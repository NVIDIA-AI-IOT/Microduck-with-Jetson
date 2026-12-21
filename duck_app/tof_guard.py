# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MicroDuck's real tof.stream protocol; fail-closed range checks, no motor I/O.

Pinned firmware source: microduck 96b89d8, tof/src/lib.rs and duck-ipc-proto.
5/9 are usable ST range statuses; 255 means no target, not a measured clearance.
"""
import asyncio
import copy
import json
import math
import time

MAX_AGE_S = .25
VALID_STATUS = {5, 9}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def ranges(snapshot):
    """Return the 64 zone ranges in metres, with None for unusable zones."""
    if not isinstance(snapshot, dict) or snapshot.get('available') is not True:
        raise RuntimeError('ToF sensor unavailable')
    age = snapshot.get('age_s')
    frame = snapshot.get('frame', {})
    if not finite(age) or not 0 <= age <= MAX_AGE_S:
        raise RuntimeError('ToF readings are stale')
    if frame.get('rows') != 8 or frame.get('cols') != 8:
        raise RuntimeError('Expected an 8x8 ToF frame')
    distances_mm = frame.get('distance_mm')
    statuses = frame.get('status')
    if (not isinstance(distances_mm, list) or not isinstance(statuses, list)
            or len(distances_mm) != 64 or len(statuses) != 64):
        raise RuntimeError('Incomplete ToF frame')
    result = []
    for distance, code in zip(distances_mm, statuses):
        if type(code) is not int or not 0 <= code <= 255:
            raise RuntimeError('Invalid ToF status')
        if type(distance) is not int:
            raise RuntimeError('Invalid ToF distance')
        result.append(distance / 1000 if code in VALID_STATUS and 0 < distance <= 4000 else None)
    return result


class TofObserver:
    """One local sensor subscription; retain only its newest frame."""

    def __init__(self, path='/run/tofd/tof.sock', clock_ns=time.monotonic_ns):
        self.path = path
        self.clock_ns = clock_ns
        self.frame = None
        self.sensor = None
        self.reason = 'ToF not connected'

    def ingest(self, frame):
        if not isinstance(frame, dict):
            raise ValueError('Invalid ToF frame')
        stamp = frame.get('t_ns')
        seq = frame.get('seq')
        if type(stamp) is not int or stamp <= 0 or type(seq) is not int or seq < 0:
            raise ValueError('ToF requires firmware monotonic timestamps and sequence numbers')
        if self.frame and (seq <= self.frame['seq'] or stamp <= self.frame['t_ns']):
            raise ValueError('Repeated or reordered ToF frame')
        age = (self.clock_ns() - stamp) / 1e9
        ranges({'available': True, 'age_s': age, 'frame': frame})
        self.frame = copy.deepcopy(frame)

    def snapshot(self):
        if not self.sensor or self.frame is None:
            raise RuntimeError(self.reason or 'ToF has no fresh readings')
        result = {'available': True, 'sensor': self.sensor,
                  'age_s': (self.clock_ns() - self.frame['t_ns']) / 1e9,
                  'frame': copy.deepcopy(self.frame)}
        ranges(result)
        return result

    async def run(self):
        while True:
            writer = None
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(self.path), 1)
                writer.write(b'{"jsonrpc":"2.0","id":1,"method":"tof.stream","params":{}}\n')
                await writer.drain()
                while True:
                    raw = await asyncio.wait_for(reader.readline(), 1)
                    if not raw:
                        raise ConnectionError('ToF socket closed')
                    message = json.loads(raw)
                    if message.get('id') == 1:
                        info = message.get('result', {})
                        self.sensor = info.get('sensor') if info.get('accepted') is True else None
                        self.reason = info.get('unavailable') or 'ToF subscription unavailable'
                        if self.sensor not in ('VL53L5CX', 'VL53L8CX'):
                            raise RuntimeError(self.reason)
                    elif message.get('method') == 'tof.frame':
                        self.ingest(message.get('params'))
            except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
                self.reason = str(exc)
            finally:
                self.frame = None
                self.sensor = None
                if writer:
                    writer.close()
            await asyncio.sleep(1)
