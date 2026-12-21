# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stock MicroDuck ToF wire decoder, independent of transport and robot services.

Source: pollen-robotics/microduck @ 96b89d8, tof/src/lib.rs and
duck-ipc-proto/src/lib.rs. A distance sensor is not a learned perception policy.
This module verifies message structure, not physical range accuracy or safety.
"""
import math
import time


def decode_frame(frame):
    """Keep ST's three outcomes distinct; never turn missing returns into metres."""
    if not isinstance(frame, dict) or frame.get('rows') != 8 or frame.get('cols') != 8:
        raise ValueError('Expected an 8x8 ToF frame')
    for field in ('seq', 't_ns'):
        if type(frame.get(field)) is not int or frame[field] < 0:
            raise ValueError('Invalid ToF sequence or timestamp')
    distances, statuses = frame.get('distance_mm'), frame.get('status')
    if not isinstance(distances, list) or not isinstance(statuses, list) or len(distances) != 64 or len(statuses) != 64:
        raise ValueError('Incomplete ToF frame')
    zones = []
    for distance, status in zip(distances, statuses):
        if type(distance) is not int or not -32768 <= distance <= 32767:
            raise ValueError('Invalid signed 16-bit ToF distance')
        if type(status) is not int or not 0 <= status <= 255:
            raise ValueError('Invalid ToF status')
        kind = 'range' if status in (5, 9) and distance > 0 else 'no_target' if status == 255 else 'unusable'
        zones.append({'kind': kind, 'status': status,
                      'distance_m': distance / 1000 if kind == 'range' else None})
    return {'rows': 8, 'cols': 8, 'seq': frame['seq'], 'robot_t_ns': frame['t_ns'], 'zones': zones}


# Range sensors the stock firmware reports; the simulator reports 'sim'.
TOF_SENSORS = ('VL53L5CX', 'VL53L8CX')
APPROACH_STOP_DISTANCE_M = .18
# Older readings cannot permit motion. Display-only freshness is looser.
MOTION_TOF_MAX_AGE_S = .25
# The simulator forward brake that peer.js enforces and the dashboard draws:
# the six upper rows of the four central columns, excluding the two floor rows.
FORWARD_BRAKE = {'rows': 6, 'first_col': 2, 'last_col': 5, 'min_range_m': .12, 'max_range_m': 4.0,
                 'stop_distance_m': .20, 'max_age_s': MOTION_TOF_MAX_AGE_S}


class ToFUnavailable(RuntimeError):
    """A fresh, complete range grid is unavailable."""


def approach_clearance_m(tof):
    """Use the received robot ranges to veto an approach, including during a burst."""
    age = tof.get('receive_age_s')
    zones = tof.get('zones') or []
    if (tof.get('available') is not True or type(age) not in (int, float) or not 0 <= age <= MOTION_TOF_MAX_AGE_S
            or tof.get('rows') != 8 or tof.get('cols') != 8 or len(zones) != 64):
        raise ToFUnavailable('I stopped because fresh ToF readings were unavailable.')
    # Include low objects in the bottom rows. A measured surface can be the
    # target, the floor, or another obstacle; the range alone cannot identify it.
    distances = [zone['distance_m'] for i, zone in enumerate(zones)
                 if 2 <= i % 8 <= 5 and zone['kind'] == 'range']
    if not distances:
        raise ToFUnavailable('I stopped because ToF could not measure a surface ahead.')
    nearest = min(distances)
    if nearest <= APPROACH_STOP_DISTANCE_M:
        raise RuntimeError(f'I stopped because ToF measured a surface {nearest * 100:.1f} cm ahead '
                           f'(stop distance {APPROACH_STOP_DISTANCE_M * 100:.0f} cm).')
    return nearest


class RemoteTofStream:
    """Consume tof.frame notifications on an already established WebRTC channel.

    The robot's monotonic timestamp and the Nano's clock have unrelated origins.
    Reception age alone cannot bound sensor/network delay. Diagnostics expose
    that uncertainty explicitly; this object cannot authorize an approach.
    Call reset on every connection/subscription change, including robot reboot.
    """
    def __init__(self, clock=time.monotonic, *, simulation=False):
        self.clock = clock
        self.simulation = simulation
        self.reset()

    def reset(self):
        self.sensor = None
        self.frame = None
        self.received_at = None

    def subscribe(self, result):
        self.reset()
        if not isinstance(result, dict) or result.get('accepted') is not True:
            raise ValueError('ToF subscription unavailable')
        sensors = ('sim',) if self.simulation else TOF_SENSORS
        if result.get('sensor') not in sensors:
            raise ValueError('Unrecognized ToF sensor for this target')
        if result.get('rows') != 8 or result.get('cols') != 8:
            raise ValueError('Unsupported ToF resolution')
        self.sensor = result['sensor']

    def receive(self, message):
        if self.sensor is None:
            raise ValueError('Subscribe to this robot before reading ToF')
        if not isinstance(message, dict) or message.get('method') != 'tof.frame':
            raise ValueError('Expected a tof.frame notification')
        frame = decode_frame(message.get('params'))
        if self.frame and (frame['seq'] <= self.frame['seq'] or
                           frame['robot_t_ns'] <= self.frame['robot_t_ns']):
            raise ValueError('Repeated or reordered ToF frame; reset on reconnect')
        self.frame, self.received_at = frame, self.clock()

    def snapshot(self, max_receive_age_s):
        if type(max_receive_age_s) not in (int, float) or not math.isfinite(max_receive_age_s) or max_receive_age_s <= 0:
            raise ValueError('A finite positive receive-age limit is required')
        if self.frame is None:
            raise ValueError('No ToF frame received')
        age = self.clock() - self.received_at
        if not 0 <= age <= max_receive_age_s:
            raise ValueError('ToF reception is stale')
        # The caller receives an independent structure; it cannot alter ordering
        # checks by changing a previous diagnostic snapshot.
        import copy
        return {**copy.deepcopy(self.frame), 'sensor': self.sensor, 'receive_age_s': age,
                'sensor_age_verified': False, 'hardware_verified': False,
                'usable_for_motion': False}
