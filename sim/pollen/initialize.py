#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enable Pollen's simulation policy and wait until the real body is ready for a client."""

import argparse
import json
import socket
import time
from pathlib import Path


def initialize(runtime: Path, port: int, timeout: float = 20) -> None:
    """Use native Pollen startup; wait through recovery without changing client safety."""
    with socket.create_connection(('127.0.0.1', port), timeout=3) as body, socket.socket(socket.AF_UNIX) as robot:
        robot.settimeout(3)
        deadline = time.monotonic() + timeout
        while True:
            try:
                robot.connect(str(runtime / 'robot.sock'))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Pollen robot socket did not become ready')
                time.sleep(.1)
        body_file, robot_file = body.makefile('rwb', buffering=0), robot.makefile('rwb', buffering=0)

        def exchange(stream, request):
            stream.write(json.dumps(request).encode() + b'\n')
            line = stream.readline()
            if not line:
                raise RuntimeError('Simulation connection closed')
            result = json.loads(line)
            if 'error' in result:
                raise RuntimeError(str(result['error']))
            return result

        def rpc(method, params=None):
            return exchange(robot_file, {'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}})['result']

        exchange(body_file, {'op': 'hello', 'protocol': 1})
        try:
            if rpc('robot.enable', {'on': True, 'toggle': False}).get('accepted') is not True:
                raise RuntimeError('Pollen refused to enable')
            deadline = time.monotonic() + timeout
            ready_since, previous_time = None, None
            last_blocker = "no advancing samples"
            while time.monotonic() < deadline:
                policies, health = rpc('robot.policies'), rpc('robot.health')
                state = exchange(body_file, {'op': 'read'})
                advancing = previous_time is None or state['sim_time'] > previous_time
                previous_time = state['sim_time']
                ready = (policies.get('homed') is True and policies.get('enabled') is True
                         and policies.get('sitting') is False and health.get('healthy') is True
                         and state['imu']['gravity'][2] < -.9 and state['trunk_z'] > .1 and advancing)
                if ready:
                    if ready_since is None:
                        ready_since = time.monotonic()
                    if time.monotonic() - ready_since >= 1:
                        print('Pollen is homed, healthy and standing; the client may now connect.')
                        return
                else:
                    ready_since = None
                    last_blocker = (health.get('reason') if not health.get('healthy') else None) or (
                        f"homed={policies.get('homed')}, enabled={policies.get('enabled')}, "
                        f"sitting={policies.get('sitting')}, trunk_z={state['trunk_z']:.3f} m, "
                        f"gravity_z={state['imu']['gravity'][2]:.3f}, advancing={advancing}")
                time.sleep(.1)
            raise RuntimeError(f'Pollen did not remain homed, healthy and standing: {last_blocker}')
        except Exception:
            rpc('robot.stop')
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', required=True, type=Path, help='Host directory mounted as /runtime in the simulator container')
    parser.add_argument('--port', type=int, default=7801, help='Isaac body port on loopback')
    args = parser.parse_args()
    initialize(args.runtime, args.port)
