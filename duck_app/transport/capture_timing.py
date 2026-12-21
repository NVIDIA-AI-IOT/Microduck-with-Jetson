# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pair WebRTC captures with robot pose and ToF on the robot clock."""
import copy
import math

from ..perception.approach_geometry import vector


TOF_MAX_RECEIVE_AGE = .5
# At the supported 10 Hz subscription a pair spans 100 ms. Never interpolate
# across a dropped sample or associate depth beyond the existing 150 ms limit.
CAPTURE_MAX_GAP_NS = 150_000_000
CAPTURE_MAX_AGE_S = .350


class FrameNotReady(RuntimeError):
    """The next exposure can have a fresh timestamp and matching pose."""


def _pose_at_capture(before, after, stamp):
    """Reconstruct measured poses on robot CLOCK_MONOTONIC. Commands stay discrete."""
    span = after['t_ns'] - before['t_ns']
    fraction = (stamp - before['t_ns']) / span if span else 0.

    def blend(a, b, size):
        return [(1-fraction)*u + fraction*v for u, v in zip(vector(a, size), vector(b, size))]

    def rotation(a, b):
        # WXYZ quaternions q and -q describe the same orientation.
        a, b = vector(a, 4), vector(b, 4)
        na, nb = math.hypot(*a), math.hypot(*b)
        if min(na, nb) < 1e-9:
            raise RuntimeError('Invalid capture pose quaternion')
        a, b = [v / na for v in a], [v / nb for v in b]
        dot = sum(u*v for u, v in zip(a, b))
        if dot < 0:
            b, dot = [-v for v in b], -dot
        if dot > .9995:
            q = blend(a, b, 4)
            return [v / math.hypot(*q) for v in q]
        angle = math.acos(dot)
        a_weight, b_weight = math.sin((1-fraction)*angle), math.sin(fraction*angle)
        return [(a_weight*u + b_weight*v) / math.sin(angle) for u, v in zip(a, b)]

    def pose(a, b):
        return {'pos': blend(a['pos'], b['pos'], 3), 'quat': rotation(a['quat'], b['quat'])}

    state = copy.deepcopy(before)
    state['t_ns'] = stamp
    state['t'] = (1-fraction)*before['t'] + fraction*after['t']
    state['joints'] = blend(before['joints'], after['joints'], len(before['joints']))
    state['imu']['quat'] = rotation(before['imu']['quat'], after['imu']['quat'])
    if 'gyro' in state['imu']:
        state['imu']['gyro'] = blend(before['imu']['gyro'], after['imu']['gyro'], 3)
    start, end = before['odom'], after['odom']
    yaw_a, yaw_b = vector([start['yaw'], end['yaw']], 2)
    yaw = yaw_a + fraction*math.remainder(yaw_b - yaw_a, 2*math.pi)
    state['odom'].update(position=blend(start['position'], end['position'], 3),
                         yaw=math.remainder(yaw, 2*math.pi))
    state['frames'] = {name: pose(p, after['frames'][name]) for name, p in before['frames'].items()}
    if 'camera' not in state['frames']:
        raise RuntimeError('Robot telemetry has no camera pose')
    if 'skeleton' in state:
        if len(before['skeleton']) != len(after['skeleton']):
            raise RuntimeError('Robot skeleton changed between capture samples')
        state['skeleton'] = [pose(a, b) for a, b in zip(before['skeleton'], after['skeleton'])]
    return state


def pair_capture(states, depths, stamp, current, sensor):
    """Reconstruct a capture from buffered telemetry without changing the buffers."""
    def at(t):
        left = next((s for s, _ in reversed(states) if s['t_ns'] <= t), None)
        right = next((s for s, _ in states if s['t_ns'] >= t), None)
        if left is None or right is None or right['t_ns'] - left['t_ns'] > CAPTURE_MAX_GAP_NS:
            return None
        return _pose_at_capture(left, right, t), (left['t_ns'], right['t_ns'])

    latest, received_at = states[-1]
    age = (latest['t_ns'] - stamp) / 1e9 + current - received_at
    if not 0 <= age <= CAPTURE_MAX_AGE_S:
        raise FrameNotReady('Native camera capture is stale')
    camera = at(stamp)
    if camera is None:
        raise FrameNotReady('No matching robot pose around camera capture')
    state, bracket = camera
    snapshot = {'state': state, 'state_bracket_ns': bracket,
                'shared_control': {'telemetry_age_s': current - received_at},
                'tof': {'available': False, 'error': 'No time-matched ToF frame'}}
    for depth, received in sorted(depths, key=lambda row: abs(row[0]['robot_t_ns'] - stamp)):
        dt = depth['robot_t_ns'] - stamp
        if abs(dt) > CAPTURE_MAX_GAP_NS:
            break
        if not 0 <= current - received <= TOF_MAX_RECEIVE_AGE:
            continue
        depth_pose = at(depth['robot_t_ns'])
        if depth_pose is not None:
            snapshot['tof'] = {'available': True, **copy.deepcopy(depth), 'sensor': sensor,
                               'receive_age_s': current - received, 'usable_for_motion': False,
                               'hardware_verified': False, 'sensor_age_verified': False}
            snapshot['tof_state'], snapshot['tof_state_bracket_ns'] = depth_pose
            break
    return snapshot, age
