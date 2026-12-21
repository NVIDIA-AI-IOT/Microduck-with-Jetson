# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timed gait commands and odometry feedback for a single authorized movement."""
import asyncio
import contextlib
import copy
import math
import time

from ..transport.direct_transport import motion_twist
from ..tof_guard import finite
from ..perception.tof_protocol import ToFUnavailable, approach_clearance_m


TURN_TOLERANCE_DEGREES = 5.0
# Consecutive odometry samples further apart, or a larger yaw step between
# them, cannot measure a turn or walk.
ODOMETRY_MAX_GAP_S = 0.35
ODOMETRY_MAX_YAW_STEP_RAD = 0.7


def turn_yaw(state):
    yaw = ((state or {}).get('odom') or {}).get('yaw')
    return yaw if finite(yaw) else math.nan


def turn_feedback(trace):
    """Integrate increasing, fresh odometry samples across the yaw wrap."""
    if len(trace) < 2:
        return None
    previous = None
    rotation = 0.0
    for sample in trace:
        elapsed, yaw = sample.get('elapsed_s'), turn_yaw(sample)
        if not finite(elapsed) or not math.isfinite(yaw):
            return None
        if previous is not None:
            gap = elapsed - previous[0]
            delta = math.remainder(yaw - previous[1], math.tau)
            if not 0 < gap <= ODOMETRY_MAX_GAP_S or abs(delta) > ODOMETRY_MAX_YAW_STEP_RAD:
                return None
            rotation += delta
        previous = elapsed, yaw
    return {'source': 'robot_odometry_estimate', 'heading_change_deg': round(math.degrees(rotation), 2)}


def walk_command_feedback(trace, action):
    """Compare a continuous window of robotd's applied command with forward-axis odometry."""
    sign = 1 if action == 'forward' else -1
    samples = []
    limits = set()
    under_speed_since = None
    for sample in trace:
        if sample['elapsed_s'] < 0.15:
            continue
        move = sample.get('move') or {}
        requested, applied = move.get('requested'), move.get('applied')
        if not all(isinstance(v, list) and len(v) == 3 and all(map(finite, v)) for v in (requested, applied)):
            return {'command_status': 'insufficient_evidence'}
        safety = sample.get('safety') or {}
        active_limits = [flag for flag in ('limp', 'fallen', 'picked_up') if safety.get(flag)]
        if active_limits:
            return {'command_status': 'limited', 'limited_by': active_limits}
        if sign * requested[0] <= 0.01:
            under_speed_since = None
            samples.clear()
            limits.clear()
            continue
        samples.append(sample)
        limits.update(move.get('limited_by') or [])
        if sign * applied[0] < 0.65 * sign * requested[0] and not move.get('limited_by'):
            if under_speed_since is None:
                under_speed_since = sample['elapsed_s']
        else:
            under_speed_since = None
    if (
        len(samples) < 3
        or samples[-1]['elapsed_s'] - samples[0]['elapsed_s'] < 0.25
        or any(not 0 < b['elapsed_s'] - a['elapsed_s'] <= ODOMETRY_MAX_GAP_S for a, b in zip(samples, samples[1:]))
    ):
        return {'command_status': 'insufficient_evidence'}
    # An ordinary acceleration ramp can cross the threshold briefly.
    if under_speed_since is not None and samples[-1]['elapsed_s'] - under_speed_since >= .25:
        limits.add('applied_velocity_reduced')
    if limits:
        return {'command_status': 'limited', 'limited_by': sorted(limits)}
    yaw = turn_yaw(samples[0])
    if not math.isfinite(yaw):
        return {'command_status': 'insufficient_evidence'}
    start, end = (sample['odom']['position'] for sample in (samples[0], samples[-1]))
    progress = sign * ((end[0] - start[0]) * math.cos(yaw) + (end[1] - start[1]) * math.sin(yaw))
    expected = sum(
        (b['elapsed_s'] - a['elapsed_s']) * sign * a['move']['applied'][0]
        for a, b in zip(samples, samples[1:])
    )
    return {
        'command_status': 'applied_little_progress' if progress < min(0.015, 0.30 * expected) else 'progress',
        'along_command_m': round(progress, 5),
    }


def movement_feedback(trace, action):
    """Describe the robot's position estimate, without claiming measured travel.

    Ignore the initial posture transition. A nearly static late window is useful
    evidence of a stalled gait; the policy name alone only says which model ran.
    Missing, short or discontinuous telemetry cannot establish this condition.
    """
    if action not in {'forward', 'back'}:
        return None
    points = []
    for sample in trace:
        position = (sample.get('odom') or {}).get('position')
        elapsed = sample.get('elapsed_s')
        if (
            not finite(elapsed)
            or not isinstance(position, list)
            or len(position) != 3
            or not all(map(finite, position))
        ):
            return None
        points.append((elapsed, position))
    if len(points) < 2:
        return None

    def horizontal_distance(first, second):
        return math.hypot(first[0] - second[0], first[1] - second[1])

    tail = [p for p in points if p[0] >= max(0.6, points[-1][0] - 1.1)]
    coverage = tail[-1][0] - tail[0][0] if len(tail) > 1 else 0
    continuous = all(0 < b[0] - a[0] <= ODOMETRY_MAX_GAP_S for a, b in zip(tail, tail[1:]))
    span = max((horizontal_distance(a[1], b[1]) for a in tail for b in tail), default=0)
    return {
        **walk_command_feedback(trace, action),
        'source': 'robot_odometry_estimate',
        'horizontal_change_m': round(horizontal_distance(points[0][1], points[-1][1]), 5),
        'height_change_m': round(points[-1][1][2] - points[0][1][2], 5),
        'late_window_s': round(coverage, 4),
        'late_position_span_m': round(span, 5),
        'little_progress': len(tail) >= 5 and coverage >= 0.85 and continuous and span < 0.003,
    }


class TurnOdometryGap(RuntimeError):
    """Heading samples were too far apart to measure a commanded turn."""


class WalkingMotion:
    """Track a walk through command and final stop measurement."""

    def __init__(self, controller, action, target_degrees, result):
        self.controller = controller
        self.action = action
        self.target_degrees = target_degrees
        self.result = result
        self.direction = 1 if action == 'turn_left' else -1

    def _reached_angle(self, state, commands):
        stamp = self.controller.state_at
        if time.monotonic() - stamp > ODOMETRY_MAX_GAP_S:
            raise TurnOdometryGap('Robot odometry was lost during the turn')
        if stamp == self.angle_at:
            return False
        yaw = turn_yaw(state)
        gap = stamp - self.angle_at
        delta = math.remainder(yaw - self.angle_yaw, math.tau)
        if gap <= 0 or not math.isfinite(delta) or abs(delta) > ODOMETRY_MAX_YAW_STEP_RAD:
            raise RuntimeError('Robot odometry was discontinuous during the turn')
        if gap > ODOMETRY_MAX_GAP_S:
            raise TurnOdometryGap('Robot odometry was discontinuous during the turn')
        self.rotation += delta
        self.angle_at, self.angle_yaw = stamp, yaw
        # Begin stopping early enough to account for the gait coasting.
        lead = min(4., max(0., self.direction * math.degrees(delta) / gap * .12))
        return commands > 0 and self.direction * math.degrees(self.rotation) + lead >= self.target_degrees

    def _record_state(self, state, stamp, twist):
        if stamp != self.trace_at:
            self.trace_at = stamp
            sample = {'elapsed_s': round(time.monotonic() - self.started, 4), 'policy': state.get('policy')}
            for field in ('move', 'odom', 'joints', 'targets', 'safety'):
                sample[field] = copy.deepcopy(state.get(field))
            self.result['motion_trace'].append(sample)
        if state['policy'] not in {'stand', 'walk'}:
            raise RuntimeError('Walking posture changed; stopped')
        if time.monotonic() - self.started > .3 and stamp != self.checked_at:
            self.checked_at = stamp
            requested = (state.get('move') or {}).get('requested', [])
            changed = len(requested) != 3 or not all(
                abs(value - twist[axis]) <= .01 for value, axis in zip(requested, ('vx', 'vy', 'vyaw')))
            self.overwritten = self.overwritten + 1 if changed else 0
            if self.overwritten >= 3:
                raise RuntimeError('Another control request changed movement; stopped')

    async def run(self, seconds, guard, actuate, stop_on_proximity):
        controller = self.controller
        result = self.result
        await controller.ready_health(guard)
        state = guard()
        twist = motion_twist(controller.settings, self.action)
        if self.target_degrees is not None:
            self.angle_at, self.angle_yaw = controller.state_at, turn_yaw(state)
            if not math.isfinite(self.angle_yaw) or time.monotonic() - self.angle_at > ODOMETRY_MAX_GAP_S:
                raise RuntimeError('Fresh robot odometry is required for an angle turn')
            self.rotation = 0.
            result['target_degrees'] = self.target_degrees
        self.started = time.monotonic()
        deadline = self.started + seconds
        alignment_turn = self.target_degrees is not None and stop_on_proximity
        count = 0
        walking = False
        self.overwritten, self.checked_at, self.trace_at = 0, -1, None
        result.update(twist=twist, requested_seconds=seconds, direction_verified=False, motion_trace=[])
        health_at = time.monotonic()
        controller._motion_health_polling = True
        controller.emit({'kind': 'action_event', 'event': 'moving', 'action': self.action, 'seconds': seconds})
        stop_started = False

        async def timed_stop():
            nonlocal stop_started
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            stop_started = True
            with contextlib.suppress(Exception):
                await actuate('robot.stop')

        timer = asyncio.create_task(timed_stop())
        try:
            while time.monotonic() < deadline and not stop_started:
                state = guard()
                walking |= state['policy'] == 'walk'
                if time.monotonic() - health_at >= controller.settings.health_poll_seconds:
                    controller.check_health(await controller.read('robot.health'), controller.settings)
                    health_at = time.monotonic()
                    state = guard()
                if self.target_degrees is not None:
                    try:
                        if self._reached_angle(state, count):
                            break
                    except TurnOdometryGap:
                        if not alignment_turn:
                            raise
                        result['turn_odometry_lost'] = True
                        break
                self._record_state(state, controller.state_at, twist)
                # A health RPC can yield across the deadline.
                if stop_started or time.monotonic() >= deadline:
                    break
                if stop_on_proximity and twist['vx'] > 0:
                    try:
                        approach_clearance_m(controller.shared.tof_status())
                    except ToFUnavailable as exc:
                        result.update(tof_unavailable=True, proximity_stop=str(exc))
                        break
                    except RuntimeError as exc:
                        result['proximity_stop'] = str(exc)
                        break
                if count and deadline - time.monotonic() <= .1:
                    await timer
                    break
                at = time.monotonic()
                await actuate('robot.move', twist)
                count += 1
                await asyncio.sleep(max(0, min(.1 - (time.monotonic() - at), deadline - time.monotonic())))
        finally:
            # A stop already sent must finish before the controller verifies zero velocity.
            if not stop_started and time.monotonic() < deadline:
                timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

        paused = 'proximity_stop' in result or result.get('turn_odometry_lost')
        elapsed = round(min(seconds, time.monotonic() - self.started), 3) if self.target_degrees is not None or paused else seconds
        result.update(seconds=elapsed, twist=twist, commands_acknowledged=count,
                      walking_policy_observed=walking, exact_steps_verified=False)
        if not walking and not paused:
            raise RuntimeError('Commands accepted, but walking was not observed')
        feedback = movement_feedback(result['motion_trace'], self.action)
        if feedback:
            result['movement_feedback'] = feedback
            if feedback['little_progress']:
                result.setdefault('warnings', []).append('Odometry estimates little progress; physical travel is not verified.')

    def record_stopped_turn(self, state, stamp):
        if self.result.get('turn_odometry_lost'):
            self.result['angle_target_reached'] = False
            return
        if self.target_degrees is not None:
            stop_delta = math.remainder(turn_yaw(state) - self.angle_yaw, math.tau)
            self.result['angle_target_reached'] = False
            if math.isfinite(stop_delta) and abs(stop_delta) <= ODOMETRY_MAX_YAW_STEP_RAD:
                observed = round(math.degrees(self.rotation + stop_delta), 2)
                self.result['turn_feedback'] = {'source': 'robot_odometry_estimate',
                                                'heading_change_deg': observed, 'window': 'through_stop'}
                directed = self.direction * observed
                self.result['angle_target_reached'] = (
                    directed > 0 and abs(directed - self.target_degrees) <= TURN_TOLERANCE_DEGREES)
        elif self.action in {'turn_left', 'turn_right'}:
            trace = self.result['motion_trace']
            stopped = turn_feedback(trace + [{'elapsed_s': stamp - self.started, 'odom': (state or {}).get('odom')}])
            feedback = stopped or turn_feedback(trace)
            if feedback is not None:
                self.result['turn_feedback'] = {**feedback, 'window': 'through_stop' if stopped else 'during_command'}
