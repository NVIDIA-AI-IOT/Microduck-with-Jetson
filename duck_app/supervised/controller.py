# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded robot control on the Nano, without a browser or video decoder."""
import asyncio
import contextlib
import copy
import math
import re
import time

from ..config import PHYSICAL_NAVIGATION, SIMULATION, SIM_POLICY_ACTIONS, STATE_HZ
from ..transport.direct_transport import LOOK_TARGETS
from .live_settings import load_settings
from ..tof_guard import finite
from .walking_motion import WalkingMotion, turn_yaw

SETTINGS = load_settings()
POLICY_COMPLETION_TIMEOUT_S = 12.0


def _posture_ready(policies):
    return (
        policies.get('enabled') is True
        and policies.get('mode') == 'walk'
        and type(policies.get('homed')) is bool
        and type(policies.get('sitting')) is bool
    )


def _stationary(move):
    velocities = move.get('requested', []) + move.get('applied', [])
    return len(velocities) == 6 and all(finite(value) and abs(value) <= 0.001 for value in velocities)


class LowControlRate(RuntimeError):
    """A fresh health sample may clear a temporary control-loop slowdown."""


class Controller:
    def __init__(self, shared, emit, settings=None):
        self.shared = shared
        self.emit = emit
        self.state = None
        self.state_at = 0
        self.settings = settings or SETTINGS
        self.sequence = None
        self.connected = False
        self.generation = 0
        self.active = False
        self._motion_health_polling = False

    async def observe(self):
        while True:
            began = time.monotonic()
            try:
                observation = await self.shared.call({'op': 'observe'})
                age = observation['age_s'] + (time.monotonic() - began)
                if not math.isfinite(age) or age < 0 or age > self.settings.telemetry_max_age_seconds:
                    raise RuntimeError('Robot telemetry is stale')
                if observation['sequence'] != self.sequence:
                    self.sequence = observation['sequence']
                    self.state = observation['state']
                    self.state_at = time.monotonic() - age
                    self.emit({'kind': 'telemetry', 'state': self.state})
                if not self.connected:
                    self.connected = True
                    self.emit({'kind': 'connection', 'connected': True})
            except Exception as exc:
                self.connected = False
                self.state = None
                self.sequence = None
                self.emit({'kind': 'connection', 'connected': False, 'error': str(exc)})
            await asyncio.sleep(max(0.01, 1 / STATE_HZ - (time.monotonic() - began)))

    async def read(self, method):
        return await self.shared.call({'op': 'read', 'method': method})

    async def health(self):
        health = await self.read('robot.health')
        policies = await self.read('robot.policies')
        self.emit({'kind': 'health', 'health': health, 'policies': policies})
        return health, policies

    async def poll_health(self):
        while True:
            if not self._motion_health_polling:
                try:
                    await self.health()
                except Exception as exc:
                    self.emit({'kind': 'health_error', 'error': str(exc)})
            await asyncio.sleep(3)

    def check(self, token, *, allow_fallen=False):
        if token != self.generation:
            raise RuntimeError('Stopped by user')
        if not self.connected or not self.state or time.monotonic() - self.state_at > self.settings.telemetry_max_age_seconds:
            raise RuntimeError('Robot telemetry is stale')
        safety = self.state.get('safety') or {}
        expected_fall = allow_fallen and safety.get('fallen') is True
        if (
            (safety.get('fallen') is not False and not expected_fall)
            or safety.get('limp') is not False
            or safety.get('picked_up')
        ):
            raise RuntimeError('Robot is not upright and ready')
        return self.state

    @staticmethod
    def check_health(health, settings=None):
        settings = settings or SETTINGS
        percent = health.get('battery', {}).get('percent')
        temperature = health.get('cpu_temp_c')
        if not finite(percent):
            raise RuntimeError('Robot battery reading is unavailable; wait for fresh health data')
        if percent < settings.battery_min_percent:
            raise RuntimeError(f'Battery below {settings.battery_min_percent:g}%; recharge first')
        if not SIMULATION:
            if not finite(temperature):
                raise RuntimeError('Robot CPU temperature is unavailable')
            if temperature >= settings.cpu_max_c:
                raise RuntimeError(f'Robot is too warm; let it cool below {settings.cpu_max_c:g} C')
        motor = health.get('motors', {}).get('max_c')
        if not finite(motor):
            raise RuntimeError('Robot motor temperature is unavailable')
        if motor >= settings.motor_max_c:
            raise RuntimeError('Robot motors are too warm')
        if health.get('healthy') is False:
            reason = str(health.get('reason') or 'robot reported unhealthy')
            if re.fullmatch(r'control loop at [0-9.]+ Hz, below the [0-9.]+ Hz floor', reason):
                raise LowControlRate('Robot health check failed: ' + reason)
            raise RuntimeError('Robot health check failed: ' + reason)
        if health.get('healthy') is not True:
            raise RuntimeError('Robot health verdict is unavailable')

    async def ready_health(self, guard):
        """Wait out a brief rate dip while stationary, before issuing motion."""
        deadline = time.monotonic() + 5.
        while True:
            health, policies = await self.health()
            try:
                self.check_health(health, self.settings)
            except LowControlRate:
                state = guard()
                if not _stationary(state.get('move') or {}) or time.monotonic() + .2 >= deadline:
                    raise
                await asyncio.sleep(.2)
                guard()
                continue
            return health, policies

    async def zero(self, rpc, *, upright_token=None):
        reply = await rpc('robot.stop', {})
        since = time.monotonic()
        upright_since = None
        while time.monotonic() - since < 4:
            await asyncio.sleep(0.1)
            if not (self.connected and self.state and since <= self.state_at and time.monotonic() - self.state_at < self.settings.telemetry_max_age_seconds):
                upright_since = None
                continue
            state = self.state if upright_token is None else self.check(upright_token, allow_fallen=True)
            move = state.get('move') or {}
            if not _stationary(move) or (upright_token is not None and
                    (state['safety']['fallen'] or state['policy'] not in {'stand', 'walk'})):
                upright_since = None
                continue
            if upright_token is not None:
                if upright_since is None:
                    upright_since = self.state_at
                if self.state_at - upright_since < .4:
                    continue
            return {'accepted': reply.get('accepted'), 'stop_verified': True,
                    'policy': state['policy'], 'move': move, 'safety': state['safety']}
        if upright_token is not None:
            raise RuntimeError('Could not verify a settled upright stop after the rollover')
        raise RuntimeError('Stop sent, but zero velocity was not verified')

    async def look(self, action, control):
        """Verify a stock gaze against measured head joints without changing body posture."""
        from .head_settling import HEAD_SETTLE_TIMEOUT_SECONDS, HeadSettling

        if self.active:
            raise RuntimeError('Another movement is active')
        self.active = True
        token = self.generation
        lease = heartbeat = None
        lease_errors = []
        target = copy.deepcopy(LOOK_TARGETS[action])
        result = {'action': action, 'target': target, 'pose_verified': False, 'control_commands': []}

        def guard():
            state = self.check(token)
            if lease_errors:
                raise lease_errors[0]
            if state.get('policy') not in {'sit', 'stand', 'walk'}:
                raise RuntimeError('Robot must be active before moving its head')
            if not _stationary(state.get('move') or {}):
                raise RuntimeError('Robot must be stationary before moving its head')
            return state

        try:
            health, policies = await self.ready_health(guard)
            guard()
            if policies.get('enabled') is not True or policies.get('homed') is not True:
                raise RuntimeError('Robot must be active before moving its head')
            if not isinstance(control, dict) or set(control) != {'manual_epoch', 'control_session'}:
                raise ValueError('Invalid control context')
            lease = (await self.shared.call({'op': 'claim', **control, 'duration_seconds': 0}))['token']
            heartbeat = asyncio.create_task(self._keepalive(lease, lease_errors))
            guard()
            reply = await self.shared.call({'op': 'rpc', 'token': lease, 'method': 'robot.look', 'params': target})
            result.update(reply)
            result['control_commands'].append({'method': 'robot.look', 'params': target, 'accepted': reply.get('accepted')})
            began = time.monotonic()
            settling = HeadSettling(reply.get('head') or {}, began, looking_down=action == 'look_down',
                                    simulated=SIMULATION)
            while time.monotonic() - began < HEAD_SETTLE_TIMEOUT_SECONDS:
                settled = settling.update(guard(), self.state_at)
                result['head_feedback'] = settling.feedback
                if settled:
                    # Recheck ownership before reporting a verified pose.
                    await self.shared.call({'op': 'heartbeat', 'token': lease})
                    guard()
                    result.update(pose_verified=True, settle_seconds=round(time.monotonic() - began, 4))
                    return result
                await asyncio.sleep(.02)
            raise RuntimeError('Head pose did not settle before the deadline')
        except BaseException as exc:
            exc.control_result = result
            raise
        finally:
            if heartbeat:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
            if lease:
                with contextlib.suppress(Exception):
                    await self.shared.call({'op': 'release', 'token': lease})
            self.active = False

    async def _claim(self, seconds, control, guard, *, angle_turn=False):
        health, policies = await self.ready_health(guard)
        guard()
        if not _posture_ready(policies):
            raise RuntimeError('Robot posture controller is not ready')
        if control is not None and (not isinstance(control, dict) or set(control) != {'manual_epoch', 'control_session'}):
            raise ValueError('Invalid control context')
        capabilities = await self.shared.call({'op': 'status'})
        remote_limit = capabilities.get('max_motion_seconds', 3)
        if angle_turn:
            remote_limit = capabilities.get('max_angle_turn_seconds', remote_limit)
        if remote_limit is not None and seconds > remote_limit:
            raise RuntimeError(
                'Robot control service needs the matching motion settings update before this duration can run'
            )
        claim = {'op': 'claim', **(control or {})}
        if capabilities.get('motion_protocol') == 2:
            claim['duration_seconds'] = seconds
        return (await self.shared.call(claim))['token'], capabilities

    async def _keepalive(self, lease, errors):
        next_at = time.monotonic() + 0.2
        while True:
            await asyncio.sleep(max(0, next_at - time.monotonic()))
            began = time.monotonic()
            try:
                await self.shared.call({'op': 'heartbeat', 'token': lease})
            except Exception as exc:
                errors.append(exc)
                return
            next_at = began + 0.2
            if next_at <= time.monotonic():
                next_at = time.monotonic() + 0.2

    async def action(
        self,
        action,
        seconds=None,
        control=None,
        *,
        target_degrees=None,
        stop_on_proximity=False,
    ):
        if target_degrees is not None:
            if (
                not (SIMULATION or PHYSICAL_NAVIGATION)
                or action not in {'turn_left', 'turn_right'}
                or type(target_degrees) not in (int, float)
                or not 0 < target_degrees <= 180
            ):
                raise ValueError('A turn requires an angle greater than zero and at most 180 degrees')
            if not math.isfinite(turn_yaw(self.check(self.generation))):
                raise RuntimeError('Fresh robot odometry is required for an angle turn')
        if action in LOOK_TARGETS:
            if seconds not in (None, 0):
                raise ValueError('Head direction takes no duration')
            return await self.look(action, control)
        if action == 'chirp':
            return await self.shared.call({'op': 'sound'})
        if action in {'viewer_online', 'viewer_offline'}:
            return await self.shared.call(
                {'op': 'viewer', 'live': action == 'viewer_online', 'camera_epoch': (control or {}).get('camera_epoch', 0)}
            )
        if action == 'status':
            health, policies = await self.health()
            evidence = {'health': health, 'policies': policies, 'state': self.state}
            age = time.monotonic() - self.state_at
            if self.connected and self.state and 0 <= age <= self.settings.telemetry_max_age_seconds:
                evidence['odometry'] = {'pose': self.state.get('odom'), 'age_s': age}
                follow = self.state.get('follow')
                if isinstance(follow, dict):
                    status = 'tracking' if follow.get('target') else 'searching'
                    evidence['follow'] = {**follow, 'status': status}
                else:
                    evidence['follow'] = {'status': 'off'}
            return evidence
        if action == 'stop':
            self.generation += 1

            async def stop(*_):
                return await self.shared.call({'op': 'stop'})

            return await self.zero(stop)
        return await self._run_motion(action, seconds, control, target_degrees, stop_on_proximity)

    async def available_policy_actions(self, policies=None):
        """Loaded and approved one-shots for the posture robotd currently reports."""
        catalog = await self.read('robot.skills')
        if policies is None:
            policies = await self.read('robot.policies')
        if (not _posture_ready(policies) or not policies['homed'] or not self.connected
                or time.monotonic() - self.state_at > self.settings.telemetry_max_age_seconds):
            return []
        sitting = policies['sitting']
        if (self.state or {}).get('policy') not in ({'sit'} if sitting else {'stand', 'walk'}):
            return []
        pose = 'seated' if sitting else 'standing'
        eligible = {skill['name'] for skill in catalog.get('skills', [])
                    if skill.get('entry_pose', 'standing') == pose}
        loaded = {slot['slot'] for slot in policies.get('slots', [])
                  if slot.get('path') and not slot.get('error')}
        return [name for name in SIM_POLICY_ACTIONS if name in eligible and name in loaded]

    async def _run_policy(self, action, policies, guard, actuate, token, lease_errors):
        if action not in await self.available_policy_actions(policies):
            raise RuntimeError(f'{action} is unavailable in the current posture')
        idle_policies = {'sit'} if policies['sitting'] else {'stand', 'walk'}
        guard()
        self._motion_health_polling = True
        await actuate('robot.do', {'skill': action})
        deadline = time.monotonic() + POLICY_COMPLETION_TIMEOUT_S
        rollover = action == 'roulade'
        observed = False
        while time.monotonic() < deadline:
            # The watchdog can end the lease while the one-shot rolls. After
            # sending it, only observe recovery and keep honoring operator Stop.
            if lease_errors and not rollover:
                raise lease_errors[0]
            state = self.check(token, allow_fallen=rollover)
            policy = state['policy']
            observed |= policy == action
            if observed and policy in idle_policies and (not rollover or state['safety']['fallen'] is False):
                return {'action': action, 'skill_observed': True}
            await asyncio.sleep(.05)
        if rollover and observed:
            raise RuntimeError('The rollover started, but the duck did not settle upright')
        raise RuntimeError(f'{action} did not complete a measured policy transition')

    async def _prepare_posture(self, want_sit, policies, guard, actuate):
        initialized = not policies['homed']
        if initialized:
            self.emit({'kind': 'action_event', 'event': 'initializing'})
            await actuate('robot.init')
            guard()
            deadline = time.monotonic() + 8
            while not policies['homed'] and time.monotonic() < deadline:
                await asyncio.sleep(.2)
                guard()
                policies = await self.read('robot.policies')
            if not policies['homed']:
                raise RuntimeError('Home posture was not reached; no walking started')

        # A held robot with configured models may still need an explicit enable.
        if initialized or (policies['homed'] and guard().get('policy') == 'held'):
            enabled_at = time.monotonic()
            await actuate('robot.enable', {'on': True, 'toggle': False})
            guard()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                await asyncio.sleep(.1)
                state = guard()
                if self.state_at >= enabled_at and state.get('policy') in {'stand', 'walk', 'sit'}:
                    break
            else:
                raise RuntimeError('Robot remained held after enable; no walking started')
            # Enabling can start the firmware's own transition from sit to stand.
            policies = await self.read('robot.policies')
            guard()
            if not _posture_ready(policies) or policies['homed'] is not True:
                raise RuntimeError('Robot posture controller is not ready after enable')

        posture_changed = policies['sitting'] != want_sit
        if posture_changed:
            await actuate('robot.do', {'skill': 'sit_toggle'})
            guard()
            self.emit({'kind': 'action_event', 'event': 'sitting' if want_sit else 'standing'})
        began = time.monotonic()
        settle = 1.8 if posture_changed or initialized else .2
        expected = {'sit'} if want_sit else {'stand', 'walk'}
        while time.monotonic() - began < 10:
            await asyncio.sleep(.2)
            state = guard()
            policies = await self.read('robot.policies')
            if (time.monotonic() - began >= settle and policies['sitting'] == want_sit
                    and policies['homed'] and policies.get('enabled') is True and state['policy'] in expected):
                return
        raise RuntimeError('Requested posture was not confirmed')

    async def _run_motion(self, action, seconds, control, target_degrees, stop_on_proximity):
        policy_action = SIMULATION and action in SIM_POLICY_ACTIONS
        if not policy_action and action not in {'stand', 'sit', 'forward', 'back', 'turn_left', 'turn_right'}:
            raise ValueError('Unsupported action')
        angle_turn = target_degrees is not None
        seconds = (0 if policy_action or action in {'stand', 'sit'}
                   else self.settings.duration(seconds=seconds, angle_turn=angle_turn))
        if self.active:
            raise RuntimeError('Another movement is active')
        self.active = True
        token = self.generation
        lease = heartbeat = walk = failure = None
        activated = False
        lease_errors = []
        began = time.monotonic()
        result = {'control_commands': []}

        def guard():
            state = self.check(token)
            if lease_errors:
                raise lease_errors[0]
            return state

        async def actuate(method, params=None):
            reply = await self.shared.call({'op': 'rpc', 'token': lease, 'method': method, 'params': params or {}})
            if method != 'robot.move':
                result['control_commands'].append({
                    'elapsed_s': round(time.monotonic() - began, 4), 'method': method,
                    'params': copy.deepcopy(params or {}), 'accepted': reply.get('accepted'),
                })
            return reply

        async def stop_rollover(method, params):
            if not lease_errors:
                try:
                    return await actuate(method, params)
                except (OSError, RuntimeError):
                    # The browser watchdog may have retired the lease just before Stop.
                    pass
            return await self.shared.call({'op': 'stop'})

        try:
            lease, capabilities = await self._claim(seconds, control, guard, angle_turn=angle_turn)
            heartbeat = asyncio.create_task(self._keepalive(lease, lease_errors))
            guard()
            activated = True
            await actuate('robot.stop')
            guard()
            # The pad may have changed posture between the health check and the claim.
            policies = await self.read('robot.policies')
            guard()
            if not _posture_ready(policies):
                raise RuntimeError('Robot posture controller changed; no walking started')
            result['posture_before'] = copy.deepcopy(policies)
            if policy_action:
                result.update(await self._run_policy(action, policies, guard, actuate, token, lease_errors))
                return result

            await self._prepare_posture(action == 'sit', policies, guard, actuate)
            result.update(action=action, posture='sitting' if action == 'sit' else 'standing',
                          transport=capabilities.get('transport'),
                          exclusive_control=capabilities.get('exclusive_control', True),
                          preparation_seconds=round(time.monotonic() - began, 4))
            if action in {'stand', 'sit'}:
                return result
            if capabilities.get('body_pose_release') or capabilities.get('transport') == 'stock_direct_webrtc':
                await actuate('robot.pose', {'active': False})
                guard()
                result['body_pose_released'] = True
            walk = WalkingMotion(self, action, target_degrees, result)
            await walk.run(seconds, guard, actuate, stop_on_proximity)
            return result
        except BaseException as exc:
            failure = exc
            exc.control_result = result
            raise
        finally:
            try:
                if activated:
                    verify_rollover = failure is None and action == 'roulade'
                    result.update(await self.zero(stop_rollover if action == 'roulade' else actuate,
                                                  upright_token=token if verify_rollover else None))
                    if verify_rollover:
                        result['upright_verified'] = True
                    if failure is None and walk is not None:
                        walk.record_stopped_turn(self.state, self.state_at)
            except Exception as exc:
                result['stop_error'] = str(exc)
                self.emit({'kind': 'stop_error', 'error': str(exc)})
                if failure is None:
                    failure = exc
                    exc.control_result = result
                    raise
            finally:
                if heartbeat:
                    heartbeat.cancel()
                    await asyncio.gather(heartbeat, return_exceptions=True)
                if lease:
                    with contextlib.suppress(Exception):
                        await self.shared.call({'op': 'release', 'token': lease})
                self._motion_health_polling = False
                self.active = False
                self.emit({'kind': 'action_event', 'event': 'finished', 'result': result,
                           'error': str(failure) if failure else None})
