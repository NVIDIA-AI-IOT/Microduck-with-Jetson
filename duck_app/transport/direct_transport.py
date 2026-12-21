# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supervised, camera-independent stock WebRTC control from the Jetson.

Only one new application request can arm its exact controller action.
Permits, claims and queued commands are discarded on stop or connection loss.
The peer is a transport, never an agent; no robot services are installed.
"""
import asyncio
from collections import deque
import copy
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time

from ..tof_guard import finite
from ..perception.tof_protocol import FORWARD_BRAKE, RemoteTofStream
from ..config import PHYSICAL_NAVIGATION, SIMULATION, SIM_POLICY_ACTIONS, SIGNAL_PORT, ROBOT_WEB_PORT, STATE_HZ
from .capture_timing import CAPTURE_MAX_GAP_NS, TOF_MAX_RECEIVE_AGE, FrameNotReady, pair_capture


# Stock robot RPCs the application may send, and the peer's own lease and frame calls.
# direct_peer enforces the same lists, adding robot.subscribe for its telemetry stream.
READS = {'robot.model', 'robot.health', 'robot.policies', 'robot.skills'}
PHYSICAL = {'robot.move', 'robot.pose', 'robot.init', 'robot.enable', 'robot.do', 'robot.sound', 'robot.look'}
PEER_INTERNAL = {'__lease', '__heartbeat', '__release', '__frame'}
# Longest side of a head-camera frame sent to the vision model.
FRAME_MAX_SIDE = 768
MOTIONS = {'forward', 'back', 'turn_left', 'turn_right'}


# Gaze points in the stock API's trunk frame (+X forward, +Y left, +Z up).
# The firmware solves and clamps its own joint targets; these are directions,
# not calibrated camera viewpoints or application-side servo angles.
LOOK_TARGETS = {
    'look_up': {'x': 1.0, 'y': 0.0, 'z': .5, 'neck_pitch': 0.0},
    'look_down': {'x': 1.0, 'y': 0.0, 'z': -.5, 'neck_pitch': 0.0},
    'look_left': {'x': 1.0, 'y': .5, 'z': 0.0, 'neck_pitch': 0.0},
    'look_right': {'x': 1.0, 'y': -.5, 'z': 0.0, 'neck_pitch': 0.0},
    'look_center': {'x': 1.0, 'y': 0.0, 'z': 0.0, 'neck_pitch': 0.0},
}
HEALTH_MAX_AGE = 5




def motion_twist(settings, action, *, close_turn=False):
    if action == 'forward':
        return {'vx': settings.forward_speed_mps, 'vy': 0, 'vyaw': 0}
    if action == 'back':
        return {'vx': -settings.reverse_speed_mps, 'vy': 0, 'vyaw': 0}
    # The simulated VelStand gait sustains yaw while stepping forward.
    vx = 0
    if SIMULATION:
        vx = getattr(settings, 'sim_turn_forward_speed_mps', None) or 0
    if close_turn:
        # A forward-assisted arc can pass a nearby target before facing it.
        # Use the same stock walker with a smaller forward input.
        vx = min(vx, .09)
    return {'vx': vx, 'vy': 0, 'vyaw': settings.turn_speed_radps if action == 'turn_left' else -settings.turn_speed_radps}


def _matches_command(params, expected):
    return (set(params) == set(expected)
            and not any(not finite(params[k]) or abs(params[k] - v) > 1e-12 for k, v in expected.items()))


class DirectTransport:
    def __init__(self, host, serial, emit, settings, *, clock=time.monotonic, sender=None):
        self.host = str(ipaddress.IPv4Address(host))
        if not isinstance(serial, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', serial):
            raise ValueError('A pinned robot serial is required for direct control')
        self.robot_serial, self.emit, self.settings, self.clock = serial, emit, settings, clock
        self.sender = sender
        self.lock = threading.RLock()
        self.camera_peer_id = None
        self.capture_changed = threading.Condition(self.lock)
        self.capture_states = deque(maxlen=64)
        self.capture_depths = deque(maxlen=32)
        self.video_info = None
        self.video_report = None
        self.last_capture_stamp = None
        self.session = secrets.token_hex(16)
        self.state = None
        self.state_at = 0
        self.sequence = None
        self.connected = False
        self.closed = False
        self.lease = None
        self.permit = None
        self.authorization = None
        self.pending = {}
        self.pending_methods = {}
        self.process = None
        self.reader = self.stderr_reader = None
        self.policies = None
        self.policies_at = None
        self.health = None
        self.health_at = None
        self.health_session = None
        self.tof = RemoteTofStream(clock, simulation=SIMULATION)
        self._reset_tof('Waiting for ToF subscription')
        self.last_error = 'Direct robot connection is starting'
        self.last_invalidation = None
        self._stop_pending = None
        self.io_lock = asyncio.Lock()
        self.peer_epoch = 0

    def _ready(self):
        return bool(not self.closed and self.connected and self.state is not None
                    and 0 <= self.clock() - self.state_at < self.settings.telemetry_max_age_seconds)

    def camera_status(self):
        """Actual backend decoder activity; never a prerequisite for motor control."""
        with self.lock:
            report = self.video_report or {}
            stamp = report.get('frame_at')
            age = None if stamp is None else self.clock() - stamp
            live = bool(self.connected and not self.closed and age is not None and 0 <= age < 1.)
            return {'camera_live': live, 'video_live': live, 'camera_signal': 'unverified',
                    'camera_transport': 'backend_webrtc', 'camera_client': None,
                    'camera_epoch': self.session, 'frame_age_seconds': age,
                    'frame_sequence': report.get('sequence', 0),
                    'video': {k: report[k] for k in ('width', 'height') if k in report},
                    'fps': report.get('fps', 0) if live else 0}

    def _receive_video_status(self, message):
        sampled, age = message.get('sampled_at'), message.get('frame_age_s')
        sequence, fps = message.get('sequence'), message.get('fps')
        if (not finite(sampled) or not finite(age) or age < 0
                or type(sequence) is not int or sequence < 1
                or not finite(fps) or not 0 <= fps <= 240
                or any(type(message.get(k)) is not int or not 1 <= message[k] <= 4096
                       for k in ('width', 'height'))):
            self.video_report = None
            return
        if self.video_report and sequence <= self.video_report['sequence']:
            return
        self.video_report = {k: message[k] for k in ('sequence', 'width', 'height', 'fps')}
        self.video_report['frame_at'] = sampled - age

    def clear_health(self):
        with self.lock:
            self.health = self.health_at = self.health_session = None

    def health_status(self, control_session):
        """Health has its own receipt age; it never makes telemetry ready."""
        with self.lock:
            age = None if self.health_at is None else self.clock() - self.health_at
            fresh = bool(self.connected and not self.closed and self.health is not None
                         and self.health_session == self.session == control_session
                         and age is not None and 0 <= age < HEALTH_MAX_AGE)
            result = {'health_fresh': fresh, 'health_age_s': age}
            if fresh:
                result['health'] = copy.deepcopy(self.health)
            return result

    def _reset_tof(self, reason):
        self.tof.reset()
        self.capture_depths.clear()
        self.tof_error = reason
        self.tof_subscription_received = False
        self.tof_pending_frame = None

    def _receive_tof_frame(self, message):
        try:
            sampled, age = message.get('sampled_at'), message.get('frame_age_s')
            if not finite(sampled) or not finite(age) or age < 0:
                raise ValueError('Invalid ToF receipt timestamp')
            self.tof.receive({'method': 'tof.frame', 'params': message.get('frame')})
            # Preserve the browser receipt time through both IPC hops. The
            # robot's t_ns has another clock origin and is not a Nano timestamp.
            self.tof.received_at = sampled - age
            self.capture_depths.append((self.tof.frame, self.tof.received_at))
            self.tof_error = None
            self.capture_changed.notify_all()
        except ValueError as exc:
            self.tof_error = str(exc)

    def tof_status(self):
        """Display-only depth; independent receipt freshness never permits motion."""
        with self.lock:
            error = self.tof_error
            if not self.connected or self.closed:
                error = 'Direct control channel is disconnected'
            if not error:
                try:
                    return {'available': True, 'forward_brake': FORWARD_BRAKE, **self.tof.snapshot(TOF_MAX_RECEIVE_AGE)}
                except ValueError as exc:
                    error = str(exc)
            result = {'available': False, 'error': error, 'usable_for_motion': False,
                      'sensor_age_verified': False, 'hardware_verified': False, 'forward_brake': FORWARD_BRAKE}
            if self.tof.sensor is not None:
                result['sensor'] = self.tof.sensor
            if self.tof.received_at is not None:
                result['receive_age_s'] = self.clock() - self.tof.received_at
            return result

    def capture_snapshot(self, session, stamp):
        """Match the camera stamp to robot telemetry without subtracting unrelated host clocks."""
        if type(stamp) is not int or stamp <= 0:
            raise RuntimeError('Camera supplied no native capture timestamp')
        deadline = time.monotonic() + CAPTURE_MAX_GAP_NS / 1e9
        with self.capture_changed:
            while True:
                if session != self.session or self.closed or not self.connected:
                    raise RuntimeError('Robot connection changed during capture')
                if not self._ready():
                    raise FrameNotReady('Waiting for fresh camera pose telemetry')
                if self.capture_states and self.capture_states[-1][0]['t_ns'] >= stamp:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FrameNotReady('No robot pose after the camera capture')
                self.capture_changed.wait(remaining)

            if self.last_capture_stamp is not None and stamp <= self.last_capture_stamp:
                raise FrameNotReady('Native camera frame was already observed or arrived out of order')
            depths = () if self.tof_error else self.capture_depths
            snapshot, age = pair_capture(self.capture_states, depths, stamp, self.clock(), self.tof.sensor)
            self.last_capture_stamp = stamp
            return snapshot, age

    def capabilities(self):
        with self.lock:
            ready = self._ready()
            return {'available': ready, 'ready': ready, 'owner': 'hermes' if self.lease or self._stop_pending else 'idle',
                    'motion_blocked': bool(self._stop_pending),
                    'connected_channel': bool(self.connected and not self.closed),
                    'transport': 'stock_direct_webrtc', 'exclusive_control': False,
                    'manual_takeover_guaranteed': False, 'allow_without_gamepad': True,
                    'viewer_connected': ready, 'pad_connected': None,
                    'control_session': self.session, 'manual_epoch': 0, 'motion_protocol': 2,
                    'max_motion_seconds': self.settings.max_motion_seconds,
                    **({'max_angle_turn_seconds': self.settings.angle_turn_limit}
                       if (SIMULATION or PHYSICAL_NAVIGATION) and getattr(self.settings, 'max_angle_turn_seconds', None) is not None else {}),
                    'camera_required': False,
                    'reason': ('Previous action cleanup is unverified; press Stop to retry cleanup.' if self._stop_pending
                               else self.last_error if not ready else 'Movement requests run once after safety checks.')}

    def invalidate(self, reason, *, disconnected=False, preserve_reads=False, rotate_session=True):
        with self.lock:
            self.last_invalidation = {'reason': str(reason)[-700:],
                                      'snapshot': self._control_snapshot()}
            if self.lease:
                self._stop_pending = (self.peer_epoch, self.lease)
            if rotate_session or disconnected:
                self.session = secrets.token_hex(16)
                self.clear_health()
                self.capture_states.clear()
                self.capture_depths.clear()
                self.last_capture_stamp = None
                self.capture_changed.notify_all()
            self.permit = self.lease = self.authorization = None
            self.last_error = str(reason)
            if disconnected:
                self.camera_peer_id = None
                self.peer_epoch += 1
                self.connected = False
                self.video_info = None
                self.video_report = None
                self._reset_tof('Direct control channel is disconnected')
                self.state = self.sequence = None
                self.policies = None
                self.policies_at = None
            def fail_pending(future):
                if not future.done():
                    future.set_exception(RuntimeError(str(reason)))

            for key, future in list(self.pending.items()):
                # Telemetry freshness governs motor eligibility. A health or
                # policy read may still finish over the connected RPC channel.
                if preserve_reads and not disconnected and self.pending_methods.get(key) in READS:
                    continue
                future.get_loop().call_soon_threadsafe(fail_pending, future)
                self.pending.pop(key, None)
                self.pending_methods.pop(key, None)

    def receive(self, message):
        """Process peer evidence. Monotonic timestamps include IPC queue age."""
        with self.lock:
            kind = message.get('kind')
            if kind == 'identity':
                robot = message.get('robot', {})
                if (robot.get('serial') != self.robot_serial
                        or robot.get('simulated', False) is not SIMULATION):
                    self.invalidate('Unexpected robot identity', disconnected=True)
                    raise RuntimeError('Unexpected robot identity')
                self.camera_peer_id = robot.get('producer_id')
                self.clear_health()
                self.capture_states.clear()
                self.video_info = None
                self.video_report = None
                self.last_capture_stamp = None
                self._reset_tof('Waiting for ToF subscription')
                self.emit({'kind': 'identity', 'robot': copy.deepcopy(robot)})
            elif kind == 'video_info':
                self.video_info = copy.deepcopy(message.get('info'))
            elif kind == 'video_status':
                self._receive_video_status(message)
            elif kind == 'connected':
                self.connected = True
                self.last_error = ''
            elif kind == 'telemetry':
                state = message.get('state')
                stamp = state.get('t') if isinstance(state, dict) else None
                sampled = message.get('sampled_at')
                age = message.get('state_age_s', 0)
                if not finite(stamp) or stamp < 0 or not finite(sampled) or not finite(age) or age < 0:
                    self.invalidate('Invalid robot telemetry', disconnected=True)
                    raise ValueError('Invalid robot telemetry')
                if self.sequence is not None and stamp < self.sequence:
                    self.invalidate('Robot telemetry clock reset', disconnected=True)
                    raise ValueError('Robot telemetry clock reset')
                if self.sequence is None or stamp > self.sequence:
                    self.sequence = stamp
                    self.state = copy.deepcopy(state)
                    self.state_at = sampled - age
                    stamp_ns = state.get('t_ns')
                    if type(stamp_ns) is int and stamp_ns > 0:
                        if self.capture_states and stamp_ns < self.capture_states[-1][0]['t_ns']:
                            self.capture_states.clear()
                            self.capture_depths.clear()
                        if not self.capture_states or stamp_ns > self.capture_states[-1][0]['t_ns']:
                            self.capture_states.append((self.state, self.state_at))
                            self.capture_changed.notify_all()
            elif kind == 'disconnected':
                self.invalidate(message.get('error') or 'Direct robot connection ended', disconnected=True)
            elif kind == 'tof_subscription':
                pending, self.tof_pending_frame = self.tof_pending_frame, None
                self.tof_subscription_received = True
                result = message.get('result')
                try:
                    self.tof.subscribe(result)
                    self.tof_error = None
                    if pending is not None:
                        self._receive_tof_frame(pending)
                except ValueError as exc:
                    self.tof_error = str((result.get('unavailable') if isinstance(result, dict) else None) or exc)
            elif kind == 'tof_frame':
                if not self.tof_subscription_received:
                    # Keep only the newest frame if it arrives before the
                    # subscription acknowledgement crosses the IPC boundary.
                    self.tof_pending_frame = copy.deepcopy(message)
                elif self.tof.sensor is not None:
                    self._receive_tof_frame(message)
            elif kind == 'tof_error':
                self._reset_tof(str(message.get('error') or 'ToF stream unavailable'))
                self.tof_subscription_received = True
            elif kind == 'reply':
                future = self.pending.pop(message.get('id'), None)
                self.pending_methods.pop(message.get('id'), None)
                if future is not None and not future.done():
                    if message.get('error'):
                        future.set_exception(RuntimeError(str(message['error'])))
                    else:
                        future.set_result(message.get('result'))

    def authorize(self, action, seconds, control_session, *, target_degrees=None, gaze_heading=None):
        """Arm the immutable one-use action selected for a new user request."""
        with self.lock:
            if self.settings.execution_mode != 'supervised':
                raise RuntimeError('Direct physical actions require supervised mode')
            policy_action = SIMULATION and action in SIM_POLICY_ACTIONS
            if not policy_action and action not in MOTIONS | {'stand', 'sit', 'chirp'} | LOOK_TARGETS.keys():
                raise ValueError('Unsupported approved action')
            if gaze_heading is not None and (target_degrees is None or not finite(gaze_heading)
                                             or abs(gaze_heading) > math.pi):
                raise ValueError('A fixed gaze heading requires a bounded angle turn')
            if target_degrees is not None:
                if (not (SIMULATION or PHYSICAL_NAVIGATION) or action not in {'turn_left', 'turn_right'}
                        or not finite(target_degrees) or not 0 < target_degrees <= 180):
                    raise ValueError('Only an explicit simulator turn can use the angle budget')
                duration = self.settings.duration(seconds=seconds, angle_turn=True)
            else:
                duration = self.settings.duration(seconds=seconds) if action in MOTIONS else 0
            if action not in MOTIONS and seconds not in (None, 0):
                raise ValueError('Posture, head direction and sound do not take a duration')
            if not self._ready() or control_session != self.session:
                raise RuntimeError('Robot connection changed; create a new movement request')
            if self._stop_pending:
                raise RuntimeError('Previous action cleanup is unverified; press Stop to retry cleanup.')
            if self.lease or self.permit and self.clock() < self.permit['expires_at']:
                raise RuntimeError('Another physical action is already approved or active')
            self.permit = {'action': action, 'seconds': duration, 'session': self.session,
                           'expires_at': self.clock() + 5}
            if gaze_heading is not None:
                self.permit['gaze_heading'] = gaze_heading
            return copy.deepcopy(self.permit)

    async def _send(self, method, params=None, *, token=None, timeout=None):
        try:
            return await self._request(method, params, token=token, timeout=timeout)
        except BaseException:
            if method == 'robot.health':
                self.clear_health()
            raise

    async def _request(self, method, params=None, *, token=None, timeout=None):
        if method not in READS | PHYSICAL | {'robot.stop'} | PEER_INTERNAL:
            raise ValueError('RPC is outside the direct application API')
        params = copy.deepcopy(params or {})
        timeout = timeout or (2 if method in READS else .5)
        with self.lock:
            if not self.connected or self.closed:
                raise RuntimeError('Direct control channel is disconnected')
            request_session = self.session
            request = {'id': secrets.token_hex(16), 'method': method, 'params': params,
                       'deadline': self.clock() + timeout, 'token': token}
        if self.sender is not None:
            result = await asyncio.wait_for(self.sender(copy.deepcopy(request)), timeout)
        else:
            if self.process is None or self.process.returncode is not None:
                raise RuntimeError('Direct control peer is unavailable')
            future = asyncio.get_running_loop().create_future()
            self.pending[request['id']] = future
            self.pending_methods[request['id']] = method
            try:
                self.process.stdin.write((json.dumps(request) + '\n').encode())
                await self.process.stdin.drain()
                result = await asyncio.wait_for(future, timeout)
            except asyncio.TimeoutError:
                raise TimeoutError(f'{method} timed out; completion is unknown, do not retry') from None
            finally:
                self.pending.pop(request['id'], None)
                self.pending_methods.pop(request['id'], None)
        if not isinstance(result, dict) or result.get('accepted') is False:
            raise RuntimeError(f'{method} rejected: {result}')
        if method == 'robot.look':
            head = result.get('head')
            if (not isinstance(head, dict) or set(head) != {'neck_pitch', 'head_pitch', 'head_yaw', 'head_roll'}
                    or any(not finite(v) for v in head.values()) or type(result.get('clamped')) is not bool):
                raise RuntimeError('robot.look returned no valid firmware gaze result')
            # Stock robot.look acknowledges with the solved joints, rather than
            # IntentResult.accepted. This confirms intent reception, not motion.
            result = {**result, 'accepted': True}
        if method in PHYSICAL | {'robot.stop'} and result.get('accepted') is not True:
            raise RuntimeError(f'{method} did not acknowledge acceptance')
        if method == 'robot.policies':
            with self.lock:
                self.policies = copy.deepcopy(result)
                self.policies_at = self.clock()
        elif method == 'robot.health':
            with self.lock:
                # Stamp this reply before the controller awaits robot.policies.
                # A reply from an earlier session cannot repopulate its cache.
                if self.connected and not self.closed and self.session == request_session:
                    self.health = copy.deepcopy(result)
                    self.health_at = self.clock()
                    self.health_session = request_session
        return result

    def _control_snapshot(self, token=None):
        """Bounded failure evidence; never include control tokens or raw authority."""
        now = self.clock()
        auth = self.authorization or {}
        def age(stamp):
            return now - stamp if finite(stamp) else None
        snapshot = {
            'observed_at': now,
            'lease_present': bool(self.lease),
            'token_matches': token == self.lease if token is not None and self.lease else None,
            'authorization_present': bool(self.authorization),
            'connected': self.connected, 'closed': self.closed,
            'telemetry_present': self.state is not None,
            'telemetry_age_s': age(self.state_at) if self.state is not None else None,
            'heartbeat_age_s': age(auth.get('heartbeat_at')),
            'lease_remaining_s': auth['expires_at'] - now if finite(auth.get('expires_at')) else None,
        }
        return snapshot

    def _lease_error(self, message, token, snapshot=None):
        error = RuntimeError(message)
        error.control_diagnostics = {
            **(snapshot if snapshot is not None else self._control_snapshot(token)),
            'last_invalidation': copy.deepcopy(self.last_invalidation),
        }
        return error

    def _check_lease(self, token):
        if not self.lease or token != self.lease or not self.authorization or not self._ready():
            raise self._lease_error('Approved control session ended', token)
        auth = self.authorization
        if self.clock() >= auth['expires_at'] or self.clock() - auth['heartbeat_at'] >= self.settings.approval_heartbeat_seconds:
            snapshot = self._control_snapshot(token)
            self.invalidate('Approved control lease expired', preserve_reads=True, rotate_session=False)
            raise self._lease_error('Approved control lease expired', token, snapshot)
        return auth

    def _approve_rpc(self, method, params, auth):
        if method == 'robot.stop':
            if auth.get('motion_started') is not None:
                auth['motion_stopped'] = True
            return
        if self.settings.execution_mode != 'supervised':
            raise RuntimeError('Preview mode: no physical command sent')
        if SIMULATION and auth['action'] in SIM_POLICY_ACTIONS:
            if (method != 'robot.do' or params != {'skill': auth['action']}
                    or auth.get('policy_started') or not self._posture_ready(self.settings.telemetry_max_age_seconds, allow_seated=True)):
                raise RuntimeError('RPC outside the approved simulator policy or posture is unverified')
            auth['policy_started'] = True
            auth['acted'] = True
            return
        if method == 'robot.pose':
            if (set(params) != {'active'} or params['active'] is not False
                    or auth['action'] not in MOTIONS or auth.get('pose_released')
                    or auth.get('motion_started') is not None or auth.get('motion_stopped')):
                raise RuntimeError('Body-pose release is outside the approved walking preparation')
            auth['pose_released'] = True
        elif method == 'robot.move':
            if auth['action'] not in MOTIONS or auth.get('motion_stopped'):
                raise RuntimeError('Movement is outside the approved action')
            expected = motion_twist(self.settings, auth['action'])
            if not _matches_command(params, expected):
                raise RuntimeError('Velocity differs from the approved action')
            if auth.get('motion_started') is None:
                auth['motion_started'] = self.clock()
            if self.clock() - auth['motion_started'] >= auth['seconds']:
                raise RuntimeError('Approved movement duration ended')
        elif method in {'robot.init', 'robot.enable', 'robot.do'}:
            self._approve_posture(method, params, auth)
        elif method == 'robot.sound':
            if auth['action'] != 'chirp' or params != {'tag': 'chirp'} or auth.get('sounded'):
                raise RuntimeError('Sound is outside this approval')
            auth['sounded'] = True
        elif method == 'robot.look':
            expected = LOOK_TARGETS.get(auth['action'])
            if expected is None or auth.get('looked') or not _matches_command(params, expected):
                raise RuntimeError('Head direction differs from the approved action')
            auth['looked'] = True
        else:
            raise ValueError('Physical RPC is outside the approved API')
        if method not in {'robot.sound', 'robot.look'}:
            auth['acted'] = True

    def _approve_posture(self, method, params, auth):
        if method == 'robot.init':
            if params or auth['action'] not in MOTIONS | {'stand', 'sit'} or auth.get('initialized'):
                raise RuntimeError('Initialization is outside this approval')
            if not self.policies or self.policies.get('homed') is not False:
                raise RuntimeError('Initialization was not required by fresh policies')
            auth['initialized'] = True
        elif method == 'robot.enable':
            safety = (self.state or {}).get('safety') or {}
            upright = self._ready() and all(safety.get(k) is False for k in ('fallen', 'limp', 'picked_up'))
            homed_held = (self.policies and self.policies_at is not None
                          and 0 <= self.clock() - self.policies_at < self.settings.telemetry_max_age_seconds
                          and self.policies.get('homed') is True and self.policies.get('enabled') is True
                          and self.policies.get('mode') == 'walk' and (self.state or {}).get('policy') == 'held')
            if (params != {'on': True, 'toggle': False} or auth['action'] not in MOTIONS | {'stand', 'sit'}
                    or auth.get('enabled') or not upright or not (auth.get('initialized') or homed_held)):
                raise RuntimeError('Enable is outside this approval')
            auth['enabled'] = True
        elif method == 'robot.do':
            if params != {'skill': 'sit_toggle'} or auth['action'] not in MOTIONS | {'stand', 'sit'} or auth.get('toggled'):
                raise RuntimeError('Posture transition is outside this approval')
            target = auth['action'] == 'sit'
            if not self.policies or type(self.policies.get('sitting')) is not bool or self.policies['sitting'] == target:
                raise RuntimeError('Posture transition does not match the approved target')
            auth['toggled'] = True

    def _posture_ready(self, max_age=HEALTH_MAX_AGE, *, allow_seated=False):
        sitting = (self.policies or {}).get('sitting')
        return (self.policies and self.policies_at is not None and 0 <= self.clock() - self.policies_at < max_age
                and self.policies.get('homed') is True and self.policies.get('enabled') is True
                and (sitting is False or allow_seated and sitting is True) and self.policies.get('mode') == 'walk'
                and (self.state or {}).get('policy') in ({'sit'} if sitting else {'stand', 'walk'}))

    async def revoke(self, token, reason):
        async with self.io_lock:
            with self.lock:
                if token and token==self.lease:self.invalidate(reason,preserve_reads=True,rotate_session=False)
            await self._drain_stop()

    async def _drain_stop(self):
        pending=self._stop_pending
        if pending is None:return
        peer_epoch,token=pending
        if self.connected and peer_epoch==self.peer_epoch:
            await self._send('__release',{'token':token})
        # A replaced connection isolates its old lease. Never Stop the new session.
        if self._stop_pending==pending:self._stop_pending=None

    async def call(self, request):
        op = request.get('op')
        if op not in {'claim', 'rpc', 'release', 'stop'}:
            return await self._call(request)
        async with self.io_lock:
            if op == 'rpc':
                with self.lock:
                    self._check_lease(request.get('token'))
            if op != 'stop':
                await self._drain_stop()
            return await self._call(request)

    async def _claim(self, request):
        with self.lock:
            permit, self.permit = self.permit, None
            if (self.settings.execution_mode != 'supervised' or not self._ready() or self.lease or not permit
                    or self._stop_pending or self.clock() >= permit['expires_at']
                    or permit['session'] != self.session or request.get('control_session', self.session) != self.session
                    or request.get('manual_epoch', 0) != 0 or request.get('duration_seconds') != permit['seconds']):
                raise RuntimeError('A fresh matching user request is required')
            self.lease = token = secrets.token_hex(16)
            preparation = self.settings.lease_preparation_seconds
            self.authorization = {**permit, 'heartbeat_at': self.clock(), 'acted': False,
                                  'expires_at': self.clock() + preparation + permit['seconds']
                                  + self.settings.approval_expiry_grace_seconds}
            params = {'token': token, 'duration_seconds': permit['seconds'], 'preparation_seconds': preparation}
            if 'gaze_heading' in permit:
                params['gaze_heading'] = permit['gaze_heading']
            if SIMULATION and permit['action'] in SIM_POLICY_ACTIONS:
                params['skill'] = permit['action']
        try:
            await self._send('__lease', params)
            with self.lock:
                if self.lease == token and self.authorization:
                    self.authorization['heartbeat_at'] = self.clock()
        except BaseException:
            self.invalidate('Direct control claim failed')
            raise
        return {'token': token, 'exclusive_control': False}

    async def _release(self, token):
        with self.lock:
            if token != self.lease:
                return {'accepted': True, 'retired': True}
            self._check_lease(token)
        try:
            result = await self._send('__release', {'token': token})
        except BaseException:
            self.invalidate('Direct lease cleanup failed')
            raise
        with self.lock:
            if self.lease == token:
                self.lease = self.authorization = None
        return result

    async def _call(self, request):
        op = request.get('op')
        token = request.get('token')
        if op == 'status':
            with self.lock:
                return self.capabilities()
        if op == 'observe':
            with self.lock:
                if not self._ready():
                    raise RuntimeError('Direct robot telemetry is stale or disconnected')
                return {'age_s': self.clock() - self.state_at, 'sequence': (self.session, self.sequence),
                        'state': copy.deepcopy(self.state)}
        if op == 'claim':
            return await self._claim(request)
        if op == 'release':
            return await self._release(token)
        if op == 'heartbeat':
            with self.lock:
                auth = self._check_lease(token)
                auth['heartbeat_at'] = self.clock()
            return await self._send('__heartbeat', {'token': token})
        if op == 'read' and request.get('method') in READS:
            return await self._send(request['method'])
        if op == 'rpc':
            method, params = request.get('method'), request.get('params')
            with self.lock:
                auth = self._check_lease(token)
                self._approve_rpc(method, params or {}, auth)
            try:
                return await self._send(method, params, token=token)
            except BaseException:
                self.invalidate('Physical RPC failed; a new approval is required')
                raise
        if op == 'stop':
            self.invalidate('Stopped by user')
            result = await self._send('robot.stop')
            self._stop_pending = None
            return result
        if op == 'sound':
            with self.lock:
                if not self.permit or self.permit['action'] != 'chirp':
                    raise RuntimeError('A fresh sound approval is required')
                session = self.session
            claimed = await self.call({'op': 'claim', 'control_session': session, 'duration_seconds': 0})
            token = claimed['token']
            try:
                return await self.call({'op': 'rpc', 'token': token, 'method': 'robot.sound', 'params': {'tag': 'chirp'}})
            finally:
                if self.lease == token:
                    await self.call({'op': 'release', 'token': token})
        raise ValueError('Unsupported direct adapter operation')

    async def _read_peer(self, process):
        try:
            while line := await process.stdout.readline():
                self.receive(json.loads(line))
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self.invalidate(self.last_error or 'Direct peer ended', disconnected=True)

    async def _drain_stderr(self, process):
        while line := await process.stderr.readline():
            # Diagnostics are retained as a bounded error; stdout is the protocol.
            self.last_error = line.decode(errors='replace').strip()[-1200:]

    async def _start(self):
        python = os.environ.get('DUCK_DIRECT_PYTHON') or sys.executable
        self.invalidate('Direct control reconnecting', disconnected=True)
        self.process = await asyncio.create_subprocess_exec(
            python, str(Path(__file__).with_name('direct_peer.py')), '--host', self.host,
            '--serial', self.robot_serial, '--signal-port', str(SIGNAL_PORT),
            '--web-port', str(ROBOT_WEB_PORT), '--state-hz', str(STATE_HZ), *(['--simulation'] if SIMULATION else []),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            # One camera frame reply is a single JSON line of base64 JPEG.
            limit=4 * 1024 * 1024)
        self.reader = asyncio.create_task(self._read_peer(self.process))
        self.stderr_reader = asyncio.create_task(self._drain_stderr(self.process))

    async def monitor(self):
        retry_at = stop_retry_at = 0
        was_ready = False
        try:
            while not self.closed:
                if self.sender is None and (self.process is None or self.process.returncode is not None or self.reader and self.reader.done()) and self.clock() >= retry_at:
                    await self._close_peer()
                    try:
                        await self._start()
                    except Exception as exc:
                        self.last_error = str(exc)
                    retry_at = self.clock() + 3
                with self.lock:
                    ready = self._ready()
                    expired = bool(self.authorization and (self.clock() >= self.authorization['expires_at']
                                   or self.clock() - self.authorization['heartbeat_at'] >= self.settings.approval_heartbeat_seconds))
                    if (was_ready and not ready) or expired:
                        self.invalidate('Direct telemetry or approval heartbeat expired',
                                        preserve_reads=True, rotate_session=False)
                    was_ready = ready
                    self.emit({'kind': 'shared_control', **self.capabilities()})
                if self._stop_pending and self.clock() >= stop_retry_at:
                    try:
                        async with self.io_lock:await self._drain_stop()
                    except Exception as exc:
                        stop_retry_at = self.clock() + 1
                        self.emit({'kind': 'stop_error', 'error': str(exc)})
                await asyncio.sleep(.05)
        finally:
            await self._close_peer()

    async def _close_peer(self):
        process, self.process = self.process, None
        if process is not None:
            if process.stdin:
                process.stdin.close()
            try:
                # Allow the peer's bounded stop and browser cleanup to finish;
                # killing Python before Chromium closes can strand a live peer.
                await asyncio.wait_for(process.wait(), 6)
            except asyncio.TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 1)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
        tasks = [task for task in (self.reader, self.stderr_reader) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.reader = self.stderr_reader = None

    async def close(self):
        self.closed = True
        self.invalidate('Application closed')
        await self._close_peer()
