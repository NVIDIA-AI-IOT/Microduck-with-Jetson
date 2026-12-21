# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-free robot API. Run with ``python -m duck_app.providers.service --help``."""
import argparse
import base64
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import threading
import time

from .protocol import BASE_ACTIONS, MAX_JPEG_BYTES, MAX_JSON_BYTES, SCHEMA, ProviderError, identifier

_MOTIONS = {'forward', 'back', 'turn_left', 'turn_right'}
_FENCES = {'instance_id', 'robot_id', 'session_id'}


def _number(value, name, low, high, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value > high or value < low or (not zero and value == low):
        raise ProviderError(400, 'invalid_request', f'Invalid {name}')
    return float(value)


def _fields(body, allowed, required=()):
    if not isinstance(body, dict) or set(body) - set(allowed) or set(required) - set(body):
        raise ProviderError(400, 'invalid_request', 'Unexpected or missing request fields')


class ProviderService:
    """One pinned robot, one expiring operator, and a non-evicting action ledger.

    Preparing an action never moves hardware. Its short-lived ticket must be
    committed once while the owner and native control session are still fresh.
    Completed IDs remain reserved for this instance, including failed actions.
    """

    def __init__(self, bridge, robot_id, mode, settings, *, scene_view=None, api_key=None,
                 clock=time.monotonic, lease_seconds=3., ticket_seconds=3., max_operations=1024,
                 instance_id=None, start_watchdog=True):
        self.bridge, self.settings = bridge, settings
        self.robot_id = identifier(robot_id, 'robot ID')
        if mode not in {'physical', 'simulation'}:
            raise ValueError('Invalid robot mode')
        self.mode, self.clock = mode, clock
        transport = getattr(bridge, 'transport', None)
        native_caps = transport.capabilities() if hasattr(transport, 'capabilities') else {}
        self.native_camera_supported = native_caps.get('transport') != 'coordinated_ssh'
        self.scene_view = scene_view if mode == 'simulation' else None
        self.api_key = api_key or secrets.token_urlsafe(32)
        self.instance_id = instance_id or secrets.token_hex(16)
        self.lease_seconds, self.ticket_seconds = lease_seconds, ticket_seconds
        self.max_operations = max_operations
        self.lock, self.stop_lock, self.capture_lock, self.scene_lock = (threading.RLock(), threading.Lock(), threading.Lock(), threading.Lock())
        self.owner = None
        self.last_owner_id = None
        self.epoch = 0
        self.operations = {}
        self.capture_ids = set()
        self.active_id = None
        self.stop_blocked = False
        self.last_stop_result = None
        self.closed = threading.Event()
        self.max_motion_seconds = min(getattr(settings, 'max_motion_seconds', None) or 60., 60.)
        self.max_angle_seconds = min(getattr(settings, 'angle_turn_limit', None) or self.max_motion_seconds, 60.)
        self.selected_camera = 'robot'
        self.display_lock = threading.Lock()
        if start_watchdog:
            self.watchdog = threading.Thread(target=self._watch, name='provider-owner-watchdog', daemon=True)
            self.watchdog.start()

    def envelope(self, **payload):
        return {'instance_id': self.instance_id, 'robot_id': self.robot_id,
                'robot': {'id': self.robot_id, 'name': self.robot_id, 'mode': self.mode}, **payload}

    def _cameras(self):
        cameras = [{'id': 'robot', 'label': 'Robot POV', 'kind': 'robot_pov', 'agent_input': True}]
        if self.scene_view is not None:
            try:
                views = self.scene_view.info()['views']
                cameras.extend({'id': identifier(view, 'camera ID'), 'label': view.replace('_', ' ').title(),
                                'kind': 'spectator', 'agent_input': False} for view in views if view != 'robot')
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return cameras

    def manifest(self):
        return self.envelope(schema=SCHEMA, name='Microduck Pollen provider', cameras=self._cameras(),
                             agent_camera_id='robot', default_camera_id='robot', capabilities={
                                 'actions': sorted(BASE_ACTIONS), 'paired_capture': self.native_camera_supported and hasattr(self.bridge, 'capture_observation'),
                                 'fresh_capture': self.native_camera_supported, 'follow': False, 'approach': False, 'policy_actions': False,
                                 'angle_turns': self.mode == 'simulation' and self.native_camera_supported, 'action_tickets': True,
                                 'max_motion_seconds': self.max_motion_seconds,
                                 'max_angle_turn_seconds': self.max_angle_seconds if self.mode == 'simulation' else None,
                                 'display_frames': True})

    def _native_status(self):
        status = copy.deepcopy(self.bridge.status())
        robot = status.get('robot') or {}
        if isinstance(robot, dict) and robot.get('serial') not in (None, self.robot_id):
            raise ProviderError(409, 'identity_changed', 'Connected robot does not match the pinned provider robot')
        shared = status.setdefault('shared_control', {})
        transport = getattr(self.bridge, 'transport', None)
        stamp = getattr(transport, 'state_at', None)
        shared['telemetry_age_s'] = max(0., time.monotonic() - stamp) if isinstance(stamp, (int, float)) and stamp > 0 else None
        shared['max_motion_seconds'] = self.max_motion_seconds
        if self.mode == 'simulation':
            shared['max_angle_turn_seconds'] = self.max_angle_seconds
        with self.lock:
            blocked = self.stop_blocked
        if blocked:
            shared.update(motion_blocked=True, ready=False, reason='Previous stop is unverified; retry Stop before moving.')
        return status

    def status(self):
        # Polling or displaying video deliberately does not renew the owner.
        return self.envelope(status=self._native_status())

    def _identity(self, body):
        if not isinstance(body, dict) or body.get('instance_id') != self.instance_id or body.get('robot_id') != self.robot_id:
            raise ProviderError(409, 'identity_changed', 'Provider or robot changed; reconnect before continuing')

    def _owner(self, body, *, allow_expired=False):
        self._identity(body)
        owner = self.owner
        if owner is None or body.get('session_id') != owner['id']:
            raise ProviderError(409, 'wrong_owner', 'This request does not own the robot connection')
        if not allow_expired and (owner['expired'] or self.clock() - owner['heartbeat_at'] >= self.lease_seconds):
            raise ProviderError(409, 'owner_expired', 'Operator heartbeat expired; reconnect before moving')
        return owner

    def acquire(self, body):
        _fields(body, {'instance_id', 'robot_id', 'client_id'}, {'instance_id', 'robot_id', 'client_id'})
        self._identity(body)
        client_id = identifier(body['client_id'], 'client ID')
        self.watchdog_tick()
        with self.lock:
            if self.owner is not None:
                if self.owner['client_id'] == client_id and not self.owner['expired']:
                    return self.envelope(session_id=self.owner['id'], lease_seconds=self.lease_seconds)
                raise ProviderError(409, 'owner_busy', 'Another operator owns this provider')
            blocked = self.stop_blocked
        if blocked:
            self._native_stop()
        with self.lock:
            if self.owner is not None or self.stop_blocked or self.active_id is not None:
                raise ProviderError(409, 'cleanup_pending', 'Previous operator cleanup has not completed', self.last_stop_result)
            owner = {'id': secrets.token_hex(16), 'client_id': client_id, 'heartbeat_at': self.clock(),
                     'sequence': -1, 'expired': False}
            self.owner = owner
            self.epoch += 1
            # Acquisition gives a short opportunity to send heartbeat; it does
            # not refresh native motion permission. Only heartbeat does that.
            return self.envelope(session_id=owner['id'], lease_seconds=self.lease_seconds)

    def heartbeat(self, session_id, body):
        _fields(body, _FENCES | {'sequence'}, _FENCES | {'sequence'})
        with self.lock:
            owner = self._owner(body)
            if session_id != owner['id'] or type(body['sequence']) is not int or body['sequence'] <= owner['sequence']:
                raise ProviderError(409, 'stale_heartbeat', 'Heartbeat sequence must increase for the active owner')
            owner.update(sequence=body['sequence'], heartbeat_at=self.clock())
            self.bridge.heartbeat_viewer()
            return self.envelope(session_id=owner['id'], lease_seconds=self.lease_seconds)

    def _cancel_pending(self, reason):
        self.epoch += 1
        for operation in self.operations.values():
            if operation['state'] == 'reserved':
                operation.update(state='cancelled', error=reason)
            elif operation['state'] == 'running':
                operation['cancel_reason'] = reason

    def _native_stop(self):
        with self.stop_lock:
            try:
                result = self.bridge.finish(self.bridge.begin('stop'), timeout=8)
                if not isinstance(result, dict) or result.get('stop_verified') is not True:
                    raise ProviderError(503, 'stop_unverified', 'Robot stop could not be verified', result)
            except Exception as exc:
                result = getattr(exc, 'control_result', None)
                with self.lock:
                    self.stop_blocked, self.last_stop_result = True, result
                if isinstance(exc, ProviderError):
                    raise
                raise ProviderError(503, 'stop_unverified', str(exc), result) from exc
            with self.lock:
                self.stop_blocked, self.last_stop_result = False, result
            return result

    def stop(self, body):
        _fields(body, _FENCES, _FENCES)
        with self.lock:
            self._identity(body)
            if self.owner is not None:
                self._owner(body, allow_expired=True)
            elif body.get('session_id') != self.last_owner_id:
                raise ProviderError(409, 'wrong_owner', 'Stop requires the current or most recently expired owner')
            self._cancel_pending('Stopped by operator')
            self.stop_blocked = True
        return self.envelope(result=self._native_stop())

    def release(self, session_id, body):
        _fields(body, _FENCES, _FENCES)
        with self.lock:
            owner = self._owner(body, allow_expired=True)
            if owner['id'] != session_id:
                raise ProviderError(409, 'wrong_owner', 'Session ID does not match')
            owner['expired'] = True
            self._cancel_pending('Operator released the connection')
            self.stop_blocked = True
        try:
            result = self._native_stop()
        finally:
            # A lost stop acknowledgement blocks re-acquisition, but must not
            # strand an expired owner that can never heartbeat or release.
            with self.lock:
                self.last_owner_id = owner['id']
                if self.owner is owner:
                    self.owner = None
        return self.envelope(result=result, released=True)

    def watchdog_tick(self):
        with self.lock:
            now = self.clock()
            for operation in self.operations.values():
                if operation['state'] == 'reserved' and now >= operation['expires_at']:
                    operation.update(state='expired', error='Action ticket expired; request a new action')
            owner = self.owner
            if owner is None or owner['expired'] or now - owner['heartbeat_at'] < self.lease_seconds:
                return
            owner['expired'] = True
            self._cancel_pending('Operator heartbeat expired')
            self.stop_blocked = True
        try:
            self._native_stop()
        except ProviderError:
            pass
        with self.lock:
            self.last_owner_id = owner['id']
            if self.owner is owner:
                self.owner = None

    def _watch(self):
        while not self.closed.wait(.1):
            self.watchdog_tick()

    def _control(self, body):
        session, epoch = body.get('control_session'), body.get('manual_epoch')
        if not isinstance(session, str) or not session or len(session) > 256 or type(epoch) is not int or epoch < 0:
            raise ProviderError(400, 'invalid_request', 'A native control session and manual epoch are required')
        status = self._native_status()
        shared = status.get('shared_control') or {}
        if shared.get('control_session') != session or shared.get('manual_epoch') != epoch:
            raise ProviderError(409, 'control_changed', 'Native control ownership changed; request a new action')
        if shared.get('ready') is not True or shared.get('motion_blocked') or status.get('connected') is not True:
            raise ProviderError(409, 'robot_not_ready', 'Robot is not ready for supervised control')
        return {'control_session': session, 'manual_epoch': epoch}

    def _action_body(self, body):
        allowed = _FENCES | {'operation_id', 'control_session', 'manual_epoch', 'action', 'seconds',
                             'proposal_id', 'target_degrees', 'stop_on_proximity', 'gaze_heading'}
        _fields(body, allowed, _FENCES | {'operation_id', 'control_session', 'manual_epoch', 'action'})
        identifier(body['operation_id'], 'operation ID')
        action = body['action']
        if not isinstance(action, str) or action not in BASE_ACTIONS:
            raise ProviderError(400, 'unsupported_action', 'This provider does not advertise that action')
        if body.get('proposal_id') is not None:
            identifier(body['proposal_id'], 'proposal ID')
        angle = body.get('target_degrees')
        if angle is not None:
            if self.mode != 'simulation' or not self.native_camera_supported or action not in {'turn_left', 'turn_right'}:
                raise ProviderError(400, 'unsupported_action', 'Angle turns require a simulation provider')
            _number(angle, 'turn angle', 0, 180)
        seconds = body.get('seconds')
        if action in _MOTIONS:
            _number(seconds, 'duration', 0, self.max_angle_seconds if angle is not None else self.max_motion_seconds)
        elif seconds is not None and (type(seconds) not in (int, float) or seconds != 0):
            raise ProviderError(400, 'invalid_request', 'This action does not accept a duration')
        if 'stop_on_proximity' in body and type(body['stop_on_proximity']) is not bool:
            raise ProviderError(400, 'invalid_request', 'stop_on_proximity must be boolean')
        if body.get('stop_on_proximity') and action != 'forward':
            raise ProviderError(400, 'invalid_request', 'Proximity stopping only applies to forward motion')
        if body.get('gaze_heading') is not None:
            if angle is None:
                raise ProviderError(400, 'invalid_request', 'Gaze heading requires an angle turn')
            _number(body['gaze_heading'], 'gaze heading', -math.pi, math.pi, zero=True)

    def _operation(self, operation, *, ticket=False):
        result = {key: copy.deepcopy(operation[key]) for key in ('id', 'state', 'result', 'error', 'control_result') if key in operation}
        if ticket and operation['state'] == 'reserved':
            result.update(ticket=operation['ticket'], expires_in_s=max(0, operation['expires_at'] - self.clock()))
        return self.envelope(operation=result)

    def reserve(self, body):
        self._action_body(body)
        with self.lock:
            owner = self._owner(body)
            operation = self.operations.get(body['operation_id'])
            if operation is not None:
                if operation['body'] != body:
                    raise ProviderError(409, 'operation_conflict', 'Operation ID was already used with another request')
                if operation['state'] == 'reserved' and self.clock() >= operation['expires_at']:
                    operation.update(state='expired', error='Action ticket expired')
                return self._operation(operation, ticket=True)
            if len(self.operations) >= self.max_operations:
                raise ProviderError(409, 'ledger_full', 'Provider action ledger is full; restart provider and reconnect')
            if self.active_id is not None or any(op['state'] == 'reserved' for op in self.operations.values()):
                raise ProviderError(409, 'action_busy', 'Another action is pending or still completing')
            if owner['sequence'] < 0:
                raise ProviderError(409, 'heartbeat_required', 'Send an operator heartbeat before preparing an action')
            self._control(body)
            operation = {'id': body['operation_id'], 'body': copy.deepcopy(body), 'state': 'reserved',
                         'ticket': secrets.token_urlsafe(32), 'expires_at': self.clock() + self.ticket_seconds,
                         'epoch': self.epoch}
            self.operations[operation['id']] = operation
            return self._operation(operation, ticket=True)

    def execute(self, operation_id, body):
        _fields(body, _FENCES | {'ticket'}, _FENCES | {'ticket'})
        identifier(operation_id, 'operation ID')
        with self.lock:
            self._owner(body)
            operation = self.operations.get(operation_id)
            if operation is None or operation['body']['session_id'] != body['session_id']:
                raise ProviderError(404, 'unknown_operation', 'Unknown action for this owner')
            if not isinstance(body['ticket'], str) or not secrets.compare_digest(body['ticket'], operation['ticket']):
                raise ProviderError(409, 'invalid_ticket', 'Action ticket does not match')
            if operation['state'] != 'reserved':
                return self._operation(operation)
            if self.clock() >= operation['expires_at']:
                operation.update(state='expired', error='Action ticket expired; no action was executed')
                return self._operation(operation)
            if operation['epoch'] != self.epoch or self.active_id is not None:
                operation.update(state='cancelled', error='Control was stopped or replaced')
                return self._operation(operation)
            request = operation['body']
            try:
                control = self._control(request)
                operation['state'] = 'running'
                self.active_id = operation_id
                future = self.bridge.begin_authorized(request['action'], request.get('seconds'), control,
                                                      target_degrees=request.get('target_degrees'),
                                                      stop_on_proximity=request.get('stop_on_proximity', False),
                                                      gaze_heading=request.get('gaze_heading'))
            except Exception as exc:
                operation.update(state='failed', error=str(exc), control_result=getattr(exc, 'control_result', None))
                if self.active_id == operation_id:
                    self.active_id = None
                return self._operation(operation)
            threading.Thread(target=self._finish, args=(operation, future), name='provider-action', daemon=True).start()
            return self._operation(operation)

    def _finish(self, operation, future):
        try:
            result = self.bridge.finish(future, timeout=max(35, (operation['body'].get('seconds') or 0) + 15))
            with self.lock:
                operation.update(state='cancelled' if operation.get('cancel_reason') else 'complete', result=result)
                if operation.get('cancel_reason'):
                    operation['error'] = operation['cancel_reason']
        except BaseException as exc:
            with self.lock:
                operation.update(state='failed', error=str(exc), control_result=getattr(exc, 'control_result', None))
        finally:
            with self.lock:
                if self.active_id == operation['id']:
                    self.active_id = None

    def operation(self, operation_id):
        identifier(operation_id, 'operation ID')
        with self.lock:
            operation = self.operations.get(operation_id)
            if operation is None:
                raise ProviderError(404, 'unknown_operation', 'Unknown action')
            return self._operation(operation)

    def read_status(self, body):
        _fields(body, _FENCES, _FENCES)
        with self.lock:
            self._owner(body)
        result = self.bridge.finish(self.bridge.begin('status'), timeout=5)
        with self.lock:
            self._owner(body)
        return self.envelope(result=result)

    @staticmethod
    def _jpeg(jpeg):
        if not isinstance(jpeg, bytes) or not 4 <= len(jpeg) <= MAX_JPEG_BYTES or jpeg[:2] != b'\xff\xd8':
            raise ProviderError(503, 'invalid_frame', 'Camera returned an invalid or oversized JPEG')
        return jpeg

    def capture(self, body):
        _fields(body, _FENCES | {'capture_id', 'control_session', 'paired'}, _FENCES | {'capture_id', 'control_session'})
        if not self.native_camera_supported:
            raise ProviderError(400, 'unsupported_capture', 'This native transport does not supply agent camera observations')
        capture_id = identifier(body['capture_id'], 'capture ID')
        paired = body.get('paired', False)
        if type(paired) is not bool:
            raise ProviderError(400, 'invalid_request', 'paired must be boolean')
        if paired and not hasattr(self.bridge, 'capture_observation'):
            raise ProviderError(400, 'unsupported_capture', 'Paired observations are not supported')
        with self.lock:
            self._owner(body)
            native = self._native_status().get('shared_control') or {}
            if not body.get('control_session') or native.get('control_session') != body['control_session']:
                raise ProviderError(409, 'control_changed', 'Camera control session changed')
            epoch = self.epoch
            if capture_id in self.capture_ids:
                raise ProviderError(409, 'capture_reused', 'Capture ID was already used; request a fresh capture')
            if len(self.capture_ids) >= self.max_operations * 4:
                raise ProviderError(409, 'ledger_full', 'Provider capture ledger is full; restart and reconnect')
            if not self.capture_lock.acquire(blocking=False):
                raise ProviderError(409, 'camera_busy', 'Another native capture is in progress')
            self.capture_ids.add(capture_id)
        try:
            started = time.monotonic()
            deadline = started + 5
            if paired:
                jpeg, metadata, geometry, snapshot = self.bridge.capture_observation(body['control_session'], deadline=deadline)
            else:
                jpeg, metadata = self.bridge.take_frame(deadline=deadline)
            self._jpeg(jpeg)
            with self.lock:
                self._owner(body)
                current = self._native_status().get('shared_control') or {}
                if current.get('control_session') != body['control_session'] or self.epoch != epoch:
                    raise ProviderError(409, 'control_changed', 'Robot connection changed during camera capture')
            capture = {'id': capture_id, 'camera_id': 'robot', 'jpeg_base64': base64.b64encode(jpeg).decode(),
                       'metadata': metadata, 'elapsed_ms': round((time.monotonic() - started) * 1000, 3)}
            if paired:
                capture.update(geometry=geometry, snapshot=snapshot)
            return self.envelope(capture=capture)
        finally:
            self.capture_lock.release()

    def select_camera(self, body):
        _fields(body, _FENCES | {'id'}, _FENCES | {'id'})
        with self.lock:
            self._owner(body)
        camera_id = identifier(body['id'], 'camera ID')
        if camera_id not in {camera['id'] for camera in self._cameras()}:
            raise ProviderError(404, 'unknown_camera', 'Camera is not advertised by this provider')
        if camera_id != 'robot':
            with self.scene_lock:
                self.scene_view.select({'view': camera_id})
        with self.lock:
            self._owner(body)
            self.selected_camera = camera_id
        return self.envelope(camera_id=camera_id, agent_camera_id='robot')

    def display_frame(self, camera_id):
        identifier(camera_id, 'camera ID')
        if camera_id not in {camera['id'] for camera in self._cameras()}:
            raise ProviderError(404, 'unknown_camera', 'Camera is not advertised by this provider')
        if camera_id == 'robot':
            if not self.native_camera_supported:
                raise ProviderError(503, 'camera_unavailable', 'This native transport does not supply camera frames')
            if not self.display_lock.acquire(blocking=False):
                raise ProviderError(409, 'camera_busy', 'Another display frame is being read')
            try:
                jpeg, metadata = self.bridge.take_frame(deadline=time.monotonic() + 3)
            finally:
                self.display_lock.release()
            age = metadata.get('frame_age_ms')
        else:
            with self.scene_lock:
                # The native viewer has one selected spectator camera. A GET is
                # read-only and cannot silently change it for another operator.
                if camera_id != self.selected_camera:
                    raise ProviderError(409, 'camera_not_selected', 'Select this spectator camera before reading it')
                jpeg, mime = self.scene_view.frame()
                if mime != 'image/jpeg':
                    raise ProviderError(503, 'invalid_frame', 'Spectator camera did not return JPEG')
            age = None
        return self._jpeg(jpeg), {'X-Microduck-Instance-Id': self.instance_id, 'X-Microduck-Robot-Id': self.robot_id,
                                  'X-Microduck-Camera-Id': camera_id,
                                  **({'X-Frame-Age-Ms': str(age)} if age is not None else {})}

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        with self.lock:
            self._cancel_pending('Provider is shutting down')
            self.stop_blocked = True
        try:
            self._native_stop()
        except ProviderError:
            pass
        finally:
            self.bridge.close()


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'MicroduckProvider/1'

        def log_message(self, *_):
            pass  # Never log credentials or request bodies.

        def setup(self):
            super().setup()
            self.connection.settimeout(8)

        def _send(self, payload, status=200, mime='application/json', headers=None):
            encoded = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
            if len(encoded) > (MAX_JPEG_BYTES if mime == 'image/jpeg' else MAX_JSON_BYTES):
                raise ProviderError(503, 'oversized_response', 'Provider response exceeds its size limit')
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(encoded)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Connection', 'close')
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(encoded)

        def _body(self):
            try:
                length = int(self.headers.get('Content-Length', '-1'))
                if not 0 < length <= MAX_JSON_BYTES or self.headers.get('Transfer-Encoding'):
                    raise ValueError
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError
                body = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                if not isinstance(body, dict):
                    raise ValueError
                return body
            except (ValueError, UnicodeError):
                raise ProviderError(400, 'invalid_request', 'A bounded JSON object is required') from None

        def _dispatch(self):
            authorization = self.headers.get('Authorization', '')
            if not secrets.compare_digest(authorization.encode(), ('Bearer ' + service.api_key).encode()):
                raise ProviderError(401, 'unauthorized', 'A provider API key is required')
            if self.headers.get('Origin'):
                raise ProviderError(403, 'browser_origin', 'Connect through the dashboard backend, not a browser cross-origin request')
            path = self.path
            if not re.fullmatch(r'/v1(?:/[A-Za-z0-9_-]+)*', path):
                raise ProviderError(404, 'not_found', 'Unknown provider endpoint')
            path = path[3:] or '/'
            method = self.command
            if method == 'GET':
                if path == '/provider':
                    return service.manifest()
                if path == '/status':
                    return service.status()
                if path == '/policy-actions':
                    return service.envelope(actions=[])
                match = re.fullmatch(r'/actions/([A-Za-z0-9_-]+)', path)
                if match:
                    return service.operation(match[1])
                match = re.fullmatch(r'/cameras/([A-Za-z0-9_-]+)/frame', path)
                if match:
                    frame, headers = service.display_frame(match[1])
                    self._send(frame, mime='image/jpeg', headers=headers)
                    return None
            if method in {'POST', 'DELETE'}:
                body = self._body()
                if method == 'POST':
                    dispatch = {'/sessions': service.acquire, '/actions': service.reserve, '/stop': service.stop,
                                '/read/status': service.read_status, '/cameras/robot/capture': service.capture,
                                '/cameras/select': service.select_camera}
                    if path in dispatch:
                        return dispatch[path](body)
                    match = re.fullmatch(r'/sessions/([A-Za-z0-9_-]+)/heartbeat', path)
                    if match:
                        return service.heartbeat(match[1], body)
                    match = re.fullmatch(r'/actions/([A-Za-z0-9_-]+)/execute', path)
                    if match:
                        return service.execute(match[1], body)
                match = re.fullmatch(r'/sessions/([A-Za-z0-9_-]+)', path)
                if method == 'DELETE' and match:
                    return service.release(match[1], body)
            raise ProviderError(404, 'not_found', 'Unknown provider endpoint')

        def _handle(self):
            try:
                result = self._dispatch()
                if result is not None:
                    self._send(result)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                status = exc.status if isinstance(exc, ProviderError) else 503
                error = {'code': exc.code if isinstance(exc, ProviderError) else 'robot_unavailable', 'message': str(exc)}
                if getattr(exc, 'control_result', None) is not None:
                    error['control_result'] = exc.control_result
                try:
                    self._send(service.envelope(error=error), status)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                self.close_connection = True

        do_GET = _handle
        do_POST = _handle
        do_DELETE = _handle

    return Handler


def _process_start(pid):
    try:
        # comm may contain spaces or parentheses; fields after its final ')' start at state.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _write_ready(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + secrets.token_hex(6) + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w') as output:
            json.dump(payload, output, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-host', required=True, type=ipaddress.IPv4Address)
    parser.add_argument('--robot-serial', required=True)
    parser.add_argument('--mode', required=True, choices=('physical', 'simulation'))
    parser.add_argument('--listen', type=ipaddress.IPv4Address, default=ipaddress.IPv4Address('127.0.0.1'))
    parser.add_argument('--port', type=int, default=8780)
    parser.add_argument('--signal-port', type=int, default=8443)
    parser.add_argument('--web-port', type=int, default=8080)
    parser.add_argument('--ready-file')
    parser.add_argument('--scene-view-file')
    parser.add_argument('--owner-pid', type=int)
    args = parser.parse_args(argv)
    for address in (args.robot_host, args.listen):
        if not address.is_private or address.is_unspecified or address.is_multicast or address.is_reserved:
            parser.error('Use an explicit private or loopback IPv4 address')
    if args.robot_host.is_loopback and args.mode != 'simulation':
        parser.error('Physical robots require their private LAN address')
    if not 0 <= args.port <= 65535 or not all(1 <= port <= 65535 for port in (args.signal_port, args.web_port)):
        parser.error('Invalid provider or robot port')
    try:
        identifier(args.robot_serial, 'robot serial')
    except ProviderError as exc:
        parser.error(str(exc))
    owner_stamp = _process_start(args.owner_pid) if args.owner_pid is not None else None
    if args.owner_pid is not None and owner_stamp is None:
        parser.error('Owner process is not running')
    transport = os.environ.get('DUCK_CONTROL_TRANSPORT', 'stock_direct')
    if transport != 'stock_direct':
        parser.error('Robot providers currently require stock_direct; stock_coordinated needs owner-scoped cancellation and is not supported')
    os.environ.update(DUCK_ROBOT_TARGET=args.mode, DUCK_ROBOT_SERIAL=args.robot_serial,
                      DUCK_SIGNAL_PORT=str(args.signal_port), DUCK_ROBOT_WEB_PORT=str(args.web_port),
                      DUCK_CONTROL_TRANSPORT=transport)
    if not os.environ.get('DUCK_LIVE_SETTINGS'):
        os.environ['DUCK_LIVE_SETTINGS'] = str(Path(__file__).resolve().parents[2] / 'config' / (args.mode + '-control.json'))
    # No native imports before the target and port settings above are pinned.
    from ..supervised.live_settings import load_settings
    from ..transport.direct_bridge import DirectBridge
    settings = load_settings()
    if settings.execution_mode != 'supervised':
        parser.error('Provider requires supervised execution mode')
    bridge = DirectBridge(str(args.robot_host), args.robot_serial, settings=settings)
    scene = None
    if args.scene_view_file and args.mode == 'simulation':
        from ..dashboard.scene_view import SceneView
        scene = SceneView(args.scene_view_file)
    service = ProviderService(bridge, args.robot_serial, args.mode, settings, scene_view=scene,
                              api_key=os.environ.get('DUCK_PROVIDER_API_KEY'))
    server = ThreadingHTTPServer((str(args.listen), args.port), make_handler(service))
    server.daemon_threads = True
    url = f'http://{args.listen}:{server.server_port}/v1'
    if args.ready_file:
        _write_ready(args.ready_file, {'url': url, 'base_url': url, 'api_key': service.api_key,
                                      'pid': os.getpid(), 'manifest': service.manifest()})
    def terminate(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)
    if args.owner_pid is not None:
        def watch_owner():
            while not service.closed.wait(.5):
                if _process_start(args.owner_pid) != owner_stamp:
                    terminate()
                    return
        threading.Thread(target=watch_owner, name='provider-parent-watchdog', daemon=True).start()
    print(f'Microduck robot provider: {url}', flush=True)
    try:
        server.serve_forever(poll_interval=.1)
    finally:
        server.server_close()
        service.close()
        if args.ready_file:
            try:
                ready = json.loads(Path(args.ready_file).read_text())
                if ready.get('manifest', {}).get('instance_id') == service.instance_id:
                    Path(args.ready_file).unlink(missing_ok=True)
            except (OSError, ValueError):
                pass


if __name__ == '__main__':
    main()
