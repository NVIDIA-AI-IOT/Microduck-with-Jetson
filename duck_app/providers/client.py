# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes bridge for one identity-pinned robot provider.

Only bounded actions cross this connection. Status polling never renews the
operator lease, display cameras never supply agent observations, and an
uncertain mutation is reconciled and stopped rather than submitted again.
"""

import base64
import binascii
import copy
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import math
import threading
import time
from urllib.parse import quote
import uuid

from .protocol import (MAX_JPEG_BYTES, ProviderError, normalize_base_url,
                       request_image, request_json, validate_manifest)
from ..supervised.live_settings import load_settings


VIEWER_MAX_AGE = 3.0
HEARTBEAT_INTERVAL = .65
STATUS_INTERVAL = .15


def _age(value, extra):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    return value + extra


class _ProviderCamera:
    """Compatibility facade; provider credentials never reach browser signaling."""

    def cancel(self):
        pass

    def close(self):
        pass

    def poll(self, *_args, **_kwargs):
        raise RuntimeError('This camera is supplied by the configured robot provider')

    receive = poll


class _ProviderTransport:
    def __init__(self, bridge):
        self.bridge = bridge

    @property
    def session(self):
        return self.bridge.status()['shared_control'].get('control_session')

    @property
    def robot_serial(self):
        return self.bridge.robot_id

    def capabilities(self):
        return self.bridge.status()['shared_control']


class RemoteBridge:
    fresh_capture_retry = True

    def __init__(self, base_url, api_key='', manifest=None, settings=None, *,
                 json_request=None, image_request=None, clock=time.monotonic, start=True):
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.settings = settings or load_settings()
        self.clock = clock
        self._json_request = json_request or request_json
        self._image_request = image_request or request_image
        self.lock = threading.RLock()
        self.session_lock = threading.Lock()
        self.stop_lock = threading.Lock()
        self.closed = False
        self.fenced = False
        self.error = 'Connecting to the robot provider'
        self.manifest = copy.deepcopy(manifest) if manifest else None
        if self.manifest is not None:
            validate_manifest(self.manifest)
        self.instance_id = self.manifest['instance_id'] if self.manifest else None
        self.robot_id = self.manifest['robot']['id'] if self.manifest else None
        self.client_id = uuid.uuid4().hex
        self.owner_session = None
        self.last_owner_session = None
        self.owner_heartbeat_confirmed = False
        self.owner_renewed_at = None
        self.owner_lease_seconds = 3.0
        self.sequence = 0
        self.viewer_at = None
        self.command_epoch = 0
        self._actuation_attempted = False
        self.snapshot = None
        self.snapshot_at = None
        self.snapshot_rtt = 0.
        self.camera = _ProviderCamera()
        self.transport = _ProviderTransport(self)
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='robot-provider')
        self.wake = threading.Event()
        self.threads = []
        self.scene_view = RemoteSceneView(self)
        if start:
            for target in (self._watch_status, self._watch_operator):
                thread = threading.Thread(target=target, daemon=True)
                self.threads.append(thread)
                thread.start()

    def _redact(self, value):
        """Provider text is untrusted; never reflect the server-side API key."""
        if isinstance(value, str):
            return value.replace(self.api_key, '[redacted]') if self.api_key else value
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._redact(item) for item in value)
        if isinstance(value, dict):
            return {self._redact(key): self._redact(item) for key, item in value.items()}
        return value

    def _check_open(self):
        if self.closed:
            raise RuntimeError('Application closed')
        if self.fenced:
            raise RuntimeError(self.error)
        if self.manifest is None:
            raise RuntimeError('Robot provider discovery is not available yet')

    def _fence(self, message):
        with self.lock:
            self.fenced = True
            self.error = message
            self.command_epoch += 1
            self.snapshot = None
            self.owner_session = None

    def _identity(self, result):
        identity = result.get('robot') if isinstance(result, dict) else None
        if (not isinstance(result, dict) or result.get('instance_id') != self.instance_id
                or result.get('robot_id') != self.robot_id
                or not isinstance(identity, dict) or identity.get('id') != self.robot_id
                or identity.get('mode') != self.manifest['robot']['mode']):
            self._fence('Robot provider identity changed; reconnect in Settings before continuing')
            raise RuntimeError(self.error)
        return result

    def _request(self, path, *, method='GET', body=None, timeout=2.):
        self._check_open()
        try:
            result = self._json_request(self.base_url, path, self.api_key, method=method,
                                        body=body, timeout=timeout,
                                        instance_id=self.instance_id, robot_id=self.robot_id)
        except ProviderError as exc:
            exc.args = (self._redact(str(exc)),)
            exc.control_result = self._redact(exc.control_result)
            code = str(getattr(exc, 'code', ''))
            if code in {'identity_changed', 'identity_mismatch', 'provider_changed', 'robot_changed', 'instance_mismatch'}:
                self._fence('Robot provider identity changed; reconnect in Settings before continuing')
            if code in {'session_expired', 'invalid_session', 'session_required', 'owner_required', 'owner_expired', 'wrong_owner'}:
                with self.lock:
                    self.owner_session = None
                    self.owner_renewed_at = None
                    self.owner_heartbeat_confirmed = False
                    self.command_epoch += 1
            raise
        return self._identity(result)

    def _fences(self):
        return {'instance_id': self.instance_id, 'robot_id': self.robot_id}

    def _viewer_fresh(self):
        return self.viewer_at is not None and 0 <= self.clock() - self.viewer_at < VIEWER_MAX_AGE

    def heartbeat_viewer(self):
        with self.lock:
            self.viewer_at = self.clock()

    def _send_heartbeat(self, session):
        with self.lock:
            if not self._viewer_fresh():
                raise RuntimeError('Dashboard disconnected; heartbeat cancelled')
            self.sequence += 1
            sequence = self.sequence
        self._request('/sessions/' + quote(session, safe='') + '/heartbeat', method='POST',
                      body={**self._fences(), 'session_id': session, 'sequence': sequence}, timeout=.8)
        with self.lock:
            if self.owner_session == session:
                self.owner_renewed_at = self.clock()
                self.owner_heartbeat_confirmed = True

    def _ensure_owner(self):
        with self.session_lock:
            self._check_open()
            with self.lock:
                if not self._viewer_fresh():
                    raise RuntimeError('Dashboard disconnected; reconnect before requesting an action')
                session = self.owner_session
                if session is not None:
                    age = self.clock() - self.owner_renewed_at
                    if age >= self.owner_lease_seconds:
                        self.owner_session = session = None
                        self.owner_heartbeat_confirmed = False
                        self.command_epoch += 1
                    elif self.owner_heartbeat_confirmed:
                        return session
            if session is None:
                # This is a reservation only, never an action. Failed creation
                # is not replayed in this request; any lost reply expires.
                result = self._request('/sessions', method='POST',
                                       body={**self._fences(), 'client_id': self.client_id}, timeout=1.)
                session, lease = result.get('session_id'), result.get('lease_seconds')
                if (not isinstance(session, str) or not session or type(lease) not in (int, float)
                        or not math.isfinite(lease) or not 0 < lease <= 30):
                    raise RuntimeError('Robot provider returned an invalid operator session')
                with self.lock:
                    self.owner_session = self.last_owner_session = session
                    self.owner_lease_seconds = float(lease)
                    self.owner_renewed_at = self.clock()
                    self.owner_heartbeat_confirmed = False
                    self.sequence = 0
                    self.command_epoch += 1
            # Acquiring a session deliberately does not heartbeat the native
            # controller. Explicitly confirm the viewer before any action.
            self._send_heartbeat(session)
            return session

    def _owner_body(self, *, acquire=True):
        session = self._ensure_owner() if acquire else (self.owner_session or self.last_owner_session)
        if not session:
            raise RuntimeError('No active robot provider operator session')
        return {**self._fences(), 'session_id': session}

    def _discover(self):
        if self.manifest is not None:
            return
        result = self._json_request(self.base_url, '/provider', self.api_key, timeout=2.)
        validate_manifest(result)
        with self.lock:
            self.manifest = copy.deepcopy(result)
            self.instance_id = result['instance_id']
            self.robot_id = result['robot']['id']

    def _refresh_status(self):
        self._discover()
        started = self.clock()
        result = self._request('/status', timeout=1.)
        value = result.get('status')
        if not isinstance(value, dict) or not isinstance(value.get('shared_control'), dict):
            raise RuntimeError('Robot provider returned an invalid telemetry snapshot')
        with self.lock:
            self.snapshot = copy.deepcopy(value)
            self.snapshot_at = self.clock()
            self.snapshot_rtt = max(0., self.snapshot_at - started)
            self.error = None

    def _renew_owner(self):
        if not self._viewer_fresh() or self.fenced or self.manifest is None:
            return
        session = self._ensure_owner()
        with self.lock:
            if self.clock() - self.owner_renewed_at < HEARTBEAT_INTERVAL:
                return
        self._send_heartbeat(session)

    def _watch_status(self):
        while not self.closed:
            try:
                self._refresh_status()
            except Exception as exc:
                with self.lock:
                    if not self.fenced:
                        self.error = self._redact(str(exc))
            self.wake.wait(STATUS_INTERVAL)

    def _watch_operator(self):
        while not self.closed:
            try:
                self._renew_owner()
            except Exception as exc:
                with self.lock:
                    if not self.fenced:
                        self.error = self._redact(str(exc))
            self.wake.wait(.2)

    def _session_tag(self, native):
        return f'{self.owner_session}/{native}' if self.owner_session and native else None

    def status(self):
        with self.lock:
            result = copy.deepcopy(self.snapshot or {})
            cached_age = None if self.snapshot_at is None else max(0., self.clock() - self.snapshot_at)
            extra = (cached_age or 0.) + self.snapshot_rtt
            control = result.setdefault('shared_control', {})
            native_session = control.get('control_session')
            control['provider_control_session'] = native_session
            control['control_session'] = self._session_tag(native_session)
            control['transport'] = 'stock_direct_webrtc'
            control['provider_transport'] = 'http'
            control['telemetry_age_s'] = _age(control.get('telemetry_age_s', 0.), extra)
            owner_live = bool(self.owner_session and self.owner_heartbeat_confirmed and self.owner_renewed_at is not None
                              and self.clock() - self.owner_renewed_at < self.owner_lease_seconds)
            fresh = (not self.closed and not self.fenced and cached_age is not None
                     and control['telemetry_age_s'] is not None
                     and control['telemetry_age_s'] < self.settings.telemetry_max_age_seconds)
            if not fresh:
                control.update(available=False, ready=False, connected_channel=False,
                               viewer_connected=False, reason=self.error or 'Robot provider telemetry is stale')
                result.pop('state', None)
                result.pop('health', None)
                result['health_fresh'] = False
                result['connected'] = False
                result['camera_live'] = result['video_live'] = False
                result['fps'] = 0
                result['tof'] = {'available': False, 'usable_for_motion': False,
                                 'error': 'Robot provider telemetry is stale'}
            else:
                result['connected'] = result.get('connected') is True
                control['viewer_connected'] = self._viewer_fresh() and owner_live
                if not owner_live:
                    control.update(available=False, ready=False,
                                   reason='Waiting for the dashboard operator session')
            health_age = _age(result.get('health_age_s'), extra)
            result['health_age_s'] = health_age
            if health_age is None or health_age >= 5.:
                result.pop('health', None)
                result['health_fresh'] = False
            frame_age = _age(result.get('frame_age_seconds'), extra)
            result['frame_age_seconds'] = frame_age
            if frame_age is None or frame_age >= 1.:
                result['camera_live'] = result['video_live'] = False
                result['fps'] = 0
            tof = result.get('tof')
            if isinstance(tof, dict) and 'receive_age_s' in tof:
                tof['receive_age_s'] = _age(tof['receive_age_s'], extra)
                if tof['receive_age_s'] is None or tof['receive_age_s'] >= .5:
                    tof.update(available=False, usable_for_motion=False, error='Distance readings are stale')
                    tof.pop('zones', None)
            robot = (self.manifest or {}).get('robot', {})
            result.update(control_transport='stock_direct_webrtc', camera_transport='provider_http',
                          camera_required=False, movement_requires_user_confirmation=False,
                          camera_serial=robot.get('id'), camera_simulation=robot.get('mode') == 'simulation',
                          camera_epoch=control.get('control_session'),
                          robot={'serial': robot.get('id'), 'name': robot.get('name'),
                                 'simulated': robot.get('mode') == 'simulation'},
                          provider_instance_id=self.instance_id, provider_cache_age_s=cached_age,
                          provider_round_trip_s=self.snapshot_rtt,
                          provider_capabilities=copy.deepcopy((self.manifest or {}).get('capabilities', {})))
            result.pop('camera_host', None)
            result.pop('camera_client', None)
            return self._redact(result)

    def _context(self, control=None):
        self._ensure_owner()
        status = self.status()
        current = status['shared_control']
        if not current.get('ready') or not current.get('available'):
            raise RuntimeError(current.get('reason') or 'Fresh robot telemetry is required')
        if control is not None and (control.get('control_session') != current.get('control_session')
                                    or control.get('manual_epoch') != current.get('manual_epoch')):
            raise RuntimeError('Robot control changed; request the action again')
        return self.owner_session, current['provider_control_session'], self.command_epoch

    def _check_context(self, context, *, viewer=True):
        self._check_open()
        owner, native, epoch = context
        current = self.status()['shared_control']
        if (owner != self.owner_session or epoch != self.command_epoch
                or native != current.get('provider_control_session')
                or (viewer and not self._viewer_fresh())):
            raise RuntimeError('Robot control changed or the dashboard disconnected; action cancelled')

    def begin(self, action, seconds=None, control=None):
        self._check_open()
        if action == 'stop':
            with self.lock:
                self.command_epoch += 1
            return self.executor.submit(self._stop)
        if action == 'status':
            return self.executor.submit(self._read_status)
        raise RuntimeError('Physical actions require a new user request')

    def _read_status(self):
        body = self._owner_body()
        result = self._request('/read/status', method='POST', body=body, timeout=6.).get('result')
        if not isinstance(result, dict):
            raise RuntimeError('Robot provider returned invalid status evidence')
        self._refresh_status()
        return self._redact(result)

    def _stop(self):
        with self.stop_lock:
            body = self._owner_body(acquire=False)
            result = self._request('/stop', method='POST', body=body, timeout=6.).get('result')
            if not isinstance(result, dict) or result.get('stop_verified') is not True:
                error = RuntimeError('Robot provider could not verify Stop')
                error.control_result = result
                raise error
            return self._redact(result)

    def _stop_after_error(self, error, operation=None):
        with self.lock:
            self.command_epoch += 1
        prior = getattr(error, 'control_result', None)
        try:
            stopped = self._stop()
        except Exception as stop_error:
            stopped = getattr(stop_error, 'control_result', None)
            if not isinstance(stopped, dict):
                stopped = {'stop_verified': False, 'stop_error': str(stop_error)}
        detail = dict(prior) if isinstance(prior, dict) else {}
        detail.update(stopped)
        if operation is not None:
            detail['provider_operation'] = operation
        error.args = (self._redact(str(error)),)
        error.control_result = self._redact(detail)
        return error

    def begin_authorized(self, action, seconds, control, *, target_degrees=None,
                         stop_on_proximity=False, gaze_heading=None):
        self._check_open()
        capabilities = self.manifest.get('capabilities', {})
        if action not in capabilities.get('actions', []):
            raise RuntimeError('This robot provider does not support the requested action')
        if target_degrees is not None and capabilities.get('angle_turns') is not True:
            raise RuntimeError('This robot provider does not support angle-based turns')
        context = self._context(control)
        body = {**self._fences(), 'session_id': context[0], 'operation_id': uuid.uuid4().hex,
                'control_session': context[1], 'manual_epoch': control['manual_epoch'],
                'action': action, 'seconds': seconds}
        for key, value in (('proposal_id', control.get('proposal_id')), ('target_degrees', target_degrees),
                           ('gaze_heading', gaze_heading)):
            if value is not None:
                body[key] = value
        if stop_on_proximity:
            body['stop_on_proximity'] = True
        return self.executor.submit(self._action, body, context)

    def _action(self, body, context):
        operation_id = body['operation_id']
        path = '/actions/' + quote(operation_id, safe='')
        attempted = False
        try:
            with self.lock:
                self._check_context(context)
                attempted = True
                self._actuation_attempted = True
            operation = self._request('/actions', method='POST', body=body).get('operation')
            if (not isinstance(operation, dict) or operation.get('id') != operation_id
                    or operation.get('state') != 'reserved' or not isinstance(operation.get('ticket'), str)):
                raise RuntimeError('Robot provider did not return a valid action ticket')
            self._check_context(context)
            operation = self._request(path + '/execute', method='POST',
                                      body={**self._fences(), 'session_id': context[0],
                                            'ticket': operation['ticket']}).get('operation')
            deadline = self.clock() + self.settings.lease_preparation_seconds + (body.get('seconds') or 0) + 7
            while True:
                self._check_context(context)
                if not isinstance(operation, dict) or operation.get('id') != operation_id:
                    raise RuntimeError('Robot provider returned an invalid action result')
                if operation.get('state') == 'complete':
                    result = operation.get('result')
                    if not isinstance(result, dict):
                        raise RuntimeError('Robot provider returned an invalid completion')
                    return self._redact(result)
                if operation.get('state') in {'failed', 'expired', 'cancelled'}:
                    error = RuntimeError(str(operation.get('error') or 'Robot provider action did not complete'))
                    error.control_result = operation.get('control_result')
                    raise error
                if self.clock() >= deadline:
                    raise TimeoutError('Robot provider action timed out; completion is unknown')
                self.wake.wait(.1)
                operation = self._request(path).get('operation')
        except Exception as exc:
            if not attempted:
                raise
            # Never replay reserve/execute after a lost response. Read its
            # outcome if reachable, then invalidate the reservation with Stop.
            try:
                observed = self._request(path, timeout=1.).get('operation')
                if not isinstance(observed, dict):
                    observed = {'id': operation_id, 'state': 'unknown'}
            except Exception:
                observed = {'id': operation_id, 'state': 'unknown'}
            raise self._stop_after_error(exc, observed)

    def finish(self, future, timeout=35):
        try:
            return future.result(timeout)
        except FutureTimeout as exc:
            if future.done():
                raise
            error = TimeoutError('Robot provider response timed out; completion is unknown')
            self._stop_after_error(error)
            future.cancel()
            raise error from exc

    def _capture(self, session=None, *, paired=False, deadline=None):
        self._check_open()
        if paired and self.manifest.get('capabilities', {}).get('paired_capture') is not True:
            raise RuntimeError('This robot provider does not support paired camera observations')
        context = self._context()
        if session is not None and session != self._session_tag(context[1]):
            raise RuntimeError('Robot connection changed before camera capture')
        capture_id = uuid.uuid4().hex
        timeout = 5. if deadline is None else min(5., deadline - self.clock())
        if timeout <= 0:
            raise TimeoutError('Fresh camera capture timed out')
        started = self.clock()
        result = self._request('/cameras/robot/capture', method='POST', timeout=timeout,
                               body={**self._fences(), 'session_id': context[0],
                                     'control_session': context[1], 'capture_id': capture_id,
                                     'paired': paired}).get('capture')
        self._check_context(context)
        if not isinstance(result, dict) or result.get('id') != capture_id:
            raise RuntimeError('Robot provider returned an invalid camera observation')
        try:
            jpeg = base64.b64decode(result['jpeg_base64'], validate=True)
        except (KeyError, ValueError, TypeError, binascii.Error) as exc:
            raise RuntimeError('Robot provider returned invalid camera bytes') from exc
        if not 4 <= len(jpeg) <= MAX_JPEG_BYTES or not jpeg.startswith(b'\xff\xd8'):
            raise RuntimeError('Robot provider returned an invalid JPEG')
        meta = copy.deepcopy(result.get('metadata'))
        if not isinstance(meta, dict):
            raise RuntimeError('Robot provider returned invalid camera metadata')
        rtt = max(0., self.clock() - started)
        elapsed = result.get('elapsed_ms', 0.)
        elapsed = elapsed if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0 else 0.
        network_ms = max(0., rtt * 1000 - elapsed)
        age = _age(meta.get('frame_age_ms'), network_ms)
        if age is None or age >= (350 if paired else 1000):
            raise RuntimeError('Robot camera frame is stale after provider transport')
        meta.update(frame_age_ms=age, provider_round_trip_ms=rtt * 1000,
                    provider_network_bound_ms=network_ms,
                    provider_instance_id=self.instance_id, robot_id=self.robot_id,
                    camera_id='robot', source='provider_robot_pov')
        if not paired:
            return jpeg, self._redact(meta)
        geometry, snapshot = result.get('geometry'), result.get('snapshot')
        if not isinstance(geometry, dict) or not isinstance(snapshot, dict):
            raise RuntimeError('Robot provider returned incomplete paired observation data')
        snapshot = copy.deepcopy(snapshot)
        control = snapshot.get('shared_control')
        if isinstance(control, dict):
            control['telemetry_age_s'] = _age(control.get('telemetry_age_s'), network_ms / 1000)
        tof = snapshot.get('tof')
        if isinstance(tof, dict):
            tof['receive_age_s'] = _age(tof.get('receive_age_s'), network_ms / 1000)
            if tof['receive_age_s'] is None or tof['receive_age_s'] >= .5:
                tof.update(available=False, usable_for_motion=False)
        return jpeg, self._redact(meta), self._redact(geometry), self._redact(snapshot)

    def take_frame(self, *, deadline=None):
        return self._capture(deadline=deadline)

    def capture_observation(self, session, *, deadline=None):
        return self._capture(session, paired=True, deadline=deadline)

    def available_policy_actions(self, session):
        if (not self.manifest or self.manifest.get('capabilities', {}).get('policy_actions') is not True
                or session != self.transport.session):
            return []
        result = self._request('/policy-actions').get('actions')
        return self._redact(result) if isinstance(result, list) else []

    def connection_info(self, *_args):
        status = self.status()
        manifest = self.manifest or {}
        robot = copy.deepcopy(manifest.get('robot', {'id': None, 'name': 'Microduck', 'mode': 'unknown'}))
        robot['connected'] = status.get('connected') is True
        cameras = []
        for item in manifest.get('cameras', []):
            camera = {key: item[key] for key in ('id', 'label', 'kind', 'agent_input') if key in item}
            camera.update(transport='provider_http',
                          frame_url='/api/provider/cameras/' + quote(item['id'], safe='') + '/frame')
            if item['id'] == 'robot':
                camera['live'] = status.get('camera_live') is True
            else:
                camera['select_url'] = '/api/provider/cameras/select'
            cameras.append(camera)
        return self._redact({'schema': 'microduck.connection.v1', 'instance_id': self.instance_id,
                'robot': robot, 'cameras': cameras,
                'agent_camera_id': 'robot', 'default_camera_id': 'robot',
                'telemetry': {'url': '/api/status'}, 'viewport_url': None,
                'provider': {'instance_id': self.instance_id, 'connected': robot['connected']}})

    def _camera_id(self, camera_id):
        self._check_open()
        if not isinstance(camera_id, str) or camera_id not in [item['id'] for item in self.manifest['cameras']]:
            raise ValueError('Choose a camera advertised by the connected robot provider')
        return quote(camera_id, safe='')

    def display_frame(self, camera_id):
        camera = self._camera_id(camera_id)
        try:
            jpeg, meta = self._image_request(self.base_url, '/cameras/' + camera + '/frame', self.api_key,
                                             timeout=3., instance_id=self.instance_id, robot_id=self.robot_id)
        except ProviderError as exc:
            exc.args = (self._redact(str(exc)),)
            exc.control_result = self._redact(exc.control_result)
            if exc.code == 'identity_changed':
                self._fence('Robot provider identity changed; reconnect in Settings before continuing')
            raise
        if (not isinstance(meta, dict) or meta.get('instance_id') != self.instance_id
                or meta.get('robot_id') != self.robot_id or meta.get('camera_id') != camera_id):
            self._fence('Robot provider camera identity changed; reconnect in Settings before continuing')
            raise RuntimeError(self.error)
        if not isinstance(jpeg, bytes) or not 4 <= len(jpeg) <= MAX_JPEG_BYTES or not jpeg.startswith(b'\xff\xd8'):
            raise RuntimeError('Robot provider returned an invalid display image')
        return jpeg, 'image/jpeg'

    def select_display(self, camera_id):
        self._camera_id(camera_id)
        result = self._request('/cameras/select', method='POST',
                               body={**self._owner_body(), 'id': camera_id})
        self.scene_view.selected = camera_id
        return self._redact(result)

    def control_poll(self, *_args, **_kwargs):
        raise RuntimeError('Control is managed by the configured robot provider')

    def safe_switch_evidence(self):
        # Acquiring a session or reading telemetry never commands the robot.
        # This evidence must not be represented as a verified physical Stop.
        with self.lock:
            return {'safe_to_disconnect': not self._actuation_attempted,
                    'reason': 'no_actuation_submitted' if not self._actuation_attempted else 'verified_stop_required'}

    def close(self):
        with self.session_lock:
            if self.closed:
                return
            with self.lock:
                self.command_epoch += 1
                session = self.owner_session
            if session and not self.fenced:
                try:
                    self._request('/sessions/' + quote(session, safe=''), method='DELETE',
                                  body={**self._fences(), 'session_id': session}, timeout=3.)
                except Exception:
                    pass  # The provider lease independently expires and stops.
            self.closed = True
        self.wake.set()
        for thread in self.threads:
            thread.join(2.)
        self.executor.shutdown(wait=False, cancel_futures=True)


class RemoteSceneView:
    def __init__(self, bridge):
        self.bridge = bridge
        self.selected = next((item['id'] for item in (bridge.manifest or {}).get('cameras', [])
                              if item.get('kind') == 'spectator'), 'robot')

    def info(self):
        cameras = self.bridge.connection_info()['cameras']
        return {'url': None, 'views': [item['id'] for item in cameras if item.get('kind') == 'spectator'],
                'selected': self.selected, 'transport': 'provider_http'}

    def select(self, payload):
        if not isinstance(payload, dict) or set(payload) != {'view'}:
            raise ValueError('Choose a camera advertised by the connected robot provider')
        return self.bridge.select_display(payload['view'])

    def frame(self):
        return self.bridge.display_frame(self.selected)


HTTPBridge = RemoteBridge
