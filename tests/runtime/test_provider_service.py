# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider ownership, no-replay control, and POV provenance regressions."""
import base64
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from duck_app.providers.protocol import (ProviderError, identity_body, normalize_base_url, probe_provider,
                                         request_image, request_json, validate_manifest)
from duck_app.providers.service import ProviderService, _process_start, _write_ready, make_handler

POV = b'\xff\xd8robot-pov\xff\xd9'
SCENE = b'\xff\xd8spectator\xff\xd9'


def completed(value):
    future = Future()
    future.set_result(value)
    return future


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class Bridge:
    def __init__(self):
        self.session = 'native-1'
        self.heartbeats = self.stops = self.captures = 0
        self.actions = []
        self.pending = None
        self.stop_error = False
        self.action_error = None
        self.transport = SimpleNamespace(state_at=time.monotonic())
        self.closed = False

    def status(self):
        return {'connected': True, 'robot': {'serial': 'duck-a'}, 'state': {'policy': 'sit'},
                'shared_control': {'ready': True, 'control_session': self.session, 'manual_epoch': 0}}

    def heartbeat_viewer(self):
        self.heartbeats += 1

    def begin(self, action):
        if action == 'status':
            return completed({'health': {'battery': 90}, 'policies': {'enabled': True}, 'state': {'policy': 'sit'}})
        assert action == 'stop'
        self.stops += 1
        if self.stop_error:
            error = RuntimeError('Stop acknowledgement lost')
            error.control_result = {'stop_verified': False, 'accepted': None}
            raise error
        if self.pending is not None and not self.pending.done():
            self.pending.set_result({'stop_verified': True, 'stopped_early': True})
        return completed({'stop_verified': True})

    def begin_authorized(self, action, seconds, control, **options):
        self.actions.append((action, seconds, control, options))
        if self.action_error:
            raise self.action_error
        self.pending = Future()
        return self.pending

    def finish(self, future, timeout=35):
        return future.result(timeout)

    def take_frame(self, **_):
        self.captures += 1
        return POV + str(self.captures).encode(), {'frame_age_ms': 5, 'width': 320, 'height': 240}

    def capture_observation(self, session, **kwargs):
        assert session == self.session
        jpeg, metadata = self.take_frame(**kwargs)
        return jpeg, {**metadata, 'capture_t_ns': 123}, {'camera': 'robot'}, {'pose': {'x': 1}, 'tof': [42]}

    def close(self):
        self.closed = True


class Scene:
    def __init__(self):
        self.selected = None

    def info(self):
        return {'views': ['perspective', 'top']}

    def select(self, body):
        self.selected = body['view']

    def frame(self):
        return SCENE, 'image/jpeg'


@pytest.fixture
def service():
    clock, bridge, scene = Clock(), Bridge(), Scene()
    service = ProviderService(bridge, 'duck-a', 'simulation', SimpleNamespace(max_motion_seconds=10, angle_turn_limit=12),
                              clock=clock, api_key='test-private-key', scene_view=scene, start_watchdog=False)
    yield service
    service.close()


def owner(service, client='operator'):
    body = identity_body(service.manifest())
    session = service.acquire({**body, 'client_id': client})['session_id']
    body['session_id'] = session
    service.heartbeat(session, {**body, 'sequence': 0})
    return body


def prepared(service, body, operation='op-a', **options):
    request = {**body, 'operation_id': operation, 'action': 'forward', 'seconds': 1,
               'control_session': service.bridge.session, 'manual_epoch': 0, **options}
    reply = service.reserve(request)
    return request, {**body, 'ticket': reply['operation']['ticket']}


def wait_finished(service, operation='op-a'):
    deadline = time.monotonic() + 2
    while service.operation(operation)['operation']['state'] == 'running' and time.monotonic() < deadline:
        time.sleep(.005)
    assert service.operation(operation)['operation']['state'] != 'running'
    return service.operation(operation)['operation']


def test_only_owner_heartbeat_renews_permission(service):
    body = owner(service)
    assert service.bridge.heartbeats == 1
    for _ in range(5):
        service.status()
        service.read_status(body)
        service.display_frame('robot')
    assert service.bridge.heartbeats == 1
    with pytest.raises(ProviderError, match='increase'):
        service.heartbeat(body['session_id'], {**body, 'sequence': 0})
    with pytest.raises(ProviderError, match='own'):
        service.heartbeat('intruder', {**body, 'session_id': 'intruder', 'sequence': 1})
    assert service.bridge.heartbeats == 1
    service.clock.now += 3.1
    service.watchdog_tick()
    assert service.bridge.stops == 1
    assert service.owner is None
    with pytest.raises(ProviderError, match='own'):
        service.read_status(body)


def test_status_cannot_keep_a_pending_action_alive(service):
    body = owner(service)
    _, execute = prepared(service, body)
    service.clock.now += 3.1
    service.status()
    service.watchdog_tick()
    assert service.operation('op-a')['operation']['state'] in {'cancelled', 'expired'}
    with pytest.raises(ProviderError):
        service.execute('op-a', execute)
    assert not service.bridge.actions


def test_prepare_commit_and_duplicates_never_replay(service):
    body = owner(service)
    request, execute = prepared(service, body)
    assert not service.bridge.actions
    assert service.reserve(request)['operation']['state'] == 'reserved'
    assert service.execute('op-a', execute)['operation']['state'] == 'running'
    assert service.execute('op-a', execute)['operation']['state'] == 'running'
    service.bridge.pending.set_result({'stop_verified': True, 'distance_m': .1})
    assert wait_finished(service)['state'] == 'complete'
    assert service.execute('op-a', execute)['operation']['state'] == 'complete'
    assert service.reserve(request)['operation']['state'] == 'complete'
    assert len(service.bridge.actions) == 1
    with pytest.raises(ProviderError, match='another request'):
        service.reserve({**request, 'seconds': 2})


def test_expired_ticket_and_changed_native_session_cannot_move(service):
    body = owner(service)
    _, execute = prepared(service, body)
    service.clock.now += 2
    service.heartbeat(body['session_id'], {**body, 'sequence': 1})
    service.clock.now += 1.1
    assert service.execute('op-a', execute)['operation']['state'] == 'expired'
    _, execute = prepared(service, body, 'op-b')
    service.bridge.session = 'native-2'
    reply = service.execute('op-b', execute)
    assert reply['operation']['state'] == 'failed'
    assert not service.bridge.actions


def test_failed_action_stays_used_and_preserves_control_evidence(service):
    body = owner(service)
    error = RuntimeError('Unsafe or unverified state')
    error.control_result = {'stop_verified': False, 'head_feedback': {'pitch': .1}}
    service.bridge.action_error = error
    _, execute = prepared(service, body)
    result = service.execute('op-a', execute)['operation']
    assert result['state'] == 'failed'
    assert result['control_result'] == error.control_result
    service.execute('op-a', execute)
    assert len(service.bridge.actions) == 1


def test_stop_cancels_tickets_and_failed_stop_blocks_new_owner(service):
    body = owner(service)
    _, execute = prepared(service, body)
    service.bridge.stop_error = True
    with pytest.raises(ProviderError) as caught:
        service.stop(body)
    assert caught.value.control_result == {'stop_verified': False, 'accepted': None}
    assert service.status()['status']['shared_control']['motion_blocked']
    assert service.execute('op-a', execute)['operation']['state'] == 'cancelled'
    with pytest.raises(ProviderError):
        prepared(service, body, 'op-b')
    service.clock.now += 4
    service.watchdog_tick()
    with pytest.raises(ProviderError):
        service.acquire({**identity_body(service.manifest()), 'client_id': 'replacement'})
    service.bridge.stop_error = False
    replacement = owner(service, 'replacement')
    assert replacement['session_id'] != body['session_id']
    assert service.bridge.heartbeats == 2


def test_owner_loss_stops_running_action_and_releases_after_cleanup(service):
    body = owner(service)
    _, execute = prepared(service, body)
    service.execute('op-a', execute)
    service.clock.now += 3.1
    service.watchdog_tick()
    result = wait_finished(service)
    assert result['state'] == 'cancelled'
    assert result['result']['stop_verified'] is True
    assert service.bridge.stops == 1


def test_ledger_never_evicts_an_action_and_fails_closed(service):
    service.max_operations = 1
    body = owner(service)
    _, execute = prepared(service, body)
    service.stop(body)
    with pytest.raises(ProviderError, match='ledger is full'):
        prepared(service, body, 'op-b')
    assert service.execute('op-a', execute)['operation']['state'] == 'cancelled'
    assert not service.bridge.actions


@pytest.mark.parametrize('changes', [{'instance_id': 'another-provider'}, {'robot_id': 'duck-b'},
                                     {'session_id': 'other-owner'}])
def test_identity_and_owner_are_fenced_before_action(service, changes):
    body = owner(service)
    with pytest.raises(ProviderError):
        prepared(service, {**body, **changes})
    assert not service.operations


@pytest.mark.parametrize('changes', [{'seconds': True}, {'seconds': float('nan')}, {'seconds': 11},
                                     {'action': 'follow_person'}, {'manual_epoch': True},
                                     {'action': 'sit', 'seconds': 1}, {'action': 'chirp', 'target_degrees': 30},
                                     {'stop_on_proximity': 'yes'}, {'target_degrees': 181}, {'rpc': 'robot.move'}])
def test_unadvertised_or_unbounded_controls_are_rejected(service, changes):
    body = owner(service)
    with pytest.raises(ProviderError):
        prepared(service, body, **changes)
    assert not service.bridge.actions


def test_fresh_agent_pov_is_independent_of_spectator_selection(service):
    body = owner(service)
    service.select_camera({**body, 'id': 'perspective'})
    assert service.display_frame('perspective')[0] == SCENE
    display, _ = service.display_frame('robot')
    capture = service.capture({**body, 'capture_id': 'capture-a', 'control_session': 'native-1', 'paired': True})['capture']
    assert base64.b64decode(capture['jpeg_base64']).startswith(POV)
    assert base64.b64decode(capture['jpeg_base64']) != display
    assert capture['camera_id'] == 'robot' and capture['metadata']['capture_t_ns'] == 123
    assert capture['snapshot']['tof'] == [42]
    assert capture['geometry'] == {'camera': 'robot'}
    assert capture['elapsed_ms'] >= 0
    assert service.manifest()['agent_camera_id'] == 'robot'
    assert service.bridge.heartbeats == 1
    with pytest.raises(ProviderError, match='already used'):
        service.capture({**body, 'capture_id': 'capture-a', 'control_session': 'native-1'})


def test_physical_provider_never_exposes_spectator_or_angle_actions(service):
    service.mode, service.scene_view = 'physical', None
    assert [camera['id'] for camera in service.manifest()['cameras']] == ['robot']
    body = owner(service)
    with pytest.raises(ProviderError, match='simulation'):
        prepared(service, body, action='turn_left', target_degrees=45)


def test_http_contract_auth_status_and_image_identity(service):
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}/v1'
    try:
        manifest = probe_provider(base, service.api_key)
        assert manifest['robot']['id'] == 'duck-a'
        with pytest.raises(ProviderError) as caught:
            probe_provider(base, 'wrong-key')
        assert caught.value.status == 401
        snapshot = request_json(base, '/status', service.api_key, instance_id=service.instance_id, robot_id='duck-a')
        assert snapshot['status']['shared_control']['telemetry_age_s'] >= 0
        jpeg, metadata = request_image(base, '/cameras/robot/frame', service.api_key,
                                       instance_id=service.instance_id, robot_id='duck-a')
        assert jpeg.startswith(POV) and metadata['camera_id'] == 'robot'
        assert service.bridge.heartbeats == 0
        with pytest.raises(ProviderError, match='identity changed'):
            request_image(base, '/cameras/robot/frame', service.api_key, robot_id='duck-b')
        with pytest.raises(ProviderError) as caught:
            request_json(base, '/actions', service.api_key, method='POST', body={'invalid': 'body'})
        assert caught.value.status == 400
    finally:
        server.shutdown()
        thread.join(2)
        server.server_close()


def test_ready_file_is_private_and_provider_metadata_is_verified(service, tmp_path):
    ready = tmp_path / 'ready.json'
    _write_ready(ready, {'api_key': service.api_key, 'manifest': service.manifest()})
    assert ready.stat().st_mode & 0o777 == 0o600
    assert json.loads(ready.read_text())['manifest']['instance_id'] == service.instance_id
    assert _process_start(os.getpid()) is not None
    assert _process_start(999999999) is None
    manifest = service.manifest()
    manifest['cameras'][0]['agent_input'] = False
    with pytest.raises(ProviderError):
        validate_manifest(manifest)
    manifest = service.manifest()
    manifest['capabilities']['actions'] = [{}]
    with pytest.raises(ProviderError):
        validate_manifest(manifest)


@pytest.mark.parametrize('url', ['http://localhost:0/v1', 'http://user:secret@localhost/v1', 'http://localhost/',
                                  'http://localhost/v1?token=secret', 'http://localhost/v1#fragment'])
def test_credentials_and_nonprovider_urls_are_not_accepted(url):
    with pytest.raises(ValueError):
        normalize_base_url(url)


def test_failed_release_can_be_recovered_without_expired_owner_deadlock(service):
    body = owner(service)
    service.bridge.stop_error = True
    with pytest.raises(ProviderError):
        service.release(body['session_id'], body)
    assert service.owner is None
    assert service.stop_blocked
    service.bridge.stop_error = False
    replacement = owner(service, 'new-operator')
    assert replacement['session_id'] != body['session_id']


@pytest.mark.parametrize('url, expected', [
    ('HTTP://ROBOT:80/v1/', 'http://robot/v1'),
    ('https://ROBOT:443/v1', 'https://robot/v1'),
    ('http://[::1]:80/v1', 'http://[::1]/v1'),
    ('http://ROBOT:8780/v1', 'http://robot:8780/v1')])
def test_provider_url_uses_browser_compatible_canonical_origin(url, expected):
    assert normalize_base_url(url) == expected


def test_cli_rejects_coordinated_before_native_controller_import(monkeypatch, capsys):
    from duck_app.providers.service import main
    monkeypatch.setenv('DUCK_CONTROL_TRANSPORT', 'stock_coordinated')
    with pytest.raises(SystemExit) as caught:
        main(['--robot-host', '127.0.0.1', '--robot-serial', 'duck-a', '--mode', 'simulation'])
    assert caught.value.code == 2
    assert 'owner-scoped cancellation' in capsys.readouterr().err
