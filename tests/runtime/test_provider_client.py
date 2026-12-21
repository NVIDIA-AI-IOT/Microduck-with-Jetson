# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP bridge invariants: identity, leases, no command replay, and POV isolation."""

import base64
import copy

import pytest

from duck_app.providers.client import RemoteBridge
from duck_app.providers.protocol import ProviderError


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Provider:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.instance_id = 'provider-one'
        self.robot_id = 'duck-one'
        self.session_number = 0
        self.fail = None
        self.on_reserve = None
        self.operation = None
        self.manifest = self.envelope(
            schema='microduck.provider.v1', agent_camera_id='robot', default_camera_id='robot',
            cameras=[{'id': 'robot', 'label': 'Robot POV', 'kind': 'robot_pov', 'agent_input': True},
                     {'id': 'perspective', 'label': 'Perspective', 'kind': 'spectator', 'agent_input': False}],
            capabilities={'actions': ['stand', 'sit', 'forward'], 'paired_capture': True,
                          'follow': False, 'approach': False, 'action_tickets': True, 'angle_turns': False})
        self.native_status = {
            'connected': True, 'state': {'policy': 'stand'}, 'health': {'cpu': 42}, 'health_fresh': True,
            'health_age_s': .1, 'camera_live': True, 'video_live': True, 'frame_age_seconds': .1,
            'fps': 15, 'camera_host': 'never-send-to-browser',
            'shared_control': {'available': True, 'ready': True, 'connected_channel': True,
                               'control_session': 'native-one', 'manual_epoch': 0, 'telemetry_age_s': .05},
            'tof': {'available': True, 'receive_age_s': .1, 'zones': [123]}}

    def envelope(self, **body):
        return {'instance_id': self.instance_id, 'robot_id': self.robot_id,
                'robot': {'id': self.robot_id, 'name': 'Duck', 'mode': 'simulation'}, **body}

    def request(self, base, path, key, **options):
        body = options.get('body') or {}
        method = options.get('method', 'GET')
        self.calls.append((method, path, copy.deepcopy(body)))
        if self.fail:
            self.fail(method, path, body)
        if path == '/provider':
            return self.manifest
        if path == '/status':
            self.clock.advance(.02)
            return self.envelope(status=copy.deepcopy(self.native_status))
        if path == '/sessions':
            self.session_number += 1
            return self.envelope(session_id=f'owner-{self.session_number}', lease_seconds=3.)
        if path.endswith('/heartbeat') or method == 'DELETE':
            return self.envelope(ok=True)
        if path == '/read/status':
            return self.envelope(result={'state': {'policy': 'stand'}, 'health': {'cpu': 42}, 'policies': {}})
        if path == '/stop':
            return self.envelope(result={'stop_verified': True, 'stopped': True})
        if path == '/actions':
            self.operation = {'id': body['operation_id'], 'state': 'reserved', 'ticket': 'one-use-ticket'}
            if self.on_reserve:
                self.on_reserve()
            return self.envelope(operation=self.operation)
        if path.endswith('/execute'):
            self.operation = {**self.operation, 'state': 'complete', 'result': {'policy': 'stand'}}
            return self.envelope(operation=self.operation)
        if path.startswith('/actions/'):
            return self.envelope(operation=self.operation)
        if path == '/cameras/select':
            return self.envelope(selected=body['id'])
        if path == '/cameras/robot/capture':
            self.clock.advance(.04)
            return self.envelope(capture={
                'id': body['capture_id'], 'jpeg_base64': base64.b64encode(b'\xff\xd8POV\xff\xd9').decode(),
                'elapsed_ms': 20., 'metadata': {'frame_age_ms': 50., 'width': 480, 'height': 640},
                'geometry': {'model': 'duck'}, 'snapshot': {'state': {'t_ns': 100},
                    'shared_control': {'telemetry_age_s': .01},
                    'tof': {'available': True, 'receive_age_s': .1}}})
        raise AssertionError((method, path, body))

    def image(self, base, path, key, **options):
        camera_id = path.split('/')[2]
        self.calls.append(('GET', path, {}))
        return b'\xff\xd8DISPLAY\xff\xd9', {'instance_id': self.instance_id, 'robot_id': self.robot_id,
                                         'camera_id': camera_id, 'frame_age_ms': '20'}


@pytest.fixture
def connected():
    clock = Clock()
    provider = Provider(clock)
    bridge = RemoteBridge('http://robot.local:8780/v1', 'secret', provider.manifest,
                          clock=clock, start=False, json_request=provider.request, image_request=provider.image)
    bridge._refresh_status()
    bridge.heartbeat_viewer()
    bridge._ensure_owner()
    yield bridge, provider, clock
    bridge.close()


def test_status_does_not_renew_operator_and_expires_cached_evidence(connected):
    bridge, provider, clock = connected
    calls = len(provider.calls)
    status = bridge.status()
    assert status['shared_control']['control_session'] == 'owner-1/native-one'
    assert status['shared_control']['telemetry_age_s'] == pytest.approx(.07)
    assert status['camera_transport'] == 'provider_http'
    assert 'camera_host' not in status
    assert len(provider.calls) == calls
    clock.advance(.55)
    stale = bridge.status()
    assert stale['connected'] is False
    assert stale['shared_control']['ready'] is False
    assert stale['health_fresh'] is False
    assert 'health' not in stale and 'state' not in stale
    assert stale['tof']['available'] is False
    assert stale['camera_live'] is False
    assert len(provider.calls) == calls


def test_heartbeat_only_while_browser_fresh_and_owner_changes_fence_selection(connected):
    bridge, provider, clock = connected
    selected = bridge.status()['shared_control']
    clock.advance(.7)
    bridge._renew_owner()
    heartbeats = [call for call in provider.calls if call[1].endswith('/heartbeat')]
    assert [call[2]['sequence'] for call in heartbeats] == [1, 2]
    clock.advance(4.)
    bridge._renew_owner()
    assert len([call for call in provider.calls if call[1].endswith('/heartbeat')]) == 2
    bridge.heartbeat_viewer()
    bridge._ensure_owner()
    bridge._refresh_status()
    assert bridge.status()['shared_control']['control_session'] == 'owner-2/native-one'
    with pytest.raises(RuntimeError, match='control changed'):
        bridge.begin_authorized('stand', None, selected)
    assert not any(call[1] == '/actions' for call in provider.calls)


def test_provider_replacement_permanently_fences_without_using_new_robot(connected):
    bridge, provider, _ = connected
    provider.instance_id = 'provider-restarted'
    with pytest.raises(RuntimeError, match='identity changed'):
        bridge._refresh_status()
    assert bridge.fenced
    assert bridge.status()['connected'] is False
    provider.instance_id = 'provider-one'
    with pytest.raises(RuntimeError, match='identity changed'):
        bridge.begin('status')


def test_protocol_identity_error_also_fences(connected):
    bridge, provider, _ = connected
    def fail(*_):
        raise ProviderError(409, 'identity_changed', 'Restarted')
    provider.fail = fail
    with pytest.raises(ProviderError):
        bridge._refresh_status()
    assert bridge.fenced


@pytest.mark.parametrize('uncertain_path', ['/actions', '/execute'])
def test_uncertain_action_post_is_never_replayed_and_stop_is_preserved(connected, uncertain_path):
    bridge, provider, _ = connected
    def fail(method, path, body):
        if method == 'POST' and (path == uncertain_path or path.endswith(uncertain_path)):
            raise ProviderError(503, 'unreachable', 'Lost response')
    provider.fail = fail
    selected = bridge.status()['shared_control']
    with pytest.raises(ProviderError) as caught:
        bridge.finish(bridge.begin_authorized('stand', None, selected))
    assert caught.value.control_result['stop_verified'] is True
    assert 'provider_operation' in caught.value.control_result
    reserves = [c for c in provider.calls if c[1] == '/actions']
    executes = [c for c in provider.calls if c[1].endswith('/execute')]
    assert len(reserves) == 1
    assert len(executes) == (0 if uncertain_path == '/actions' else 1)
    assert len([c for c in provider.calls if c[1] == '/stop']) == 1


def test_stop_between_reservation_and_execution_cancels_ticket(connected):
    bridge, provider, _ = connected
    def stop():
        bridge.finish(bridge.begin('stop'))
    provider.on_reserve = stop
    with pytest.raises(RuntimeError, match='control changed'):
        bridge.finish(bridge.begin_authorized('stand', None, bridge.status()['shared_control']))
    assert not any(c[1].endswith('/execute') for c in provider.calls)


def test_successful_bounded_action_carries_native_control_and_unique_ticket(connected):
    bridge, provider, _ = connected
    selected = {**bridge.status()['shared_control'], 'proposal_id': 'request-one'}
    result = bridge.finish(bridge.begin_authorized('stand', None, selected))
    assert result == {'policy': 'stand'}
    reserve = next(c[2] for c in provider.calls if c[1] == '/actions')
    assert reserve['control_session'] == 'native-one'
    assert reserve['session_id'] == 'owner-1'
    assert reserve['proposal_id'] == 'request-one'
    execute = next(c[2] for c in provider.calls if c[1].endswith('/execute'))
    assert execute['ticket'] == 'one-use-ticket'
    assert not any(c[1] == '/stop' for c in provider.calls)


def test_spectator_display_never_changes_agent_pov_and_metadata_accounts_for_network(connected):
    bridge, provider, _ = connected
    bridge.select_display('perspective')
    displayed, content_type = bridge.display_frame('perspective')
    observed, meta = bridge.take_frame()
    assert b'DISPLAY' in displayed and content_type == 'image/jpeg'
    assert b'POV' in observed
    assert meta['camera_id'] == 'robot'
    assert meta['frame_age_ms'] == pytest.approx(70.)
    assert meta['provider_network_bound_ms'] == pytest.approx(20.)
    capture = next(c for c in provider.calls if c[1] == '/cameras/robot/capture')
    assert capture[2]['paired'] is False
    descriptor = bridge.connection_info()
    assert descriptor['instance_id'] == 'provider-one'
    assert descriptor['agent_camera_id'] == 'robot'
    assert all(c['frame_url'].startswith('/api/provider/cameras/') for c in descriptor['cameras'])
    assert 'secret' not in repr(descriptor)
    assert 'robot.local' not in repr(descriptor)


def test_paired_capture_ages_snapshot_and_fences_old_session(connected):
    bridge, provider, _ = connected
    _, meta, geometry, snapshot = bridge.capture_observation(bridge.transport.session)
    assert geometry == {'model': 'duck'}
    assert snapshot['shared_control']['telemetry_age_s'] == pytest.approx(.03)
    assert snapshot['tof']['receive_age_s'] == pytest.approx(.12)
    with pytest.raises(RuntimeError, match='connection changed'):
        bridge.capture_observation('old-owner/native-one')
    assert len([c for c in provider.calls if c[1] == '/cameras/robot/capture']) == 1


def test_display_identity_change_fences_client(connected):
    bridge, provider, _ = connected
    provider.robot_id = 'another-robot'
    with pytest.raises(RuntimeError, match='camera identity changed'):
        bridge.display_frame('robot')
    assert bridge.fenced
    assert bridge.status()['connected'] is False


def test_unsupported_follow_rejected_before_network_action(connected):
    bridge, provider, _ = connected
    with pytest.raises(RuntimeError, match='does not support'):
        bridge.begin_authorized('follow_person', None, bridge.status()['shared_control'])
    assert not any(c[1] == '/actions' for c in provider.calls)


def test_unauthorized_browser_status_does_not_claim_owner():
    clock = Clock()
    provider = Provider(clock)
    bridge = RemoteBridge('http://robot.local/v1', 'secret', provider.manifest,
                          clock=clock, start=False, json_request=provider.request)
    try:
        bridge._refresh_status()
        assert bridge.status()['shared_control']['ready'] is False
        bridge._renew_owner()
        assert not any(c[1] == '/sessions' for c in provider.calls)
        with pytest.raises(RuntimeError, match='Dashboard disconnected'):
            bridge.take_frame()
    finally:
        bridge.close()


def test_safe_switch_proof_only_before_any_actuation_attempt(connected):
    bridge, provider, _ = connected
    assert bridge.safe_switch_evidence() == {'safe_to_disconnect': True, 'reason': 'no_actuation_submitted'}
    bridge.finish(bridge.begin('status'))
    assert bridge.safe_switch_evidence()['safe_to_disconnect'] is True
    bridge.finish(bridge.begin_authorized('stand', None, bridge.status()['shared_control']))
    bridge.finish(bridge.begin('stop'))
    assert bridge.safe_switch_evidence() == {'safe_to_disconnect': False, 'reason': 'verified_stop_required'}


@pytest.mark.parametrize('mode', ['simulation', 'physical'])
def test_client_service_real_http_roundtrip(mode):
    """Exercise the actual wire contract, including the first explicit heartbeat."""
    from concurrent.futures import Future
    from http.server import ThreadingHTTPServer
    import threading
    import time
    from types import SimpleNamespace

    from duck_app.providers.service import ProviderService, make_handler
    from duck_app.supervised.live_settings import load_settings

    class Native:
        def __init__(self):
            self.transport = SimpleNamespace(state_at=time.monotonic())
            self.actions = []
            self.heartbeats = 0

        def status(self):
            self.transport.state_at = time.monotonic()
            return {'robot': {'serial': 'wire-duck'}, 'connected': True, 'health_age_s': 0.,
                    'health_fresh': True, 'health': {'cpu': 42}, 'state': {'policy': 'stand'},
                    'shared_control': {'control_session': 'native-wire', 'manual_epoch': 0,
                                       'available': True, 'ready': True, 'connected_channel': True},
                    'frame_age_seconds': 0., 'camera_live': True}

        def heartbeat_viewer(self):
            self.heartbeats += 1

        def begin(self, action):
            result = {'stop_verified': True} if action == 'stop' else {'state': {'policy': 'stand'}}
            future = Future()
            future.set_result(result)
            return future

        def begin_authorized(self, action, seconds, control, **options):
            assert self.heartbeats > 0
            self.actions.append((action, seconds, control, options))
            future = Future()
            future.set_result({'policy': action})
            return future

        def finish(self, future, timeout=35):
            return future.result(timeout)

        def take_frame(self, **options):
            return b'\xff\xd8robot-observation\xff\xd9', {'frame_age_ms': 0.}

        def close(self):
            pass

    native = Native()
    settings = load_settings()
    service = ProviderService(native, 'wire-duck', mode, settings, api_key='wire-secret', start_watchdog=False)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bridge = RemoteBridge(f'http://127.0.0.1:{server.server_port}/v1', 'wire-secret',
                          service.manifest(), settings, start=False)
    try:
        bridge._refresh_status()
        bridge.heartbeat_viewer()
        bridge._ensure_owner()
        assert native.heartbeats == 1
        assert bridge.status()['shared_control']['ready'] is True
        assert bridge.finish(bridge.begin('status'))['state']['policy'] == 'stand'
        assert b'robot-observation' in bridge.take_frame()[0]
        assert b'robot-observation' in bridge.display_frame('robot')[0]
        result = bridge.finish(bridge.begin_authorized('stand', None, bridge.status()['shared_control']))
        assert result == {'policy': 'stand'}
        assert len(native.actions) == 1
        assert native.actions[0][2]['control_session'] == 'native-wire'
        assert bridge.finish(bridge.begin('stop'))['stop_verified'] is True
        assert bridge.connection_info()['robot']['mode'] == mode
    finally:
        bridge.close()
        server.shutdown()
        server.server_close()
        service.close()
        thread.join(2)


def test_remote_text_cannot_reflect_provider_key_to_browser(connected):
    bridge, provider, _ = connected
    provider.native_status['health']['detail'] = 'provider echoed secret'
    provider.native_status['shared_control']['reason'] = 'Bearer secret'
    bridge._refresh_status()
    assert 'secret' not in repr(bridge.status())
    bridge.manifest['robot']['name'] = 'secret in name'
    assert 'secret' not in repr(bridge.connection_info())
    def fail(method, path, body):
        if path == '/actions':
            raise ProviderError(503, 'unreachable', 'token secret', {'detail': 'secret'})
    provider.fail = fail
    with pytest.raises(ProviderError) as caught:
        bridge.finish(bridge.begin_authorized('stand', None, bridge.status()['shared_control']))
    assert 'secret' not in str(caught.value)
    assert 'secret' not in repr(caught.value.control_result)
