# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider changes revoke old work before credentials or robot mode change."""
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duck_app.providers import configuration as config


def manifest(mode='simulation', robot_id='duck-test', instance='provider-1'):
    return {'schema': 'microduck.provider.v1', 'instance_id': instance, 'robot_id': robot_id,
            'robot': {'id': robot_id, 'name': 'Test duck', 'mode': mode},
            'agent_camera_id': 'robot', 'default_camera_id': 'robot',
            'cameras': [{'id': 'robot', 'kind': 'robot_pov', 'label': 'Robot POV', 'agent_input': True}],
            'capabilities': {'action_tickets': True, 'actions': ['sit', 'stand']}}


def manager(tmp_path, stop_verified=True):
    initial = config._selection('http://127.0.0.1:9123/v1', 'old-private-key', manifest())
    instance = config.ProviderConfiguration(tmp_path / 'provider.json', initial,
        probe=Mock(return_value=manifest('physical', 'duck-physical', 'provider-2')))
    app = SimpleNamespace(lock=threading.RLock(), closing=False, stop=Mock(return_value={'stop_verified': stop_verified}))
    instance.bind(app)
    return instance, app


def test_private_config_and_public_responses_never_expose_keys(tmp_path):
    instance, app = manager(tmp_path)
    instance.probe.return_value['capabilities']['new-private-key'] = True
    result = instance.connect({'base_url': 'http://robot.example:9123/v1', 'api_key': 'new-private-key'})
    saved = json.loads(instance.path.read_text())
    assert saved['api_key'] == 'new-private-key'
    assert saved['manifest']['capabilities']['new-private-key'] is True
    assert result['provider']['manifest']['capabilities']['[redacted]'] is True
    assert instance.path.stat().st_mode & 0o777 == 0o600
    assert 'new-private-key' not in json.dumps(result)
    assert 'old-private-key' not in json.dumps(instance.public())
    assert config.load_selection(instance.path)['manifest']['robot']['mode'] == 'physical'
    assert app.closing and instance.restart_requested


def test_test_is_read_only_and_omitted_key_is_not_sent_to_other_provider(tmp_path):
    instance, app = manager(tmp_path)
    assert instance.test({'base_url': 'http://robot.example/v1'})['manifest']['robot']['id'] == 'duck-physical'
    instance.probe.assert_called_once_with('http://robot.example/v1', '')
    app.stop.assert_not_called()
    assert not instance.path.exists()
    assert not instance.restart_requested and not app.closing
    instance.test({'base_url': instance.selection['base_url']})
    assert instance.probe.call_args.args[1] == 'old-private-key'


def test_probe_failure_does_not_stop_or_change_current_robot(tmp_path):
    instance, app = manager(tmp_path)
    instance.probe.side_effect = RuntimeError('secret-auth-detail')
    with pytest.raises(RuntimeError, match='Cannot verify') as failure:
        instance.connect({'base_url': 'http://offline.example/v1', 'api_key': 'secret-auth-detail'})
    assert 'secret-auth-detail' not in str(failure.value)
    app.stop.assert_not_called()
    assert not instance.path.exists() and not instance.switching and not app.closing


@pytest.mark.parametrize('result', [None, {}, {'stop_verified': False}, {'stop_verified': 1}])
def test_unverified_stop_does_not_persist_or_restart(tmp_path, result):
    instance, app = manager(tmp_path)
    app.stop.return_value = result
    previous = copy.deepcopy(instance.selection)
    with pytest.raises(RuntimeError, match='confirm Stop'):
        instance.connect({'base_url': 'http://robot.example/v1'})
    assert instance.selection == previous and not instance.path.exists()
    assert not instance.restart_requested and not instance.switching and not app.closing


def test_stop_fences_new_requests_before_persist_and_restart(tmp_path):
    instance, app = manager(tmp_path)
    events = []
    def stop():
        assert app.closing is True
        events.append('stop')
        return {'stop_verified': True}
    def persist(path, candidate):
        assert events == ['stop']
        events.append('persist')
    app.stop.side_effect = stop
    instance.persist = persist
    instance.connect({'base_url': 'http://robot.example/v1'})
    assert events == ['stop', 'persist'] and instance.restart_requested
    assert instance.public()['switching'] is True


def test_persistence_failure_keeps_old_selection(tmp_path):
    instance, app = manager(tmp_path)
    old = copy.deepcopy(instance.selection)
    instance.persist = Mock(side_effect=OSError('disk unavailable'))
    with pytest.raises(OSError):
        instance.connect({'base_url': 'http://robot.example/v1'})
    assert instance.selection == old and not instance.restart_requested and not app.closing


def test_mode_and_history_are_scoped_before_imports(tmp_path):
    initial = config._selection('http://robot.example/v1', 'key', manifest('physical', 'other-duck'))
    environment = {'DUCK_ROBOT_TARGET': 'simulation', 'DUCK_ROBOT_SERIAL': 'duck-sim',
                   'DUCK_LIVE_SETTINGS': '/operator/simulation.json', 'DUCK_ENABLE_HARDWARE_NAVIGATION': '1'}
    config.apply_environment(initial, environ=environment, root=tmp_path)
    assert environment['DUCK_ROBOT_TARGET'] == 'physical'
    assert environment['DUCK_LIVE_SETTINGS'] == str(tmp_path / 'config/physical-control.json')
    assert environment['DUCK_ENABLE_HARDWARE_NAVIGATION'] == '0'
    assert environment['DUCK_PROVIDER_CAPABILITIES'] == json.dumps(initial['manifest']['capabilities'])
    old_runs = environment['DUCK_LIVE_RUNS']
    another = config._selection('http://another.example/v1', 'key', manifest('simulation', 'duck-sim'))
    config.apply_environment(another, environ=environment, root=tmp_path)
    assert environment['DUCK_LIVE_SETTINGS'] == '/operator/simulation.json'
    assert environment['DUCK_LIVE_RUNS'] != old_runs


def test_dashboard_entrypoint_does_not_import_app_config_before_bootstrap():
    code = "import sys; import duck_app.dashboard.server; assert 'duck_app.config' not in sys.modules; assert 'duck_app.agent.robot_tools' not in sys.modules"
    completed = subprocess.run([sys.executable, '-c', code], cwd=config.ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_bootstrap_keeps_pinned_disconnected_provider_without_network_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(config.os, 'environ', dict(os.environ))
    selected = config._selection('http://offline.example/v1', 'key', manifest('physical'))
    path = tmp_path / 'provider.json'
    config._private_json(path, selected)
    monkeypatch.setenv('DUCK_PROVIDER_CONFIG', str(path))
    monkeypatch.delenv('DUCK_ROBOT_PROVIDER_URL', raising=False)
    monkeypatch.setattr(config, 'ensure_native_provider', lambda *args, **kwargs: None)
    probe = Mock(side_effect=AssertionError('Saved provider must not need network at boot'))
    monkeypatch.setattr(config, 'probe_provider', probe)
    result = config.bootstrap(root=tmp_path)
    assert result.selection == selected
    probe.assert_not_called()


def test_http_connect_flushes_response_before_restart(tmp_path):
    from duck_app.dashboard.http import make_handler
    instance, app = manager(tmp_path)
    events = []
    instance.reconnect_after_response = lambda: events.append('restart')
    handler = object.__new__(make_handler(app, 8778))
    handler.json = lambda status, result: events.append('response')
    handler.wfile = SimpleNamespace(flush=lambda: events.append('flush'))
    handler.handle_command('/api/provider/connect', {'base_url': 'http://robot.example/v1'})
    assert events == ['response', 'flush', 'restart']


def test_camera_route_uses_only_fixed_id_and_keeps_agent_capture_separate():
    from duck_app.dashboard.http import make_handler
    bridge = SimpleNamespace(display_frame=Mock(return_value=(b'JPEG', 'image/jpeg')),
                             take_frame=Mock(side_effect=AssertionError('Not an agent capture')))
    app = SimpleNamespace(bridge=bridge)
    handler = object.__new__(make_handler(app, 8778))
    handler.headers = {'Host': '127.0.0.1:8778'}
    handler.path = '/api/provider/cameras/perspective/frame'
    handler.data = lambda status, image, kind: (status, image, kind)
    handler.json = lambda status, body: (status, body)
    assert handler.do_GET() == (200, b'JPEG', 'image/jpeg')
    bridge.display_frame.assert_called_once_with('perspective')
    bridge.take_frame.assert_not_called()
    handler.path = '/api/provider/cameras/https://unrelated.example/frame'
    assert handler.do_GET()[0] == 404


def test_initial_offline_provider_can_disengage_without_false_stop_claim(tmp_path):
    instance, app = manager(tmp_path, stop_verified=False)
    app.bridge = SimpleNamespace(safe_switch_evidence=lambda: {
        'safe_to_disconnect': True, 'reason': 'no_actuation_submitted'})
    result = instance.connect({'base_url': 'http://robot.example/v1'})
    assert result['reconnecting'] is True
    assert result['reconnect_reason'] == 'no_actuation_submitted'
    assert 'stop_verified' not in result
    app.stop.assert_called_once()


def test_attempted_action_prevents_disengaging_unreachable_provider(tmp_path):
    instance, app = manager(tmp_path, stop_verified=False)
    app.bridge = SimpleNamespace(safe_switch_evidence=lambda: {
        'safe_to_disconnect': False, 'reason': 'actuation_attempted'})
    with pytest.raises(RuntimeError, match='confirm Stop'):
        instance.connect({'base_url': 'http://robot.example/v1'})
    assert not instance.restart_requested and not instance.path.exists()


def test_native_provider_is_reused_across_dashboard_exec(tmp_path, monkeypatch):
    monkeypatch.setattr(config.os, 'environ', {})
    ready = tmp_path / 'ready.json'
    config._private_json(ready, {'pid': 12345, 'base_url': 'http://127.0.0.1:9123/v1',
                                'api_key': 'private-local-key', 'manifest': manifest()})
    monkeypatch.setenv('DUCK_NATIVE_PROVIDER_SPEC', json.dumps({'robot_serial': 'duck-test'}))
    monkeypatch.setenv('DUCK_OWNED_PROVIDER_PID', '12345')
    monkeypatch.setenv('DUCK_OWNED_PROVIDER_START_TICKS', 'unchanged-start')
    monkeypatch.setenv('DUCK_OWNED_PROVIDER_READY_FILE', str(ready))
    monkeypatch.setattr(config, '_start_ticks', lambda pid: 'unchanged-start')
    launch = Mock(side_effect=AssertionError('Self-exec must not restart the native provider'))
    monkeypatch.setattr(config.subprocess, 'Popen', launch)
    selected = config.ensure_native_provider(None, root=tmp_path)
    assert selected['managed_native'] is True
    assert selected['manifest']['instance_id'] == 'provider-1'
    launch.assert_not_called()


def test_cleanup_does_not_signal_reused_process_id(monkeypatch):
    monkeypatch.setattr(config.os, 'environ', {})
    monkeypatch.setenv('DUCK_OWNED_PROVIDER_PID', '12345')
    monkeypatch.setenv('DUCK_OWNED_PROVIDER_START_TICKS', 'previous-start')
    monkeypatch.setattr(config, '_start_ticks', lambda pid: 'different-start')
    kill = Mock()
    monkeypatch.setattr(config.os, 'kill', kill)
    config.cleanup_native_provider()
    kill.assert_not_called()


@pytest.mark.parametrize('managed,mode,instance,host,expected', [
    (True, 'simulation', 'provider-1', '127.0.0.1', '/launcher.py'),
    (False, 'simulation', 'provider-1', '127.0.0.1', None),
    (True, 'physical', 'provider-1', '127.0.0.1', None),
    (True, 'simulation', 'external-provider', '127.0.0.1', None),
    (True, 'simulation', 'provider-1', '192.168.1.50', None),
])
def test_scene_reset_is_limited_to_managed_local_simulator(managed, mode, instance, host, expected):
    native = config._selection('http://localhost:9123/v1', 'key', manifest())
    selected = config._selection('http://localhost:9123/v1', 'key', manifest(mode, instance=instance), managed_native=managed)
    environment = {'DUCK_NATIVE_PROVIDER_SPEC': json.dumps({'robot_host': host}),
                   'DUCK_SIM_RESET_LAUNCHER': '/launcher.py'}
    assert config.scene_reset_launcher(selected, native, environ=environment) == expected


def test_simple_choices_hide_urls_and_keys_and_show_missing_robot(tmp_path):
    instance, app = manager(tmp_path)
    result = instance.robot_connections()
    assert result['current_mode'] == 'simulation'
    assert [(choice['mode'], choice['label'], choice['available'], choice['current'])
            for choice in result['choices']] == [
        ('simulation', 'Isaac Sim', True, True),
        ('physical', 'Physical Microduck', False, False)]
    text = json.dumps(result)
    assert 'old-private-key' not in text and '127.0.0.1' not in text
    assert 'base_url' not in text and 'api_key' not in text
    app.stop.assert_not_called()
    instance.probe.assert_not_called()
    assert instance.presets_path.stat().st_mode & 0o777 == 0o600


def test_missing_simple_choice_cannot_stop_or_change_current_robot(tmp_path):
    instance, app = manager(tmp_path)
    with pytest.raises(RuntimeError, match='No physical Microduck'):
        instance.connect_mode({'mode': 'physical'})
    app.stop.assert_not_called()
    instance.probe.assert_not_called()
    assert not instance.path.exists() and not instance.switching


@pytest.mark.parametrize('payload', [{}, {'mode': 'camera'}, {'mode': 'simulation', 'base_url': 'http://other/v1'}])
def test_simple_connect_accepts_only_known_mode(tmp_path, payload):
    instance, app = manager(tmp_path)
    with pytest.raises(ValueError, match='Choose Isaac Sim'):
        instance.connect_mode(payload)
    app.stop.assert_not_called()


def test_simple_connect_uses_saved_secret_and_retains_both_choices(tmp_path):
    instance, app = manager(tmp_path)
    instance.connect({'base_url': 'http://physical.example/v1', 'api_key': 'physical-secret'})
    selected = config.load_selection(instance.path)
    restarted = config.ProviderConfiguration(instance.path, selected, probe=Mock(return_value=manifest()))
    second_app = SimpleNamespace(lock=threading.RLock(), closing=False,
                                 stop=Mock(return_value={'stop_verified': True}))
    restarted.bind(second_app)
    choices = restarted.robot_connections()['choices']
    assert all(choice['available'] for choice in choices)
    assert choices[1]['current'] is True
    result = restarted.connect_mode({'mode': 'simulation'})
    restarted.probe.assert_called_once_with('http://127.0.0.1:9123/v1', 'old-private-key')
    second_app.stop.assert_called_once()
    assert result['reconnecting'] and result['mode'] == 'simulation'
    assert 'base_url' not in json.dumps(result) and 'private-key' not in json.dumps(result)
    assert config.load_selection(instance.path)['manifest']['robot']['mode'] == 'simulation'


@pytest.mark.parametrize('changed', [manifest('physical'), manifest(robot_id='different-duck')])
def test_simple_choice_refuses_changed_identity_before_stopping(tmp_path, changed):
    instance, app = manager(tmp_path)
    instance.probe.return_value = changed
    with pytest.raises(RuntimeError, match='connected robot changed'):
        instance.connect_mode({'mode': 'simulation'})
    app.stop.assert_not_called()
    assert not instance.path.exists()


def test_saved_native_port_is_not_selectable_after_its_process_ends(tmp_path):
    original = config._selection('http://localhost:9123/v1', 'old-key', manifest(), managed_native=True)
    first = config.ProviderConfiguration(tmp_path / 'provider.json', original, native=original)
    physical = config._selection('http://localhost:9456/v1', 'new-key', manifest('physical', 'physical-duck', 'new-instance'), managed_native=True)
    second = config.ProviderConfiguration(first.path, physical, native=physical)
    choices = second.robot_connections()['choices']
    assert choices[0]['available'] is False
    assert choices[1]['available'] is True
    new_sim = config._selection('http://localhost:9789/v1', 'new-sim-key', manifest(instance='restarted'), managed_native=True)
    third = config.ProviderConfiguration(first.path, new_sim, native=new_sim)
    assert third.robot_connections()['choices'][0]['available'] is True
    assert third.presets['simulation']['base_url'] == 'http://localhost:9789/v1'


def test_http_simple_connection_uses_same_flush_then_restart_contract(tmp_path):
    from duck_app.dashboard.http import make_handler
    instance, app = manager(tmp_path)
    instance.probe.return_value = manifest()
    events = []
    instance.reconnect_after_response = lambda: events.append('restart')
    handler = object.__new__(make_handler(app, 8778))
    handler.json = lambda status, result: events.append(('response', status, result))
    handler.wfile = SimpleNamespace(flush=lambda: events.append('flush'))
    handler.handle_command('/api/robot-connect', {'mode': 'simulation'})
    assert events[0][0:2] == ('response', 202)
    assert events[0][2]['mode'] == 'simulation'
    assert events[1:] == ['flush', 'restart']
    handler.headers = {'Host': '127.0.0.1:8778'}
    handler.path = '/api/robot-connections'
    handler.json = lambda status, body: (status, body)
    status, body = handler.do_GET()
    assert status == 200 and body['current_mode'] == 'simulation'
    assert 'base_url' not in json.dumps(body)
