# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Jetson shell preset up to the point where it would start the app."""
import errno
import json
import os
import socket
import subprocess
import shutil
import sys
from pathlib import Path

import pytest
import tomllib

from duck_app.models import load_profile

PRESET = Path(__file__).resolve().parents[2] / 'deploy/hil/start-jetson.sh'


@pytest.fixture
def hil_launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(PRESET.parents[2] / 'scripts'))
    from scripts import jetson_hil
    return jetson_hil


@pytest.mark.parametrize('address', ['127.0.0.1', '0.0.0.0'])
def test_workstation_port_check_rejects_live_listeners(hil_launcher, address):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((address, 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match=f'Workstation port {port} is unavailable'):
            hil_launcher.check_workstation_ports([port])


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux TCP TIME_WAIT reuse behavior')
def test_workstation_port_check_allows_immediate_restart_after_tcp_close(hil_launcher):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2) as client:
            server, _ = listener.accept()
            with server:
                server.settimeout(2)
                # Let the server close first, so its local port enters TIME_WAIT.
                server.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b''
                client.shutdown(socket.SHUT_WR)
                assert server.recv(1) == b''
    with socket.socket() as old_probe:
        with pytest.raises(OSError) as error:
            old_probe.bind(address)
        assert error.value.errno == errno.EADDRINUSE
    hil_launcher.check_workstation_ports([address[1]])
    with socket.socket() as restarted:
        restarted.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        restarted.bind(address)
        restarted.listen()


@pytest.fixture
def launch_environment(tmp_path):
    recorder = tmp_path / 'record-launch'
    recorder.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], {k: v for k, v in os.environ.items() if k.startswith('DUCK_')}]))\n"
    )
    recorder.chmod(0o755)
    gst = tmp_path / 'gst-inspect-1.0'
    gst.write_text('#!/bin/sh\n[ "$1" = webrtcsink ] || [ "$1" = webrtcsrc ]\n')
    gst.chmod(0o755)
    return {'HOME': str(tmp_path), 'PATH': f"{tmp_path}:{os.defpath}", 'DUCK_DIRECT_PYTHON': str(recorder)}


def test_hil_dashboard_uses_the_simulated_duck_and_jetson_models(tmp_path, launch_environment):
    runtime = str(tmp_path / 'office')
    output = subprocess.check_output(['bash', PRESET, runtime, 'dashboard'], env=launch_environment)
    arguments, env = json.loads(output)
    assert arguments == ['scripts/launch.py', '--simulator', '127.0.0.1', '--model-profile', 'jetson-backend', '--port', '8778']
    assert env['DUCK_RUNTIME_DIR'] == runtime
    assert env['DUCK_ROBOT_SERIAL'] == 'sim-duck-a'
    assert Path(env['DUCK_SIM_RESET_LAUNCHER']).resolve() == PRESET.parents[2] / 'sim/launch.py'
    profile = load_profile('jetson-backend', environ={}, env_overrides=False)
    assert profile.role('llm').model == 'nemotron-e2b'
    assert profile.role('vlm') is None
    assert 'vision' not in profile.services
    assert load_profile('jetson-hil', environ={}).role('vlm').model == 'cosmos3-edge-int4'



@pytest.mark.parametrize('physical', [False, True])
def test_jetson_launcher_honors_saved_profile_and_environment_override(tmp_path, launch_environment, physical):
    root = tmp_path / "Checkout with spaces"
    preset = root / 'deploy/hil/start-jetson.sh'
    preset.parent.mkdir(parents=True)
    shutil.copyfile(PRESET, preset)
    (root / 'data').mkdir()
    (root / 'data/model-profile').write_text('data/my vision.json\n')
    args = ['--physical', '192.0.2.5', 'duck-7'] if physical else ['/tmp/session', 'dashboard']
    for override in (None, 'another-profile'):
        env = dict(launch_environment)
        if override:
            env['DUCK_MODEL_PROFILE'] = override
        output = subprocess.check_output(['bash', preset, *args], env=env)
        arguments, _ = json.loads(output)
        assert arguments[arguments.index('--model-profile') + 1] == (override or 'data/my vision.json')


def test_physical_preset_pins_the_requested_robot_and_clears_simulator_state(launch_environment):
    env = {**launch_environment, 'DUCK_SIM_RUNTIME': '/old/sim', 'DUCK_SIM_RESET_LAUNCHER': '/old/reset'}
    output = subprocess.check_output(['bash', PRESET, '--physical', '192.0.2.5', 'duck-7'], env=env)
    arguments, settings = json.loads(output)
    assert arguments == ['scripts/launch.py', '--live-robot', '192.0.2.5', '--model-profile', 'jetson-backend', '--port', '8765']
    assert settings['DUCK_ROBOT_TARGET'] == 'physical'
    assert settings['DUCK_ROBOT_SERIAL'] == 'duck-7'
    assert settings['DUCK_ROBOT_SSH'] == 'microduck@192.0.2.5'
    assert settings['DUCK_CONTROL_TRANSPORT'] == 'stock_direct'
    assert Path(settings['DUCK_LIVE_RUNS']) == PRESET.parents[2] / 'data/physical-runs/duck-7'
    assert {'DUCK_SIM_RUNTIME', 'DUCK_SIM_RESET_LAUNCHER'}.isdisjoint(settings)


def test_repository_local_setup_paths_work_in_a_clone_with_spaces(tmp_path, launch_environment):
    root = tmp_path / "Microduck's checkout"
    preset = root / 'deploy/hil/start-jetson.sh'
    preset.parent.mkdir(parents=True)
    shutil.copyfile(PRESET, preset)
    runtime = root / 'data/jetson-runtime'
    (runtime / 'hermes-agent').mkdir(parents=True)
    output = subprocess.check_output(['bash', preset, '/tmp/session', 'dashboard'], env=launch_environment)
    _, settings = json.loads(output)
    assert settings['DUCK_HERMES_ROOT'] == str(runtime / 'hermes-agent')
    assert settings['DUCK_HERMES_PYTHON'] == str(runtime / 'planner-venv/bin/python')
    assert settings['DUCK_MODEL_DIR'] == str(runtime / 'models')


def test_explicit_runtime_and_hermes_overrides_are_preserved(tmp_path, launch_environment):
    runtime = tmp_path / 'custom runtime'
    (runtime / 'hermes-agent').mkdir(parents=True)
    custom_hermes = tmp_path / 'custom Hermes'
    env = launch_environment | {'HIL_HOME': str(runtime), 'DUCK_HERMES_ROOT': str(custom_hermes)}
    output = subprocess.check_output(['bash', PRESET, '/tmp/session', 'dashboard'], env=env)
    _, settings = json.loads(output)
    assert settings['DUCK_HERMES_ROOT'] == str(custom_hermes)
    assert settings['DUCK_HERMES_PYTHON'] == str(runtime / 'planner-venv/bin/python')
    assert settings['DUCK_MODEL_DIR'] == str(runtime / 'models')


def test_workstation_and_jetson_register_identical_simulation_tools(tmp_path):
    import sys
    from textwrap import dedent

    from sim.pollen.robotd_config import TEMPLATE

    probe = dedent("""
        import json
        from unittest.mock import Mock
        from duck_app.agent.hermes_host import microduck_voice
        from plugins.microduck import register

        registry = Mock()
        register(registry)
        schemas = {call.kwargs['name']: call.kwargs['schema'] for call in registry.register_tool.call_args_list}
        print(json.dumps({'voice': microduck_voice(), 'tools': schemas}))
    """)
    root = PRESET.parents[2]
    # Both launchers give the dashboard a simulator runtime with Pollen's config.
    (tmp_path / 'robotd.toml').write_text(TEMPLATE.read_text())
    registrations = []
    for profile in ('rtx-pro', 'jetson-hil'):
        env = {'PATH': os.defpath, 'HOME': str(tmp_path), 'DUCK_MODEL_PROFILE': profile,
               'DUCK_CONTROL_TRANSPORT': 'stock_direct', 'DUCK_ROBOT_TARGET': 'simulation',
               'DUCK_PLANNER_PROFILE': 'native', 'DUCK_SIM_RUNTIME': str(tmp_path)}
        registrations.append(json.loads(subprocess.check_output([sys.executable, '-c', probe], cwd=root, env=env)))
    assert registrations[0] == registrations[1]
    assert {'look_around', 'approach_scene', 'search_scene', 'inspect_scene'} <= registrations[0]['tools'].keys()
    assert {'pick_up_object', 'drop_off_object', 'calibrate_pickup'}.isdisjoint(registrations[0]['tools'])
    assert (root / 'SOUL.md').read_text().strip() in registrations[0]['voice']


def test_jetson_config_keeps_the_stock_walker_and_applies_session_options(tmp_path):
    from duck_app.supervised.follow import set_follow
    from sim.pollen.robotd_config import TEMPLATE, render_config

    stock = tomllib.loads(TEMPLATE.read_text())
    tuning = stock['follow']
    bundle = tmp_path / 'bundle'
    (bundle / 'policies').mkdir(parents=True)
    for path in stock['policy'].values():
        if isinstance(path, str) and path != 'none':
            (bundle / 'policies' / Path(path).name).touch()
    session = tmp_path / 'operator "trial"'
    session.mkdir()

    for target in ('person', 'duck'):
        sil = tomllib.loads(render_config(follow=target))
        hil = tomllib.loads(render_config(follow=target, runtime=session, bundle=bundle))
        assert sil['follow'] == dict(tuning, enabled=True, target=target, socket='/runtime/frame.sock')
        assert hil['follow'] == dict(sil['follow'], socket=str(session / 'frame.sock'))
        assert hil['policy']['walk'] == str(bundle / 'policies' / Path(stock['policy']['walk']).name)
        assert hil['policy']['enabled'] == stock['policy']['enabled']
        assert hil['policy']['ground_pick'] == sil['policy']['ground_pick'] == 'none'
        assert hil['update_gate']['min_achieved_hz'] == sil['update_gate']['min_achieved_hz'] == 0.0
        assert hil['theremin']['socket'] == str(session / 'tof.sock')
    assert render_config() == TEMPLATE.read_text()

    path = session / 'robotd.toml'
    path.write_text(render_config(runtime=session, bundle=bundle))
    expected_follow = dict(tuning, enabled=False, target='person', socket=str(session / 'frame.sock'))
    assert tomllib.loads(path.read_text())['follow'] == expected_follow
    assert set_follow(path, True) is False
    assert tomllib.loads(path.read_text())['follow'] == dict(expected_follow, enabled=True)


def test_chat_follow_changes_only_the_workstation_runtime_config(tmp_path, monkeypatch):
    from duck_app.agent.robot_tools import direct_tool_names, validate_tool
    from duck_app.supervised.follow import set_follow
    from sim.pollen.robotd_config import render_config

    monkeypatch.setenv('DUCK_CONTROL_TRANSPORT', 'stock_direct')
    monkeypatch.setenv('DUCK_SIM_RUNTIME', str(tmp_path))
    path = tmp_path / 'robotd.toml'
    original = render_config()
    path.write_text(original)
    monkeypatch.setattr('duck_app.supervised.follow.SIMULATION', False)
    assert 'robot_follow' not in direct_tool_names()
    with pytest.raises(ValueError, match='unavailable'):
        validate_tool('robot_follow', {'enabled': True}, explicit_duration=True)

    monkeypatch.setattr('duck_app.supervised.follow.SIMULATION', True)
    assert 'robot_follow' in direct_tool_names()
    assert validate_tool('robot_follow', {'enabled': True}, explicit_duration=True) == {'action': 'follow_person'}
    assert validate_tool('robot_follow', {'enabled': False}, explicit_duration=True) == {'action': 'stop'}
    with pytest.raises(ValueError, match='enable or disable'):
        validate_tool('robot_follow', {'enabled': 'true'}, explicit_duration=True)

    assert set_follow(path, True) is False
    enabled = tomllib.loads(path.read_text())
    stock = tomllib.loads(original)
    tuning = stock.pop('follow')
    assert enabled.pop('follow') == dict(tuning, enabled=True, target='person', socket='/runtime/frame.sock')
    assert enabled == stock
    assert set_follow(path, False) is True
    disabled = tomllib.loads(path.read_text())
    assert disabled.pop('follow')['enabled'] is False
    assert disabled == enabled

    tuned = render_config(follow='duck') + 'person_stop_m = 0.45\n\n[laser]\nenabled = false\n'
    path.write_text(tuned)
    assert set_follow(path, False) is True
    assert set_follow(path, True) is False
    expected = tomllib.loads(tuned)
    expected['follow']['target'] = 'person'
    assert tomllib.loads(path.read_text()) == expected


def test_generated_follow_config_explicitly_disables_optional_duck_veto():
    import tomllib
    from sim.pollen.robotd_config import render_config
    for target in (None, 'person', 'duck'):
        config = tomllib.loads(render_config(follow=target))
        assert config['follow']['duck_veto'] == 0.0
        if target:
            assert config['follow']['target'] == target
