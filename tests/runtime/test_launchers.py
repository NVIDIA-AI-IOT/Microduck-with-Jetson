# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check launcher refusals, the model manifest round trip and the standalone console without real services."""
from contextlib import ExitStack
import importlib.util
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sim import launch as simulator

ROOT = Path(__file__).resolve().parents[2]


def run_launcher(*args, **env):
    """Every case here is refused during argument checks, before any model server or app starts.

    PATH has no docker or model servers, so a broken check fails fast instead of starting services.
    """
    base = {'PATH': '/nonexistent', 'HOME': os.environ.get('HOME', '/tmp')}
    return subprocess.run([sys.executable, str(ROOT / 'scripts/launch.py'), '--model-profile', 'rtx-pro', *args],
                          env={**base, **env}, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize('args, env, message', [
    ((), {}, 'Choose --live-robot, --simulator, --provider-url, or --models-only'),
    (('--live-robot', '192.168.1.20', '--simulator', '127.0.0.1'), {}, 'not allowed with argument'),
    (('--simulator', '127.0.0.1'), {}, 'A simulator requires DUCK_ROBOT_SERIAL'),
    (('--live-robot', '192.168.1.20'), {}, 'A physical robot requires its verified DUCK_ROBOT_SERIAL'),
    (('--live-robot', '192.168.1.20'), {'DUCK_ROBOT_SERIAL': 'test-duck', 'DUCK_CONTROL_TRANSPORT': 'stock_coordinated'},
     'Robot connections require DUCK_CONTROL_TRANSPORT=stock_direct'),
    (('--live-robot', '192.168.1.20'), {'DUCK_PLANNER_PROFILE': 'tiny', 'DUCK_ROBOT_SERIAL': 'test-duck'}, 'must be native or compact'),
    (('--simulator', '127.0.0.1'), {'DUCK_PLANNER_PROFILE': 'compact', 'DUCK_ROBOT_SERIAL': 'sim-duck-a',
                                    'DUCK_SIGNAL_PORT': '8453', 'DUCK_ROBOT_WEB_PORT': '18081'},
     'compact robot profile requires --live-robot'),
    (('--live-robot', '192.168.1.20'), {'DUCK_PLANNER_PROFILE': 'compact', 'DUCK_ROBOT_SERIAL': 'test-duck', 'DUCK_CONTROL_TRANSPORT': 'stock_direct',
                                        'DUCK_LLM_CONTEXT': '8192'}, 'requires a 4096-token context'),
])
def test_launcher_refuses_invalid_combinations(args, env, message):
    result = run_launcher(*args, **env)
    assert result.returncode == 2
    assert message in result.stderr


def test_model_manifest_written_for_a_model_folder_verifies_it(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('model_assets', ROOT / 'scripts/models/model_assets.py')
    model_assets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_assets)
    monkeypatch.setattr(model_assets, 'MANIFEST', tmp_path / 'model-assets.json')
    for directory in model_assets.DIRECTORIES:
        (tmp_path / 'models' / directory).mkdir(parents=True)
        (tmp_path / 'models' / directory / 'weights.bin').write_bytes(directory.encode())
    model_dir = tmp_path / 'models'
    model_assets.write(model_dir, model_assets.DIRECTORIES)
    assert model_assets.verify(model_dir, set(model_assets.DIRECTORIES)) == 0
    (model_dir / model_assets.DIRECTORIES[0] / 'weights.bin').write_bytes(b'changed')
    assert model_assets.verify(model_dir, set(model_assets.DIRECTORIES)) == 1


@pytest.fixture
def console(monkeypatch):
    """Replace prerequisites, Docker and Isaac with fakes; record what the console starts."""
    started = []
    monkeypatch.setattr(simulator, 'prerequisites', lambda: ('client', None, Path('/ort'), {}, ['0']))
    monkeypatch.setattr(simulator, 'prepare_local_scene', lambda client, trace: ({'ASSETS': Path('/assets')}, Path('/run')))
    monkeypatch.setattr(simulator.time, 'sleep', lambda _: None)

    def start_scene(stack, *args, **kwargs):
        started.append(kwargs)
        return body
    body = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(simulator, 'start_scene', start_scene)
    return started, body


def test_console_check_stops_after_prerequisites(console):
    started, _ = console
    simulator.run_console(check=True)
    assert started == []


@pytest.mark.parametrize('gui', [False, True])
def test_isaac_cache_persists_without_exposing_display_to_headless_launch(tmp_path, monkeypatch, gui):
    cache = tmp_path / 'persistent Kit cache'
    auth = tmp_path / 'Xauthority'
    auth.write_bytes(b'local display credential')
    monkeypatch.setattr(Path, 'is_socket', lambda path: str(path) == '/tmp/.X11-unix/X77')
    env = {'DISPLAY': ':77' if gui else 'no-desktop', 'XAUTHORITY': str(auth),
           'XDG_CACHE_HOME': str(tmp_path / 'other-cache'), 'DUCK_SIM_KIT_CACHE': str(cache)}
    command = simulator._isaac_container_command([], Path('/assets'), tmp_path / 'output', gui=gui, env=env)
    assert cache.is_dir()
    (cache / 'compiled.shader').write_bytes(b'cached shader')
    again = simulator._isaac_container_command([], Path('/assets'), tmp_path / 'output', gui=gui, env=env)
    assert command == again
    assert (cache / 'compiled.shader').read_bytes() == b'cached shader'
    assert f'type=bind,source={cache},target=/tmp/duck-kit-cache' in command
    assert not (tmp_path / 'other-cache').exists()
    forwarded = [command[index + 1] for index, value in enumerate(command[:-1]) if value == '-e']
    assert 'DUCK_SIM_KIT_CACHE=/tmp/duck-kit-cache' in forwarded
    assert ('DISPLAY' in forwarded) is gui
    assert any('duck.xauth' in value for value in command) is gui
    assert any('.X11-unix' in value for value in command) is gui


def test_default_isaac_cache_uses_xdg_cache_home(tmp_path):
    command = simulator._isaac_container_command([], Path('/assets'), tmp_path / 'output', gui=False,
                                                env={'XDG_CACHE_HOME': str(tmp_path)})
    cache = tmp_path / 'microduck/kit-6.2'
    assert cache.is_dir()
    assert f'type=bind,source={cache},target=/tmp/duck-kit-cache' in command


def test_console_reports_isaac_exit_before_pollen_serves(console, monkeypatch):
    started, body = console
    body.poll = lambda: 1
    with pytest.raises(RuntimeError, match='Pollen did not serve its stock console'):
        simulator.run_console(gui=True)
    assert started[0]['gui'] is True


def test_console_reports_isaac_exit_after_pollen_serves(console, monkeypatch, capsys):
    _, body = console
    polls = iter([None, None, 1])
    body.poll = lambda: next(polls)

    class Page:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _limit):
            return b'<title>duck console</title>'
    monkeypatch.setattr(simulator, 'urlopen', lambda *args, **kwargs: Page())
    with pytest.raises(RuntimeError, match='Isaac exited'):
        simulator.run_console()
    assert simulator.STOCK_CONSOLE in capsys.readouterr().out


def test_pollen_image_tag_follows_the_dockerfile_and_its_copied_files(tmp_path):
    pollen = tmp_path / 'pollen'
    shutil.copytree(ROOT / 'sim/pollen', pollen)
    tag = simulator.pollen_image(pollen)
    assert tag == simulator.pollen_image(pollen)
    (pollen / 'initialize.py').write_text('# not copied into the image\n')
    assert simulator.pollen_image(pollen) == tag
    for name in ('pollen-revision', 'start.sh', 'Dockerfile'):
        (pollen / name).write_text((pollen / name).read_text() + '\n')
        assert simulator.pollen_image(pollen) != tag, name
        tag = simulator.pollen_image(pollen)


def test_jetson_hil_models_resolve_inside_the_checkout_unless_overridden(tmp_path):
    from duck_app import models
    assert models.load_profile('jetson-hil', environ={}).model_dir == ROOT / 'data/jetson-runtime/models'
    override = models.load_profile('jetson-hil', environ={'DUCK_MODEL_DIR': str(tmp_path)})
    assert override.model_dir == tmp_path
    assert models.load_profile('rtx-pro', environ={}).model_dir == Path.home() / 'models/microduck'



@pytest.mark.parametrize('reply, error', [(b'ready\n', None), (b'', 'Scene reset failed')])
def test_dashboard_reset_waits_for_the_simulation_launcher(reply, error):
    """The dashboard runs sim/launch.py --reset-scene; the workstation or HIL launcher answers on reset.sock."""
    import socket
    import tempfile
    import threading
    with tempfile.TemporaryDirectory(dir='/tmp') as runtime, socket.socket(socket.AF_UNIX) as listener:
        listener.bind(f'{runtime}/reset.sock')
        listener.listen(1)

        def launcher():
            peer, _ = listener.accept()
            with peer:
                peer.sendall(reply)
        thread = threading.Thread(target=launcher)
        thread.start()
        result = subprocess.run([sys.executable, str(ROOT / 'sim/launch.py'), '--reset-scene'], capture_output=True,
                                text=True, timeout=60,
                                env={'PATH': '/nonexistent', 'HOME': os.environ.get('HOME', '/tmp'),
                                     'DUCK_SIM_RUNTIME': runtime})
        thread.join(5)
    assert (result.returncode == 0) == (error is None), result.stderr
    if error:
        assert error in result.stderr


@pytest.fixture
def scene_launch(tmp_path, monkeypatch):
    """Exercise the real scene setup, replacing only the external processes."""
    monkeypatch.delenv('DUCK_PERSON_DETECTOR', raising=False)
    monkeypatch.delenv('DUCK_DUCK_DETECTOR', raising=False)
    body = Mock(name='Isaac body')
    start_body = Mock(return_value=body)
    docker = Mock(return_value='test-pollen-container\n')
    initialize = Mock()
    monkeypatch.setattr(simulator, 'start_body', start_body)
    monkeypatch.setattr(simulator.subprocess, 'check_output', docker)
    monkeypatch.setattr(simulator.subprocess, 'run', initialize)
    runtime = tmp_path / 'runtime'
    runtime.mkdir()

    def launch(follow=None):
        with ExitStack() as stack:
            return simulator.start_scene(stack, None, 'client', {'POLICIES': Path('/policies')},
                                         Path('/ort'), tmp_path, runtime, 'test-viewer-token', follow=follow)
    return SimpleNamespace(launch=launch, body=body, start_body=start_body, docker=docker,
                           initialize=initialize, runtime=runtime)


def test_default_scene_does_not_mount_detector_weights(scene_launch):
    assert scene_launch.launch() is scene_launch.body
    command = scene_launch.docker.call_args.args[0]
    assert command[:2] == ['docker', 'run']
    assert not any('_detect.onnx' in argument for argument in command)
    assert command[-1] == simulator.POLLEN_IMAGE


@pytest.mark.parametrize('target', ['person', 'duck'])
@pytest.mark.parametrize('enable_follow', [False, True])
def test_explicit_detector_is_resolved_and_mounted_read_only(scene_launch, tmp_path, monkeypatch, target, enable_follow):
    model = tmp_path / "model's weights.onnx"
    model.write_bytes(b'local model fixture')
    alias = tmp_path / 'person-model.onnx'
    alias.symlink_to(model)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(f'DUCK_{target.upper()}_DETECTOR', alias.name)

    follow = target if enable_follow else None
    assert scene_launch.launch(follow) is scene_launch.body

    command = scene_launch.docker.call_args.args[0]
    position = command.index('--mount')
    assert command[position + 1] == (f'type=bind,source={model},'
                                    f'target=/opt/robot/detector/{target}/current/{target}_detect.onnx,readonly')
    assert command[-1] == simulator.POLLEN_IMAGE
    assert model.read_bytes() == b'local model fixture'
    assert scene_launch.start_body.call_count == 1
    assert (scene_launch.runtime / 'standing.ready').exists() == bool(follow)


@pytest.mark.parametrize('target', ['person', 'duck'])
@pytest.mark.parametrize('kind', ['unset', 'missing', 'directory', 'unreadable', 'comma', 'quote', 'newline', 'fifo'])
def test_invalid_detector_is_rejected_before_starting_isaac(scene_launch, tmp_path, monkeypatch, target, kind):
    model = tmp_path / 'detector.onnx'
    if kind == 'directory':
        model.mkdir()
    elif kind == 'fifo':
        os.mkfifo(model)
    elif kind not in ('unset', 'missing'):
        model = tmp_path / {'comma': 'model,other.onnx', 'quote': 'model"other.onnx',
                           'newline': 'model\nother.onnx'}.get(kind, 'detector.onnx')
        model.write_bytes(b'local model fixture')
    if kind != 'unset':
        monkeypatch.setenv(f'DUCK_{target.upper()}_DETECTOR', str(model))
    if kind == 'unreadable':
        monkeypatch.setattr(simulator.os, 'access', lambda *_args: False)

    with pytest.raises(RuntimeError, match=f'DUCK_{target.upper()}_DETECTOR'):
        # An invalid explicit selection also fails when following is enabled later by the agent.
        scene_launch.launch(target if kind == 'unset' else None)

    scene_launch.start_body.assert_not_called()
    scene_launch.docker.assert_not_called()
    scene_launch.initialize.assert_not_called()
    assert not list(scene_launch.runtime.iterdir())


def test_both_detectors_can_be_supplied_for_agent_selection(scene_launch, tmp_path, monkeypatch):
    for target in ('person', 'duck'):
        model = tmp_path / f'{target}.onnx'
        model.write_bytes(b'local model fixture')
        monkeypatch.setenv(f'DUCK_{target.upper()}_DETECTOR', str(model))
    scene_launch.launch('duck')
    command = scene_launch.docker.call_args.args[0]
    mounts = [argument for argument in command if argument.startswith('type=bind,')]
    assert len(mounts) == 2
    for target in ('person', 'duck'):
        assert any(f'target=/opt/robot/detector/{target}/current/{target}_detect.onnx,readonly' in mount
                   for mount in mounts)


def test_default_image_does_not_download_or_copy_detector_weights():
    recipe = (ROOT / 'sim/pollen/Dockerfile').read_text()
    assert 'microduck-person-detector' not in recipe
    assert 'person_detect.onnx' not in recipe
    assert 'microduck-duck-detector' not in recipe
    assert 'duck_detect.onnx' not in recipe


@pytest.mark.parametrize('provider,expected', [(True, '/api/provider/cameras/robot/frame'), (False, '/api/sim-frame')])
def test_dashboard_readiness_reads_camera_without_mutating_selection(monkeypatch, provider, expected):
    robot = {'camera_serial': simulator.SIM_SERIAL, 'shared_control': {'ready': True},
             'camera_live': False, 'tof': {'available': True, 'zones': [1] * 64}}
    status = {'robot': robot, 'models': {'startup': {'state': 'ready'}}}
    if provider:
        robot['camera_transport'] = 'provider_http'
        status['connection'] = {'agent_camera_id': 'robot', 'cameras': [
            {'id': 'perspective', 'kind': 'spectator', 'agent_input': False,
             'frame_url': '/api/provider/cameras/perspective/frame'},
            {'id': 'robot', 'kind': 'robot_pov', 'agent_input': True,
             'frame_url': '/api/provider/cameras/robot/frame'}]}
    calls = []
    def request(url, timeout):
        calls.append(url)
        if url.endswith('/api/status'):
            return io.BytesIO(json.dumps(status).encode())
        assert url == 'http://127.0.0.1:8778' + expected
        return io.BytesIO(b'\xff\xd8JPEG')
    monkeypatch.setattr(simulator, 'urlopen', request)
    process = SimpleNamespace(poll=lambda: None)
    simulator.wait_dashboard(process, process, SimpleNamespace(services={}), 'http://127.0.0.1:8778', require_head_camera=False)
    assert calls == ['http://127.0.0.1:8778/api/status', 'http://127.0.0.1:8778' + expected]


@pytest.mark.parametrize('profile_name, filename', [
    ('qwen-0.8b-q8', 'Qwen3.5-0.8B-Q8_0.gguf'),
    ('qwen-2b-q4', 'Qwen3.5-2B-Q4_0.gguf'),
])
def test_qwen_profiles_launch_from_operator_model_folder(tmp_path, profile_name, filename):
    from duck_app import models
    from scripts.launch import service_command

    model_dir = tmp_path / 'my models'
    model_dir.mkdir()
    profile = models.load_profile(profile_name, environ={'DUCK_MODEL_DIR': str(model_dir)})
    with pytest.raises(RuntimeError, match='download it or fix model_dir'):
        service_command(profile, 'llm', profile.role('llm'), 4096)
    (model_dir / filename).write_bytes(b'test model; inference is replaced by an argument recorder')
    server = tmp_path / 'test llama server'
    server.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    server.chmod(0o755)
    command = service_command(profile, 'llm', profile.role('llm'), 4096)
    result = subprocess.run(command, capture_output=True, text=True, timeout=10,
                            env={'PATH': os.defpath, 'DUCK_LLAMA_SERVER': str(server)})
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[args.index('-m') + 1] == str(model_dir / filename)
    assert args[args.index('-c') + 1] == '4096'
    assert args[args.index('--alias') + 1] == profile.role('llm').model
    assert '--offline' in args


def test_qwen_direct_launch_accepts_environment_and_rejects_invalid_context(tmp_path):
    model = tmp_path / 'Qwen3.5-0.8B-Q8_0.gguf'
    model.write_bytes(b'test model')
    server = tmp_path / 'llama-server'
    server.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    server.chmod(0o755)
    env = {'PATH': os.defpath, 'DUCK_MODEL_DIR': str(tmp_path),
           'DUCK_LLAMA_SERVER': str(server), 'DUCK_QWEN_CONTEXT': '8192'}
    command = [str(ROOT / 'scripts/models/serve_qwen.sh'), '0.8b', '--q8']
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[args.index('-m') + 1] == str(model)
    assert args[args.index('-c') + 1] == '8192'
    rejected = subprocess.run(command + ['--context', '0'], capture_output=True, text=True, timeout=10, env=env)
    assert rejected.returncode == 2
    assert 'positive token count' in rejected.stderr
    assert not rejected.stdout


@pytest.mark.parametrize('installation', ['runtime', 'home', 'override'])
def test_hermes_installation_discovery_uses_local_paths(tmp_path, installation):
    home = tmp_path / 'home'
    runtime = tmp_path / 'runtime'
    env = {'PATH': os.defpath, 'HOME': str(home), 'HIL_HOME': str(runtime),
           'DUCK_MODEL_PROFILE': 'qwen-0.8b-q8', 'PYTHONDONTWRITEBYTECODE': '1'}
    if installation == 'runtime':
        hermes = runtime / 'hermes-agent'
        python = runtime / 'planner-venv/bin/python'
    elif installation == 'home':
        hermes = home / '.hermes/hermes-agent'
        python = hermes / 'venv/bin/python3'
    else:
        hermes = tmp_path / 'custom hermes'
        python = tmp_path / 'custom python'
        env.update(DUCK_HERMES_ROOT=str(hermes), DUCK_HERMES_PYTHON=str(python))
    hermes.mkdir(parents=True)
    (hermes / 'run_agent.py').touch()
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()
    output = subprocess.check_output([sys.executable, '-c',
        'import json; from duck_app.config import HERMES_ROOT, HERMES_PYTHON; '
        'print(json.dumps([str(HERMES_ROOT), str(HERMES_PYTHON)]))'], cwd=ROOT, env=env, text=True, timeout=10)
    assert json.loads(output) == [str(hermes), str(python)]
