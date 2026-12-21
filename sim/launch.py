#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the Microduck office scene with Isaac Sim and Pollen’s WebRTC console."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.pollen.robotd_config import add_follow_option, render_config

SIM_DIR = ROOT / 'sim'
ISAAC_IMAGE = 'nvcr.io/nvidia/isaac-sim:6.2.0'
STOCK_CONSOLE = 'http://127.0.0.1:18081/'
TRACE_STATE_PORT = 8807


def pollen_image(directory=SIM_DIR / 'pollen'):
    """Tag the Pollen image by its Dockerfile and every file it copies, so changing any of them rebuilds it."""
    dockerfile = (directory / 'Dockerfile').read_text()
    sources = [token for line in dockerfile.splitlines() if line.startswith('COPY ')
               for token in line.split()[1:-1] if not token.startswith('--')]
    digest = hashlib.sha256()
    for name in ('Dockerfile', *sources):
        digest.update(name.encode() + b'\0' + (directory / name).read_bytes())
    return f'microduck-native-cafe:{digest.hexdigest()[:16]}'


POLLEN_IMAGE = pollen_image()
# Loopback ports for the Isaac body, its camera frames and the spectator viewer,
# and the serial the simulated duck reports to Pollen.
BODY_PORT = 7801
FRAME_PORT = 7901
VIEWER_PORT = 8877
SIM_SERIAL = 'sim-duck-a'
# Pollen's daemons load this ONNX Runtime release by its versioned library name.
ORT_VERSION = (SIM_DIR / 'pollen/onnxruntime-version').read_text().strip()
ORT_LIBRARY = f'libonnxruntime.so.{ORT_VERSION}'


def workstation_python():
    local = ROOT / '.venv/bin/python'
    return str(local) if local.is_file() else sys.executable


def isaac_python(env):
    """Use the pinned container unless an installed Isaac 6.2 Python is selected."""
    isaac = env.get('DUCK_ISAAC_PYTHON')
    if isaac:
        isaac = Path(isaac).expanduser().absolute()
        if not os.access(isaac, os.X_OK):
            raise RuntimeError(f'Invalid Isaac Sim 6.2 Python executable: {isaac}')
        return str(isaac)
    if subprocess.run(['docker', 'image', 'inspect', ISAAC_IMAGE],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        raise RuntimeError(f'Run docker pull {ISAAC_IMAGE} to install Isaac Sim 6.2.')
    return None


def cafe_assets(client):
    result = subprocess.check_output([client, str(SIM_DIR / 'fetch_assets.py')], text=True)
    paths = dict(line.split('=', 1) for line in result.splitlines()
                 if line.startswith(('ASSETS=', 'POLICIES=')))
    return {name: Path(paths[name]).resolve() for name in ('ASSETS', 'POLICIES')}


def prerequisites():
    """Resolve machine-local installations before allocating the GPU or starting services."""
    env = os.environ.copy()
    client = workstation_python()
    isaac = isaac_python(env)
    subprocess.run(['docker', 'info', '--format', '{{.ServerVersion}}'], check=True, stdout=subprocess.DEVNULL)
    gpu_probe = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                               capture_output=True, text=True)
    if gpu_probe.returncode:
        raise RuntimeError((gpu_probe.stderr or gpu_probe.stdout).strip() or 'nvidia-smi failed.')
    ids = gpu_probe.stdout.split()
    if not ids:
        raise RuntimeError('No NVIDIA GPUs detected.')
    ort = env.get('DUCK_ORT_LIB_DIR')
    if not ort:
        for python in dict.fromkeys(filter(None, (client, isaac))):
            capi = subprocess.check_output([python, '-c',
                'from importlib.util import find_spec; from pathlib import Path; s = find_spec("onnxruntime"); '
                'print(Path(s.origin).parent / "capi" if s else "")'], text=True).strip()
            if capi and (Path(capi) / ORT_LIBRARY).is_file():
                ort = capi
                break
    ort = Path(ort or '').expanduser().resolve()
    if not (ort / ORT_LIBRARY).is_file():
        raise RuntimeError(f'Install onnxruntime=={ORT_VERSION} in the client environment or set DUCK_ORT_LIB_DIR.')

    if subprocess.run([client, '-c', 'from pxr import Usd']).returncode:
        raise RuntimeError('Run scripts/setup_workstation.sh to prepare the scene Python environment.')
    return client, isaac, ort, env, ids


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _isaac_container_command(body_args, assets_dir, output, *, gui, env):
    display_args = []
    if gui:
        match = re.fullmatch(r':([0-9]+)(?:\.[0-9]+)?', env.get('DISPLAY', ''))
        if not match:
            raise RuntimeError('Run --gui from a terminal on the workstation’s graphical desktop.')
        x_socket = Path('/tmp/.X11-unix') / f'X{match[1]}'
        auth = Path(env.get('XAUTHORITY') or Path.home() / '.Xauthority').resolve()
        if not x_socket.is_socket() or not auth.is_file():
            raise RuntimeError('The local X11 socket or XAUTHORITY file is missing for this display.')
        display_args = [
            '--hostname', socket.gethostname(),
            '-e', 'DISPLAY',
            '-e', 'XAUTHORITY=/tmp/duck.xauth',
            '--mount', f'type=bind,source={x_socket},target={x_socket},readonly',
            '--mount', f'type=bind,source={auth},target=/tmp/duck.xauth,readonly',
        ]

    cache_home = Path(env.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    cache = Path(env.get('DUCK_SIM_KIT_CACHE') or cache_home / 'microduck/kit-6.2').expanduser().resolve()
    if any(character in str(cache) for character in (',', '"', '\n', '\r')):
        raise RuntimeError('The Kit cache path must not contain commas, double quotes, or newlines.')
    cache.mkdir(parents=True, exist_ok=True)

    # The USD references use host paths. Group 1234 owns /isaac-sim in the pinned image.
    return [
        'docker', 'run', '--rm', '--init', '--network', 'host', '--gpus', 'device=0',
        '--user', f'{os.getuid()}:{os.getgid()}', '--group-add', '1234',
        '-e', 'HOME=/tmp',
        '-e', 'ACCEPT_EULA=Y',
        '-e', 'OMNI_KIT_ALLOW_ROOT=1',
        '-e', 'OMNI_HUB_ENABLE=0',
        '-e', 'NVIDIA_DRIVER_CAPABILITIES=all',
        '-e', 'DUCK_SIM_VIEWER_RESOLUTION',
        '-e', 'DUCK_SIM_VIEWER_TOKEN',
        '-e', 'DUCK_SIM_KIT_CACHE=/tmp/duck-kit-cache',
        *display_args,
        '--mount', f'type=bind,source={cache},target=/tmp/duck-kit-cache',
        '--mount', f'type=bind,source={SIM_DIR},target={SIM_DIR},readonly',
        '--mount', f'type=bind,source={assets_dir},target={assets_dir},readonly',
        '--mount', f'type=bind,source={output},target=/out',
        '--entrypoint', '/isaac-sim/python.sh', ISAAC_IMAGE, *body_args, '--output', '/out',
    ]


def start_body(stack, isaac, run, assets, viewer_token, *, trace=False, gui=False):
    """Start the body on the host or in Docker and wait for its first physics clock."""
    output = run / 'body'
    output.mkdir(parents=True, exist_ok=True)
    assets_dir = assets['ASSETS']
    body_args = [
        str(SIM_DIR / 'native_body.py'), '--camera', '--port', str(BODY_PORT), '--frame-port', str(FRAME_PORT), '--viewer-port', str(VIEWER_PORT),
        '--duration', '14400', '--assets', str(assets_dir),
    ]
    if gui:
        if not os.environ.get('DISPLAY'):
            raise RuntimeError('Run --gui from a terminal on the workstation’s graphical desktop.')
        body_args.append('--gui')
    if trace:
        body_args.extend(('--trace', '--state-port', str(TRACE_STATE_PORT)))
    env = os.environ | {'DUCK_SIM_VIEWER_TOKEN': viewer_token}
    if isaac:
        command = [isaac, *body_args, '--output', str(output)]
    else:
        command = _isaac_container_command(body_args, assets_dir, output, gui=gui, env=env)

    log_path = run / 'body.log'
    with log_path.open('a') as log:
        # A restart can reuse this log. Only accept the new process's ready marker.
        offset = log.tell()
        body = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                env=env, start_new_session=True)
    stack.callback(stop_process, body)
    with log_path.open() as log:
        log.seek(offset)
        deadline = time.monotonic() + 420
        while 'NATIVE_CLOCK_READY' not in log.readline():
            if body.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f'Isaac failed to become ready. See {log_path}')
            if log.tell() == os.fstat(log.fileno()).st_size:
                time.sleep(.2)
    return body


def detector_mounts(*, follow=None):
    """Mount explicitly supplied detectors without adding model weights to the image."""
    mounts = []
    for target in ('person', 'duck'):
        variable = f'DUCK_{target.upper()}_DETECTOR'
        selected = os.environ.get(variable)
        if not selected:
            if follow == target:
                raise RuntimeError(f'{target.title()} following requires {variable} to name a local model file. '
                                   'See sim/README.md for optional detector setup and terms.')
            continue
        try:
            detector = Path(selected).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f'Cannot resolve {variable}: {selected}') from exc
        if not detector.is_file() or not os.access(detector, os.R_OK):
            raise RuntimeError(f'{variable} must be a readable regular file: {detector}')
        # Docker parses --mount as CSV. Reject separators rather than changing the mount's meaning.
        if any(character in str(detector) for character in (',', '"', '\n', '\r')):
            raise RuntimeError(f'{variable} path must not contain commas, double quotes, or newlines.')
        mounts.extend(['--mount', f'type=bind,source={detector},'
                                 f'target=/opt/robot/detector/{target}/current/{target}_detect.onnx,readonly'])
    return mounts


def start_scene(stack, isaac, client, assets, ort, run, runtime, viewer_token, *, follow=None, trace=False, gui=False):
    """Start Isaac, connect Pollen's daemons, and wait for robotd to stand the duck up."""
    detector_mount = detector_mounts(follow=follow)
    standing_ready = runtime / 'standing.ready'
    if follow:
        standing_ready.unlink(missing_ok=True)
    (runtime / 'robotd.toml').write_text(render_config(follow=follow))
    body = start_body(stack, isaac, run, assets, viewer_token, trace=trace, gui=gui)

    # With follow enabled, mediad must wait for the duck to stand before it feeds robotd frames.
    follow_env = ['-e', 'WAIT_FOR_STANDING=1'] if follow else []
    pollen_dir = SIM_DIR / 'pollen'
    command = [
        'docker', 'run', '-d', '--rm', '--network', 'host',
        '--user', f'{os.getuid()}:{os.getgid()}',
        '-e', f'SIM_SERIAL={SIM_SERIAL}', '-e', f'BODY_PORT={BODY_PORT}', '-e', f'FRAME_PORT={FRAME_PORT}',
        '-e', f'ORT_DYLIB_PATH=/ort/{ORT_LIBRARY}', *follow_env,
        '-v', f'{runtime}:/runtime',
        '-v', f"{assets['POLICIES']}:/policies:ro",
        '-v', f'{ort}:/ort:ro',
        '-e', 'ROBOTD_CONFIG=/runtime/robotd.toml',
        '-v', f'{pollen_dir / "start.sh"}:/usr/local/bin/start-microduck-sim:ro',
        '-v', f'{pollen_dir / "sim_telemetry.py"}:/usr/local/bin/sim_telemetry.py:ro',
        *detector_mount,
        POLLEN_IMAGE,
    ]
    container = subprocess.check_output(command, text=True).strip()
    stack.callback(subprocess.run, ['docker', 'stop', container], check=False, stdout=subprocess.DEVNULL)
    subprocess.run([client, str(pollen_dir / 'initialize.py'), '--runtime', str(runtime), '--port', str(BODY_PORT)],
                   check=True, timeout=70)
    if follow:
        standing_ready.touch()
    return body


def prepare_local_scene(client, *, trace, extra_ports=()):
    ports = extra_ports + (BODY_PORT, FRAME_PORT, 8453, 18081, VIEWER_PORT) + ((TRACE_STATE_PORT,) if trace else ())
    for port in ports:
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Port {port} is in use. Stop the conflicting service or use another workstation.')
    if subprocess.run(['docker', 'image', 'inspect', POLLEN_IMAGE], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode:
        subprocess.run(['docker', 'build', '-t', POLLEN_IMAGE, str(SIM_DIR / 'pollen')], check=True)
    assets = cafe_assets(client)
    log_root = ROOT / 'data/logs'
    log_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='demo-', dir=log_root))
    print(f'Demo logs: {run}', flush=True)
    return assets, run


def run_console(*, check=False, follow=None, gui=False):
    client, isaac, ort, env, _ = prerequisites()
    if check:
        return
    trace = env.get('DUCK_SIM_TRACE') == '1'
    assets, run = prepare_local_scene(client, trace=trace)
    with tempfile.TemporaryDirectory(prefix='microduck-') as temp, ExitStack() as owned:
        body = start_scene(owned, isaac, client, assets, ort, run, Path(temp), secrets.token_urlsafe(32),
                           follow=follow, trace=trace, gui=gui)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and body.poll() is None:
            try:
                with urlopen(STOCK_CONSOLE, timeout=2) as response:
                    if b'<title>duck console</title>' in response.read(65536):
                        break
            except (URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('Pollen did not serve its stock console.')
        print(f'Open {STOCK_CONSOLE} and click Connect. Press Ctrl+C here to stop.', flush=True)
        while body.poll() is None:
            time.sleep(5)
            with urlopen(STOCK_CONSOLE, timeout=5):
                pass
        raise RuntimeError('Isaac exited. See the demo logs.')


def wait_dashboard(app, body, profile, dashboard, *, require_head_camera=True):
    """Wait for models, control, ToF and a frame without changing the display.

    Provider mode verifies the advertised Robot POV over the dashboard proxy.
    require_head_camera additionally requires the stream's camera_live metadata;
    HIL may omit that flag while still proving a real frame can be read.
    """
    # HIL resets reuse already-running models selected on the remote Jetson.
    services = profile.services.values() if profile is not None else ()
    deadline = time.monotonic() + 240 + sum(s.get('startup_timeout_s', 120) for s in services)
    while time.monotonic() < deadline:
        if app.poll() is not None or body.poll() is not None:
            raise RuntimeError('The simulator or model/dashboard launcher exited during startup.')
        try:
            with urlopen(dashboard + '/api/status', timeout=3) as response:
                status = json.load(response)
            robot = status['robot']
            frame_path = '/api/sim-frame'
            if robot.get('camera_transport') == 'provider_http':
                connection = status.get('connection') or {}
                frame_path = next((camera.get('frame_url') for camera in connection.get('cameras', [])
                    if camera.get('id') == connection.get('agent_camera_id')
                    and camera.get('kind') == 'robot_pov' and camera.get('agent_input') is True
                    and isinstance(camera.get('frame_url'), str)
                    and re.fullmatch(r'/api/provider/cameras/[A-Za-z0-9_-]{1,128}/frame', camera['frame_url'])), None)
            if (frame_path and status['models']['startup']['state'] == 'ready' and robot['camera_serial'] == SIM_SERIAL
                    and robot['shared_control']['ready'] and (robot['camera_live'] or not require_head_camera)
                    and robot['tof']['available'] and len(robot['tof']['zones']) == 64):
                with urlopen(dashboard + frame_path, timeout=10) as frame:
                    if frame.read(2) == b'\xff\xd8':
                        return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    raise RuntimeError('Timed out waiting for the models, robot connection, camera, ToF and Isaac viewport.')


def request_reset(runtime):
    """Ask the running simulation launcher to restart Isaac and Pollen; the agent dashboard calls this on reset."""
    with socket.socket(socket.AF_UNIX) as peer:
        peer.settimeout(700)
        peer.connect(str(Path(runtime) / 'reset.sock'))
        if peer.makefile('rb').readline() != b'ready\n':
            raise RuntimeError('Scene reset failed; inspect the simulation logs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check workstation prerequisites and exit')
    parser.add_argument('--gui', action='store_true', help='Open the live RTX viewport on the workstation desktop')
    add_follow_option(parser)
    parser.add_argument('--reset-scene', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reset_scene:
        request_reset(os.environ['DUCK_SIM_RUNTIME'])
        return
    run_console(check=args.check, follow=args.follow, gui=args.gui)


if __name__ == '__main__':
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        sys.exit(str(exc))
