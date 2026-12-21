#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test the agent on one workstation: Isaac Sim, Pollen, the model servers, and the dashboard."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import launch as simulator
from sim.pollen.robotd_config import add_follow_option

DASHBOARD = 'http://127.0.0.1:8776'


def prerequisites(profile):
    client, isaac, ort, env, ids = simulator.prerequisites()
    import launch
    if subprocess.run([client, '-c', 'import numpy, PIL; from pxr import Usd']).returncode:
        raise RuntimeError('Install numpy, Pillow, and usd-core in the workstation Python environment.')
    gpu = env.setdefault('DUCK_MODEL_GPU', '1' if '1' in ids else ids[0])
    if gpu not in ids:
        raise RuntimeError(f'DUCK_MODEL_GPU={gpu} is unavailable. Detected GPU indices: {", ".join(ids)}')
    env.setdefault('DUCK_DIRECT_PYTHON', client)
    env.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(Path.home() / '.cache/ms-playwright'))
    chrome = env.get('DUCK_DIRECT_CHROME') or shutil.which('google-chrome') or shutil.which('chromium')
    if not chrome:
        chrome = subprocess.check_output([env['DUCK_DIRECT_PYTHON'], '-c',
            'from playwright.sync_api import sync_playwright\nwith sync_playwright() as p: print(p.chromium.executable_path)'],
            env=env, text=True).strip()
    if not os.access(chrome, os.X_OK):
        raise RuntimeError('Install Chromium with Playwright or set DUCK_DIRECT_CHROME.')
    env['DUCK_DIRECT_CHROME'] = chrome
    subprocess.run([env['DUCK_DIRECT_PYTHON'], '-c', 'import playwright.async_api'], check=True)
    from duck_app.config import HERMES_ROOT, HERMES_PYTHON
    if not (HERMES_ROOT / 'run_agent.py').is_file() or not HERMES_PYTHON.is_file():
        raise RuntimeError('Set DUCK_HERMES_ROOT and DUCK_HERMES_PYTHON to your installed Hermes checkout and interpreter.')
    for name in launch.models.ROLES:
        role = profile.role(name)
        if role is None or not role.base_url:
            continue
        if launch.healthy(role):
            launch.verify_model(role)
            print(f'{name}: {role.model} already served', flush=True)
        elif role.service:
            launch.service_command(profile, role.service, role, str(role.get('context') or ''), model_gpu=gpu)
            print(f'{name}: {role.model} will start from profile {profile.name}', flush=True)
        else:
            raise RuntimeError(f'{name}: {role.model} needs a running endpoint at {role.base_url}.')
    print(f'Isaac Sim: {isaac or simulator.ISAAC_IMAGE}\nModel GPU: {gpu}', flush=True)
    return client, isaac, ort, env


def run_demo(profile, client, isaac, ort, env, *, follow=None):
    try:
        with urlopen(DASHBOARD + '/api/status', timeout=3) as reply:
            status = json.load(reply)
        if (status.get('model_profile') == profile.name and status.get('models', {}).get('startup', {}).get('state') == 'ready'
                and status.get('robot', {}).get('camera_serial') == simulator.SIM_SERIAL
                and (status['robot'].get('shared_control') or {}).get('ready')):
            if follow:
                raise RuntimeError('Stop the existing demo before selecting a follow target.')
            print(f'MicroDuck demo already running: {DASHBOARD}.', flush=True)
            return
    except (URLError, TimeoutError, ConnectionError, ValueError):
        pass
    trace = env.get('DUCK_SIM_TRACE') == '1'
    assets, run = simulator.prepare_local_scene(client, trace=trace, extra_ports=(8776,))
    viewer_token = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix='microduck-', dir='/tmp') as temp, ExitStack() as owned:
        runtime = Path(temp)
        scene = owned.enter_context(ExitStack())
        body = simulator.start_scene(scene, isaac, client, assets, ort, run, runtime, viewer_token, follow=follow, trace=trace)
        control = owned.enter_context(socket.socket(socket.AF_UNIX))
        control.bind(str(runtime / 'reset.sock'))
        control.listen(1)
        control.settimeout(.5)
        env.update(DUCK_CAMERA_RECEIVER_IMAGE=simulator.POLLEN_IMAGE, DUCK_ROBOT_SERIAL=simulator.SIM_SERIAL, DUCK_SIGNAL_PORT='8453', DUCK_ROBOT_WEB_PORT='18081',
                   DUCK_STATE_HZ='50', DUCK_SIM_RUNTIME=temp, DUCK_SIM_RESET_LAUNCHER=str(simulator.SIM_DIR / 'launch.py'),
                   DUCK_SIM_VIEWER_URL_FILE=str(run / 'body/viewer.json'))
        env.setdefault('DUCK_SIM_TOF_TELEMETRY_ONLY', '1')
        with (run / 'launcher.log').open('a') as log:
            app = subprocess.Popen([client, str(simulator.ROOT / 'scripts/launch.py'), '--model-profile', str(profile.path),
                '--simulator', '127.0.0.1', '--port', '8776'], cwd=simulator.ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        owned.callback(simulator.stop_process, app)
        print(f'Starting model servers. Open {DASHBOARD} when it becomes available. Logs: {run / "launcher.log"}', flush=True)
        simulator.wait_dashboard(app, body, profile, DASHBOARD)
        print(f'Ready: {DASHBOARD} (Ctrl+C to stop)', flush=True)
        while app.poll() is None and body.poll() is None:
            try:
                peer, _ = control.accept()
            except socket.timeout:
                continue
            with peer:
                scene.close()
                body = simulator.start_scene(scene, isaac, client, assets, ort, run, runtime, viewer_token,
                                   follow=follow, trace=trace)
                simulator.wait_dashboard(app, body, profile, DASHBOARD)
                peer.sendall(b'ready\n')
        raise RuntimeError('The dashboard or Isaac process exited. See the demo logs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check prerequisites and model endpoints without starting anything')
    parser.add_argument('--model-profile', default=os.environ.get('DUCK_MODEL_PROFILE', 'rtx-pro'))
    parser.add_argument('--scene', choices=('office',), help=argparse.SUPPRESS)
    add_follow_option(parser)
    args = parser.parse_args()
    import launch
    profile = launch.model_profile(args.model_profile)
    settings = prerequisites(profile)
    if not args.check:
        run_demo(profile, *settings, follow=args.follow)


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
