#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the office café in Isaac Sim locally and the controlling daemon and chat app on a Jetson."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.launch import (
    BODY_PORT, FRAME_PORT, ROOT, TRACE_STATE_PORT, VIEWER_PORT, cafe_assets, isaac_python, start_body, stop_process,
    wait_dashboard, workstation_python,
)
from hil_remote import prepare_jetson
from sim.pollen.robotd_config import add_follow_option


def stop_pollen(pollen):
    # Send Ctrl+C through the SSH terminal so the Jetson launcher cleans up its sockets.
    try:
        pollen.communicate(input=b'\x03', timeout=12)
    except subprocess.TimeoutExpired:
        stop_process(pollen)


def check_workstation_ports(ports):
    for port in ports:
        with socket.socket() as probe:
            # Match the listeners: a closed session's TIME_WAIT is reusable.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as exc:
                raise RuntimeError(f'Workstation port {port} is unavailable: {exc}') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jetson', help='SSH destination, e.g. jetson@my-jetson')
    parser.add_argument('--jetson-checkout',
                        help='Override the checkout registered by setup_jetson.sh (absolute or relative to Jetson home)')
    parser.add_argument('--scene', choices=('office',), help=argparse.SUPPRESS)
    add_follow_option(parser)
    args = parser.parse_args()
    if args.jetson.startswith('-'):
        parser.error('Expected an SSH destination')
    trace = os.environ.get('DUCK_SIM_TRACE') == '1'
    ports = (BODY_PORT, FRAME_PORT, VIEWER_PORT, 8443, 8778) + ((TRACE_STATE_PORT,) if trace else ())
    try:
        check_workstation_ports(ports)
        isaac = isaac_python(os.environ)
        assets = cafe_assets(workstation_python())
    except RuntimeError as exc:
        parser.error(str(exc))
    run = ROOT/'data'/'hil-runs'/datetime.now().strftime('%Y%m%d-%H%M%S')
    run.mkdir(parents=True)
    viewer_token = secrets.token_urlsafe(32)
    print(f'Workstation logs: {run}', flush=True)
    with tempfile.TemporaryDirectory(prefix='duck-hil-', dir='/tmp') as local, ExitStack() as stack:
        runtime = Path(local)
        ssh = ['ssh', '-S', str(runtime/'ssh')]
        subprocess.run([*ssh, '-fMNT', '-o', 'ExitOnForwardFailure=yes',
                        '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', args.jetson], check=True)
        stack.callback(subprocess.run, [*ssh, '-O', 'exit', args.jetson], check=False)
        installation = prepare_jetson(ssh, args.jetson, ROOT, assets['POLICIES'], checkout=args.jetson_checkout)
        remote = subprocess.check_output([*ssh, args.jetson, 'mktemp -d /tmp/duck-hil-XXXXXXXX'], text=True).strip()
        if not re.fullmatch(r'/tmp/duck-hil-[A-Za-z0-9]+', remote):
            raise RuntimeError('Unexpected remote runtime directory')
        print(f'Jetson logs: {remote} (including tegrastats.log)', flush=True)
        reset_listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        reset_socket = runtime/'reset.sock'
        reset_listener.bind(str(reset_socket))
        reset_listener.listen(1)
        reset_listener.settimeout(0.5)
        subprocess.run([*ssh, '-O', 'forward', '-o', 'ExitOnForwardFailure=yes',
                        '-R', f'{remote}/reset.sock:{reset_socket}',
                        '-R', f'127.0.0.1:27801:127.0.0.1:{BODY_PORT}',
                        '-R', f'127.0.0.1:27901:127.0.0.1:{FRAME_PORT}',
                        '-R', f'127.0.0.1:{VIEWER_PORT}:127.0.0.1:{VIEWER_PORT}',
                        '-L', '127.0.0.1:8443:127.0.0.1:8443',
                        '-L', '127.0.0.1:8778:127.0.0.1:8778', args.jetson], check=True)
        viewer = shlex.quote(f'{remote}/viewer.json')
        stack.callback(subprocess.run, [*ssh, args.jetson, f'rm -f -- {viewer}'], check=False)
        jetson_launcher = (f'cd {shlex.quote(installation["checkout"])} && '
                           f'HIL_HOME={shlex.quote(installation["runtime"])} '
                           f'DUCK_SIM_VIEWER_URL_FILE={viewer} exec bash deploy/hil/start-jetson.sh {shlex.quote(remote)}')
        policy_options = []
        if args.follow:
            policy_options.extend(['--follow', args.follow])
        pollen_command = jetson_launcher + ' ' + shlex.join(['pollen', *policy_options])
        scene = stack.enter_context(ExitStack())

        def start_scene(directory):
            body = start_body(scene, isaac, directory, assets, viewer_token, trace=trace)
            with (directory/'body/viewer.json').open('rb') as launch_file:
                subprocess.run([*ssh, args.jetson, f'umask 077 && cat > {viewer}.new && mv {viewer}.new {viewer}'],
                               stdin=launch_file, check=True)
            pollen = subprocess.Popen([*ssh, '-tt', args.jetson, pollen_command], stdin=subprocess.PIPE)
            scene.callback(stop_pollen, pollen)
            return body, pollen

        body, pollen = start_scene(run)
        app = subprocess.Popen([*ssh, '-tt', args.jetson, jetson_launcher + ' dashboard'])
        stack.callback(stop_process, app)
        dashboard = 'http://127.0.0.1:8778'
        print(f'Dashboard after model warmup: {dashboard}/', flush=True)
        while app.poll() is None:
            try:
                peer, _ = reset_listener.accept()
            except socket.timeout:
                if body.poll() is not None or pollen.poll() is not None:
                    raise RuntimeError('Isaac or Pollen exited; see HIL logs')
                continue
            with peer:
                scene.close()
                directory = Path(tempfile.mkdtemp(prefix='reset-', dir=run))
                print(f'Resetting HIL scene: {directory}', flush=True)
                body, pollen = start_scene(directory)
                wait_dashboard(app, body, None, dashboard, require_head_camera=False)
                peer.sendall(b'ready\n')
        if app.returncode:
            raise SystemExit(app.returncode)


if __name__ == '__main__':
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'HIL launch failed: {exc}', file=sys.stderr)
        raise SystemExit(1)
