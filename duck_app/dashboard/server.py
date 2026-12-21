# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch Hermes with a configurable robot-provider API and persistent models."""

import argparse
import fcntl
from http.server import ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import signal
import sys
import threading

# Do not import application config/tools here. Robot mode is pinned by bootstrap.
from ..providers.configuration import bootstrap, cleanup_native_provider, scene_reset_launcher

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-host', type=ipaddress.IPv4Address,
                        help='Native Pollen robot endpoint; starts a local provider automatically')
    parser.add_argument('--provider-url', help='Robot-provider API base URL ending in /v1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Dashboard port must be between 1 and 65535')
    if args.robot_host is not None and (
        not args.robot_host.is_private or args.robot_host.is_unspecified
        or (args.robot_host.is_loopback and os.environ.get('DUCK_ROBOT_TARGET') != 'simulation'
            and not os.environ.get('DUCK_NATIVE_PROVIDER_SPEC'))
    ):
        parser.error('Use the duck’s local network IPv4 address.')
    (ROOT / 'data').mkdir(exist_ok=True)
    lock = (ROOT / 'data/app.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manager = app = None
    restarting = False
    try:
        manager = bootstrap(args.robot_host, args.provider_url)
        # These imports read mode-dependent settings and tool schemas exactly once.
        from ..config import MODEL_PROFILE
        from ..supervised.live_settings import load_settings
        from ..supervised.app import SupervisedApp
        from ..providers.client import RemoteBridge
        from .http import make_handler

        selection = manager.selection
        settings = load_settings()
        if settings.execution_mode != 'supervised':
            parser.error('Robot providers require supervised execution mode')
        bridge = RemoteBridge(selection['base_url'], api_key=selection.get('api_key', ''),
                              manifest=selection['manifest'], settings=settings)
        app = SupervisedApp(bridge, settings=settings)
        app.scene_view = getattr(bridge, 'scene_view', None)
        app.scene_reset_launcher = scene_reset_launcher(selection, manager.native)
        manager.bind(app)
        with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(app, args.port)) as server:
            manager.bind(app, server)

            def terminate(*_):
                threading.Thread(target=server.shutdown, daemon=True).start()

            signal.signal(signal.SIGTERM, terminate)
            # Keep settings reachable if the selected robot or a model is offline.
            def prepare():
                print(f'Preparing model profile {MODEL_PROFILE.name}...', flush=True)
                try:
                    print(json.dumps({'model_startup': app.prepare_models()}), flush=True)
                except Exception:
                    print('Model preparation is unavailable; dashboard settings remain accessible.', flush=True)

            threading.Thread(target=prepare, name='dashboard-model-startup', daemon=True).start()
            print(f'Live MicroDuck + Hermes: http://127.0.0.1:{args.port}', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        restarting = manager.restart_requested
    finally:
        try:
            if app is not None:
                try:
                    app.close()
                except Exception:
                    if not restarting:
                        raise
                    # Stop was verified (or this client never submitted an
                    # action), and requests are already fenced. Replacing this
                    # process must still complete if worker cleanup fails.
                    print('Completing provider reconnection after application cleanup failed.', flush=True)
        finally:
            lock.close()
            if not restarting:
                cleanup_native_provider()
    if restarting:
        # Replace only this application process. The launcher's model servers and
        # the model-free native provider retain their PIDs and resident engines.
        os.execv(sys.executable, [sys.executable, '-m', 'duck_app.dashboard.server', *sys.argv[1:]])


if __name__ == '__main__':
    main()
