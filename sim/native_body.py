# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the café with Newton in Isaac Sim 6.2 and expose the simulated body to Pollen."""

import argparse
import os
from pathlib import Path
import signal
import sys
import tempfile
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='Override automatically fetched café assets')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--port', type=int, default=7801)
    parser.add_argument('--frame-port', type=int, default=7901)
    parser.add_argument('--state-port', type=int, help='Read-only simulation telemetry port')
    parser.add_argument('--trace', action='store_true', help='Save the full 50 Hz physics trace and model diagnostics')
    parser.add_argument('--duration', type=float, default=1200., help='Wall seconds after physics activation')
    parser.add_argument('--camera', action='store_true')
    parser.add_argument('--gui', action='store_true', help='Show the running scene in the Isaac Sim desktop viewport')
    parser.add_argument('--observer-video', type=Path, help='Local-only actual scene recording; never a control input')
    parser.add_argument('--viewer-port', type=int, help='Loopback spectator camera port')
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args()
    if args.viewer_port is not None and not args.camera:
        parser.error('--viewer-port requires --camera')
    if args.open_browser and args.viewer_port is None:
        parser.error('--open-browser requires --viewer-port')
    if args.observer_video and (not args.camera or args.observer_video.exists()):
        parser.error('--observer-video requires --camera and a new output file')

    sys.argv[1:] = []
    from isaacsim import SimulationApp

    with tempfile.TemporaryDirectory(prefix='microduck-kit-') as kit_data:
        if args.gui:
            cache_home = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
            cache = Path(os.environ.get('DUCK_SIM_KIT_CACHE') or cache_home / 'microduck/kit-6.2')
            cache.mkdir(parents=True, exist_ok=True)
            (Path(kit_data) / 'cache').symlink_to(cache.resolve(), target_is_directory=True)
        extra_args = ['--portable-root', kit_data]
        if args.gui:
            # The stock Python viewport experience leaves the Newton tensor extension optional.
            extra_args.extend(('--enable', 'isaacsim.physics.newton.tensors'))
        if runtime := os.environ.get('ISAAC_PATH'):
            for folder in ('extsDeprecated', 'extscache'):
                extension_path = Path(runtime) / folder
                if extension_path.is_dir():
                    extra_args.extend(('--ext-folder', str(extension_path)))
        experience = '' if args.gui else str(Path(__file__).parent / 'isaac' / 'physics.kit')
        config = {'headless': not args.gui, 'disable_viewport_updates': not args.gui, 'extra_args': extra_args}
        if not args.gui:
            config['limit_cpu_threads'] = 4
        app = SimulationApp(config, experience=experience)

        def interrupt(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        exit_code = 0
        try:
            # Kit registers the Newton and USD modules used by the body.
            from isaac.body import run

            run(args, app)
        except KeyboardInterrupt:
            pass
        except Exception:
            traceback.print_exc()
            exit_code = 1
        finally:
            app.close(exit_code=exit_code)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
