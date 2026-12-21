#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover and prepare a Jetson installation before starting the HIL simulator."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys



def pollen_revision(root):
    """The pinned Pollen commit for a checkout; it names the Jetson's daemon bundle folder."""
    revision = (root / 'sim/pollen/pollen-revision').read_text().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise RuntimeError('Invalid Pollen revision.')
    return revision

def inspect_installation(checkout=None):
    """Run on Jetson; report paths without installing or starting anything."""
    home = Path.home()
    registry_path = Path(os.environ.get('XDG_CONFIG_HOME', home / '.config')) / 'microduck/hil.json'
    registry = {}
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text())
            if not isinstance(registry, dict) or not isinstance(registry.get('checkout'), str):
                raise ValueError('expected a checkout path')
            if registry.get('runtime') is not None and not isinstance(registry['runtime'], str):
                raise ValueError('expected a runtime path')
        except (ValueError, OSError) as exc:
            if not checkout:
                raise RuntimeError(f'Invalid Jetson setup registration {registry_path}; rerun setup_jetson.sh.') from exc
            registry = {}
    if checkout:
        root = Path(checkout).expanduser()
        if not root.is_absolute():
            root = home / root
    elif registry:
        root = Path(registry['checkout']).expanduser()
        if not root.is_absolute():
            raise RuntimeError(f'Jetson setup registration needs an absolute checkout path: {registry_path}')
    else:
        root = next((candidate for candidate in (home / 'Microduck-with-Jetson', home / 'microduck-hil/app')
                     if (candidate / 'deploy/hil/start-jetson.sh').is_file()), None)
        if root is None:
            raise RuntimeError('No Jetson checkout found. Run setup_jetson.sh on Jetson, or pass --jetson-checkout.')
    root = root.resolve()
    if not (root / 'deploy/hil/start-jetson.sh').is_file():
        raise RuntimeError(f'No HIL checkout at {root}; rerun Jetson setup or pass --jetson-checkout.')
    registered_runtime = registry.get('runtime') if registry and Path(registry['checkout']).expanduser().resolve() == root else None
    runtime = os.environ.get('HIL_HOME') or registered_runtime
    if runtime:
        runtime = Path(runtime).expanduser()
        if not runtime.is_absolute():
            raise RuntimeError('The Jetson runtime path must be absolute. Rerun setup_jetson.sh.')
    else:
        runtime = root / 'data/jetson-runtime'
        if not runtime.is_dir():
            runtime = home / 'microduck-hil'
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    pollen = pollen_revision(root)
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise RuntimeError('Invalid repository revision in Jetson checkout.')
    runtime = runtime.resolve()
    return {'checkout': str(root), 'runtime': str(runtime), 'revision': revision,
            'pollen_revision': pollen, 'policies': str(runtime / 'pollen' / pollen / 'policies')}


def check_runtime(root, runtime):
    """Run the installer's read-only dependency check before transferring policies."""
    script = root / 'scripts/setup_jetson.sh'
    if not script.is_file():
        raise RuntimeError(f'Missing {script}; use the same updated revision on both computers.')
    subprocess.run(['bash', str(script), '--check'], cwd=root,
                   env=os.environ | {'HIL_HOME': str(runtime)}, check=True)


def verify_policies(root, runtime):
    sys.path.insert(0, str(root))
    from sim.pollen.robotd_config import render_config
    bundle = runtime / 'pollen' / pollen_revision(root)
    if not (bundle / 'emotions').is_dir():
        raise RuntimeError(f'Missing Pollen emotions directory: {bundle / "emotions"}')
    render_config(bundle=bundle)
    print('Jetson policy configuration OK', flush=True)


def remote_call(ssh, destination, action, *arguments, capture=False):
    command = shlex.join(['python3', '-', action, *map(str, arguments)])
    result = subprocess.run([*ssh, destination, command], input=Path(__file__).read_text(),
                            text=True, stdout=subprocess.PIPE if capture else None, check=True)
    if capture:
        try:
            return json.loads(result.stdout)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('Could not read Jetson setup information; check its SSH login output.') from exc


def prepare_jetson(ssh, destination, root, policies, *, checkout=None):
    """Check revisions and dependencies, then copy policies over the existing SSH master."""
    info = remote_call(ssh, destination, 'inspect', *([checkout] if checkout else []), capture=True)
    fields = ('checkout', 'runtime', 'revision', 'pollen_revision', 'policies')
    if not isinstance(info, dict) or any(not isinstance(info.get(key), str) for key in fields):
        raise RuntimeError('Jetson returned incomplete setup information.')
    local_revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if info['revision'] != local_revision:
        raise RuntimeError(f'Repository revisions differ. Workstation: {local_revision}; Jetson: {info["revision"]}. '
                           'Check out the same commit on both computers before launching.')
    if info['pollen_revision'] != pollen_revision(root):
        raise RuntimeError('Pollen revisions differ; check for uncommitted runtime changes on either computer.')
    print(f'Jetson checkout: {info["checkout"]}\nChecking Jetson installation...', flush=True)
    remote_call(ssh, destination, 'prepare', info['checkout'], info['runtime'])
    print('Copying verified walking policies to Jetson...', flush=True)
    subprocess.run(['rsync', '-a', '--protect-args', '-e', shlex.join(ssh), '--',
                    str(policies) + '/', f'{destination}:{info["policies"]}/'], check=True)
    remote_call(ssh, destination, 'verify', info['checkout'], info['runtime'])
    return info


def remote_main():
    action, *arguments = sys.argv[1:]
    if action == 'inspect' and len(arguments) <= 1:
        print(json.dumps(inspect_installation(*arguments)))
    elif action in ('prepare', 'verify') and len(arguments) == 2:
        root, runtime = map(Path, arguments)
        if not root.is_absolute() or not runtime.is_absolute():
            raise RuntimeError('Jetson checkout and runtime paths must be absolute.')
        if action == 'prepare':
            check_runtime(root, runtime)
            (runtime / 'pollen' / pollen_revision(root) / 'policies').mkdir(parents=True, exist_ok=True)
        else:
            verify_policies(root, runtime)
    else:
        raise RuntimeError('Invalid Jetson preparation command.')


if __name__ == '__main__':
    try:
        remote_main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Jetson setup check failed: {exc}', file=sys.stderr)
        raise SystemExit(1)
