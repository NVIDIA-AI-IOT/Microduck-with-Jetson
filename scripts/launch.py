#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the app and the model servers its model profile declares. No system service changes."""
import argparse
import ipaddress
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duck_app import models
from duck_app.models import healthy, served_models
from duck_app.config import memory

ROLE_LABELS = {'llm': 'LLM', 'vlm': 'vision'}


def model_profile(name=None):
    return models.load_profile(name, env_overrides=False)


def verify_model(role):
    if role.model not in served_models(role):
        raise RuntimeError(f'The configured {ROLE_LABELS[role.name]} endpoint {role.base_url} does not serve '
                           f'{role.model}. Existing servers were left unchanged.')


def service_command(profile, name, role, context, *, model_gpu=None):
    spec = profile.services[name]
    fill = lambda value: profile.expand(value, model=role.model, context=context,
                                       model_gpu=model_gpu or os.environ.get('DUCK_MODEL_GPU', '1'))
    for path in spec.get('requires', []):
        if not Path(fill(path)).is_file():
            raise RuntimeError(f'Service {name} needs {fill(path)}; download it or fix model_dir in {profile.path.name}.')
    if spec['kind'] == 'process':
        command = [fill(a) for a in spec['command']]
        if not (Path(command[0]).is_file() or shutil.which(command[0])):
            raise RuntimeError(f'Service {name} executable {command[0]} was not found.')
        return command + [fill(a) for a in spec.get('args', [])]
    command = ['docker', 'run', '--rm', '--name', spec['container']]
    if spec.get('gpus'):
        command += ['--gpus', fill(spec['gpus'])]
    for port in spec.get('publish', []):
        command += ['-p', fill(port)]
    for volume in spec.get('volumes', []):
        command += ['-v', fill(volume)]
    for key, value in spec.get('env', {}).items():
        command += ['-e', f'{key}={fill(value)}']
    command += [fill(option) for option in spec.get('docker_options', [])]
    return command + [spec['image']] + [fill(a) for a in spec.get('args', [])]


def start_service(profile, name, role, context, environment, logs):
    spec = profile.services[name]
    needed = spec.get('min_available_mib', 0)
    if needed and memory()['available_mib'] < needed:
        raise RuntimeError(f'Need at least {needed} MiB available to start {name}.')
    command = service_command(profile, name, role, context, model_gpu=environment.get('DUCK_MODEL_GPU'))
    if spec['kind'] == 'docker' and subprocess.run(
            ['docker', 'container', 'inspect', spec['container']],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0:
        # Never adopt (and later remove) a container this launcher did not start.
        raise RuntimeError(f'Container {spec["container"]} already exists but {role.base_url} is not healthy yet; '
                           'wait for it to finish loading, or remove it, then start again.')
    env = environment.copy()
    if spec['kind'] != 'docker':
        for key, value in spec.get('env', {}).items():
            env[key] = value.replace('{model_gpu}', environment.get('DUCK_MODEL_GPU', '1'))
    log = logs / f'{name}.log'
    with log.open('a') as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'Starting {name} for {role.model}; log: {log}', flush=True)
    return process


def wait_ready(role, process, name, timeout):
    deadline = time.monotonic() + timeout
    while not healthy(role):
        if process.poll() is not None:
            raise RuntimeError(f'{name} exited; inspect data/logs/{name}.log.')
        if time.monotonic() > deadline:
            raise RuntimeError(f'{name} startup timed out.')
        time.sleep(.5)
    verify_model(role)


def stop(p, container=None):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
    if container:
        subprocess.run(['docker', 'rm', '-f', container], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-llm', '--no-qwen', dest='no_llm', action='store_true',
                        help='Run direct tools without starting the LLM server')
    parser.add_argument('--models-only', action='store_true',
                        help='Start or verify the profile\'s model servers and hold them until stopped; no app')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--model-profile', default=None,
                        help=f'Model profile name or JSON file (default: {models.selected_name()}; '
                             f'available: {", ".join(models.available_profiles())})')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--live-robot', type=ipaddress.IPv4Address, help='Use the physical MicroDuck')
    target.add_argument('--simulator', type=ipaddress.IPv4Address, help='Use Pollen WebRTC backed by an Isaac Sim body')
    target.add_argument('--provider-url', help='Use an existing robot API provider (HTTP(S) base URL ending in /v1)')
    args = parser.parse_args()
    robot_host = args.simulator if args.simulator is not None else args.live_robot
    if robot_host is None and not args.provider_url and not args.models_only:
        parser.error('Choose --live-robot, --simulator, --provider-url, or --models-only')
    profile = model_profile(args.model_profile)
    app_environment = os.environ.copy()
    if robot_host is not None:
        app_environment['DUCK_ROBOT_TARGET'] = 'simulation' if args.simulator is not None else 'physical'
    if args.live_robot is not None:
        if not app_environment.get('DUCK_ROBOT_SERIAL'):
            parser.error('A physical robot requires its verified DUCK_ROBOT_SERIAL')
        app_environment.setdefault('DUCK_CONTROL_TRANSPORT', 'stock_direct')
        app_environment.setdefault('DUCK_LIVE_SETTINGS', str(ROOT / 'config/physical-control.json'))
    if args.simulator is not None:
        app_environment['DUCK_CONTROL_TRANSPORT'] = 'stock_direct'
        required = ('DUCK_ROBOT_SERIAL', 'DUCK_SIGNAL_PORT', 'DUCK_ROBOT_WEB_PORT')
        if any(not app_environment.get(key) for key in required):
            parser.error('A simulator requires DUCK_ROBOT_SERIAL, DUCK_SIGNAL_PORT and DUCK_ROBOT_WEB_PORT')
        app_environment.setdefault('DUCK_LIVE_SETTINGS', str(ROOT / 'config/simulation-control.json'))
    if not args.models_only and app_environment.get('DUCK_CONTROL_TRANSPORT', 'stock_direct') != 'stock_direct':
        parser.error('Robot connections require DUCK_CONTROL_TRANSPORT=stock_direct')
    app_environment['DUCK_MODEL_PROFILE'] = str(profile.path)
    for key in ('DUCK_LLM_URL', 'DUCK_LLM_MODEL', 'DUCK_QWEN_URL', 'DUCK_QWEN_MODEL'):
        app_environment.pop(key, None)
    llm = profile.role('llm')
    context = str(llm.get('context')) if llm and llm.get('context') else None
    context = app_environment.get('DUCK_LLM_CONTEXT') or app_environment.get('DUCK_QWEN_CONTEXT') or context \
        or ('65536' if robot_host is not None or args.provider_url else '4096')
    planner_profile = app_environment.get('DUCK_PLANNER_PROFILE', 'native')
    if planner_profile not in {'native', 'compact'}:
        parser.error('DUCK_PLANNER_PROFILE must be native or compact')
    if planner_profile == 'compact':
        if not args.live_robot or app_environment.get('DUCK_CONTROL_TRANSPORT') != 'stock_direct':
            parser.error('The compact robot profile requires --live-robot and stock_direct control')
        compact_context = str(models.COMPACT_CONTEXT_TOKENS)
        if any(app_environment.get(key) not in (None, compact_context) for key in ('DUCK_LLM_CONTEXT', 'DUCK_QWEN_CONTEXT')):
            parser.error(f'The compact profile requires a {compact_context}-token context')
        context = compact_context
        app_environment['DUCK_LLM_THINKING'] = app_environment['DUCK_QWEN_THINKING'] = '0'
    app_environment['DUCK_LLM_CONTEXT'] = app_environment['DUCK_QWEN_CONTEXT'] = context
    app_environment.setdefault('DUCK_PROMPT_CACHE', '1')
    logs = ROOT / 'data/logs'
    logs.mkdir(parents=True, exist_ok=True)
    owned = []
    app = None
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        print(f'Model profile: {profile.name} ({profile.path})', flush=True)
        if profile.description:
            print(f'  {profile.description}', flush=True)
        started = {}
        for name in models.ROLES:
            role = profile.role(name)
            if role is None or role.base_url is None:
                continue
            label = ROLE_LABELS[name]
            print(f'{label}: {role.model} at {role.base_url}', flush=True)
            if role.service in started:
                wait_ready(role, *started[role.service])
                print(f'  Served by the {role.service} service started above.', flush=True)
                continue
            if healthy(role):
                verify_model(role)
                print(f'  Using the existing {label} server; its process is unchanged.', flush=True)
                continue
            if name == 'llm' and args.no_llm:
                print('  LLM endpoint unavailable; direct tools can run without it.', flush=True)
                continue
            if role.service is None:
                if name == 'llm':
                    raise RuntimeError(f'LLM endpoint {role.base_url} is unavailable and profile '
                                       f'{profile.name} does not start it; start it separately.')
                print(f'  {label} endpoint unavailable and not started by this profile; continuing without it.', flush=True)
                continue
            role_context = context if name == 'llm' else str(role.get('context') or context)
            process = start_service(profile, role.service, role, role_context, app_environment, logs)
            spec = profile.services[role.service]
            owned.append((process, spec.get('container') if spec['kind'] == 'docker' else None))
            started[role.service] = (process, role.service, spec.get('startup_timeout_s', 120))
            wait_ready(role, *started[role.service])
        if args.models_only:
            print('Model servers ready. Stop with Ctrl+C or SIGTERM.', flush=True)
            while not owned or all(process.poll() is None for process, _ in owned):
                time.sleep(1)
            raise RuntimeError('An owned model server exited; inspect data/logs.')
        if planner_profile == 'compact':
            if llm is None or models.context_window(llm) != models.COMPACT_CONTEXT_TOKENS:
                raise RuntimeError(f'Compact Hermes requires a {models.COMPACT_CONTEXT_TOKENS}-token model server; '
                                   'the existing server was left unchanged.')
        elif llm is not None and (not args.no_llm or healthy(llm)):
            required = llm.get('min_context', models.NATIVE_MIN_CONTEXT_TOKENS)
            window = models.context_window(llm)
            if window is not None and window < required:
                raise RuntimeError(f'LLM at {llm.base_url} reports a {window}-token context. '
                                   f'The native planner needs at least {required} tokens.')
        command = [sys.executable, '-m', 'duck_app.dashboard.server', '--port', str(args.port)]
        if args.provider_url:
            command += ['--provider-url', args.provider_url]
        else:
            command += ['--robot-host', str(robot_host)]
        print(f'Starting local app at http://127.0.0.1:{args.port}', flush=True)
        app = subprocess.Popen(command, cwd=ROOT, env=app_environment)
        app.wait()
        return app.returncode
    except KeyboardInterrupt:
        print('\nStopping app and its owned model processes.', flush=True)
        return 0
    finally:
        stop(app)
        for process, container in reversed(owned):
            stop(process, container)

if __name__ == '__main__':
    sys.exit(main())
