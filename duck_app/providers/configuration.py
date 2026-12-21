# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist a robot provider and configure its mode before importing the app.

This module must remain independent of duck_app.config and the agent tools.
Credentials stay on the dashboard host; browser responses contain only metadata.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .protocol import normalize_base_url, probe_provider, validate_manifest

ROOT = Path(__file__).resolve().parents[2]
CONNECTION_LABELS = {'simulation': 'Isaac Sim', 'physical': 'Physical Microduck'}


def _private_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _start_ticks(pid):
    try:
        return Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def _public_manifest(manifest, api_key=''):
    # Deliberately do not forward provider-supplied arbitrary fields or URLs.
    value = {key: copy.deepcopy(manifest[key]) for key in
             ('schema', 'instance_id', 'robot_id', 'default_camera_id', 'agent_camera_id') if key in manifest}
    value['robot'] = {key: manifest['robot'][key] for key in ('id', 'name', 'mode')}
    value['cameras'] = [{key: camera[key] for key in ('id', 'label', 'kind', 'agent_input') if key in camera}
                        for camera in manifest['cameras']]
    value['capabilities'] = {key: copy.deepcopy(item) for key, item in manifest['capabilities'].items()
                             if isinstance(item, bool) or key == 'actions'}
    if api_key:
        # A misconfigured provider must not reflect the submitted credential.
        def redact(item):
            if isinstance(item, str):
                return item.replace(api_key, '[redacted]')
            if isinstance(item, list):
                return [redact(x) for x in item]
            if isinstance(item, dict):
                return {redact(key): redact(val) for key, val in item.items()}
            return item
        value = redact(value)
    return value


def public_selection(selection):
    return {'provider_type': 'microduck_http', 'base_url': selection['base_url'],
            'has_api_key': bool(selection.get('api_key')),
            'manifest': _public_manifest(selection['manifest'], selection.get('api_key', ''))}


def _selection(base_url, api_key, manifest, *, managed_native=False):
    if not isinstance(api_key, str) or len(api_key) > 4096 or '\n' in api_key or '\r' in api_key:
        raise ValueError('API key must be a single line of at most 4096 characters')
    return {'version': 1, 'provider_type': 'microduck_http',
            'base_url': normalize_base_url(base_url), 'api_key': api_key,
            'manifest': validate_manifest(copy.deepcopy(manifest)),
            'managed_native': managed_native, 'connection_id': uuid.uuid4().hex}


def load_selection(path):
    path = Path(path)
    if not path.exists():
        return None
    if path.stat().st_mode & 0o077:
        raise ValueError('Provider configuration must be private (chmod 600)')
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('version') != 1 or value.get('provider_type') != 'microduck_http':
        raise ValueError('Unsupported saved provider configuration')
    result = _selection(value['base_url'], value.get('api_key', ''), value['manifest'],
                        managed_native=value.get('managed_native') is True)
    identifier = value.get('connection_id')
    if isinstance(identifier, str) and len(identifier) == 32 and all(c in '0123456789abcdef' for c in identifier):
        result['connection_id'] = identifier
    return result


def apply_environment(selection, *, environ=None, root=ROOT):
    """Pin target mode, safe operator settings and history before app imports."""
    env = os.environ if environ is None else environ
    manifest = selection['manifest']
    robot = manifest['robot']
    original = json.loads(env.setdefault('DUCK_PROVIDER_ORIGINAL_OPTIONS', json.dumps({
        'mode': env.get('DUCK_ROBOT_TARGET', 'physical'),
        'robot_id': env.get('DUCK_ROBOT_SERIAL', ''),
        'settings': env.get('DUCK_LIVE_SETTINGS'),
        'hardware_navigation': env.get('DUCK_ENABLE_HARDWARE_NAVIGATION') == '1',
        'runs': env.get('DUCK_LIVE_RUNS', str(Path(root) / 'data' / 'provider-runs')),
    })))
    mode = robot['mode']
    env['DUCK_ROBOT_TARGET'] = mode
    env['DUCK_ROBOT_SERIAL'] = robot['id']
    env['DUCK_CONTROL_TRANSPORT'] = 'stock_direct'
    env['DUCK_PROVIDER_CAPABILITIES'] = json.dumps(manifest['capabilities'])
    matching = original['mode'] == mode and original['robot_id'] == robot['id']
    settings = original['settings'] if matching and original['settings'] else str(
        Path(root) / 'config' / ('simulation-control.json' if mode == 'simulation' else 'physical-control.json'))
    env['DUCK_LIVE_SETTINGS'] = settings
    env['DUCK_ENABLE_HARDWARE_NAVIGATION'] = '1' if matching and original['hardware_navigation'] else '0'
    scope = hashlib.sha256((selection['base_url'] + '\0' + robot['id'] + '\0' + mode).encode()).hexdigest()[:20]
    env['DUCK_LIVE_RUNS'] = str(Path(original['runs']) / scope / selection['connection_id'])


def scene_reset_launcher(selection, native, *, environ=None):
    """Expose local scene reset only for the managed loopback simulator."""
    env = os.environ if environ is None else environ
    spec = json.loads(env.get('DUCK_NATIVE_PROVIDER_SPEC', '{}'))
    if (selection.get('managed_native') and native is not None
            and selection['manifest']['instance_id'] == native['manifest']['instance_id']
            and selection['manifest']['robot']['mode'] == 'simulation'
            and spec.get('robot_host') == '127.0.0.1'):
        return env.get('DUCK_SIM_RESET_LAUNCHER')
    return None


class ProviderConfiguration:
    def __init__(self, path, selection, *, native=None, probe=probe_provider, persist=_private_json):
        self.path = Path(path)
        self.selection = copy.deepcopy(selection)
        self.native = native
        self.probe, self.persist = probe, persist
        self.lock = threading.Lock()
        self.switching = False
        self.restart_requested = False
        self.runtime_id = uuid.uuid4().hex
        self.app = self.server = None
        self.presets_path = self.path.with_name(self.path.stem + '.connections.json')
        self.presets = self._load_presets()
        for target in (native, selection):
            if target is not None:
                self.presets[target['manifest']['robot']['mode']] = copy.deepcopy(target)
        self._save_presets(self.presets)

    def _load_presets(self):
        if not self.presets_path.exists():
            return {}
        if self.presets_path.stat().st_mode & 0o077:
            raise ValueError('Saved robot connections must be private (chmod 600)')
        value = json.loads(self.presets_path.read_text(encoding='utf-8'))
        if not isinstance(value, dict) or value.get('version') != 1 or not isinstance(value.get('connections'), dict):
            raise ValueError('Invalid saved robot connections')
        result = {}
        for mode, target in value['connections'].items():
            if mode not in CONNECTION_LABELS or not isinstance(target, dict):
                raise ValueError('Invalid saved robot connection')
            selected = _selection(target['base_url'], target.get('api_key', ''), target['manifest'],
                                  managed_native=target.get('managed_native') is True)
            if selected['manifest']['robot']['mode'] != mode:
                raise ValueError('Saved robot connection has the wrong mode')
            result[mode] = selected
        return result

    def _save_presets(self, presets):
        _private_json(self.presets_path, {'version': 1, 'connections': presets})

    def _preset_available(self, target):
        if target is None:
            return False
        if not target.get('managed_native'):
            return True
        # A previously launched native process is not a reusable network
        # address. Its random port/key must match this launch's actual service.
        return (self.native is not None and target['base_url'] == self.native['base_url']
                and target['manifest']['instance_id'] == self.native['manifest']['instance_id']
                and target['manifest']['robot']['id'] == self.native['manifest']['robot']['id']
                and target['manifest']['robot']['mode'] == self.native['manifest']['robot']['mode'])

    def robot_connections(self):
        # Two user-facing choices; addresses and credentials stay server-side.
        with self.lock:
            current = self.selection['manifest']['robot']['mode']
            choices = []
            for mode, label in CONNECTION_LABELS.items():
                target = self.presets.get(mode)
                available = self._preset_available(target)
                manifest = _public_manifest(target['manifest'], target.get('api_key', '')) if target else {}
                reason = '' if available else (
                    'Start the Isaac Sim setup to connect.' if mode == 'simulation' else
                    'No physical Microduck is connected. Start the physical robot setup first.')
                choices.append({'mode': mode, 'label': label, 'available': available,
                                'current': mode == current, 'reason': reason,
                                'robot': manifest.get('robot'), 'cameras': manifest.get('cameras', []),
                                'agent_camera_id': manifest.get('agent_camera_id')})
            return {'current_mode': current, 'runtime_id': self.runtime_id,
                    'switching': self.switching, 'choices': choices}

    def connect_mode(self, payload):
        if (not isinstance(payload, dict) or set(payload) != {'mode'}
                or not isinstance(payload['mode'], str) or payload['mode'] not in CONNECTION_LABELS):
            raise ValueError('Choose Isaac Sim or Physical Microduck')
        mode = payload['mode']
        with self.lock:
            target = copy.deepcopy(self.presets.get(mode))
            if not self._preset_available(target):
                raise RuntimeError('Start the Isaac Sim setup first.' if mode == 'simulation' else
                                   'No physical Microduck is connected. Start the physical robot setup first.')
        try:
            candidate = self._candidate({'base_url': target['base_url'], 'api_key': target.get('api_key', '')})
        except RuntimeError:
            raise RuntimeError(f'{CONNECTION_LABELS[mode]} is not reachable. Check that it is running and try again.') from None
        expected, observed = target['manifest']['robot'], candidate['manifest']['robot']
        if observed['mode'] != mode or observed['id'] != expected['id']:
            raise RuntimeError('The connected robot changed. Run its setup again before connecting.')
        result = self._connect_selection(candidate)
        return {'reconnecting': result['reconnecting'], 'reconnect_reason': result['reconnect_reason'],
                'mode': mode, 'runtime_id': self.runtime_id}

    def bind(self, app, server=None):
        self.app, self.server = app, server
        app.provider_configuration = self

    def public(self):
        with self.lock:
            result = public_selection(self.selection)
            result.update(switching=self.switching, runtime_id=self.runtime_id, ready=not self.switching)
            if self.native is not None:
                result['local_provider'] = public_selection(self.native)
            return result

    def _candidate(self, payload):
        if not isinstance(payload, dict) or set(payload) - {'base_url', 'api_key'} or 'base_url' not in payload:
            raise ValueError('Expected base_url and optionally api_key')
        base_url = normalize_base_url(payload['base_url'])
        key = payload.get('api_key')
        if 'api_key' not in payload:
            key = self.selection.get('api_key', '') if base_url == self.selection['base_url'] else ''
            if self.native is not None and base_url == self.native['base_url']:
                key = self.native.get('api_key', '')
        if not isinstance(key, str) or len(key) > 4096 or '\n' in key or '\r' in key:
            raise ValueError('API key must be a single line of at most 4096 characters')
        try:
            manifest = self.probe(base_url, key)
        except Exception:
            raise RuntimeError('Cannot verify this robot provider. Check its API URL, key, and network connection.') from None
        return _selection(base_url, key, manifest,
                          managed_native=self.native is not None and base_url == self.native['base_url'])

    def test(self, payload):
        return public_selection(self._candidate(payload))

    def connect(self, payload):
        return self._connect_selection(self._candidate(payload))

    def _connect_selection(self, candidate):
        with self.lock:
            if self.switching:
                raise RuntimeError('A provider connection change is already in progress')
            self.switching = True
        old_closing = False
        try:
            with self.app.lock:
                old_closing = self.app.closing
                if old_closing:
                    raise RuntimeError('Dashboard is shutting down')
                # Reject new agent requests before Stop revokes the old generation.
                self.app.closing = True
            try:
                result = self.app.stop()
            except Exception:
                result = None
            reconnect_reason = 'verified_stop'
            if not isinstance(result, dict) or result.get('stop_verified') is not True:
                # A newly opened dashboard may point at an already offline or
                # restarted provider. It can disengage only if this client has
                # never even attempted an action reservation. This is not stop
                # proof and must never bypass uncertainty after any actuation.
                evidence_method = getattr(getattr(self.app, 'bridge', None), 'safe_switch_evidence', None)
                evidence = evidence_method() if callable(evidence_method) else {}
                if (not isinstance(evidence, dict) or evidence.get('safe_to_disconnect') is not True
                        or evidence.get('reason') != 'no_actuation_submitted'):
                    raise RuntimeError('The current robot did not confirm Stop. Its connection was not changed.')
                reconnect_reason = 'no_actuation_submitted'
            presets = copy.deepcopy(self.presets)
            presets[candidate['manifest']['robot']['mode']] = copy.deepcopy(candidate)
            # Save the reusable choices before changing the active selection.
            # If this write fails, the old active configuration remains intact.
            self._save_presets(presets)
            self.persist(self.path, candidate)
            with self.lock:
                self.presets = presets
                self.selection = candidate
                self.restart_requested = True
            return {'reconnecting': True, 'reconnect_reason': reconnect_reason, 'provider': self.public()}
        except Exception:
            with self.app.lock:
                self.app.closing = old_closing
            with self.lock:
                self.switching = False
            raise

    def reconnect_after_response(self):
        if self.restart_requested and self.server is not None:
            threading.Thread(target=self.server.shutdown, name='provider-reconnect', daemon=True).start()


def _native_spec(robot_host):
    existing = os.environ.get('DUCK_NATIVE_PROVIDER_SPEC')
    if existing:
        return json.loads(existing)
    if not robot_host:
        return None
    spec = {'robot_host': str(robot_host), 'robot_serial': os.environ.get('DUCK_ROBOT_SERIAL', ''),
            'mode': os.environ.get('DUCK_ROBOT_TARGET', 'physical'),
            'signal_port': os.environ.get('DUCK_SIGNAL_PORT', '8443'),
            'web_port': os.environ.get('DUCK_ROBOT_WEB_PORT', '8080'),
            'scene_view_file': os.environ.get('DUCK_SIM_VIEWER_URL_FILE'),
            'settings': os.environ.get('DUCK_LIVE_SETTINGS'),
            'control_transport': os.environ.get('DUCK_CONTROL_TRANSPORT', 'stock_direct')}
    os.environ['DUCK_NATIVE_PROVIDER_SPEC'] = json.dumps(spec)
    return spec


def ensure_native_provider(robot_host, *, root=ROOT):
    """Start one model-free native bridge; preserve it across dashboard exec."""
    spec = _native_spec(robot_host)
    if spec is None:
        return None
    ready_path = os.environ.get('DUCK_OWNED_PROVIDER_READY_FILE')
    pid = os.environ.get('DUCK_OWNED_PROVIDER_PID')
    ticks = os.environ.get('DUCK_OWNED_PROVIDER_START_TICKS')
    if ready_path and pid and ticks and _start_ticks(pid) == ticks:
        try:
            ready = json.loads(Path(ready_path).read_text())
            if ready['pid'] == int(pid):
                return _selection(ready['base_url'], ready['api_key'], ready['manifest'], managed_native=True)
        except (OSError, ValueError, KeyError):
            pass
        raise RuntimeError('The local provider is running but its ready record is unavailable')
    if not spec['robot_serial']:
        raise ValueError('Native providers require the verified DUCK_ROBOT_SERIAL')
    if spec['control_transport'] != 'stock_direct':
        raise ValueError('Robot providers currently require stock_direct; coordinated control is not supported')
    runtime = Path(root) / 'data' / 'providers'
    runtime.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='native-', dir=runtime))
    ready_path = directory / 'ready.json'
    command = [sys.executable, '-m', 'duck_app.providers.service', '--robot-host', spec['robot_host'],
               '--robot-serial', spec['robot_serial'], '--mode', spec['mode'], '--port', '0',
               '--ready-file', str(ready_path), '--owner-pid', str(os.getpid()),
               '--signal-port', str(spec['signal_port']), '--web-port', str(spec['web_port'])]
    if spec.get('scene_view_file'):
        command += ['--scene-view-file', spec['scene_view_file']]
    environment = os.environ.copy()
    environment.update(DUCK_ROBOT_TARGET=spec['mode'], DUCK_ROBOT_SERIAL=spec['robot_serial'],
                       DUCK_CONTROL_TRANSPORT=spec['control_transport'])
    environment.pop('DUCK_PROVIDER_CAPABILITIES', None)
    if spec.get('settings'):
        environment['DUCK_LIVE_SETTINGS'] = spec['settings']
    else:
        environment['DUCK_LIVE_SETTINGS'] = str(Path(root) / 'config' / (
            'simulation-control.json' if spec['mode'] == 'simulation' else 'physical-control.json'))
    with (directory / 'provider.log').open('ab') as log:
        process = subprocess.Popen(command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    os.environ['DUCK_OWNED_PROVIDER_PID'] = str(process.pid)
    os.environ['DUCK_OWNED_PROVIDER_READY_FILE'] = str(ready_path)
    os.environ['DUCK_OWNED_PROVIDER_START_TICKS'] = _start_ticks(process.pid) or ''
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Local robot provider could not start. See {directory / "provider.log"}')
        if ready_path.is_file():
            ready = json.loads(ready_path.read_text())
            if ready.get('pid') == process.pid:
                return _selection(ready['base_url'], ready['api_key'], ready['manifest'], managed_native=True)
        time.sleep(0.1)
    cleanup_native_provider()
    raise RuntimeError('Local robot provider did not become ready within 35 seconds')


def cleanup_native_provider():
    pid, ticks = os.environ.get('DUCK_OWNED_PROVIDER_PID'), os.environ.get('DUCK_OWNED_PROVIDER_START_TICKS')
    if pid and ticks and _start_ticks(pid) == ticks:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    for key in ('DUCK_OWNED_PROVIDER_PID', 'DUCK_OWNED_PROVIDER_START_TICKS', 'DUCK_OWNED_PROVIDER_READY_FILE'):
        os.environ.pop(key, None)


def bootstrap(robot_host=None, provider_url=None, *, root=ROOT):
    path = Path(os.environ.get('DUCK_PROVIDER_CONFIG', str(Path(root) / 'data' / 'robot-provider.json')))
    # Snapshot operator choices before any mode changes and before native boot.
    os.environ.setdefault('DUCK_PROVIDER_ORIGINAL_OPTIONS', json.dumps({
        'mode': os.environ.get('DUCK_ROBOT_TARGET', 'physical'), 'robot_id': os.environ.get('DUCK_ROBOT_SERIAL', ''),
        'settings': os.environ.get('DUCK_LIVE_SETTINGS'),
        'hardware_navigation': os.environ.get('DUCK_ENABLE_HARDWARE_NAVIGATION') == '1',
        'runs': os.environ.get('DUCK_LIVE_RUNS', str(Path(root) / 'data' / 'provider-runs')),
    }))
    native = ensure_native_provider(robot_host, root=root)
    saved = load_selection(path)
    url = provider_url or os.environ.get('DUCK_ROBOT_PROVIDER_URL')
    if url and os.environ.get('DUCK_PROVIDER_BOOTSTRAPPED') != '1':
        key = os.environ.get('DUCK_ROBOT_PROVIDER_API_KEY', '')
        selected = _selection(url, key, probe_provider(normalize_base_url(url), key))
        _private_json(path, selected)
    elif saved is not None:
        selected = saved
        if saved.get('managed_native') and native is not None:
            selected = native
            if saved['manifest']['instance_id'] == native['manifest']['instance_id']:
                selected['connection_id'] = saved['connection_id']
            _private_json(path, selected)
    elif native is not None:
        selected = native
        _private_json(path, selected)
    else:
        raise ValueError('Provide --robot-host with DUCK_ROBOT_SERIAL, or --provider-url')
    apply_environment(selected, root=root)
    os.environ['DUCK_PROVIDER_BOOTSTRAPPED'] = '1'
    return ProviderConfiguration(path, selected, native=native)
