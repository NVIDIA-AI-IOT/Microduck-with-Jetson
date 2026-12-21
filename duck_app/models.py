# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model profiles: which server fills each role, and how the launcher owns it.

A profile (config/models/<name>.json) maps roles (llm, vlm) to an
API kind, an endpoint and a served model id, plus optional services the
launcher may start. Application code asks for a role, never for a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import json
import os
import re
from pathlib import Path
import urllib.request
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / 'config/models'
LOCAL_SELECTION = ROOT / 'data/model-profile'
DEFAULT_PROFILE = 'qwen-0.8b-q8'
LEGACY_NAMES = {'0.8b-q8': 'qwen-0.8b-q8', '2b-q4': 'qwen-2b-q4'}
ROLES = ('llm', 'vlm')
# The native Hermes planner needs this much context unless a profile sets
# min_context. The compact planner runs in exactly COMPACT_CONTEXT_TOKENS.
NATIVE_MIN_CONTEXT_TOKENS = 64000
COMPACT_CONTEXT_TOKENS = 4096
ROLE_APIS = {
    'llm': {'openai-chat'},
    'vlm': {'openai-chat-vision', 'native-trt'},
}
NETWORK_APIS = {'openai-chat', 'openai-chat-vision'}
CONTEXT_CHECKS = {'llamacpp-props', 'openai-models', 'none'}
SERVICE_KINDS = {'process', 'docker'}


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Role:
    name: str
    api: str
    model: str
    base_url: str | None = None
    service: str | None = None
    settings: dict = field(default_factory=dict)

    @property
    def server_root(self):
        return self.base_url.removesuffix('/v1') if self.base_url else None

    def get(self, key, default=None):
        return self.settings.get(key, default)


@dataclass(frozen=True)
class Profile:
    name: str
    path: Path
    description: str
    model_dir: Path
    roles: dict
    services: dict

    def role(self, name):
        if name not in ROLES:
            raise KeyError(name)
        return self.roles.get(name)

    def expand(self, value, **extra):
        """Fill {model_dir}, {root} and launcher-provided fields in one string."""
        return value.format(model_dir=self.model_dir, root=ROOT, **extra)


def available_profiles(directory=PROFILE_DIR):
    return sorted(p.stem for p in Path(directory).glob('*.json'))


def selected_name(environ=None):
    """DUCK_MODEL_PROFILE, then data/model-profile, then the built-in default."""
    environ = os.environ if environ is None else environ
    if environ.get('DUCK_MODEL_PROFILE'):
        return environ['DUCK_MODEL_PROFILE']
    try:
        chosen = LOCAL_SELECTION.read_text().strip()
    except OSError:
        chosen = ''
    return chosen or DEFAULT_PROFILE


def resolve_path(name_or_path, directory=PROFILE_DIR):
    if not isinstance(name_or_path, str) or not name_or_path.strip():
        raise ProfileError('Choose a model profile name or file.')
    name = LEGACY_NAMES.get(name_or_path, name_or_path)
    candidate = Path(name).expanduser()
    if candidate.suffix == '.json' or os.sep in name:
        path = candidate if candidate.is_absolute() else ROOT / candidate
    else:
        path = Path(directory) / f'{name}.json'
    if not path.is_file():
        choices = ', '.join(available_profiles(directory)) or 'none'
        raise ProfileError(f'Unknown model profile {name_or_path!r}. Available: {choices}.')
    return path


def _loopback_url(url, allow_remote=False):
    parsed = urlsplit(url) if isinstance(url, str) else None
    if parsed is None or parsed.scheme not in {'http', 'https'} or not parsed.hostname:
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    if parsed.path.rstrip('/') != '/v1':
        return False
    if allow_remote:
        return True
    try:
        return parsed.scheme == 'http' and ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def _role(name, spec, services):
    if not isinstance(spec, dict):
        raise ProfileError(f'Role {name} must be an object or null.')
    api, model = spec.get('api'), spec.get('model')
    if api not in ROLE_APIS[name]:
        raise ProfileError(f'Role {name} api must be one of {sorted(ROLE_APIS[name])}.')
    if not isinstance(model, str) or not model:
        raise ProfileError(f'Role {name} needs a served model id.')
    base_url = spec.get('base_url')
    if api in NETWORK_APIS:
        if not _loopback_url(base_url, spec.get('allow_remote') is True):
            raise ProfileError(f'Role {name} base_url must be a numeric loopback http URL ending in /v1 '
                               '(set allow_remote to use another host).')
        base_url = base_url.rstrip('/')
    service = spec.get('service')
    if service is not None and service not in services:
        raise ProfileError(f'Role {name} refers to unknown service {service!r}.')
    check = spec.get('context_check', 'none')
    if check not in CONTEXT_CHECKS:
        raise ProfileError(f'Role {name} context_check must be one of {sorted(CONTEXT_CHECKS)}.')
    key_env = spec.get('api_key_env')
    if key_env is not None and (not isinstance(key_env, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key_env)):
        raise ProfileError(f'Role {name} api_key_env must name an environment variable.')
    settings = {k: v for k, v in spec.items() if k not in {'api', 'model', 'base_url', 'service'}}
    return Role(name, api, model, base_url, service, settings)


def _service(name, spec):
    if not isinstance(spec, dict) or spec.get('kind') not in SERVICE_KINDS:
        raise ProfileError(f'Service {name} kind must be one of {sorted(SERVICE_KINDS)}.')
    if spec['kind'] == 'process':
        command = spec.get('command')
        if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
            raise ProfileError(f'Service {name} needs a command list.')
    else:
        if not isinstance(spec.get('image'), str) or not isinstance(spec.get('container'), str):
            raise ProfileError(f'Service {name} needs an image and a container name.')
    for key in ('args', 'requires', 'publish', 'volumes', 'docker_options'):
        if not all(isinstance(a, str) for a in spec.get(key, [])):
            raise ProfileError(f'Service {name} {key} must be a list of strings.')
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in spec.get('env', {}).items()):
        raise ProfileError(f'Service {name} env must map strings to strings.')
    return dict(spec)


def _apply_overrides(roles, environ):
    """Operator overrides for the LLM endpoint; DUCK_QWEN_* remain accepted."""
    llm = roles.get('llm')
    if llm is None:
        return roles
    url = environ.get('DUCK_LLM_URL') or environ.get('DUCK_QWEN_URL')
    model = environ.get('DUCK_LLM_MODEL') or environ.get('DUCK_QWEN_MODEL')
    if url and not _loopback_url(url, llm.get('allow_remote') is True):
        raise ProfileError('DUCK_LLM_URL must be a numeric loopback http URL ending in /v1.')
    if url or model:
        roles = {**roles, 'llm': Role('llm', llm.api, model or llm.model,
                                      (url or llm.base_url).rstrip('/'), llm.service, llm.settings)}
    return roles


def load_profile(name_or_path=None, *, environ=None, env_overrides=True, directory=PROFILE_DIR):
    environ = os.environ if environ is None else environ
    path = resolve_path(name_or_path or selected_name(environ), directory)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ProfileError(f'Cannot read model profile {path}: {error}') from error
    if not isinstance(data, dict) or not isinstance(data.get('roles'), dict):
        raise ProfileError(f'Model profile {path} needs a roles object.')
    unknown = set(data['roles']) - set(ROLES)
    if unknown:
        raise ProfileError(f'Unknown roles in {path.name}: {sorted(unknown)}.')
    services = {n: _service(n, s) for n, s in (data.get('services') or {}).items()}
    roles = {n: _role(n, s, services) for n, s in data['roles'].items() if s is not None}
    if env_overrides:
        roles = _apply_overrides(roles, environ)
    # A relative model_dir in a profile names a folder inside the checkout, where Jetson setup installs models.
    profile_dir = Path(data.get('model_dir') or ROOT / 'models').expanduser()
    model_dir = (Path(environ['DUCK_MODEL_DIR']).expanduser() if environ.get('DUCK_MODEL_DIR')
                 else profile_dir if profile_dir.is_absolute() else ROOT / profile_dir)
    return Profile(data.get('name', path.stem), path, data.get('description', ''), model_dir, roles, services)


_ACTIVE = None


def active_profile():
    """The profile this process uses; loaded once."""
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = load_profile()
    return _ACTIVE


def request_headers(role):
    """Read optional credentials at request time; profiles store only the variable name."""
    name = role.get('api_key_env')
    if not name:
        return {}
    value = os.environ.get(name)
    if not value:
        raise ProfileError(f'Set {name} in the model service/dashboard environment.')
    return {'Authorization': 'Bearer ' + value}


def get_json(url, timeout=5, *, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def healthy(role, timeout=2):
    """Vision APIs use model discovery; /health is not part of the OpenAI API."""
    try:
        if role.api == 'openai-chat-vision':
            # Identity is checked separately by the launcher. A reachable
            # server with another model must not trigger a competing process.
            served_models(role, timeout)
            return True
        with urllib.request.urlopen(role.server_root + '/health', timeout=timeout) as reply:
            return reply.status == 200
    except Exception:
        return False


def served_models(role, timeout=5):
    return {item.get('id') for item in get_json(role.base_url + '/models', timeout, headers=request_headers(role)).get('data', [])}


def context_window(role, timeout=5):
    """Server context in tokens, or None when the role does not declare a check."""
    check = role.get('context_check', 'none')
    if check == 'llamacpp-props':
        return get_json(role.server_root + '/props', timeout)['default_generation_settings']['n_ctx']
    if check == 'openai-models':
        for item in get_json(role.base_url + '/models', timeout, headers=request_headers(role)).get('data', []):
            if item.get('id') == role.model:
                return item.get('max_model_len')
        raise RuntimeError(f'{role.model} is not served at {role.base_url}.')
    return None


def thinking(role, environ=None):
    environ = os.environ if environ is None else environ
    value = environ.get('DUCK_LLM_THINKING', environ.get('DUCK_QWEN_THINKING'))
    if value is not None:
        return value == '1'
    return role.get('thinking', False) is True


def sampling(role):
    values = role.get('sampling', {})
    if not isinstance(values, dict):
        raise ProfileError('LLM sampling must be an object.')
    return dict(values)
