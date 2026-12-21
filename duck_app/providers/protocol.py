# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned robot-provider messages and bounded server-side HTTP calls.

This module deliberately imports no application configuration: the provider CLI
must pin its robot mode before importing the native controller.
"""
import json
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

SCHEMA = 'microduck.provider.v1'
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_JPEG_BYTES = 512 * 1024
IDENTIFIER = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
BASE_ACTIONS = frozenset({'stand', 'sit', 'chirp', 'forward', 'back', 'turn_left', 'turn_right',
                          'look_up', 'look_down', 'look_left', 'look_right', 'look_center'})


class ProviderError(RuntimeError):
    def __init__(self, status, code, message, control_result=None):
        super().__init__(message)
        self.status, self.code = status, code
        self.control_result = control_result


def identifier(value, name='identifier'):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ProviderError(400, 'invalid_request', f'Invalid {name}')
    return value


def normalize_base_url(value):
    if not isinstance(value, str) or any(ord(c) < 33 or ord(c) == 127 for c in value.strip()) or '\\' in value:
        raise ValueError('Use a full HTTP(S) robot-provider API URL ending in /v1')
    try:
        parsed = urlsplit(value.strip())
        port = parsed.port
    except ValueError:
        raise ValueError('Invalid robot-provider URL') from None
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip('/') != '/v1' or port == 0):
        raise ValueError('Use a provider URL ending in /v1, without credentials, query, or fragment')
    try:
        hostname = parsed.hostname.encode('idna').decode('ascii').lower()
    except UnicodeError:
        raise ValueError('Invalid robot-provider hostname') from None
    if ':' in hostname:
        hostname = '[' + hostname + ']'
    suffix = '' if port is None or (parsed.scheme, port) in {('http', 80), ('https', 443)} else ':' + str(port)
    return f'{parsed.scheme}://{hostname}{suffix}/v1'


def identity_body(manifest, session_id=None):
    result = {'instance_id': manifest['instance_id'], 'robot_id': manifest['robot']['id']}
    if session_id is not None:
        result['session_id'] = session_id
    return result


def verify_identity(payload, instance_id=None, robot_id=None):
    if not isinstance(payload, dict) or not isinstance(payload.get('robot'), dict):
        raise ProviderError(502, 'invalid_response', 'Provider returned an invalid identity envelope')
    actual = payload['robot'].get('id')
    if payload.get('robot_id') != actual or not isinstance(payload.get('instance_id'), str):
        raise ProviderError(502, 'invalid_response', 'Provider identity fields do not agree')
    if instance_id is not None and payload['instance_id'] != instance_id:
        raise ProviderError(409, 'identity_changed', 'Provider restarted; reconnect before continuing')
    if robot_id is not None and actual != robot_id:
        raise ProviderError(409, 'identity_changed', 'Provider robot changed; reconnect before continuing')
    return payload


def validate_manifest(value):
    verify_identity(value)
    identifier(value['instance_id'], 'provider instance')
    identifier(value['robot']['id'], 'robot ID')
    if (value.get('schema') != SCHEMA or value['robot'].get('mode') not in ('simulation', 'physical')
            or not isinstance(value['robot'].get('name'), str)
            or value.get('agent_camera_id') != 'robot' or value.get('default_camera_id') != 'robot'):
        raise ProviderError(502, 'incompatible_provider', 'Provider does not implement the Microduck robot API v1')
    caps, cameras = value.get('capabilities'), value.get('cameras')
    if not isinstance(caps, dict) or not isinstance(cameras, list) or len(cameras) > 32:
        raise ProviderError(502, 'invalid_response', 'Invalid provider capability list')
    actions = caps.get('actions')
    if (not isinstance(actions, list) or any(not isinstance(action, str) or action not in BASE_ACTIONS for action in actions)
            or caps.get('action_tickets') is not True):
        raise ProviderError(502, 'incompatible_provider', 'Unsupported provider control contract')
    seen = set()
    for camera in cameras:
        if not isinstance(camera, dict):
            raise ProviderError(502, 'invalid_response', 'Invalid camera descriptor')
        key = identifier(camera.get('id'), 'camera ID')
        if key in seen or not isinstance(camera.get('label'), str) or not camera['label'].strip():
            raise ProviderError(502, 'invalid_response', 'Invalid or repeated camera descriptor')
        seen.add(key)
        if (key == 'robot' and (camera.get('kind') != 'robot_pov' or camera.get('agent_input') is not True)
                or key != 'robot' and (camera.get('kind') != 'spectator' or camera.get('agent_input') is not False)):
            raise ProviderError(502, 'invalid_response', 'The agent camera must be robot POV')
    if 'robot' not in seen:
        raise ProviderError(502, 'invalid_response', 'Provider has no robot POV')
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError(code, 'redirect_refused', 'Robot providers must not redirect requests')


def _read(response, maximum, deadline):
    chunks, length = [], 0
    declared = response.headers.get('Content-Length')
    if declared is not None:
        try:
            if int(declared) < 0 or int(declared) > maximum:
                raise ValueError
        except ValueError:
            raise ProviderError(502, 'oversized_response', 'Provider response exceeds its size limit') from None
    while length <= maximum:
        if time.monotonic() > deadline:
            raise ProviderError(504, 'timeout', 'Provider response timed out')
        part = getattr(response, 'read1', response.read)(min(65536, maximum + 1 - length))
        if not part:
            break
        chunks.append(part)
        length += len(part)
    if length > maximum:
        raise ProviderError(502, 'oversized_response', 'Provider response exceeds its size limit')
    return b''.join(chunks)


def _request(base_url, path, api_key, method, body, timeout, maximum):
    base_url = normalize_base_url(base_url)
    if not isinstance(path, str) or not re.fullmatch(r'/[A-Za-z0-9_/-]*', path) or '//' in path or '..' in path:
        raise ValueError('Invalid provider API path')
    if not isinstance(api_key, str) or not api_key or '\r' in api_key or '\n' in api_key:
        raise ValueError('A provider API key is required')
    encoded = None if body is None else json.dumps(body, allow_nan=False, separators=(',', ':')).encode()
    if encoded is not None and len(encoded) > MAX_JSON_BYTES:
        raise ValueError('Provider request exceeds its size limit')
    request = Request(base_url + path, data=encoded, method=method,
                      headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json',
                               'Accept': 'application/json, image/jpeg'})
    deadline = time.monotonic() + timeout
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            return _read(response, maximum, deadline), response.headers, response.status
    except HTTPError as exc:
        with exc:
            raw = _read(exc, MAX_JSON_BYTES, deadline)
            headers = exc.headers
        return raw, headers, exc.code
    except (TimeoutError, OSError, URLError) as exc:
        raise ProviderError(503, 'unreachable', 'Robot provider could not be reached; no command was retried') from exc


def request_json(base_url, path, api_key, *, method='GET', body=None, timeout=8,
                 instance_id=None, robot_id=None):
    raw, headers, status = _request(base_url, path, api_key, method, body, timeout, MAX_JSON_BYTES)
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError):
        raise ProviderError(502, 'invalid_response', 'Provider did not return JSON') from None
    verify_identity(payload, instance_id, robot_id)
    if not 200 <= status < 300:
        error = payload.get('error') if isinstance(payload.get('error'), dict) else {}
        raise ProviderError(status, error.get('code', 'provider_error'),
                            error.get('message', 'Robot provider request failed'), error.get('control_result'))
    return payload


def request_image(base_url, path, api_key, *, timeout=8, instance_id=None, robot_id=None):
    raw, headers, status = _request(base_url, path, api_key, 'GET', None, timeout, MAX_JPEG_BYTES)
    if not 200 <= status < 300:
        try:
            payload = json.loads(raw)
            verify_identity(payload, instance_id, robot_id)
            error = payload.get('error') if isinstance(payload.get('error'), dict) else {}
        except (ValueError, UnicodeError):
            error = {}
        raise ProviderError(status, error.get('code', 'camera_unavailable'), error.get('message', 'Provider camera unavailable'))
    if (instance_id is not None and headers.get('X-Microduck-Instance-Id') != instance_id
            or robot_id is not None and headers.get('X-Microduck-Robot-Id') != robot_id):
        raise ProviderError(409, 'identity_changed', 'Provider camera identity changed')
    if headers.get_content_type() != 'image/jpeg' or not 4 <= len(raw) <= MAX_JPEG_BYTES or raw[:2] != b'\xff\xd8':
        raise ProviderError(502, 'invalid_frame', 'Provider returned an invalid camera frame')
    return raw, {'instance_id': headers.get('X-Microduck-Instance-Id'),
                 'robot_id': headers.get('X-Microduck-Robot-Id'),
                 'camera_id': headers.get('X-Microduck-Camera-Id'),
                 'frame_age_ms': headers.get('X-Frame-Age-Ms')}


def probe_provider(base_url, api_key, timeout=5):
    return validate_manifest(request_json(base_url, '/provider', api_key, timeout=timeout))
