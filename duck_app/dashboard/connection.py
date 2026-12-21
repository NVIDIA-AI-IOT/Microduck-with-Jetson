# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe one backend's robot, display cameras, and telemetry sources.

This is discovery only. Display selection does not change the bridge or the
robot POV used by agent observations and control.
"""
from urllib.parse import parse_qs, urlsplit


SCHEMA = 'microduck.connection.v1'
SCENE_LABELS = {'perspective': 'Perspective', 'top': 'Top', 'front': 'Front', 'side': 'Side'}


def _text(value):
    return value.strip()[:128] if isinstance(value, str) and value.strip() else None


def describe_connection(robot, scene_view=None):
    identity = robot.get('robot')
    identity = identity if isinstance(identity, dict) else {}
    configured_simulation = robot.get('camera_simulation')
    observed_simulation = identity.get('simulated')
    modes = [value for value in (configured_simulation, observed_simulation) if type(value) is bool]
    mode = ('simulation' if modes[0] else 'physical') if modes and all(v == modes[0] for v in modes) else 'unknown'
    result = {
        'schema': SCHEMA,
        'robot': {
            'id': _text(identity.get('serial')) or _text(robot.get('camera_serial')),
            'name': _text(identity.get('name')) or 'Microduck',
            'mode': mode,
            'connected': robot.get('connected') is True,
        },
        'cameras': [],
        'agent_camera_id': 'robot',
        'default_camera_id': 'robot',
        'telemetry': {'url': '/api/status'},
        'viewport_url': None,
    }
    if _text(robot.get('camera_host')):
        result['cameras'].append({
            'id': 'robot', 'label': 'Robot POV', 'kind': 'robot_pov',
            'agent_input': True, 'live': robot.get('camera_live') is True,
            'transport': _text(robot.get('camera_transport')),
        })
    if mode != 'simulation' or scene_view is None:
        return result
    try:
        info = scene_view.info()
        views, url = info['views'], info['url']
        if not isinstance(views, list) or not isinstance(url, str):
            return result
        parsed = urlsplit(url)
        # Discovery advertises only the launcher's local viewer. It is never a
        # proxy or a way to supply an arbitrary stream to the agent.
        if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}
                or not parsed.port or parsed.username or parsed.password
                or not parse_qs(parsed.query).get('token')):
            return result
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return result
    seen = set()
    for view in views:
        if not isinstance(view, str) or view not in SCENE_LABELS or view in seen:
            continue
        seen.add(view)
        result['cameras'].append({
            'id': view, 'label': SCENE_LABELS[view], 'kind': 'spectator',
            'agent_input': False, 'frame_url': '/api/sim-frame',
            'select_url': '/api/sim-view',
        })
    if seen:
        result['viewport_url'] = url
    return result
