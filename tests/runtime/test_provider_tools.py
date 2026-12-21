# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model cannot select actions omitted by a robot provider."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def probe(capabilities):
    source = '''
import json
from unittest.mock import patch
from duck_app.agent import robot_tools as t
with patch.object(t, 'direct_vision_enabled', return_value=True), patch.object(t, 'follow_config', return_value={'enabled':True}):
    tools=sorted(t.direct_tool_names())
try:
    t.validate_tool('robot_sequence', {'actions':[{'action':'forward'}]}, explicit_duration=True)
    rejected=False
except ValueError:
    rejected=True
print(json.dumps({'tools':tools,'actions':t.sequence_actions,'forward_rejected':rejected,
                  'directional_search':'turn_direction' in t.DIRECT_SEARCH_SCHEMA['parameters']['properties']}))
'''
    env = {**os.environ, 'DUCK_ROBOT_TARGET': 'simulation', 'DUCK_CONTROL_TRANSPORT': 'stock_direct',
           'DUCK_PROVIDER_CAPABILITIES': json.dumps(capabilities)}
    return json.loads(subprocess.check_output([sys.executable, '-c', source], cwd=ROOT, env=env))


def test_stationary_provider_cannot_offer_walking_following_or_head_sweeps():
    result = probe({'actions': ['sit', 'stand'], 'follow': False, 'approach': False})
    assert result['actions'] == ['stand', 'sit', 'stop']
    assert result['tools'] == ['inspect_scene', 'robot_clarify', 'robot_sequence', 'robot_status']
    assert result['forward_rejected']


def test_read_only_provider_preserves_the_separate_stop_endpoint():
    result = probe({'actions': []})
    assert result['tools'] == ['inspect_scene', 'robot_clarify', 'robot_sequence', 'robot_status']
    assert result['actions'] == ['stop']
    assert result['forward_rejected']


def test_supported_head_sweeps_do_not_imply_follow_or_approach():
    result = probe({'actions': ['look_left', 'look_right', 'look_center']})
    assert 'look_around' in result['tools']
    assert 'search_scene' not in result['tools']
    assert result['directional_search'] is False
    assert not {'robot_follow', 'approach_scene'} & set(result['tools'])
    assert result['forward_rejected']


def test_full_head_search_does_not_advertise_unavailable_body_turns():
    result = probe({'actions': ['look_left', 'look_right', 'look_center', 'look_down'], 'fresh_capture': True})
    assert 'search_scene' in result['tools']
    assert result['directional_search'] is False


def test_directional_search_requires_the_advertised_body_turns():
    result = probe({'actions': ['look_left', 'look_right', 'look_center', 'look_down', 'turn_left', 'turn_right'],
                    'fresh_capture': True})
    assert result['directional_search'] is True
