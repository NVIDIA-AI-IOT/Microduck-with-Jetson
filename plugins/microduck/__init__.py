# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard Hermes plugin entry point; no direct hardware connection or credentials."""
import copy
import json
import os
from pathlib import Path

SCHEMAS=json.loads((Path(__file__).parent/'tools.json').read_text(encoding='utf-8'))
DIRECT_SCHEMAS = json.loads((Path(__file__).parent / 'direct-tools.json').read_text(encoding='utf-8'))


def dispatch(name,args):
    try:
        from duck_app.agent.hermes_channel import invoke
    except ModuleNotFoundError:
        return json.dumps({'ok':False,'error':'Start this plugin through the MicroDuck dashboard host; its robot transport is not connected.'})
    return invoke(name,args)


def register(ctx):
    plugin = Path(__file__).resolve().parent
    # prepare_profile marks its generated plugin copies. Checked-in skills
    # have one source at the repository root; runtime copies remain plugin-local.
    skill_root = plugin / 'skills' if (plugin / '.packaged-skills').is_file() else plugin.parents[1] / 'skills'
    direct = os.environ.get('DUCK_CONTROL_TRANSPORT') == 'stock_direct'
    schemas = {'robot_status': SCHEMAS['robot_status'],
               'robot_sequence': DIRECT_SCHEMAS['robot_sequence'],
               'robot_clarify': DIRECT_SCHEMAS['robot_clarify']} if direct else SCHEMAS
    if direct:
        try:
            from duck_app.agent.robot_tools import (
                DIRECT_APPROACH_SCHEMA, DIRECT_INSPECT_SCHEMA, DIRECT_LOOK_AROUND_SCHEMA, DIRECT_SEARCH_SCHEMA,
                DIRECT_SCHEMAS as runtime_schemas, direct_tool_names, direct_vision_enabled)
        except ModuleNotFoundError:
            direct_vision_enabled = lambda: False
        else:
            schemas['robot_sequence'] = runtime_schemas['robot_sequence']
            if 'robot_follow' in direct_tool_names():
                schemas['robot_follow'] = runtime_schemas['robot_follow']
        if direct_vision_enabled():
            schemas = {**schemas, 'inspect_scene': DIRECT_INSPECT_SCHEMA, 'look_around': DIRECT_LOOK_AROUND_SCHEMA,
                       'search_scene': DIRECT_SEARCH_SCHEMA}
            if 'approach_scene' in direct_tool_names():
                schemas['approach_scene'] = DIRECT_APPROACH_SCHEMA
        else:
            sequence = copy.deepcopy(schemas['robot_sequence'])
            sequence['parameters']['properties'].pop('continue_after', None)
            schemas['robot_sequence'] = sequence
    if direct and 'direct_tool_names' in locals():
        allowed = direct_tool_names()
        schemas = {name: schema for name, schema in schemas.items() if name in allowed}
    for name,schema in schemas.items():
        if direct and name == 'robot_status':
            schema = copy.deepcopy(schema)
            schema['description'] = (
                'Read current health, posture, control readiness, battery, ToF ranges (cm), and local odometry '
                '(position in meters and yaw in degrees). For "Are you following anyone?", read this tool. '
                'follow_activity reports who is being followed, whether you are searching, or whether following is off. '
                'Read once per status question. Check movement_ready '
                'and movement_blocked_reason for motion readiness.')
        ctx.register_tool(name=name,toolset='microduck',schema=schema,
                          handler=lambda args,_name=name,**kw:dispatch(_name,args))
    skill = 'operate-supervised' if direct else 'operate'
    ctx.register_skill('operate', skill_root / skill / 'SKILL.md')
