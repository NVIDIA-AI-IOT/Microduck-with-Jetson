# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate plugin tool data and configured physical capabilities, never user prose."""
import copy
import json
import math
import os
from pathlib import Path
from ..config import PHYSICAL_NAVIGATION, SIMULATION, SIM_POLICY_ACTIONS, control_transport
from ..supervised.follow import follow_config
from ..supervised.live_settings import load_settings
from .motion_units import duration_seconds, turn_degrees

# Provider discovery is bound before importing tool schemas. Missing or malformed
# capabilities fail closed; native launches without a provider retain their schema.
_PROVIDER_TEXT = os.environ.get('DUCK_PROVIDER_CAPABILITIES')
try:
    PROVIDER_CAPABILITIES = json.loads(_PROVIDER_TEXT) if _PROVIDER_TEXT is not None else None
    if PROVIDER_CAPABILITIES is not None and not isinstance(PROVIDER_CAPABILITIES, dict):
        PROVIDER_CAPABILITIES = {}
except (TypeError, ValueError):
    PROVIDER_CAPABILITIES = {}

def provider_actions():
    if PROVIDER_CAPABILITIES is None:
        return None
    actions = PROVIDER_CAPABILITIES.get('actions', [])
    return set(actions) if isinstance(actions, list) and all(isinstance(a, str) for a in actions) else set()

def provider_supports(name):
    return PROVIDER_CAPABILITIES is None or PROVIDER_CAPABILITIES.get(name) is True

def head_sweep_enabled():
    actions = provider_actions()
    return actions is None or {'look_left', 'look_right', 'look_center'} <= actions

def search_sweep_enabled():
    actions = provider_actions()
    return head_sweep_enabled() and (actions is None or 'look_down' in actions)

def body_search_enabled():
    actions = provider_actions()
    return actions is None or {'turn_left', 'turn_right'} <= actions

SCHEMAS=json.loads((Path(__file__).resolve().parents[2]/'plugins/microduck/tools.json').read_text(encoding='utf-8'))
ACTIONS=set(SCHEMAS['robot_action']['parameters']['properties']['action']['enum'])
POSTURE_TOOLS = {'robot_stand': 'stand', 'robot_sit': 'sit'}
DIRECT_SCHEMAS = json.loads(
    (Path(__file__).resolve().parents[2] / 'plugins/microduck/direct-tools.json').read_text(encoding='utf-8'))
LOOK_DIRECTIONS = set(DIRECT_SCHEMAS['robot_look']['parameters']['properties']['direction']['enum'])
CAMERA_CHAIN_ACTIONS = {'stand', 'sit', 'forward', 'back', 'turn_left', 'turn_right'} | {
    'look_' + direction for direction in LOOK_DIRECTIONS
}
sequence = DIRECT_SCHEMAS['robot_sequence']
sequence_step_fields = sequence['parameters']['properties']['actions']['items']['properties']
sequence_actions = sequence_step_fields['action']['enum']
if SIMULATION and provider_supports('policy_actions'):
    sequence_actions.extend(SIM_POLICY_ACTIONS)
if provider_actions() is not None:
    # Stop uses the mandatory, separate provider /stop endpoint rather than
    # a motion ticket. Keep it available even on a stationary provider.
    sequence_actions[:] = [action for action in sequence_actions if action == 'stop' or action in provider_actions()]
if (SIMULATION or PHYSICAL_NAVIGATION) and provider_supports('angle_turns'):
    sequence_step_fields['angle_text'] = {'type': 'string', 'minLength': 1, 'maxLength': 80,
        'description': ('Optional turn magnitude with units, such as "45 degrees" (0 < angle <= 180). '
                        'Use only with a specified direction and omit duration_text. '
                        'Leave it out for a plain left or right turn.')}
    sequence_step_fields['action']['description'] = (
        'Use turn_left or turn_right alone for a default turn. Available one-shot skills '
        'run as a single untimed step.')
sequence['parameters']['properties']['continue_after'] = {'type': 'boolean',
    'description': ('Set true when the request also asks what the camera sees. '
                    'After the requested movements, call inspect_scene with the question. Otherwise omit.')}
SEQUENCE_ACTIONS = set(sequence_actions)
DIRECT_INSPECT_SCHEMA = {
    'name': 'inspect_scene',
    'description': 'Answer one visual question from a fresh frame of the current head-camera view. The duck stays still.',
    'parameters': {'type': 'object', 'properties': {'question': {'type': 'string', 'minLength': 1, 'maxLength': 320}},
                   'required': ['question'], 'additionalProperties': False},
}


DIRECT_LOOK_AROUND_SCHEMA = {
    'name': 'look_around',
    'description': 'Describe the surroundings from three head-camera views while standing still. For a named destination use approach_scene.',
    'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False},
}


DIRECT_SEARCH_SCHEMA = {
    'name': 'search_scene',
    'description': 'Find the named object with the head camera. For a general survey, use look_around.',
    'parameters': {'type': 'object', 'properties': {'target': {'type': 'string', 'minLength': 1, 'maxLength': 96,
        'description': 'Visual description of the named object to find.'}},
                   'required': ['target'], 'additionalProperties': False},
}


DIRECT_APPROACH_SCHEMA = {
    'name': 'approach_scene',
    'description': ('Find the named object, walk toward it, and stop nearby. Use one approach_scene call even when '
                    'asked to look around first and then go to the object. This tool checks the camera and ToF as it walks.'),
    'parameters': {'type': 'object', 'properties': {'target': {'type': 'string', 'minLength': 1, 'maxLength': 96}},
                   'required': ['target'], 'additionalProperties': False},
}


def sequence_for_robot(schema, policy_actions):
    """Limit this turn's enum to approved skills discovered on the connected robot."""
    if policy_actions is None:
        return schema
    schema = copy.deepcopy(schema)
    action = schema['parameters']['properties']['actions']['items']['properties']['action']
    action['enum'] = [name for name in action['enum'] if name not in SIM_POLICY_ACTIONS or name in policy_actions]
    return schema


def direct_vision_enabled():
    """Direct mode offers camera questions only when the model profile has a vlm role."""
    # Coordinated control deliberately has no camera tools; only stock_direct offers them.
    if not provider_supports('fresh_capture'):
        return False
    if (control_transport() != 'stock_direct'
            or os.environ.get('DUCK_PLANNER_PROFILE') == 'compact'):
        return False
    from ..models import ProfileError, active_profile
    try:
        return active_profile().role('vlm') is not None
    except (ProfileError, OSError):
        return False


if SIMULATION and direct_vision_enabled():
    if search_sweep_enabled() and body_search_enabled():
        DIRECT_SEARCH_SCHEMA['parameters']['properties']['turn_direction'] = {
            'type': 'string', 'enum': ['left', 'right'],
            'description': 'Use only when asked to turn the body until the named target is visible.'}
        DIRECT_SEARCH_SCHEMA['description'] += (
            ' A requested turn_direction rotates the body during the search.')
    if head_sweep_enabled():
        sequence_actions.append('look_around')
    if search_sweep_enabled():
        sequence_actions.append('search_scene')
        sequence_step_fields['target'] = DIRECT_SEARCH_SCHEMA['parameters']['properties']['target']
    if head_sweep_enabled():
        sequence_step_fields['action']['description'] = (sequence_step_fields['action'].get('description', '')
            + ' An available camera sweep can be the final step after movement.').strip()


def direct_tool_names():
    names = {'robot_status', 'robot_clarify'}
    if sequence_actions:
        names.add('robot_sequence')
    if follow_config() and provider_supports('follow'):
        names.add('robot_follow')
    if direct_vision_enabled():
        names.add('inspect_scene')
        if head_sweep_enabled():
            names.add('look_around')
        if search_sweep_enabled():
            names.add('search_scene')
        if follow_config() and provider_supports('approach'):
            # Approach hands the target to Pollen's follower.
            names.add('approach_scene')
    return names


def validate_direct_inspect(args):
    if (not isinstance(args, dict) or set(args) != {'question'} or not isinstance(args['question'], str)
            or not args['question'].strip() or len(args['question'].strip().encode()) > 320):
        raise ValueError('inspect_scene takes one visual question of at most 320 bytes')
    return {'question': args['question'].strip()}


def validate_direct_search(args, *, approach=False):
    fields = DIRECT_APPROACH_SCHEMA if approach else DIRECT_SEARCH_SCHEMA
    if not isinstance(args, dict) or set(args) - fields['parameters']['properties'].keys():
        raise ValueError('Unexpected search arguments')
    target = args.get('target', '')
    if not isinstance(target, str) or len(target.encode()) > 96:
        raise ValueError('Search target must be text of at most 96 bytes')
    target = target.strip()
    if approach and not target:
        raise ValueError('An approach requires a target')
    if 'turn_direction' in args and (not target or args['turn_direction'] not in ('left', 'right')):
        raise ValueError('A directional search requires a target and a left or right turn')
    return target or None


def tof_evidence(snapshot):
    """Summarize validated stock ranges without treating missing returns as clearance."""
    if not isinstance(snapshot, dict) or snapshot.get('available') is not True:
        return {'available': False, 'reason': (snapshot or {}).get('error', 'ToF unavailable')
                if isinstance(snapshot, dict) else 'ToF unavailable'}
    zones = snapshot['zones']
    ranges = [zone['distance_m'] for zone in zones if zone['kind'] == 'range']
    center = [zones[i]['distance_m'] for i in (27, 28, 35, 36) if zones[i]['kind'] == 'range']
    return {'available': True, 'sensor': snapshot['sensor'],
            'nearest_distance_cm': round(min(ranges) * 100, 1) if ranges else None,
            'center_distance_cm': round(min(center) * 100, 1) if center else None,
            'valid_zones': len(ranges), 'total_zones': len(zones),
            'center_valid_zones': len(center),
            'receive_age_s': snapshot['receive_age_s'],
            'sensor_age_verified': False, 'usable_for_motion': False}


def agent_tool_result(name, result):
    """Expose selected status evidence with explicit units; keep raw audits separate."""
    if name != 'robot_status' or not isinstance(result, dict) or result.get('ok') is not True:
        return result

    def section(parent, key):
        value = parent.get(key)
        return value if isinstance(value, dict) else {}

    health = section(result, 'health')
    state = section(result, 'state')
    safety = section(state, 'safety')
    settings = section(result, 'settings')
    odometry = section(result, 'odometry')
    pose = section(odometry, 'pose')
    position, yaw, age = pose.get('position'), pose.get('yaw'), odometry.get('age_s')
    has_odometry = (isinstance(position, list) and len(position) == 3
                    and all(type(value) in (int, float) and math.isfinite(value)
                            for value in [*position, yaw, age]) and 0 <= age <= .6)
    follow = section(result, 'follow')
    follow_activity = {'off': 'Following is off.',
                       'searching': 'Still looking. I have not found anyone to follow yet.'}.get(follow.get('status'))
    if follow.get('status') == 'tracking' and follow.get('target') in ('person', 'duck'):
        follow_activity = f"Currently following a {follow['target']}."
    policy = state.get('policy')
    posture = {'stand': 'standing', 'walk': 'standing', 'sit': 'sitting'}.get(policy, policy) if isinstance(policy, str) else None
    if safety.get('fallen') is True:
        posture = 'fallen'
    return copy.deepcopy({
        'ok': True,
        **({'follow_activity': follow_activity} if follow_activity else {}),
        'battery_percent': section(health, 'battery').get('percent'),
        'posture': posture,
        'movement_ready': result.get('movement_ready'),
        'movement_blocked_reason': result.get('movement_blocked_reason'),
        'healthy': health.get('healthy'),
        'cpu_temperature_c': health.get('cpu_temp_c'),
        'hottest_motor_temperature_c': section(health, 'motors').get('max_c'),
        'control_loop_hz': section(health, 'control_loop').get('achieved_hz'),
        'safety': {key: safety.get(key) for key in ('fallen', 'limp', 'picked_up')},
        'settings': {key: settings.get(key) for key in (
            'default_motion_seconds', 'default_turn_seconds', 'max_motion_seconds', 'seconds_per_step',
            'forward_speed_mps', 'reverse_speed_mps', 'turn_speed_radps')},
        **({'tof': tof_evidence(result['tof'])} if 'tof' in result else {}),
        **({'odometry': {
            'position_m': [round(value, 4) for value in position],
            'yaw_deg': round(math.degrees(math.remainder(yaw, math.tau)), 2),
            'age_s': round(age, 3), 'reference': 'local odometry estimate',
        } if has_odometry else {'available': False}} if 'odometry' in result else {}),
    })


def validate_tool(name, args, settings=None, *, explicit_duration=False):
    """Validate data and capabilities only. Intent belongs to the Hermes agent."""
    if name in DIRECT_SCHEMAS:
        if not explicit_duration or not isinstance(args, dict):
            raise ValueError('This tool requires direct control arguments')
        if name == 'robot_follow':
            if follow_config() is None or not provider_supports('follow'):
                raise ValueError('Chat follow controls are unavailable for this robot connection')
            if set(args) != {'enabled'} or type(args['enabled']) is not bool:
                raise ValueError('Choose whether to enable or disable following')
            return {'action': 'follow_person' if args['enabled'] else 'stop'}
        if name == 'robot_look':
            if set(args) != {'direction'} or not isinstance(args['direction'], str) or args['direction'] not in LOOK_DIRECTIONS:
                raise ValueError('Choose a supported head direction')
            action = 'look_' + args['direction']
            if provider_actions() is not None and action not in provider_actions():
                raise ValueError('This head action is unavailable for the connected provider')
            return {'action': action}
        if name == 'robot_clarify':
            spec = DIRECT_SCHEMAS[name]['parameters']
            if (set(args) - spec['properties'].keys() or set(spec['required']) - args.keys()
                    or not isinstance(args.get('question'), str) or not 1 <= len(args['question'].strip()) <= 300):
                raise ValueError('A clarification requires one question')
            if 'pending_duration_text' in args:
                duration_seconds(args['pending_duration_text'])
            return {'clarification': args['question'].strip(),
                    'pending_duration_text': args.get('pending_duration_text', '')}
        continuation = args.get('continue_after', False)
        allowed_fields = DIRECT_SCHEMAS[name]['parameters']['properties']
        if set(args) - allowed_fields.keys() or type(continuation) is not bool:
            raise ValueError('Invalid sequence options')
        if not isinstance(args.get('actions'), list) or not 1 <= len(args['actions']) <= 4:
            raise ValueError('A sequence requires 1 to 4 ordered actions')
        actions = args['actions']
        sweep = actions[-1]
        if isinstance(sweep, dict) and sweep.get('action') in ('search_scene', 'look_around'):
            if (sweep['action'] not in sequence_actions or not direct_vision_enabled() or len(actions) < 2
                    or set(sweep) - {'action', 'target'}):
                raise ValueError('A camera sweep must follow a movement and have an available camera')
            if sweep['action'] == 'look_around' and 'target' in sweep:
                raise ValueError('look_around takes no arguments')
            target = validate_direct_search({k: v for k, v in sweep.items() if k != 'action'})
            if any(not isinstance(step, dict) or not isinstance(step.get('action'), str)
                   or step['action'] not in CAMERA_CHAIN_ACTIONS for step in actions[:-1]):
                raise ValueError('Only posture, walking, turning or head steps may precede a sweep')
            prefix = validate_tool(name, {'actions': actions[:-1]}, settings, explicit_duration=True)
            return {'actions': [*prefix['actions'], {'action': 'search_scene', 'target': target}]}
        if any(not isinstance(step, dict) or set(step) - {'action', 'duration_text', 'angle_text'}
               or not isinstance(step.get('action'), str) or step['action'] not in SEQUENCE_ACTIONS
               for step in actions):
            raise ValueError('Invalid sequence action')
        steps, seen = [], set()
        for step in actions:
            action = step['action']
            if action in ('look_around', 'search_scene'):
                raise ValueError('A sweep must be the final step')
            if action in SIM_POLICY_ACTIONS and (not SIMULATION or len(actions) != 1 or 'duration_text' in step):
                raise ValueError('Simulator policies run once, alone and without a duration')
            if action == 'stop' and len(actions) != 1:
                raise ValueError('Stop must be the only step in its request')
            if 'angle_text' in step:
                if ('angle_text' not in sequence_step_fields
                        or action not in {'turn_left', 'turn_right'} or 'duration_text' in step):
                    raise ValueError('Angle targets require a supported turn without a duration')
                limit = (settings or load_settings()).angle_turn_limit
                if limit is None:
                    raise ValueError('An operator movement time limit is required for an angle turn')
                validated = {'action': action, 'seconds': float(limit), 'target_degrees': turn_degrees(step['angle_text'])}
            elif action in {'forward', 'back', 'turn_left', 'turn_right'}:
                seconds = duration_seconds(step['duration_text']) if 'duration_text' in step else None
                seconds = (settings or load_settings()).duration(seconds=seconds, turn=action in {'turn_left', 'turn_right'})
                validated = {'action': action, 'seconds': seconds}
            else:
                if 'duration_text' in step:
                    raise ValueError(f'{action} does not take a duration')
                validated = {'action': action}
            key = (action, validated.get('seconds'), validated.get('target_degrees'))
            if key in seen:
                raise ValueError('Repeated sequence steps are not permitted')
            seen.add(key)
            steps.append(validated)
        if continuation and any(step['action'] not in CAMERA_CHAIN_ACTIONS for step in steps):
            raise ValueError('A camera chain accepts posture, walking, turning, or head steps')
        return {'actions': steps, **({'continue_after': True} if continuation else {})}
    if name in POSTURE_TOOLS:
        if not explicit_duration or not isinstance(args, dict) or args:
            raise ValueError('Direct posture tools take no arguments')
        return {'action': POSTURE_TOOLS[name]}
    if name not in SCHEMAS or not isinstance(args, dict):
        raise ValueError('Unknown tool or invalid arguments')
    spec = SCHEMAS[name]['parameters']
    if set(args) - set(spec['properties']) or set(spec['required']) - set(args):
        raise ValueError('Unexpected or missing tool arguments')
    if name == 'robot_action':
        if explicit_duration and 'steps' in args:
            raise ValueError('This movement tool requires seconds; step counts are not a tool argument')
        if not isinstance(args['action'],str) or args['action'] not in ACTIONS:
            raise ValueError('Unsupported action')
        if explicit_duration and args['action'] in {'stand', 'sit'}:
            raise ValueError('Use robot_stand or robot_sit for posture; those tools take no arguments')
        if args['action'] in {'stand', 'sit', 'stop'}:
            if explicit_duration and (args.get('seconds') is None or
                    type(args.get('seconds')) in (int, float) and args['seconds'] == 0):
                args = {k: v for k, v in args.items() if k != 'seconds'}
            if set(args) != {'action'}:
                raise ValueError('Posture and stop actions do not take a duration or step count')
            return args.copy()
        settings = settings or load_settings()
        if explicit_duration and args.get('seconds') is None and args.get('steps') is None:
            raise ValueError('Hermes omitted the movement duration. Nothing was proposed or executed; send a new request with a duration.')
        return {**args, 'seconds': settings.duration(seconds=args.get('seconds'), steps=args.get('steps'))}
    for key, value in args.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be nonempty text')
    return args.copy()
