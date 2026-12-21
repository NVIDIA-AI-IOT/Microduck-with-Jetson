# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller reports and short MicroDuck replies from verified outcomes."""
from ..supervised.walking_motion import TURN_TOLERANCE_DEGREES

def result_message(action, result, steps=0):
    if not result.get('stop_verified'):
        raise ValueError('Stop was not verified; check the duck before another action.')
    if action == 'stop':
        return 'Stopped. Zero velocity verified.'
    if action in {'stand', 'sit'}:
        return ('Standing' if action == 'stand' else 'Sitting') + '. Posture confirmed; zero velocity verified.'
    if not result.get('walking_policy_observed'):
        raise ValueError('Walking was not observed.')
    label = {'forward':'forward','back':'backward','turn_left':'left','turn_right':'right'}[action]
    text = f'Sent a {label} {"turn" if action.startswith("turn") else "walking"} command for {result["seconds"]:g} seconds. Zero velocity verified afterward. Travel direction was not independently verified.'
    if action in {'turn_left', 'turn_right'} and 'turn_feedback' in result:
        angle = result['turn_feedback']['heading_change_deg']
        direction = 'left' if angle > 0 else 'right'
        observed = f'Odometry estimates {abs(angle):.1f}° {direction}.' if angle else 'Odometry shows no heading change.'
        if abs(angle) < 5:
            observed += ' The duck barely turned.'
        turn = 'walking turn' if (result.get('twist') or {}).get('vx', 0) > 0 else 'turn'
        text = f'Sent a {label} {turn} command for {result["seconds"]:g} seconds. {observed} Zero velocity verified afterward.'
    if 'target_degrees' in result:
        requested = f'Requested {result["target_degrees"]:g}° {label}.'
        if 'turn_feedback' in result:
            accuracy = (f'Within {TURN_TOLERANCE_DEGREES:g}° of the target.'
                        if result['angle_target_reached']
                        else f'Outside the {TURN_TOLERANCE_DEGREES:g}° target tolerance.')
            return f'{requested} {observed} {accuracy} Zero velocity verified afterward.'
        return f'{requested} The final angle could not be verified. Zero velocity verified afterward.'
    observations = []
    movement = result.get('movement_feedback') or {}
    if movement.get('command_status') == 'limited':
        observations.append('Robotd reported a walking limit (' + ', '.join(movement['limited_by']) + ').')
    elif movement.get('command_status') == 'applied_little_progress':
        observations.append('Robotd applied the walking command. Odometry showed little travel in that direction.')
    if movement.get('little_progress') is True:
        centimeters = movement['horizontal_change_m'] * 100
        text = (f'I tried to walk {label} for {result["seconds"]:g} seconds. My position estimate changed '
                f'by about {centimeters:.1f} cm, and I made little progress near the end. I’ve stopped.')
    elif movement.get('command_status') == 'progress':
        centimeters = movement['along_command_m'] * 100
        text = (f'Ran the {label} walking command for {result["seconds"]:g} seconds. '
                f'Robot odometry estimates {centimeters:.1f} cm of {label} travel. Zero velocity verified afterward.')
    if movement.get('command_status') != 'limited' and any('joint_range' in ((sample.get('move') or {}).get('limited_by') or [])
           for sample in result.get('motion_trace', [])):
        observations.append('The robot reported joint-range limiting during the command.')
    if observations:
        text = ' '.join(observations) + ' ' + text
    if steps:
        text += f' Your {steps}-step request used an approximate duration; physical steps were not counted.'
    return text


# Keep model-free chat in the same voice as SOUL.md.
FAILED_REPLY = 'Oh, I couldn’t do that just now.'
CANCELLED_REPLY = 'Okay, I’ll leave it there.'


def motion_reply(action, result):
    """Describe an observed action without repeating measurements."""
    if action == 'follow_person':
        if result['follow'].get('target') == 'person':
            return 'There you are! I’ll tag along.'
        return 'I’m ready to follow. Step where I can see you!'
    if action == 'chirp':
        return 'A little chirp for you!'
    if action.startswith('look_'):
        direction = action.removeprefix('look_')
        if direction == 'center':
            return 'I’m looking straight ahead.'
        return f'I took a peek {"to the " if direction in ("left", "right") else ""}{direction}.'
    if result.get('stop_verified') is not True:
        return 'I couldn’t tell if I came to a stop.'
    if action == 'stop':
        return 'Okay, I stopped.'
    if result.get('proximity_stop'):
        return 'I stopped there.'
    if action == 'stand':
        return 'I’m up on my feet!'
    if action == 'sit':
        return 'I’m tucked in!'
    if result.get('skill_observed'):
        return {'roulade': 'Whee, I did a little roll!', 'kick_left': 'A little kick to the left!',
                'kick_right': 'A little kick to the right!'}.get(action, 'I did my little trick!')
    if action in {'turn_left', 'turn_right'}:
        direction = action.removeprefix('turn_')
        angle = (result.get('turn_feedback') or {}).get('heading_change_deg')
        if result.get('angle_target_reached') is False or (angle is not None and abs(angle) < 5):
            return 'I didn’t quite make that turn.'
        if angle is not None and (angle > 0) == (direction == 'left'):
            return f'A little turn to the {direction}!'
        return f'I tried a little turn to the {direction}.'
    movement = result.get('movement_feedback') or {}
    if movement.get('little_progress') or movement.get('command_status') == 'applied_little_progress':
        return 'Oops, I barely budged!'
    if movement.get('command_status') == 'progress':
        return 'I backed up a little!' if action == 'back' else 'I toddled forward!'
    return 'I tried backing up a little.' if action == 'back' else 'I gave it a little toddle.'


def scene_reply(result):
    """Summarize the most relevant verified result of a look, search or approach."""
    target = result.get('target')
    if 'arrival_verified' in result:
        if result['arrival_verified']:
            return f'There we go! I’m by the {target}.'
        return f'I’m not sure I made it to the {target}.'
    if target:
        return f'There’s the {target}!' if result.get('found') else f'Oh, I didn’t spot the {target}.'
    for view in result.get('views', [result]):
        if view.get('ok') and not view.get('truncated') and view.get('answer'):
            return view['answer'].strip()
    return 'Oh, I couldn’t get a clear peek.'
