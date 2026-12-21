# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from duck_app.agent.action_reply import result_message
from duck_app.supervised.walking_motion import movement_feedback, turn_feedback


def test_right_turn_reports_signed_rotation_across_the_yaw_wrap():
    headings_deg = [-174, 179, 173, 166]
    samples = [{'elapsed_s': tick * .1, 'odom': {'yaw': math.radians(heading)}}
               for tick, heading in enumerate(headings_deg)]
    assert turn_feedback(samples)['heading_change_deg'] == -20
    samples[-1]['elapsed_s'] += 1  # Missing odometry makes the final heading change ambiguous.
    assert turn_feedback(samples) is None


def test_reverse_reports_measured_progress_and_distinguishes_a_stall():
    samples = [{
        'elapsed_s': tick / 10,
        'odom': {'yaw': math.pi / 2, 'position': [0., 0., .12]},
        'move': {'requested': [-.1, 0., 0.], 'applied': [-.1, 0., 0.]},
    } for tick in range(20)]
    feedback = movement_feedback(samples, 'back')
    assert feedback['command_status'] == 'applied_little_progress'
    assert feedback['little_progress'] is True
    assert feedback['horizontal_change_m'] == 0.

    result = {'stop_verified': True, 'walking_policy_observed': True, 'seconds': 2,
              'movement_feedback': feedback}
    assert 'little progress' in result_message('back', result)

    for tick, sample in enumerate(samples):
        sample['odom']['position'][1] = -tick / 200
    result['movement_feedback'] = movement_feedback(samples, 'back')
    assert result['movement_feedback']['horizontal_change_m'] == .095
    assert '8.5 cm of backward travel' in result_message('back', result)
