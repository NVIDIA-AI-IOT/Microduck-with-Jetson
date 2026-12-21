# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a stock gaze intent using fresh, measured servo positions."""
import math

JOINTS = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
HEAD_SETTLE_TIMEOUT_SECONDS = 5.0
HEAD_SETTLE_SECONDS = .2
# Loaded neck/pitch servos retain a few degrees of steady tracking error in HIL.
# Keep the tighter yaw/roll bounds explicit instead of calling an intent echo a
# measured pose. Compare with policy-compensated servo targets, not state.head.
HEAD_TOLERANCE_DEGREES = (4., 7., 2., 2.)
# The fully downward gaze can settle with a larger loaded pitch error.
HEAD_DOWN_PITCH_TOLERANCE_DEGREES = 8.
# The stock simulated position drive holds the loaded down pose with up to 4.2° neck deflection.
SIM_DOWN_NECK_TOLERANCE_DEGREES = 4.5
HEAD_MAX_SPEED_DEGREES_S = 5.
HEAD_MAX_SAMPLE_GAP_SECONDS = .25


def _vector(value, length, label):
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise RuntimeError(f'{label} is unavailable')
    return list(value)


class HeadSettling:
    def __init__(self, head, after, *, looking_down=False, simulated=False, require_target=True, settle_seconds=HEAD_SETTLE_SECONDS):
        self.goal = _vector([head.get(name) for name in JOINTS], 4, 'Firmware head target')
        neck, pitch, yaw, roll = HEAD_TOLERANCE_DEGREES
        if looking_down:
            pitch = HEAD_DOWN_PITCH_TOLERANCE_DEGREES
            if simulated:
                neck = SIM_DOWN_NECK_TOLERANCE_DEGREES
        self.tolerances = (neck, pitch, yaw, roll)
        self.settle_seconds = settle_seconds
        self.require_target = require_target
        self.after = after
        self.previous = None
        self.stable_since = None
        self.feedback = None

    def update(self, state, sampled_at):
        """Require a continuous settled window of new, post-command samples."""
        if sampled_at <= self.after or self.previous and sampled_at <= self.previous[0]:
            return False
        intent = _vector(state.get('head'), 4, 'Observed head intent')
        measured = _vector(state.get('joints'), 15, 'Measured head joints')[5:9]
        targets = _vector(state.get('targets'), 15, 'Compensated head targets')[5:9]
        errors = [math.degrees(m - t) for m, t in zip(measured, targets)]
        # The previous pose can itself be perfectly settled. It must never
        # satisfy the next gaze before robotd has applied that command.
        intent_matches = all(abs(a - b) <= 1e-4 for a, b in zip(intent, self.goal))
        speed = None
        if self.previous:
            gap = sampled_at - self.previous[0]
            if gap <= HEAD_MAX_SAMPLE_GAP_SECONDS:
                speed = max(abs(math.degrees(a - b)) / gap
                            for a, b in zip(measured, self.previous[1]))
        self.previous = sampled_at, measured
        close = (intent_matches and speed is not None and speed <= HEAD_MAX_SPEED_DEGREES_S
                 and (not self.require_target or all(
                     abs(e) <= tolerance for e, tolerance in zip(errors, self.tolerances))))
        self.stable_since = (sampled_at if self.stable_since is None else self.stable_since) if close else None
        stable_seconds = 0. if self.stable_since is None else sampled_at - self.stable_since
        self.feedback = {
            'source': 'robot_joint_measurements',
            'measured_rad': dict(zip(JOINTS, measured)),
            'compensated_target_rad': dict(zip(JOINTS, targets)),
            'error_deg': dict(zip(JOINTS, errors)),
            'tolerance_deg': dict(zip(JOINTS, self.tolerances)),
            'max_speed_deg_s': speed, 'settled_seconds': round(stable_seconds, 4),
            'intent_matches': intent_matches,
        }
        return close and stable_seconds >= self.settle_seconds
