# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator-owned control settings for simulated and physical robots.

The agent can read these settings, but cannot change them. Durations are an
operating envelope, not a calibrated count of physical steps.
"""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class LiveSettings:
    execution_mode: str
    battery_min_percent: float
    cpu_max_c: float
    motor_max_c: float
    default_motion_seconds: float
    max_motion_seconds: float | None
    forward_speed_mps: float
    reverse_speed_mps: float
    turn_speed_radps: float
    seconds_per_step: float | None
    health_poll_seconds: float
    lease_ttl_seconds: float
    lease_preparation_seconds: float
    drive_stop_grace_seconds: float
    agent_max_iterations: int
    agent_timeout_seconds: float
    agent_max_tokens: int
    history_max_turns: int
    sim_turn_forward_speed_mps: float | None = None
    max_angle_turn_seconds: float | None = None
    default_turn_seconds: float | None = None
    # Direct-control safety envelope, shared by the application's approval
    # checks and the peer that enforces them. Defaults keep older robot-side
    # settings files valid.
    telemetry_max_age_seconds: float = 0.6
    approval_heartbeat_seconds: float = 0.6
    approval_expiry_grace_seconds: float = 4.0

    def __post_init__(self):
        if self.execution_mode not in {'preview', 'supervised', 'live'}:
            raise ValueError('execution_mode must be preview, supervised or live')
        for key, value in asdict(self).items():
            if key == 'execution_mode':
                continue
            if key in {'seconds_per_step', 'max_motion_seconds', 'sim_turn_forward_speed_mps',
                       'max_angle_turn_seconds', 'default_turn_seconds'} and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be a finite positive number')
        for key in ('agent_max_iterations', 'agent_max_tokens', 'history_max_turns'):
            if type(getattr(self, key)) is not int:
                raise ValueError(f'{key} must be an integer')
        if self.battery_min_percent > 100:
            raise ValueError('Battery threshold must be a percentage')
        defaults = (self.default_motion_seconds, self.default_turn_seconds)
        if self.max_motion_seconds is not None and any(
                seconds is not None and seconds > self.max_motion_seconds for seconds in defaults):
            raise ValueError('Default movement exceeds the configured maximum')

    def public(self):
        return asdict(self)

    @property
    def angle_turn_limit(self):
        return self.max_angle_turn_seconds if self.max_angle_turn_seconds is not None else self.max_motion_seconds

    def duration(self, *, seconds=None, steps=None, angle_turn=False, turn=False):
        if seconds is not None and steps is not None:
            raise ValueError('Specify seconds or calibrated steps, not both')
        if steps is not None:
            if type(steps) is not int or steps <= 0:
                raise ValueError('Step count must be a positive integer')
            if self.seconds_per_step is None:
                raise ValueError('Step timing is not calibrated. Use timed motion; do not claim counted steps.')
            seconds = steps * self.seconds_per_step
        if seconds is None:
            seconds = (self.default_turn_seconds if turn and self.default_turn_seconds is not None
                       else self.default_motion_seconds)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Duration must be finite and positive')
        limit = self.angle_turn_limit if angle_turn else self.max_motion_seconds
        if limit is not None and seconds > limit:
            raise ValueError(f'Duration exceeds the operator limit of {limit:g} seconds')
        return float(seconds)


def load_settings(path=None):
    if path is None:
        path = os.environ.get('DUCK_LIVE_SETTINGS')
    if path is None:
        local = Path(__file__).resolve().parents[2] / 'config/live-control.json'
        path = local if local.is_file() else Path('/etc/hermes-control/live-control.json')
    return LiveSettings(**json.loads(Path(path).read_text(encoding='utf-8')))
