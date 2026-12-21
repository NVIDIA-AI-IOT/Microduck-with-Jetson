# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import os

from .models import active_profile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MODEL_PROFILE = active_profile()
_llm = MODEL_PROFILE.role('llm')
LLM_URL = _llm.base_url if _llm else None
LLM_MODEL = _llm.model if _llm else None
# Transports where the supervised controller drives the duck over Pollen's
# WebRTC channel. Read the selection at call time, as the launcher sets it.
SUPERVISED_TRANSPORTS = frozenset({'stock_direct'})


def control_transport():
    return os.environ.get('DUCK_CONTROL_TRANSPORT', 'stock')


ROBOT_TARGET = os.environ.get('DUCK_ROBOT_TARGET', 'physical')
if ROBOT_TARGET not in {'physical', 'simulation'}:
    raise ValueError('DUCK_ROBOT_TARGET must be physical or simulation')
SIMULATION = ROBOT_TARGET == 'simulation'
PHYSICAL_NAVIGATION = (
    ROBOT_TARGET == 'physical'
    and os.environ.get('DUCK_ENABLE_HARDWARE_NAVIGATION') == '1'
    and control_transport() == 'stock_direct'
    and bool(os.environ.get('DUCK_ROBOT_SERIAL'))
)
# Operator-approved one-shot skills. robot.skills supplies the connected duck's installed subset.
SIM_POLICY_ACTIONS = ('kick_left', 'kick_right', 'roulade')
STATE_HZ = int(os.environ.get('DUCK_STATE_HZ', '10'))
if STATE_HZ not in (10, 50):
    raise ValueError('DUCK_STATE_HZ must be 10 or 50')
SIGNAL_PORT = int(os.environ.get('DUCK_SIGNAL_PORT', '8443'))
ROBOT_WEB_PORT = int(os.environ.get('DUCK_ROBOT_WEB_PORT', '8080'))
if not (1 <= SIGNAL_PORT <= 65535 and 1 <= ROBOT_WEB_PORT <= 65535):
    raise ValueError('Robot ports must be between 1 and 65535')
_HIL_RUNTIME = Path(os.environ.get('HIL_HOME') or DATA / 'jetson-runtime').expanduser()
_HERMES_ROOTS = (_HIL_RUNTIME / 'hermes-agent', Path.home() / '.hermes/hermes-agent')
HERMES_ROOT = Path(os.environ.get('DUCK_HERMES_ROOT') or next(
    (p for p in _HERMES_ROOTS if (p / 'run_agent.py').is_file()), _HERMES_ROOTS[0])).expanduser()
_HERMES_PYTHONS = (HERMES_ROOT / 'venv/bin/python3', HERMES_ROOT / '.venv/bin/python3',
                   _HIL_RUNTIME / 'planner-venv/bin/python')
HERMES_PYTHON = Path(os.environ.get('DUCK_HERMES_PYTHON') or next(
    (p for p in _HERMES_PYTHONS if p.is_file()), _HERMES_PYTHONS[0])).expanduser()

# Free memory a model call or worker needs before it starts.
MIN_AVAILABLE_MEMORY_MIB = 512


def memory():
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, rest = line.split(':', 1)
        if key in ('MemTotal', 'MemAvailable', 'SwapFree', 'SwapTotal'):
            values[key] = int(rest.split()[0]) / 1024
    return {'total_mib': round(values['MemTotal'], 1),
            'available_mib': round(values['MemAvailable'], 1),
            'swap_used_mib': round(values['SwapTotal'] - values['SwapFree'], 1)}
