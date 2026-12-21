# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from duck_app.supervised import controller


@pytest.mark.parametrize(('recovers', 'heartbeat_failed'), [(True, True), (True, False), (False, True)])
def test_rollover_waits_for_upright_telemetry_after_lease_ends(monkeypatch, recovers, heartbeat_failed):
    now = 0.0
    started = None
    stopped = None
    policies = {'enabled': True, 'homed': True, 'mode': 'walk', 'sitting': False}
    sent = []

    async def call(request):
        nonlocal started, stopped
        sent.append(request)
        if request.get('method') == 'robot.do':
            started = now
            publish('roulade', fallen=True)
        if request.get('method') == 'robot.stop' and started is not None:
            raise RuntimeError('Fresh authorized lease required')
        if request['op'] == 'stop':
            stopped = now
        if request.get('method') == 'robot.policies':
            return policies
        return {'accepted': True}

    duck = controller.Controller(SimpleNamespace(call=call), lambda _: None)
    duck.connected = True
    duck._claim = AsyncMock(return_value=('motion-lease', {}))
    duck.available_policy_actions = AsyncMock(return_value=['roulade'])

    def publish(policy, *, fallen):
        duck.state_at = now
        duck.state = {'policy': policy, 'safety': {'fallen': fallen, 'limp': False, 'picked_up': False},
                      'move': {'requested': [0., 0., 0.], 'applied': [0., 0., 0.]}}

    async def tick(delay):
        nonlocal now
        now += delay
        elapsed = now - started
        # Pollen can report walk before the fall flag clears.
        wobbling_after_stop = stopped is not None and now - stopped < .25
        publish('roulade' if elapsed < .1 else 'walk', fallen=not recovers or elapsed < .25 or wobbling_after_stop)
        await asyncio.sleep(0)

    async def lose_lease(lease, errors):
        if heartbeat_failed:
            errors.append(RuntimeError('Lease ended'))

    duck._keepalive = lose_lease
    monkeypatch.setattr(controller, 'SIMULATION', True)
    monkeypatch.setattr(controller, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(controller, 'asyncio', SimpleNamespace(
        sleep=tick, create_task=asyncio.create_task, gather=asyncio.gather))
    monkeypatch.setattr(controller, 'POLICY_COMPLETION_TIMEOUT_S', .7)
    publish('walk', fallen=False)

    if recovers:
        result = asyncio.run(duck.action('roulade'))
        assert result['skill_observed'] and result['upright_verified'] and result['stop_verified']
    else:
        with pytest.raises(RuntimeError, match='did not settle upright') as failure:
            asyncio.run(duck.action('roulade'))
        assert failure.value.control_result['stop_verified']
        assert 'upright_verified' not in failure.value.control_result
    assert sum(request.get('method') == 'robot.do' for request in sent) == 1
    assert sum(request['op'] == 'stop' for request in sent) == 1
