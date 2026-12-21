# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from duck_app.supervised.live_settings import load_settings
from duck_app.transport import direct_transport


class PhysicalMotionTests(IsolatedAsyncioTestCase):
    def setUp(self):
        physical_mode = patch.multiple(direct_transport, SIMULATION=False, PHYSICAL_NAVIGATION=True)
        physical_mode.start()
        self.addCleanup(physical_mode.stop)
        self.clock = Mock(return_value=100.0)
        self.peer = AsyncMock(return_value={'accepted': True})
        settings = replace(load_settings(), execution_mode='supervised', forward_speed_mps=.1, turn_speed_radps=.25)
        self.transport = direct_transport.DirectTransport(
            '127.0.0.1', 'duck-001', lambda event: None, settings, clock=self.clock, sender=self.peer,
        )
        self.transport.receive({'kind': 'identity', 'robot': {'serial': 'duck-001', 'simulated': False}})
        self.transport.receive({'kind': 'connected'})
        self.publish_state(1)

    def publish_state(self, tick):
        self.transport.receive({
            'kind': 'telemetry', 'sampled_at': self.clock(), 'state_age_s': 0,
            'state': {'t': tick, 'policy': 'stand', 'safety': {'fallen': False, 'limp': False, 'picked_up': False}},
        })

    async def approved_walk(self, seconds=1, **options):
        session = self.transport.session
        self.transport.authorize('forward', seconds, session, **options)
        lease = await self.transport.call({'op': 'claim', 'control_session': session, 'duration_seconds': seconds})
        return lease['token']

    async def move(self, token, yaw=0):
        return await self.transport.call({'op': 'rpc', 'method': 'robot.move', 'token': token,
                                          'params': {'vx': .1, 'vy': 0, 'vyaw': yaw}})

    async def test_physical_control_rejects_a_simulated_peer_with_the_same_serial(self):
        with self.assertRaisesRegex(RuntimeError, 'identity'):
            self.transport.receive({'kind': 'identity', 'robot': {'serial': 'duck-001', 'simulated': True}})
        with self.assertRaises(RuntimeError):
            await self.approved_walk()
        self.peer.assert_not_awaited()

    async def test_stale_telemetry_blocks_motion_but_allows_operator_stop(self):
        token = await self.approved_walk()
        await self.move(token)
        self.clock.return_value += 1
        self.publish_state(1)  # A repeated robot timestamp does not refresh the observation.
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            await self.transport.call({'op': 'observe'})
        with self.assertRaises(RuntimeError):
            await self.move(token)
        await self.transport.call({'op': 'stop'})
        self.publish_state(2)
        with self.assertRaises(RuntimeError):
            await self.move(token)
        methods = [call.args[0]['method'] for call in self.peer.await_args_list]
        self.assertEqual(methods.count('robot.move'), 1)
        self.assertEqual(methods[-1], 'robot.stop')

    async def test_heartbeat_does_not_extend_the_commanded_walk_duration(self):
        token = await self.approved_walk(seconds=.4)
        await self.move(token)
        self.clock.return_value += .3
        self.publish_state(2)
        await self.transport.call({'op': 'heartbeat', 'token': token})
        self.clock.return_value += .11
        self.publish_state(3)
        with self.assertRaisesRegex(RuntimeError, 'duration ended'):
            await self.move(token)
        methods = [call.args[0]['method'] for call in self.peer.await_args_list]
        self.assertEqual(methods.count('robot.move'), 1)

    async def test_peer_uses_current_python_unless_explicitly_overridden(self):
        for override in (None, '/custom/runtime/bin/python'):
            with self.subTest(override=override):
                environment = {'DUCK_DIRECT_PYTHON': override} if override else {}
                process = Mock()
                with patch.dict(direct_transport.os.environ, environment, clear=True), \
                        patch.object(direct_transport.asyncio, 'create_subprocess_exec', AsyncMock(return_value=process)) as start, \
                        patch.object(self.transport, '_read_peer', AsyncMock()), \
                        patch.object(self.transport, '_drain_stderr', AsyncMock()):
                    await self.transport._start()
                    await self.transport.reader
                    await self.transport.stderr_reader
                self.assertEqual(start.await_args.args[0], override or direct_transport.sys.executable)
