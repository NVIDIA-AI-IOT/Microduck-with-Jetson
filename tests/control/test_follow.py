# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the bridge's follow lifecycle with just the Pollen peer replaced."""
import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import tomllib
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import pytest

from duck_app.supervised.follow import set_follow
from duck_app.supervised.live_settings import load_settings
from duck_app.transport.direct_bridge import DirectBridge


class FollowTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = Path(temp.name) / 'robotd.toml'
        self.config.write_text('[idle]\nenabled = false\n')
        bridge = self.bridge = DirectBridge.__new__(DirectBridge)
        bridge.loop = asyncio.get_running_loop()
        bridge.closed = False
        bridge.command_lock = threading.Lock()
        bridge.command_epoch = 0
        bridge.viewer_at = time.monotonic()
        config_lookup = patch('duck_app.transport.direct_bridge.follow_config', return_value=self.config)
        config_lookup.start()
        self.addCleanup(config_lookup.stop)
        bridge.follow_session = bridge.follow_stop = None
        bridge.settings = replace(load_settings(), execution_mode='supervised')
        bridge.transport = SimpleNamespace(session='sim-session', invalidate=Mock())
        bridge.controller = SimpleNamespace(
            connected=True, active=False, generation=0, state={'policy': 'walk'}, state_at=time.monotonic(),
            check=Mock(return_value={'policy': 'walk'}), action=AsyncMock(return_value={'stop_verified': True}))
        bridge._event = Mock()
        self.tasks = []

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def follow_on_disk(self):
        return tomllib.loads(self.config.read_text()).get('follow', {}).get('enabled', False)

    def simulate_robot(self, *, camera='looking at 8 Hz', publish_enabled=True):
        async def publish():
            while True:
                state = {'policy': 'walk'}
                if publish_enabled and self.follow_on_disk():
                    state['follow'] = {'camera': camera, 'target': 'person'}
                self.bridge.controller.state = state
                self.bridge.controller.state_at = time.monotonic()
                await asyncio.sleep(.01)

        self.tasks.append(asyncio.create_task(publish()))

    async def start_follow(self):
        return await self.bridge._authorized('follow_person', None, {'control_session': 'sim-session'}, 0)

    async def test_dashboard_disconnect_disables_follow_and_stops(self):
        self.simulate_robot()
        started = await self.start_follow()
        self.assertTrue(started['follow']['enabled'])
        self.assertTrue(self.follow_on_disk())
        self.bridge.viewer_at -= 5
        self.tasks.append(asyncio.create_task(self.bridge._watch_viewer()))
        await asyncio.sleep(0)
        stopped = await asyncio.wait_for(asyncio.wrap_future(self.bridge.follow_stop), 2)
        self.assertEqual(stopped, {'follow': {'enabled': False}, 'stop_verified': True})
        self.assertFalse(self.follow_on_disk())
        self.bridge.controller.action.assert_awaited_once_with('stop')
        self.bridge._event.assert_not_called()

    async def test_failed_detector_rolls_back_follow_and_stops(self):
        self.simulate_robot(camera='looking at 2 Hz; not running: person detector missing')
        with self.assertRaisesRegex(RuntimeError, 'person detector missing'):
            await self.start_follow()
        self.assertFalse(self.follow_on_disk())
        self.assertIsNone(self.bridge.follow_session)
        self.bridge.controller.action.assert_awaited_once_with('stop')

    async def test_stop_before_first_on_sample_waits_and_coalesces(self):
        set_follow(self.config, True)
        self.simulate_robot(publish_enabled=False)
        since = time.monotonic()
        first = self.bridge.begin('stop')
        self.assertIs(first, self.bridge.begin('stop'))
        self.assertTrue((await asyncio.wait_for(asyncio.wrap_future(first), 2.5))['stop_verified'])
        self.assertGreaterEqual(time.monotonic() - since, 1.5)
        self.assertFalse(self.follow_on_disk())
        self.bridge.transport.invalidate.assert_called_once()
        self.bridge.controller.action.assert_awaited_once_with('stop')


@pytest.mark.parametrize("native_hil", [False, True], ids=["container", "jetson-hil"])
def test_object_stream_sends_one_upright_detection_and_restores_media_socket(native_hil):
    import json
    import socket

    from duck_app.supervised.follow import detection_packet, object_detection_stream

    with TemporaryDirectory(dir='/tmp') as folder:
        tmp_path = Path(folder)
        config = tmp_path / 'robotd.toml'
        robotd_runtime = tmp_path if native_hil else Path('/runtime')
        frame_socket = robotd_runtime / 'frame.sock'
        config.write_text(f'[follow]\nenabled = false\nsocket = "{frame_socket}"\n')
        image = {'width': 360, 'height': 640, 'raw_width': 640, 'raw_height': 360, 'rotation': 90,
                 'intrinsics': {'source': 'sim', 'width': 640, 'height': 360, 'fx': 400, 'fy': 400,
                                'cx': 320, 'cy': 180}}
        packet = detection_packet({'bbox': [.25, .25, .75, .75]}, image, .2)
        with object_detection_stream(config, image, track_head=False if native_hil else None) as publish:
            active = tomllib.loads(config.read_text())['follow']
            assert active.get('head', True) is (not native_hil)
            remote = Path(tomllib.loads(config.read_text())['follow']['socket'])
            with socket.socket(socket.AF_UNIX) as peer:
                peer.settimeout(2)
                peer.connect(str(remote if native_hil else tmp_path / remote.relative_to(robotd_runtime)))
                peer.sendall(b'{"jsonrpc":"2.0","id":7,"method":"media.detect"}\n')
                with peer.makefile('rb') as stream:
                    assert json.loads(stream.readline())['id'] == 7
                    publish(packet, time.monotonic())
                    event = json.loads(stream.readline())
                    assert event['method'] == 'media.detected'
                    assert event['params']['objects'] == [
                        {'label': 'person', 'score': 1., 'box_px': [90, 160, 270, 480],
                         'ray': [0., 0.], 'foot_ray': [0., .4], 'clipped': False}]
                    assert json.loads(stream.readline())['params']['objects'] == []
        restored = tomllib.loads(config.read_text())['follow']
        assert restored['socket'] == str(frame_socket) and not restored['enabled']
        assert restored.get('head', True) is True


class FakeDuck:
    """A duck whose robotd.toml lives in memory and whose SSH tunnel is the local socket itself."""

    def __init__(self, text=''):
        from duck_app.supervised.follow import DuckConfig
        self.duck = DuckConfig('microduck@192.0.2.5')
        self.text = text
        self.duck.read_text = lambda: self.text
        self.duck.write_text = self.write
        self.duck.forward = self.forward
        self.forwarded = []

    def write(self, text):
        self.text = text

    def forward(self, local):
        from contextlib import contextmanager

        @contextmanager
        def tunnel():
            self.forwarded.append(str(local))
            yield str(local)
        return tunnel()


def test_duck_follow_streams_through_the_tunnel_and_restores_mediads_socket():
    import json
    import socket

    from duck_app.supervised.follow import detection_packet, object_detection_stream

    fake = FakeDuck('[pad]\nexpo = 0.3\n')
    image = {'width': 360, 'height': 640, 'raw_width': 640, 'raw_height': 360, 'rotation': 90,
             'intrinsics': {'source': 'sim', 'width': 640, 'height': 360, 'fx': 400, 'fy': 400, 'cx': 320, 'cy': 180}}
    with object_detection_stream(fake.duck, image, track_head=False) as publish:
        active = tomllib.loads(fake.text)['follow']
        assert active == {'enabled': False, 'target': 'person', 'head': False, 'socket': fake.forwarded[0]}
        with socket.socket(socket.AF_UNIX) as robotd:
            robotd.settimeout(2)
            robotd.connect(active['socket'])
            robotd.sendall(b'{"jsonrpc":"2.0","id":1,"method":"media.detect"}\n')
            with robotd.makefile('rb') as stream:
                assert json.loads(stream.readline())['id'] == 1
                publish(detection_packet({'bbox': [.25, .25, .75, .75]}, image, .2), time.monotonic())
                assert json.loads(stream.readline())['params']['objects'][0]['label'] == 'person'
    settings = tomllib.loads(fake.text)
    assert settings['pad'] == {'expo': .3}
    assert settings['follow'] == {'enabled': False, 'target': 'person', 'head': True, 'socket': '/run/mediad/media.sock'}


def test_duck_follow_switch_leaves_robotds_socket_default():
    fake = FakeDuck()
    assert set_follow(fake.duck, True) is False
    assert tomllib.loads(fake.text)['follow'] == {'enabled': True, 'target': 'person'}


def test_duck_config_edits_robotd_settings_with_noninteractive_sudo(monkeypatch):
    import subprocess

    from duck_app.supervised.follow import DuckConfig

    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs.get('input')))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(subprocess, 'run', run)
    duck = DuckConfig('microduck@192.0.2.5')
    assert duck.read_text() == ''
    duck.write_text('[follow]\nenabled = true\n')
    for argv, _ in calls:
        assert 'BatchMode=yes' in argv and argv[-2] == 'microduck@192.0.2.5'
        assert argv[-1].startswith('sudo -n ') and '/var/lib/robot/robotd.toml' in argv[-1]
    assert calls[1][1] == '[follow]\nenabled = true\n'
    with pytest.raises(ValueError):
        DuckConfig('-oProxyCommand=true')


def test_duck_tunnel_failure_is_reported_and_cleaned_up(monkeypatch):
    import subprocess

    from duck_app.supervised.follow import DuckConfig

    commands = []

    def run(argv, **kwargs):
        commands.append(argv[-1])
        return SimpleNamespace(returncode=1, stdout='', stderr='')
    tunnel = Mock(poll=Mock(return_value=255))
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(subprocess, 'Popen', Mock(return_value=tunnel))
    with pytest.raises(RuntimeError, match='forward'):
        with DuckConfig('microduck@192.0.2.5').forward(Path('/tmp/detect.sock')):
            pass
    tunnel.terminate.assert_called_once()
    assert commands[-1].startswith('rm -f /tmp/duck-app-targets-')


def test_physical_follow_needs_hardware_navigation_and_an_ssh_destination(monkeypatch):
    from duck_app.supervised import follow

    monkeypatch.delenv('DUCK_SIM_RUNTIME', raising=False)
    monkeypatch.setenv('DUCK_ROBOT_SSH', 'microduck@192.0.2.5')
    monkeypatch.setattr(follow, 'SIMULATION', False)
    monkeypatch.setattr(follow, 'PHYSICAL_NAVIGATION', False)
    assert follow.follow_config() is None
    monkeypatch.setattr(follow, 'PHYSICAL_NAVIGATION', True)
    assert follow.follow_config().destination == 'microduck@192.0.2.5'
    monkeypatch.delenv('DUCK_ROBOT_SSH')
    assert follow.follow_config() is None
