# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection discovery keeps display cameras separate from robot observations."""
import copy
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duck_app.dashboard.app import LiveApp
from duck_app.dashboard.connection import describe_connection
from duck_app.dashboard.http import make_handler
from duck_app.dashboard.scene_view import SceneView
from duck_app.supervised.scene import SceneActions


@pytest.fixture
def robot():
    return {
        'connected': True, 'camera_host': '127.0.0.1', 'camera_serial': 'sim-duck-a',
        'camera_simulation': True, 'camera_live': True,
        'camera_transport': 'backend_webrtc',
        'robot': {'serial': 'sim-duck-a', 'name': 'Café duck', 'simulated': True},
    }


@pytest.fixture
def scene(tmp_path):
    launch = tmp_path / 'viewer.json'
    launch.write_text(json.dumps({'url': 'http://127.0.0.1:8877/?token=test-viewer-token'}))
    return SceneView(launch)


def test_simulation_discovers_actual_views_and_marks_only_pov_as_agent_input(robot, scene):
    scene.VIEWS = ('perspective', 'side')
    before = copy.deepcopy(robot)
    result = describe_connection(robot, scene)
    assert result['schema'] == 'microduck.connection.v1'
    assert result['robot'] == {'id': 'sim-duck-a', 'name': 'Café duck', 'mode': 'simulation', 'connected': True}
    assert [camera['id'] for camera in result['cameras']] == ['robot', 'perspective', 'side']
    assert [camera['id'] for camera in result['cameras'] if camera['agent_input']] == ['robot']
    assert result['agent_camera_id'] == result['default_camera_id'] == 'robot'
    assert result['cameras'][1]['frame_url'] == '/api/sim-frame'
    assert result['telemetry']['url'] == '/api/status'
    assert robot == before


def test_physical_robot_has_only_pov_even_with_a_leftover_simulator_viewer(robot, scene):
    robot.update(camera_simulation=False, camera_serial='duck-42')
    robot['robot'] = {'serial': 'duck-42', 'name': 'My duck', 'simulated': False}
    scene.info = Mock(side_effect=AssertionError('Physical discovery must not consult a simulator'))
    result = describe_connection(robot, scene)
    assert result['robot']['mode'] == 'physical'
    assert result['robot']['id'] == 'duck-42'
    assert [camera['id'] for camera in result['cameras']] == ['robot']
    assert result['viewport_url'] is None


@pytest.mark.parametrize('configured,observed', [(None, None), ('false', None), (False, True), (True, False)])
def test_unknown_or_conflicting_mode_does_not_claim_simulation(robot, scene, configured, observed):
    robot['camera_simulation'] = configured
    robot['robot']['simulated'] = observed
    result = describe_connection(robot, scene)
    assert result['robot']['mode'] == 'unknown'
    assert [camera['id'] for camera in result['cameras']] == ['robot']
    assert result['viewport_url'] is None


def test_disconnected_pov_remains_selectable_and_old_scene_metadata_is_removed(robot, scene):
    assert len(describe_connection(robot, scene)['cameras']) == 5
    robot.update(connected=False, camera_live=False)
    scene.launch_file.unlink()
    result = describe_connection(robot, scene)
    assert result['robot']['connected'] is False
    assert len(result['cameras']) == 1
    assert result['cameras'][0]['live'] is False
    assert result['viewport_url'] is None
    assert describe_connection(robot)['cameras'] == result['cameras']


@pytest.mark.parametrize('url', [
    'http://example.com:8877/?token=x', 'javascript:alert(1)',
    'http://user:password@127.0.0.1:8877/?token=x', 'http://127.0.0.1:8877/',
])
def test_invalid_viewer_metadata_does_not_advertise_a_stream(robot, scene, url):
    scene.launch_file.write_text(json.dumps({'url': url}))
    result = describe_connection(robot, scene)
    assert [camera['id'] for camera in result['cameras']] == ['robot']
    assert result['viewport_url'] is None


def test_no_camera_is_invented_when_backend_has_no_camera_configuration():
    result = describe_connection({'connected': False})
    assert result['robot']['mode'] == 'unknown'
    assert result['robot']['id'] is None
    assert result['cameras'] == []
    assert result['agent_camera_id'] == 'robot'


def test_status_and_discovery_share_the_same_robot_snapshot(tmp_path, robot, scene):
    bridge = SimpleNamespace(status=Mock(return_value=robot))
    planner = SimpleNamespace(status=lambda: {})
    analyzer = SimpleNamespace(runtime_status=lambda: {})
    app = LiveApp(bridge, tmp_path / 'runs', planner=planner, analyzer=analyzer)
    app.scene_view = scene
    status = app.status(heartbeat=False)
    bridge.status.assert_called_once_with()
    assert status['connection'] == describe_connection(status['robot'], scene)
    assert app.connection_info() == status['connection']
    assert status['robot']['robot']['serial'] == status['connection']['robot']['id']


def test_connection_endpoint_preserves_existing_localhost_access_check(robot, scene):
    descriptor = describe_connection(robot, scene)
    app = SimpleNamespace(connection_info=Mock(return_value=descriptor))
    handler = object.__new__(make_handler(app, 8778))
    handler.path = '/api/connection'
    handler.headers = {'Host': '127.0.0.1:8778'}
    handler.json = lambda code, body: (code, body)
    assert handler.do_GET() == (200, descriptor)
    app.connection_info.assert_called_once_with()
    handler.headers = {'Host': 'untrusted.example:8778'}
    assert handler.do_GET()[0] == 403
    app.connection_info.assert_called_once_with()


def test_spectator_selection_never_replaces_the_agent_robot_pov(tmp_path, robot, scene):
    pov_camera = object()
    bridge = SimpleNamespace(camera=pov_camera, take_frame=Mock(return_value=(b'robot POV image', {'source': 'robot camera'})))
    seen = []

    def analyze(image_path, *args):
        seen.append(image_path.read_bytes())
        return {'answer': 'Robot POV answer'}

    app = SimpleNamespace(bridge=bridge, scene_view=scene, lock=threading.RLock(), path=tmp_path,
                          _check_request=lambda *args: None,
                          analyzer=SimpleNamespace(analyze=analyze))
    scene._request = Mock(return_value=(b'{"view":"perspective"}', 'application/json'))
    scene.frame = Mock(side_effect=AssertionError('Hermes must not read a spectator frame'))
    handler = object.__new__(make_handler(app, 8778))
    handler.json = lambda code, body: (code, body)
    assert handler.handle_command('/api/sim-view', {'view': 'perspective'})[0] == 200
    scene._request.assert_called_once_with('/camera', {'view': 'perspective'})
    run = {'id': 'a' * 32, 'timings': {}}
    result = SceneActions._inspect(app, run, {'question': 'What is ahead?'}, 0, threading.Event())
    assert result['ok'] is True
    assert seen == [b'robot POV image']
    assert bridge.camera is pov_camera
    assert describe_connection(robot, scene)['agent_camera_id'] == 'robot'
    bridge.take_frame.assert_called_once_with()
    scene.frame.assert_not_called()
