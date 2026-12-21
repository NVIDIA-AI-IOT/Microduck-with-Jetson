# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat through the supervised app with the planner and robot replaced at their boundaries."""
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from duck_app.agent import compact_planner
from duck_app.agent.robot_tools import validate_tool
from duck_app.dashboard.app import BusyError
from duck_app.dashboard.http import make_handler
from duck_app.models import Role
from duck_app.supervised.live_settings import load_settings
from duck_app.supervised.app import SupervisedApp

REQUEST_ID = 'a' * 32


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr('duck_app.supervised.app.SIMULATION', True)
    bridge = Mock(spec=['status', 'transport', 'begin', 'begin_authorized', 'finish'])
    bridge.transport = SimpleNamespace(robot_serial='sim-duck', host='127.0.0.1')
    bridge.status.return_value = {'shared_control': {'control_session': 'operator', 'manual_epoch': 0, 'ready': True}}
    bridge.finish.return_value = {
        'health': {'healthy': True, 'battery': {'percent': 80}, 'motors': {'max_c': 30}, 'cpu_temp_c': 40},
        'state': {'policy': 'stand', 'safety': {'fallen': False, 'limp': False, 'picked_up': False}},
    }
    app = SupervisedApp(bridge, tmp_path / 'chat', planner=Mock(), analyzer=Mock(),
                        settings=replace(load_settings(), execution_mode='supervised'))
    app.model_action_replies = False
    app.status()
    return app


def finished(chat):
    deadline = time.monotonic() + 3
    while chat.active and time.monotonic() < deadline:
        time.sleep(.005)
    assert chat.active is None, 'The chat request did not finish'
    return chat.runs[REQUEST_ID]


def test_status_keeps_host_telemetry_separate_and_preserves_memory_fields(chat):
    host = {
        'device_name': 'Jetson Orin Nano Super', 'is_jetson': True,
        'cpu_percent': 25, 'gpu_percent': 10, 'temperature_c': 49, 'power_w': 6,
        'memory': {'total_mib': 7546, 'available_mib': 1200, 'used_mib': 6346, 'swap_used_mib': 512},
    }
    chat.host_telemetry.sample = Mock(return_value=host)

    status = chat.status()

    assert status['host'] == host
    assert status['memory'] == {'total_mib': 7546, 'available_mib': 1200, 'swap_used_mib': 512}
    assert status['robot']['shared_control']['control_session'] == 'operator'
    assert status['pending_action'] is None
    chat.host_telemetry.sample.assert_called_once_with()


@pytest.mark.parametrize('with_vision', [True, False])
def test_status_uses_configured_model_roles_without_brand_assumptions(chat, monkeypatch, tmp_path, with_vision):
    from duck_app.dashboard.app import MODEL_PROFILE

    roles = {'llm': Role('llm', 'openai-chat', 'example/planner-v7', 'http://localhost:18080/v1')}
    if with_vision:
        roles['vlm'] = Role('vlm', 'openai-chat-vision', 'example/camera-reader-v3', 'http://localhost:18200/v1')
    monkeypatch.setattr('duck_app.dashboard.app.MODEL_PROFILE', replace(MODEL_PROFILE, roles=roles))
    app = SupervisedApp(chat.bridge, tmp_path / 'configured-models', planner=Mock(), analyzer=Mock(), settings=chat.settings)

    expected = {name: {'model': role.model, 'api': role.api} for name, role in roles.items()}
    status = app.status()
    assert status['model_roles'] == expected
    status['model_roles']['llm']['model'] = 'modified client copy'
    assert app.status()['model_roles'] == expected


def test_saved_run_preserves_original_models_when_current_profile_changes(chat, monkeypatch, tmp_path):
    from duck_app.dashboard.app import MODEL_PROFILE

    original_roles = {
        'llm': Role('llm', 'openai-chat', 'first/planner'),
        'vlm': Role('vlm', 'openai-chat-vision', 'first/vision'),
    }
    monkeypatch.setattr('duck_app.dashboard.app.MODEL_PROFILE', replace(MODEL_PROFILE, roles=original_roles))
    app = SupervisedApp(chat.bridge, tmp_path / 'model-history',
                        planner=Mock(return_value={'ok': True, 'response': 'Hi!'}), analyzer=Mock(), settings=chat.settings)
    app.start({'request_id': REQUEST_ID, 'message': 'Hello'})
    run = finished(app)
    expected = {name: {'model': role.model, 'api': role.api} for name, role in original_roles.items()}
    assert run['model_roles'] == expected
    assert app.messages[-1]['model_roles'] == expected
    audit_file = app.path / (REQUEST_ID + '.json')
    before = audit_file.read_bytes()
    assert json.loads(before)['model_roles'] == expected

    new_roles = {'llm': Role('llm', 'openai-chat', 'second/planner')}
    monkeypatch.setattr('duck_app.dashboard.app.MODEL_PROFILE', replace(MODEL_PROFILE, roles=new_roles))
    restored = SupervisedApp(chat.bridge, app.path, planner=Mock(), analyzer=Mock(), settings=chat.settings)
    assert restored.status()['model_roles'] == {'llm': {'model': 'second/planner', 'api': 'openai-chat'}}
    assert restored.status()['messages'][-1]['model_roles'] == expected
    assert restored.runs[REQUEST_ID]['model_roles'] == expected
    assert audit_file.read_bytes() == before
    restored.planner.assert_not_called()


def test_stop_revokes_a_pending_tool_and_records_interruption(chat):
    planning = threading.Event()
    resume = threading.Event()

    def delayed_tool(prompt, context, folder, cancel, *, tool_handler):
        planning.set()
        assert resume.wait(2)
        return tool_handler('play_sound', {})

    chat.planner.side_effect = delayed_tool
    chat.bridge.finish.return_value = {'stop_verified': True}
    chat.start({'request_id': REQUEST_ID, 'message': 'Chirp.'})
    try:
        assert planning.wait(2)
        chat.stop()
    finally:
        resume.set()

    run = finished(chat)
    assert run['status'] == 'cancelled'
    assert not run.get('tool_events')
    chat.bridge.begin.assert_called_once_with('stop')
    stop_message = next(message for message in chat.messages if (message.get('tool') or {}).get('name') == 'robot_action')
    assert stop_message['text'] == 'Okay, I stopped.'
    assert stop_message['result']['stop_verified'] is True
    history = chat.conversation.context()['history']
    assert any('do not resume or retry' in (m.get('content') or '') for m in history)


def test_untimed_turn_uses_the_simulation_turn_default():
    settings = load_settings(Path(__file__).resolve().parents[2] / 'config/simulation-control.json')
    result = validate_tool('robot_sequence', {'actions': [
        {'action': 'turn_right'},
        {'action': 'turn_left', 'duration_text': '1 second'},
        {'action': 'forward'},
    ]}, settings, explicit_duration=True)
    assert result['actions'] == [
        {'action': 'turn_right', 'seconds': 3.0},
        {'action': 'turn_left', 'seconds': 1.0},
        {'action': 'forward', 'seconds': 2.0},
    ]


def test_clarification_asks_the_operator_without_actuating(chat):
    question = 'Should I turn left or right?'
    chat.planner.side_effect = lambda *args, tool_handler: tool_handler('robot_clarify', {'question': question})
    chat.start({'request_id': REQUEST_ID, 'message': 'Turn 60 degrees.'})
    run = finished(chat)
    assert run['status'] == 'complete' and run['response'] == question
    assert run['tool_events'][0]['result']['executed'] is False
    chat.bridge.begin.assert_not_called()


def test_chat_reset_retains_the_audit_without_replaying_a_duplicate_request(chat):
    chat.planner.return_value = {'ok': True, 'response': 'Hello!'}
    request = {'request_id': REQUEST_ID, 'message': 'Hello'}
    chat.start(request)
    finished(chat)
    audit_file = chat.path / (REQUEST_ID + '.json')
    before = audit_file.read_bytes()
    chat.reset_chat()
    assert chat.start(request)['status'] == 'complete'
    assert chat.messages == [] and chat.conversation.context()['history'] == []
    assert audit_file.read_bytes() == before
    chat.planner.assert_called_once()


def test_first_scene_reset_accepts_the_chat_id_from_dashboard_status(chat, monkeypatch):
    chat.scene_reset_launcher = '/test/reset-scene.py'
    launcher = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr('duck_app.dashboard.app.subprocess.run', launcher)
    handler = object.__new__(make_handler(chat, 8778))
    handler.json = lambda status, payload: (status, payload)
    original_id = chat.status()['chat_id']
    assert original_id is None

    status, response = handler.handle_command('/api/sim/reset', {'chat_id': original_id})

    assert status == 200 and response['ok'] is True
    assert response['chat_id'] == chat.status()['chat_id'] != original_id
    assert json.loads(chat.conversation.path.read_text())['chat_id'] == response['chat_id']
    assert chat.messages == [] and chat.resetting_scene is False
    launcher.assert_called_once()
    assert launcher.call_args.args[0][-2:] == ['/test/reset-scene.py', '--reset-scene']
    chat.planner.assert_not_called()
    chat.bridge.begin.assert_not_called()

    with pytest.raises(BusyError, match='chat has changed'):
        handler.handle_command('/api/sim/reset', {'chat_id': None})
    launcher.assert_called_once()

    current_id = response['chat_id']
    status, response = handler.handle_command('/api/sim/reset', {'chat_id': current_id})
    assert status == 200 and response['chat_id'] != current_id
    assert launcher.call_count == 2


@pytest.mark.parametrize('payload', [
    None, {}, [], {'chat_id': False}, {'chat_id': 0}, {'chat_id': []},
    {'chat_id': {}}, {'chat_id': None, 'extra': True},
], ids=['null-payload', 'missing-id', 'list', 'boolean-id', 'number-id', 'list-id', 'object-id', 'extra-key'])
def test_scene_reset_rejects_invalid_payload_without_starting_reset(chat, payload):
    chat.scene_reset_launcher = '/test/reset-scene.py'
    chat.reset_scene_and_chat = Mock()
    handler = object.__new__(make_handler(chat, 8778))
    handler.json = lambda status, response: (status, response)

    with pytest.raises(ValueError, match='current chat ID'):
        handler.handle_command('/api/sim/reset', payload)

    chat.reset_scene_and_chat.assert_not_called()


def test_legacy_chat_restores_visible_messages_and_context_without_rewriting_runs(chat):
    history = [{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hi!'}]
    chat.conversation.update(history)
    chat.save({'id': REQUEST_ID, 'chat_id': None, 'message': 'Hello', 'response': 'Hi!', 'status': 'complete'})
    audit_file = chat.path / (REQUEST_ID + '.json')
    audit_before = audit_file.read_bytes()

    restored = SupervisedApp(chat.bridge, runs=chat.path, planner=Mock(), analyzer=Mock(), settings=chat.settings)

    assert restored.status()['chat_id'] is None
    assert [message['text'] for message in restored.messages] == ['Hello', 'Hi!']
    assert restored.conversation.messages == history
    assert restored.status()['model_roles']
    assert restored.messages[-1]['model_roles'] == {}
    assert audit_file.read_bytes() == audit_before
    restored.planner.assert_not_called()


def test_per_duck_runs_and_chat_history_stay_separate(chat, tmp_path, monkeypatch):
    for serial in ('duck-7', 'duck-8'):
        runs = tmp_path / 'physical-runs' / serial
        monkeypatch.setenv('DUCK_LIVE_RUNS', str(runs))
        app = SupervisedApp(chat.bridge, planner=Mock(return_value={'ok': True, 'response': 'Hi!'}),
                            analyzer=Mock(), settings=chat.settings)
        app.status()
        assert app.conversation.context()['history'] == []
        app.start({'request_id': REQUEST_ID, 'message': f'Hello, {serial}.'})
        finished(app)
        restored = SupervisedApp(chat.bridge, planner=Mock(), analyzer=Mock(), settings=chat.settings)
        assert restored.messages[0]['source'] == 'text'
        restored.planner.assert_not_called()
        assert (runs / 'conversation.json').is_file()
        saved = json.loads((runs / f'{REQUEST_ID}.json').read_text())
        assert saved['message'] == f'Hello, {serial}.'

    explicit = SupervisedApp(chat.bridge, runs=tmp_path / 'explicit', planner=Mock(),
                             analyzer=Mock(), settings=chat.settings)
    assert explicit.path == tmp_path / 'explicit'


def test_compact_status_keeps_telemetry_in_tool_activity(chat, monkeypatch):
    monkeypatch.setattr(compact_planner, '_runtime', lambda request: SimpleNamespace(requests=0))
    call = {'name': 'robot_status', 'arguments': {}}
    monkeypatch.setattr(compact_planner, '_proposal', lambda *args: (call, [], 0.02))
    chat.planner.side_effect = lambda prompt, context, *args, tool_handler: compact_planner.run(
        {'prompt': prompt, 'context': context}, tool_handler)

    chat.start({'request_id': REQUEST_ID, 'message': 'How’s your battery?'})
    run = finished(chat)

    assert run['status'] == 'complete'
    assert chat.messages[-1]['text'] == 'I’m ready to toddle! My readings are in Tool activity.'
    assert run['reply_source'] == 'controller'
    assert run['tool_events'][0]['result']['health']['battery']['percent'] == 80
    chat.bridge.begin_authorized.assert_not_called()


def test_failed_model_reply_keeps_measured_turn_in_tool_activity(chat):
    chat.direct_replies = False
    telemetry = chat.bridge.finish.return_value
    turn = {
        'seconds': 2, 'stop_verified': True, 'walking_policy_observed': True,
        'turn_feedback': {'heading_change_deg': -19.75},
    }
    chat.bridge.begin.return_value = 'status'
    chat.bridge.begin_authorized.return_value = 'turn'
    chat.bridge.finish.side_effect = lambda pending, *args: telemetry if pending == 'status' else turn

    def planner(prompt, context, *args, tool_handler=None):
        if 'action_report' in context:
            return {'ok': False, 'error': 'Model timeout'}
        return tool_handler('robot_sequence', {'actions': [{'action': 'turn_right', 'duration_text': '2 seconds'}]})

    chat.planner.side_effect = planner
    chat.start({'request_id': REQUEST_ID, 'message': 'Turn right for 2 seconds.'})
    run = finished(chat)

    assert run['status'] == 'complete'
    assert run['reply_source'] == 'controller'
    assert chat.messages[-1]['text'] == 'A little turn to the right!'
    assert run['tool_events'][0]['result']['actions'][0]['result'] == turn
    assert '19.8°' in run['action_results'][0]['response']
    assert '19.8°' in chat.planner.call_args.args[1]['action_report']
    chat.bridge.begin_authorized.assert_called_once()


def test_failed_turn_keeps_the_error_in_tool_activity(chat):
    chat.planner.side_effect = RuntimeError('Planner timed out after 45 seconds')
    chat.start({'request_id': REQUEST_ID, 'message': 'Turn right.'})
    run = finished(chat)

    assert run['status'] == 'failed'
    assert chat.messages[-1]['text'] == 'Oh, I couldn’t do that just now.'
    assert run['error'] == 'Planner timed out after 45 seconds'
    chat.bridge.begin_authorized.assert_not_called()
