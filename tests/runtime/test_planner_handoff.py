# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selection is handed off only after the owned agent has stopped and cleaned up."""
import json
from pathlib import Path
import sys
import textwrap
import threading
from types import SimpleNamespace

import pytest

from duck_app.agent.planner_pool import PersistentPlanner, PlannerCancelled
from duck_app.agent.planner_protocol import OwnedTurnEnded
from duck_app.supervised.dispatch import ProposalReady, ClarificationReady

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def planner_factory(tmp_path):
    planners = []

    def create(body):
        script = tmp_path / f'worker-{len(planners)}.py'
        script.write_text(f'import sys\nsys.path.insert(0, {str(ROOT)!r})\n' + textwrap.dedent(body))
        planner = PersistentPlanner(worker_script=script, request_validator=lambda value: value,
                                    python=sys.executable, root=ROOT, timeout_s=3,
                                    memory_reader=lambda: {'available_mib': 2048})
        planners.append(planner)
        return planner

    yield create
    for planner in planners:
        planner.close()


@pytest.mark.parametrize('handoff', [ProposalReady({'action': 'stand'}, {}),
                                   ClarificationReady('Which direction?', None)])
@pytest.mark.parametrize('parallel_calls', [1, 2])
def test_real_worker_loop_acknowledges_cleanup_then_reuses_process(planner_factory, tmp_path, handoff, parallel_calls):
    cleanup = tmp_path / 'cleaned'
    continuation = tmp_path / 'continued'
    planner = planner_factory(f'''
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        import threading
        from duck_app.agent import hermes_host
        class Host:
            def run(self, request, dispatch, trace=None):
                if request['prompt'] == 'next':
                    return {{'ok': True, 'response': 'next request'}}
                try:
                    barrier = threading.Barrier({parallel_calls})
                    def call():
                        barrier.wait()
                        dispatch('robot_sequence', {{'actions': [{{'action': 'stand'}}]}})
                    with ThreadPoolExecutor(max_workers={parallel_calls}) as pool:
                        futures = [pool.submit(call) for _ in range({parallel_calls})]
                        for future in futures:
                            future.result()
                    Path({str(continuation)!r}).touch()
                    raise AssertionError('The old agent must not continue')
                finally:
                    Path({str(cleanup)!r}).touch()
        hermes_host.HermesHost = Host
        hermes_host.serve()
    ''')

    def select(*args):
        assert not cleanup.exists()
        raise handoff

    with pytest.raises(type(handoff)) as caught:
        planner('select', {}, tmp_path / 'first', threading.Event(), tool_handler=select)
    assert caught.value is handoff
    assert cleanup.exists() and not continuation.exists()
    first = planner.status()
    assert first['ready'] and first['pid'] and first['completed_requests'] == 1
    audit = json.loads((tmp_path / 'first/handoff.json').read_text())
    assert audit['acknowledged'] and audit['handoff'] == type(handoff).__name__
    assert handoff.planner_metrics['worker_pid'] == first['pid']
    result = planner('next', {}, tmp_path / 'next', threading.Event())
    assert result['ok'] and result['worker_reused']
    assert result['worker_pid'] == first['pid']


@pytest.mark.parametrize('reply', [
    "{'id': 'wrong', 'call_id': stop['call_id'], 'kind': 'turn_ended'}",
    "{'id': stop['id'], 'call_id': 'wrong', 'kind': 'turn_ended'}",
    "{'id': stop['id'], 'call_id': stop['call_id'], 'kind': 'tool_request'}",
    "{'id': stop['id'], 'call_id': stop['call_id'], 'kind': 'turn_ended', 'extra': True}",
])
def test_unacknowledged_selection_is_never_returned_for_execution(planner_factory, tmp_path, reply):
    planner = planner_factory(f'''
        import json, sys, time
        request = json.loads(sys.stdin.readline())
        print(json.dumps({{'id': request['id'], 'call_id': 'call-1', 'kind': 'tool_request',
                          'name': 'robot_sequence', 'arguments': {{}}}}), flush=True)
        stop = json.loads(sys.stdin.readline())
        print(json.dumps({reply}), flush=True)
        time.sleep(30)
    ''')

    def select(*args):
        raise ProposalReady({'action': 'stand'}, {})

    with pytest.raises(RuntimeError, match='did not acknowledge'):
        planner('select', {}, tmp_path / 'bad', threading.Event(), tool_handler=select)
    assert planner.status()['pid'] is None
    assert not (tmp_path / 'bad/handoff.json').exists()


def test_cancellation_during_handoff_reaps_worker_without_returning_selection(planner_factory, tmp_path):
    planner = planner_factory('''
        import json, sys, time
        request = json.loads(sys.stdin.readline())
        print(json.dumps({'id': request['id'], 'call_id': 'call-1', 'kind': 'tool_request',
                          'name': 'robot_sequence', 'arguments': {}}), flush=True)
        time.sleep(30)
    ''')
    cancel = threading.Event()

    def select(*args):
        cancel.set()
        raise ProposalReady({'action': 'stand'}, {})

    with pytest.raises(PlannerCancelled):
        planner('select', {}, tmp_path / 'cancel', cancel, tool_handler=select)
    assert planner.status()['pid'] is None


@pytest.mark.parametrize('cancel_after_ack', [False, True])
def test_handoff_requires_timely_ack_and_current_request(planner_factory, tmp_path, cancel_after_ack):
    planner = planner_factory(f'''
        import json, sys, time
        request = json.loads(sys.stdin.readline())
        print(json.dumps({{'id': request['id'], 'call_id': 'call-1', 'kind': 'tool_request',
                          'name': 'robot_sequence', 'arguments': {{}}}}), flush=True)
        stop = json.loads(sys.stdin.readline())
        if {cancel_after_ack!r}:
            print(json.dumps({{'id': stop['id'], 'call_id': stop['call_id'], 'kind': 'turn_ended'}}), flush=True)
        time.sleep(30)
    ''')
    planner.timeout_s = .4
    cancel = threading.Event()
    read = planner._read

    def read_then_cancel(*args):
        result = read(*args)
        if result.get('kind') == 'turn_ended':
            cancel.set()
        return result

    planner._read = read_then_cancel

    def select(*args):
        raise ProposalReady({'action': 'stand'}, {})

    expected = PlannerCancelled if cancel_after_ack else RuntimeError
    with pytest.raises(expected, match='cancelled' if cancel_after_ack else 'timed out'):
        planner('select', {}, tmp_path / 'incomplete', cancel, tool_handler=select)
    assert planner.status()['pid'] is None
    assert not (tmp_path / 'incomplete/handoff.json').exists()


def test_resource_exhaustion_still_discards_worker(planner_factory, tmp_path):
    planner = planner_factory('''
        import json, sys, time
        request = json.loads(sys.stdin.readline())
        print(json.dumps({'id': request['id'], 'call_id': 'call-1', 'kind': 'tool_request',
                          'name': 'inspect_scene', 'arguments': {}}), flush=True)
        time.sleep(30)
    ''')
    with pytest.raises(RuntimeError, match='exhausted'):
        planner('inspect', {}, tmp_path / 'memory', threading.Event(),
                tool_handler=lambda *args: {'ok': False, 'terminal': True, 'error': 'exhausted'})
    assert planner.status()['pid'] is None
    assert (tmp_path / 'memory/terminal-tool-result.json').exists()


def test_owned_unwind_clears_plugin_binding_and_closes_fresh_agent(tmp_path, monkeypatch):
    from duck_app.agent import hermes_channel, hermes_host

    closed = []

    class Agent:
        def __init__(self, **kwargs):
            self.valid_tool_names = set(hermes_host.SCHEMAS)

        def run_conversation(self, *args, **kwargs):
            hermes_channel.invoke('robot_sequence', {})
            raise AssertionError('Agent must not resume after selection')

        def close(self):
            closed.append(True)

    host = hermes_host.HermesHost.__new__(hermes_host.HermesHost)
    host.agent_class = Agent
    host.settings = SimpleNamespace(agent_max_iterations=3, agent_max_tokens=100, agent_timeout_seconds=30)
    host.home, host.enabled_toolsets, host.loaded_skills = tmp_path, [], []
    monkeypatch.setattr(hermes_host, 'control_transport', lambda: 'browser')

    def end_turn(*args):
        raise OwnedTurnEnded('call-1')

    with pytest.raises(OwnedTurnEnded):
        host.run({'prompt': 'Stand up'}, end_turn)
    assert closed == [True]
    assert hermes_channel._handler is None


@pytest.mark.parametrize('failure', ['close_exception', 'lingering_worker'])
def test_cleanup_failure_cannot_be_acknowledged(planner_factory, tmp_path, failure):
    planner = planner_factory(f'''
        import threading
        from types import SimpleNamespace
        from pathlib import Path
        from duck_app.agent import hermes_channel, hermes_host
        class Agent:
            def __init__(self, **kwargs):
                self.valid_tool_names = set(hermes_host.SCHEMAS)
                self._tool_worker_threads_lock = threading.Lock()
                self._tool_worker_threads = {{123}} if {failure!r} == 'lingering_worker' else set()
            def run_conversation(self, *args, **kwargs):
                hermes_channel.invoke('robot_sequence', {{}})
            def close(self):
                if {failure!r} == 'close_exception':
                    raise RuntimeError('Agent cleanup failed')
        class Host(hermes_host.HermesHost):
            def __init__(self):
                self.agent_class = Agent
                self.settings = SimpleNamespace(agent_max_iterations=3, agent_max_tokens=100, agent_timeout_seconds=30)
                self.home, self.enabled_toolsets, self.loaded_skills = Path({str(tmp_path)!r}), [], []
        hermes_host.control_transport = lambda: 'browser'
        hermes_host.HermesHost = Host
        hermes_host.serve()
    ''')

    def select(*args):
        raise ProposalReady({'action': 'stand'}, {})

    with pytest.raises(RuntimeError, match='did not acknowledge'):
        planner('Stand up', {}, tmp_path / 'cleanup-error', threading.Event(), tool_handler=select)
    assert planner.status()['pid'] is None
    assert not (tmp_path / 'cleanup-error/handoff.json').exists()


def test_retired_callback_cannot_consume_next_requests_input(monkeypatch):
    import io
    from duck_app.agent import planner_protocol

    monkeypatch.setattr(planner_protocol.uuid, 'uuid4', lambda: SimpleNamespace(hex='call-1'))
    responses = io.StringIO(json.dumps({'id': 'first', 'call_id': 'call-1', 'kind': 'end_turn'}) + '\n'
                            + json.dumps({'id': 'next', 'call_id': 'call-1', 'result': {'ok': True}}) + '\n')
    output = io.StringIO()
    old = planner_protocol.OwnedToolChannel(responses, output, 'first')
    with pytest.raises(OwnedTurnEnded):
        old('robot_sequence', {})
    old.close()
    end_position = responses.tell()
    with pytest.raises(OwnedTurnEnded):
        old('robot_sequence', {})
    assert responses.tell() == end_position
    new = planner_protocol.OwnedToolChannel(responses, output, 'next')
    assert new('robot_status', {}) == {'ok': True}
    assert len(output.getvalue().splitlines()) == 2


@pytest.mark.parametrize('answer', [
    {'id': 'other', 'call_id': 'call-1', 'kind': 'end_turn'},
    {'id': 'first', 'call_id': 'other', 'kind': 'end_turn'},
    {'id': 'first', 'call_id': 'call-1', 'kind': 'end_turn', 'result': {}},
])
def test_worker_rejects_invalid_end_turn_message(monkeypatch, answer):
    import io
    from duck_app.agent import planner_protocol

    monkeypatch.setattr(planner_protocol.uuid, 'uuid4', lambda: SimpleNamespace(hex='call-1'))
    channel = planner_protocol.OwnedToolChannel(io.StringIO(json.dumps(answer) + '\n'), io.StringIO(), 'first')
    with pytest.raises(RuntimeError):
        channel('robot_sequence', {})
    assert channel.handoff_call_id is None
