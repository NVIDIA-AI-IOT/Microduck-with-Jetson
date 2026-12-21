# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes host: normal plugin discovery, skills and conversation loop.

No robot credentials or connection here. Plugin calls use an owned stdio pipe;
real results return to Hermes before its next reasoning/tool iteration.
"""
import contextlib
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from duck_app import models
from duck_app.config import (
    HERMES_ROOT, LLM_MODEL, LLM_URL, MIN_AVAILABLE_MEMORY_MIB, MODEL_PROFILE, SUPERVISED_TRANSPORTS,
    control_transport, memory)
from duck_app.agent.hermes_channel import bind
from duck_app.agent.planner_protocol import OwnedToolChannel, OwnedTurnEnded
from duck_app.supervised.live_settings import load_settings
from duck_app.agent.request_trace import HttpRequestTrace
from duck_app.agent.robot_tools import SCHEMAS, SIM_POLICY_ACTIONS, agent_tool_result, direct_tool_names, sequence_for_robot


def microduck_voice(policy_actions=None):
    voice = (ROOT / 'SOUL.md').read_text(encoding='utf-8').strip()
    if policy_actions is not None:
        labels = {'kick_left': 'kick left', 'kick_right': 'kick right', 'roulade': 'roll over'}
        names = ', '.join(labels[action] for action in policy_actions) or 'none'
        voice += (f'\n\nSpecial moves available in this posture: {names}. '
                  'Describe abilities in everyday words using this list and the tools offered this turn. '
                  'Call robot_status before answering questions about your current state. '
                  'For follow status, use the latest robot_status result. If searching, say you are still looking '
                  'and have not found anyone. Only say you are following someone when the tool reports tracking.')
    return voice


def current_turn_tool_calls(result, history):
    """Keep calls before Hermes' synthetic iteration-limit user message."""
    messages = result.get('messages', [])
    boundary = result.get('current_turn_user_idx')
    if (type(boundary) is not int or not 0 <= boundary < len(messages)
            or messages[boundary].get('role') != 'user'):
        # Older Hermes builds copy the supplied history and append the real
        # user request. Later synthetic user messages are still in this turn.
        boundary = len(history)
    return [call for message in messages[boundary + 1:]
            if message.get('role') == 'assistant' for call in message.get('tool_calls', [])]


def conversation_messages(result, history, prompt):
    """Retain one real user exchange, not Hermes' synthetic continuation prompts."""
    messages = result.get('messages', [])
    boundary = result.get('current_turn_user_idx')
    if (type(boundary) is not int or not 0 <= boundary < len(messages)
            or messages[boundary].get('role') != 'user'):
        # Legacy Hermes copies history before appending the request. Ignore
        # internal system messages when locating that expected boundary, and
        # match the prompt so repeated earlier requests cannot be mistaken for it.
        visible = [(i, m) for i, m in enumerate(messages)
                   if m.get('role') in {'user', 'assistant', 'tool'}]
        boundary = next((i for i, m in visible[len(history):]
                         if m.get('role') == 'user' and m.get('content') == prompt), None)
    if boundary is None:
        # An incomplete/older response may omit its transcript. Preserve the
        # answer without importing old or unmatched tool calls into this turn.
        response = result.get('final_response')
        tail = [{'role': 'assistant', 'content': response}] if isinstance(response, str) and response else []
    else:
        tail = [m for m in messages[boundary + 1:] if m.get('role') in {'assistant', 'tool'}]
    return copy.deepcopy(history + [{'role': 'user', 'content': prompt}] + tail)


def validate_request(request):
    if not isinstance(request, dict) or set(request) - {'prompt', 'model', 'base_url', 'context'}:
        raise ValueError('Invalid Hermes request')
    prompt = request.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 500:
        raise ValueError('Message must contain 1 to 500 bytes')
    context = request.get('context', {})
    if not isinstance(context, dict) or set(context) - {'history', 'session_id', 'warmup', 'action_report', 'policy_actions'}:
        raise ValueError('Invalid conversation context')
    if 'action_report' in context and (set(context) != {'action_report'}
            or not isinstance(context['action_report'], str) or not 1 <= len(context['action_report']) <= 2200):
        raise ValueError('Invalid action report')
    actions = context.get('policy_actions', [])
    if not isinstance(actions, list) or any(name not in SIM_POLICY_ACTIONS for name in actions):
        raise ValueError('Invalid policy actions in conversation context')
    history = context.get('history', [])
    if not isinstance(history, list) or any(not isinstance(m, dict) or m.get('role') not in {'user', 'assistant', 'tool'} for m in history):
        raise ValueError('History must contain conversation messages, not system instructions')
    if request.get('model', LLM_MODEL) != LLM_MODEL or request.get('base_url', LLM_URL) != LLM_URL:
        raise ValueError('Use the configured model endpoint')
    return {**request, 'context': context, 'model': LLM_MODEL, 'base_url': LLM_URL}


STANDARD_SAMPLING = {'temperature', 'top_p', 'presence_penalty', 'frequency_penalty', 'seed'}


def request_overrides(role, *, thinking, direct):
    """Per-request sampling from the model profile; server-specific keys go in extra_body."""
    sampling = models.sampling(role)
    template = {'enable_thinking': thinking}
    if role.get('conversational_mode') is not None:
        template['conversational_mode'] = role.get('conversational_mode')
    overrides = {'parallel_tool_calls': False,
                 **{k: v for k, v in sampling.items() if k in STANDARD_SAMPLING},
                 'extra_body': {**{k: v for k, v in sampling.items() if k not in STANDARD_SAMPLING},
                                'chat_template_kwargs': template}}
    if not direct and not role.get('conversational_mode'):
        overrides['temperature'] = 0
    return overrides


def direct_action_reply(prompt, evidence, folder):
    """Generate a text-only reply from verified controller evidence and retain its audit."""
    request = validate_request({'prompt': prompt, 'context': {'action_report': evidence}})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'request.json').write_text(json.dumps(request, indent=2))
    trace = HttpRequestTrace(folder / 'api-trace.json') if os.environ.get('DUCK_CAPTURE_LLM_TRAJECTORIES') == '1' else None
    started = time.monotonic()
    try:
        if memory()['available_mib'] < MIN_AVAILABLE_MEMORY_MIB:
            raise RuntimeError('Insufficient available memory for the model reply')
        report = compose_action_reply(request, trace=trace)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        report = {'ok': False, 'error': str(exc)}
    report.update(transport='direct', elapsed_seconds=round(time.monotonic() - started, 4))
    if trace:
        trace.finish(report)
    (folder / 'response.json').write_text(json.dumps(report, indent=2))
    return report


def compose_action_reply(request, *, trace=None):
    # This request has no tool schema, execution callback or previous authority.
    role = MODEL_PROFILE.role('llm')
    evidence = request['context']['action_report']
    task = ("Give the person a short, sweet reply in your own duck voice. Say the important thing that happened. "
            "Use everyday words even if the request asks for a number. Exact measurements, limits, and errors belong "
            "in Tool activity. Only mention Tool activity in the reply if the person asked for those details. "
            "Keep a completed move distinct from a miss, a move that couldn't start, or a stop. "
            "Mention only verified outcomes. If a routine ran but its final pose is unknown, say it ran. If the duck barely moved, "
            "say that. If a target disappeared, you can ask to look again. For stops and safety refusals, "
            "use a gentle plain reply. Never promise to act again. The examples show the tone. Use your own words.")
    messages = [{'role': 'system', 'content': microduck_voice() + '\n\n' + task}]
    examples = (
        ('Turn right 20 degrees and tell me how far.', 'Turned right by 19.7 degrees. Stopped.',
         "A little turn to the right! The exact amount is in Tool activity."),
        ('Back up a little.', 'Reverse motion was attempted. Odometry showed almost no travel. Stopped.',
         "Oops, I barely budged!"),
        ('Walk to the ball.', 'Arrival next to the ball verified.', "There we go! I'm by the ball."),
        ('Find the toy car.', 'Head swept three views. No toy car was seen.',
         "Oh! I didn't spot it. Want me to peek again?"),
        ('Roll over, please.', 'The roulade routine ran and ended. Upright posture was not verified.',
         "Whee, I did my little roll!"),
        ('Walk forward.', 'The safety preflight blocked movement. No motion was sent.',
         "Oh, I can't move just now."),
        ('Keep walking.', 'The person interrupted. Stop verified.', "Okay, I stopped."),
    )
    for prompt, facts, reply in examples:
        messages.extend([{'role': 'user', 'content': f'Request: {prompt}\nWhat happened: {facts}'},
                         {'role': 'assistant', 'content': reply}])
    messages.append({'role': 'user', 'content': f"Request: {request['prompt']}\nWhat happened: {evidence}"})
    overrides = request_overrides(role, thinking=False, direct=True)
    body = {'model': request['model'], 'messages': messages, 'max_tokens': role.get('max_tokens', 160),
            **models.sampling(role), 'temperature': 0, 'chat_template_kwargs': overrides['extra_body']['chat_template_kwargs']}
    http_request = Request(request['base_url'].rstrip('/') + '/chat/completions',
                           data=json.dumps(body).encode(),
                           headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local-only'})
    recorded = trace.record_request(http_request.get_method(), http_request.full_url, http_request.data) if trace else None
    with urlopen(http_request, timeout=4) as response:
        raw = response.read(65536)
        if recorded is not None:
            trace.record_response(recorded, response.status, raw, response.headers.get('Content-Type', ''))
    choice = json.loads(raw)['choices'][0]
    message = choice['message']
    reply = message.get('content')
    if choice.get('finish_reason') != 'stop' or message.get('tool_calls') or not isinstance(reply, str):
        return {'ok': False, 'error': 'The model did not return a complete text reply'}
    reply = reply.strip()
    if not reply or len(reply) > 600:
        return {'ok': False, 'error': 'The action reply was empty or too long'}
    return {'ok': True, 'response': reply}


def prepare_profile():
    """Install our plugin in an isolated profile; preserve operator configuration."""
    skill_names = ('operate', 'operate-supervised')
    for name in skill_names:
        if not (ROOT / 'skills' / name / 'SKILL.md').is_file():
            raise FileNotFoundError(f'Required MicroDuck skill is missing: {name}')
    home = Path(os.environ.get('DUCK_HERMES_HOME', ROOT / 'data/hermes-live'))
    home.mkdir(parents=True, exist_ok=True)
    plugin = home / 'plugins/microduck'
    shutil.copytree(ROOT / 'plugins/microduck', plugin, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in skill_names:
        destination = plugin / 'skills' / name
        # Replace only owned generated copies; unrelated operator skills stay.
        if destination.is_symlink() or not destination.resolve().is_relative_to(plugin.resolve()):
            raise ValueError('Generated skill paths must stay inside the Hermes plugin')
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(ROOT / 'skills' / name, destination,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (plugin / '.packaged-skills').touch()
    if not (home / 'config.yaml').exists():
        profile = 'hermes-supervised.yaml' if control_transport() in SUPERVISED_TRANSPORTS else 'hermes-live.yaml'
        shutil.copy2(ROOT / 'config' / profile, home / 'config.yaml')
    (home / '.no-bundled-skills').touch()
    return home


class HermesHost:
    def __init__(self):
        self.settings = load_settings()
        role = MODEL_PROFILE.role('llm')
        if role is None:
            raise RuntimeError(f'Model profile {MODEL_PROFILE.name} has no llm role')
        required = role.get('min_context', models.NATIVE_MIN_CONTEXT_TOKENS)
        window = models.context_window(role)
        if window is not None and window < required:
            raise RuntimeError(f'Native Hermes requires a server context of at least {required} tokens; '
                               f'restart the LLM server from model profile {MODEL_PROFILE.name}')
        self.home = prepare_profile()
        os.environ['HERMES_HOME'] = str(self.home)
        from run_agent import AIAgent
        self.agent_class = AIAgent
        from hermes_cli.plugins import discover_plugins
        from agent.skill_commands import build_auto_load_prompt
        discover_plugins()
        self.enabled_toolsets = ['microduck', 'skills']
        if control_transport() in SUPERVISED_TRANSPORTS:
            from toolsets import create_custom_toolset
            create_custom_toolset('microduck_skill_read', 'Read the robot operation skill', tools=['skill_view'])
            self.enabled_toolsets = ['microduck', 'microduck_skill_read']
        _, self.loaded_skills, missing = build_auto_load_prompt()
        if missing or 'microduck:operate' not in self.loaded_skills:
            raise RuntimeError('Required MicroDuck skill did not load in the Hermes profile')

    def run(self, request, dispatch, *, trace=None):
        request = validate_request(request)
        context = request['context']
        if 'action_report' in context:
            return compose_action_reply(request, trace=trace)
        direct = control_transport() in SUPERVISED_TRANSPORTS
        calls = []

        def execute(name, args):
            call = {'name': name, 'arguments': args}
            calls.append(call)
            result = dispatch(name, args)
            call['result'] = result
            return agent_tool_result(name, result) if direct else result

        bind(execute)
        role = MODEL_PROFILE.role('llm')
        thinking = models.thinking(role)
        overrides = request_overrides(role, thinking=thinking, direct=direct)
        expected = direct_tool_names() if direct else set(SCHEMAS)
        system_prompt = (
            'Use the latest request for the action, direction, and amount. Use conversation history to resolve a reference or '
            'an answer to a clarification. Ask only when a required detail is missing. “Turn 20 degrees” needs a direction. '
            '“Turn right 20 degrees” is complete: use turn_right with angle_text “20 degrees”. '
            '“Turn right” and “turn left” are complete requests. Call robot_sequence with just the corresponding '
            'turn_right or turn_left action. The controller supplies the duration. '
            'Use robot_sequence for a head direction such as look_right. If the person also asks what you see, set '
            'continue_after true on robot_sequence and then call inspect_scene to answer from the new view. '
            'For a question about your current battery, posture, or distance, call robot_status before replying. '
            'Answer capability questions without moving.\n\n'
            + ('Choose the tool for the requested destination. When asked to find an object and move toward it, '
               'call approach_scene once as the top-level tool. It handles the entire search, walk, and stop. '
               'For example, “Look around for the orange mug and walk toward it” → '
               'approach_scene({"target":"orange mug"}). For finding an object without walking, use search_scene. '
               'For a general survey of the surroundings, use look_around.\n\n'
               if 'approach_scene' in expected else '')
            + microduck_voice(context.get('policy_actions'))
        )
        session_id = context.get('session_id')
        if session_id:
            # Older dashboard sessions pinned the previous tool descriptions as well as the prompt.
            session_id = uuid.uuid5(uuid.NAMESPACE_URL, f'microduck-tools-v4\n{session_id}\n{system_prompt}').hex

        class DashboardAgent(self.agent_class):
            def _build_system_prompt(self, system_message=None):
                self._cached_system_prompt_static = system_prompt
                return system_prompt

            def _create_openai_client(self, *args, **kwargs):
                # Trace hooks belong to this turn, so don't reuse the pooled transport for them.
                if trace is not None and 'shared' in kwargs:
                    kwargs['shared'] = False
                client = super()._create_openai_client(*args, **kwargs)
                return trace.install(client) if trace is not None else client

        agent = DashboardAgent(
            base_url=request['base_url'], api_key='local-only', provider='custom',
            api_mode='chat_completions', model=request['model'],
            enabled_toolsets=self.enabled_toolsets, session_id=session_id,
            max_iterations=self.settings.agent_max_iterations,
            max_tokens=role.get('max_tokens', self.settings.agent_max_tokens),
            run_budget_seconds=self.settings.agent_timeout_seconds,
            skip_memory=True, skip_background_review=True,
            skip_context_files=True,
            load_soul_identity=False, quiet_mode=True, cwd=str(self.home),
            reasoning_config={'enabled': thinking},
            request_overrides=overrides)
        try:
            skill_tools = {'skill_view'} if direct else {'skills_list', 'skill_view', 'skill_manage'}
            allowed = expected | skill_tools
            if not expected <= agent.valid_tool_names or agent.valid_tool_names - allowed:
                raise RuntimeError('Hermes plugin/toolset did not load as configured')
            if context.get('warmup'):
                return {'ok': True, 'backend': 'Hermes AIAgent', 'tools': sorted(agent.valid_tool_names)}
            if 'microduck_skill_read' in self.enabled_toolsets:
                for index, tool in enumerate(agent.tools):
                    if tool['function']['name'] == 'robot_sequence' and 'policy_actions' in context:
                        agent.tools[index] = {**tool, 'function': sequence_for_robot(tool['function'], context['policy_actions'])}
                    if tool['function']['name'] == 'skill_view':
                        tool = copy.deepcopy(tool)
                        schema = tool['function']
                        schema['description'] = 'Read a MicroDuck operating skill or one of its linked files.'
                        schema['parameters']['properties']['name']['description'] = (
                            'Use microduck:operate.')
                        agent.tools[index] = tool
            history = context.get('history', [])
            result = agent.run_conversation(request['prompt'],
                                            conversation_history=copy.deepcopy(history))
            messages = conversation_messages(result, history, request['prompt'])
            model_calls = current_turn_tool_calls(result, history)
            failed = not result.get('completed',False) or any(result.get(k) for k in ('failed', 'interrupted', 'partial', 'error'))
            return {'ok': not failed, 'backend': 'Hermes AIAgent',
                    'response': result.get('final_response', ''), 'messages': messages,
                    'tool_calls': calls, 'model_tool_calls': model_calls,
                    'api_calls': result.get('api_calls'),
                    'skills_loaded': self.loaded_skills,
                    'turn_exit_reason': result.get('turn_exit_reason'),
                    'error': (result.get('error') or result.get('turn_exit_reason') or 'Hermes did not complete the turn') if failed else None}
        finally:
            bind(None)
            agent.close()
            # Native Hermes joins tool workers on exception unwind. A timed-out
            # tool may instead be abandoned; never reuse its process while that
            # worker could later reach the global plugin binding of a new agent.
            worker_lock = getattr(agent, '_tool_worker_threads_lock', None)
            if worker_lock is not None:
                with worker_lock:
                    if agent._tool_worker_threads:
                        raise RuntimeError('Hermes tool workers are still running after agent cleanup')


def serve():
    protocol_in, protocol_out = sys.stdin, sys.stdout
    host = None
    while line := protocol_in.readline():
        envelope = json.loads(line)
        started = time.monotonic()
        trace = None
        channel = OwnedToolChannel(protocol_in, protocol_out, envelope['id'])
        try:
            trace_path = envelope.get('trace_path')
            if os.environ.get('DUCK_CAPTURE_LLM_TRAJECTORIES') == '1' and trace_path:
                trace = HttpRequestTrace(trace_path)
            with contextlib.redirect_stdout(sys.stderr):
                if host is None:
                    host = HermesHost()

                try:
                    response = host.run(envelope['request'], channel, trace=trace)
                finally:
                    channel.close()
        except OwnedTurnEnded as ended:
            # host.run's finally block has detached the plugin and closed this
            # agent. Acknowledge before reading another request; never feed a
            # selected physical action back into the retired agent's loop.
            if ended.call_id != channel.handoff_call_id:
                raise RuntimeError('The turn ended without a matching controller handoff')
            if trace is not None:
                trace.finish({'ok': True, 'turn_exit_reason': 'controller_handoff'})
            protocol_out.write(json.dumps({'id': envelope['id'], 'call_id': ended.call_id,
                                           'kind': 'turn_ended'}) + '\n')
            protocol_out.flush()
            continue
        except Exception as exc:
            response = {'ok': False, 'error': str(exc), 'error_type': type(exc).__name__}
        response['elapsed_seconds'] = round(time.monotonic() - started, 4)
        if trace is not None:
            trace.finish(response)
        protocol_out.write(json.dumps({'id': envelope['id'], 'response': response}, ensure_ascii=False) + '\n')
        protocol_out.flush()


if __name__ == '__main__':
    sys.path.insert(0, str(HERMES_ROOT))
    # Bootstrap may re-exec Python; do it before consuming a request from stdin.
    import hermes_bootstrap  # noqa: F401
    serve()
