# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute one bounded Hermes-selected request, with fresh checks for each step."""
import copy
import json
import math
import secrets
import threading
import time

from ..config import MODEL_PROFILE, PHYSICAL_NAVIGATION, SIMULATION, SIM_POLICY_ACTIONS
from .controller import Controller, LowControlRate, _stationary
from ..agent.hermes_host import direct_action_reply
from ..agent.action_reply import CANCELLED_REPLY, FAILED_REPLY, motion_reply, result_message, scene_reply
from ..dashboard.app import LiveApp
from .scene import SceneActions
from .dispatch import TurnTools, ProposalReady, ClarificationReady
from .navigation import TargetApproach
from ..agent.robot_tools import LOOK_DIRECTIONS, direct_vision_enabled


class SupervisedApp(SceneActions, LiveApp):
    ACTIONS = {'stand', 'sit', 'forward', 'back', 'turn_left', 'turn_right', 'chirp'} | {'look_' + d for d in LOOK_DIRECTIONS}

    def __init__(self, *args, **kwargs):
        llm = MODEL_PROFILE.role('llm')
        self.direct_replies = bool(llm and llm.get('action_replies', False))
        if (SIMULATION or PHYSICAL_NAVIGATION) and (vision := MODEL_PROFILE.role('vlm')):
            self.target_location_max_age_s = vision.get('target_location_max_age_s', self.target_location_max_age_s)
        age_limit = self.target_location_max_age_s
        if type(age_limit) not in (int, float) or not math.isfinite(age_limit) or age_limit <= 0:
            raise ValueError('target_location_max_age_s must be a finite positive number')
        super().__init__(*args, **kwargs)
        if self.settings.execution_mode != 'supervised':
            raise ValueError('Supervised application requires supervised settings')
        for run in self.runs.values():
            if run['status'] == 'awaiting_confirmation':
                self._expire_review(run)
                self._set_message(run)

    def _expire_review(self, run):
        run.update(status='interrupted', approval_state='expired',
                   response='Old action review expired. Nothing was replayed; send a new request.')
        self.save(run)

    def prepare_models(self):
        self.startup = {'state': 'loading', 'cosmos': {'status': 'paused', 'reason': 'No vision model is configured'}}
        folder = self.path / 'startup' / secrets.token_hex(16)
        folder.mkdir(parents=True)
        try:
            result = self.planner('Initialize Hermes.', {'warmup': True}, folder / 'planner', self.cancel)
            if not result.get('ok'):
                raise RuntimeError(result.get('error', 'Planner warmup failed'))
            self.startup.update(state='ready', planner=result.get('planner_metrics'))
        except Exception as exc:
            self.startup.update(state='failed', error=str(exc))
        if direct_vision_enabled():
            # Vision is an optional read-only tool; its failure never blocks movement control.
            try:
                self.startup['cosmos'] = self.analyzer.prepare(folder, self.cancel)
            except Exception as exc:
                self.startup['cosmos'] = {'status': 'failed', 'error': str(exc)}
        return copy.deepcopy(self.startup)

    def _set_message(self, run):
        if run.get('chat_id') != self.conversation.chat_id:
            return
        message = self._assistant_message(run)
        for index, previous in enumerate(self.messages):
            if previous['id'] == message['id']:
                self.messages[index] = message
                break
        else:
            self.messages.append(message)

    def status(self, heartbeat=True):
        with self.lock:
            if heartbeat and hasattr(self.bridge, 'heartbeat_viewer'):
                self.bridge.heartbeat_viewer()
            result = super().status(heartbeat)
            result['pending_action'] = None
            result['robot']['movement_requires_user_confirmation'] = False
            return result

    def start(self, payload, **kwargs):
        with self.lock:
            run = super().start(payload, **kwargs)
            # The base also deduplicates older files outside its startup window.
            if run['status'] == 'awaiting_confirmation':
                self._expire_review(run)
            return run

    @staticmethod
    def _readiness_reason(control):
        reason = control.get('reason')
        if control.get('transport') == 'coordinated_ssh' and isinstance(reason, str) and reason.strip():
            return reason
        return 'Fresh robot telemetry is required'

    def _robot_status(self):
        """Keep API success separate from the robot's ability to move."""
        evidence = self.bridge.finish(self.bridge.begin('status'))
        state = evidence.get('state')
        state = state if isinstance(state, dict) else {}
        bridge_status = self.bridge.status()
        control = bridge_status.get('shared_control') or {}
        reason = None
        rate_dip = False
        try:
            Controller.check_health(evidence.get('health') or {}, self.settings)
            if control.get('motion_blocked'):
                raise RuntimeError(control.get('reason') or 'Previous action cleanup is unverified')
            if not control.get('ready'):
                raise RuntimeError(self._readiness_reason(control))
            safety = state.get('safety')
            safety = safety if isinstance(safety, dict) else {}
            flags = [safety.get(k) for k in ('fallen', 'limp', 'picked_up')]
            if any(flag is True for flag in flags):
                raise RuntimeError('Robot is not upright and ready')
            if (not isinstance(state.get('policy'), str) or not state['policy'].strip()
                    or any(type(flag) is not bool for flag in flags)):
                raise RuntimeError('Fresh robot pose/safety telemetry is unavailable')
        except RuntimeError as exc:
            reason = str(exc)
            rate_dip = isinstance(exc, LowControlRate)
        return {'ok': True, **({'rate_dip': True} if rate_dip else {}), 'health': evidence.get('health'),
                'policies': {k: v for k, v in (evidence.get('policies') or {}).items() if k != 'slots'},
                'state': {k: state.get(k) for k in ('policy', 'safety', 'move')},
                'movement_ready': reason is None, 'movement_blocked_reason': reason,
                'settings': self.settings.public(), 'control': control,
                'tof': bridge_status.get('tof'),
                **({'odometry': evidence['odometry']} if 'odometry' in evidence else {}),
                **({'follow': evidence['follow']} if 'follow' in evidence else {}),
                'camera_available': False, 'movement_requires_user_confirmation': False,
                'source': {'transport': bridge_status.get('control_transport'),
                           'reads': ['robot.health', 'robot.policies'], 'telemetry': 'robot.state'}}

    def _approach_scene(self, run, selection, generation, cancel):
        return TargetApproach(self, run, selection, generation, cancel).execute()

    def _check_request(self, run, generation, cancel):
        if (generation != self.generation or cancel.is_set() or self.closing
                or self.active != run['id']):
            raise RuntimeError('Request cancelled; no further action may run')

    def _action_timeout(self, seconds):
        return self.settings.lease_preparation_seconds + (seconds or 0) + 7

    def _action_response(self, action, result):
        if action == 'follow_person':
            follow = result['follow']
            if follow.get('target') == 'person':
                return 'Pollen person-follow mode is enabled. The camera is tracking a person.'
            return 'Pollen person-follow mode is enabled. The camera is searching for a person.'
        if action == 'stop' and result.get('follow') == {'enabled': False}:
            return 'Following is off. ' + result_message(action, result)
        if result.get('proximity_stop') and result.get('stop_verified'):
            return result['proximity_stop']
        if action in SIM_POLICY_ACTIONS:
            if not result.get('skill_observed') or not result.get('stop_verified'):
                raise RuntimeError(f'{action} completion was not verified')
            if action == 'roulade':
                if result.get('upright_verified') is not True:
                    raise RuntimeError('Rollover recovery was not verified')
                return 'Rollover completed. Upright posture and zero velocity verified.'
            return (f'{action} ran and ended. Zero commanded velocity verified. '
                    'Upright posture was not verified.')
        return result_message(action, result)

    def _preflight_status(self, run, generation, cancel, expected_control):
        deadline = time.monotonic() + 5.
        while True:
            evidence = self._robot_status()
            control = evidence.get('control') or {}
            state = evidence.get('state') or {}
            waiting_for_pose = (control.get('connected_channel') and not control.get('ready')
                                and evidence.get('movement_blocked_reason') == 'Fresh robot telemetry is required')
            if (not (evidence.get('rate_dip') or waiting_for_pose) or control.get('motion_blocked')
                    or not control.get('connected_channel', control.get('ready'))
                    or any(control.get(k) != expected_control.get(k) for k in ('manual_epoch', 'control_session'))
                    or any((state.get('safety') or {}).get(k) is not False for k in ('fallen', 'limp', 'picked_up'))
                    or not _stationary(state.get('move') or {}) or time.monotonic() + .2 >= deadline):
                return evidence
            cancel.wait(.2)
            with self.lock:
                self._check_request(run, generation, cancel)

    def _execute_selected(self, run, selection, generation, cancel, *, step_index=0, sequence=False):
        action, seconds = selection['action'], selection['seconds']
        target = {'target_degrees': selection['target_degrees']} if 'target_degrees' in selection else {}
        if 'gaze_heading' in selection:
            target['gaze_heading'] = selection['gaze_heading']
        if selection.get('stop_on_proximity'):
            target['stop_on_proximity'] = selection['stop_on_proximity']
        with self.lock:
            self._check_request(run, generation, cancel)
        # Re-read the API before motion. Keep this wait outside the
        # cancellation lock, including for chirp, whose controller skips health.
        evidence = self._preflight_status(run, generation, cancel, selection['control']) if action != 'stop' else None
        with self.lock:
            self._check_request(run, generation, cancel)
            if len(run.get('action_attempts', [])) != step_index or (not sequence and run.get('execution_attempted')):
                raise RuntimeError('This request already attempted its action; nothing was replayed')
            if action != 'stop':
                if time.monotonic() - self.last_viewer > 4:
                    raise RuntimeError('Dashboard disconnected; movement cancelled')
                if not evidence.get('movement_ready'):
                    raise RuntimeError(evidence.get('movement_blocked_reason') or 'Robot is not ready for movement')
                control = (self.bridge.status().get('shared_control') or {})
                expected = selection['control']
                if control.get('motion_blocked'):
                    raise RuntimeError(control.get('reason') or 'Previous action cleanup is unverified')
                if not control.get('ready') or not control.get('control_session'):
                    raise RuntimeError(self._readiness_reason(control))
                if any(expected.get(k) != control.get(k) or
                       (evidence.get('control') or {}).get(k) != control.get(k)
                       for k in ('manual_epoch', 'control_session')):
                    raise RuntimeError('Robot connection changed while planning; send a new request')
            # Durable at-most-once marker before enqueueing. A timeout/error or
            # restart cannot turn an uncertain result into another attempt.
            run.update(status='executing', execution_attempted=True,
                       response='Running the requested action.')
            attempt = {'action': action, 'seconds': seconds, 'completed': False, **target}
            run.setdefault('action_attempts', []).append(attempt)
            self._set_message(run)
            self.save(run)
            future = (self.bridge.begin('stop') if action == 'stop' else
                      self.bridge.begin_authorized(action, seconds,
                          {**selection['control'], 'proposal_id': run['id']}, **target))
        try:
            result = self.bridge.finish(future, self._action_timeout(seconds))
        except Exception as exc:
            with self.lock:
                attempt['completion_unknown'] = True
                if getattr(exc, 'control_result', None) is not None:
                    attempt['result'] = run['result'] = exc.control_result
                self._set_message(run)
                self.save(run)
            raise
        with self.lock:
            attempt['completed'] = True
            attempt['result'] = run['result'] = result
            self._set_message(run)
            self.save(run)
            response = ('Sent one short chirp.' if action == 'chirp' else
                        ('Head look-' + action.removeprefix('look_') + ' command accepted.'
                         if action.startswith('look_') else self._action_response(action, result)))
            run.setdefault('action_results', []).append({'action': action, 'seconds': seconds,
                                                         'result': result, 'response': response})
            self._check_request(run, generation, cancel)
            run.update(status='executing' if sequence else 'complete', response=response)
            self.save(run)
        return result

    def _execute_request(self, run, selection, generation, cancel):
        if 'actions' not in selection:
            return self._execute_selected(run, selection, generation, cancel)
        for index, step in enumerate(selection['actions']):
            if step['action'] == 'search_scene':
                motion_report = ' '.join(item['response'] for item in run['action_results'])
                scan = self._search_scene(run, {'search_target': step['target'], 'control': selection['control']},
                                          generation, cancel)
                with self.lock:
                    self._check_request(run, generation, cancel)
                    run['response'] = f"{motion_report} {run['response']}"
                    run['result'] = {'actions': copy.deepcopy(run['action_results']), 'search': scan}
                    return run['result']
            result = self._execute_selected(run, {**step, 'seconds': step.get('seconds'),
                'control': selection['control']}, generation, cancel, step_index=index, sequence=True)
            if (index + 1 < len(selection['actions']) and 'target_degrees' in step
                    and result.get('angle_target_reached') is not True):
                raise RuntimeError('The turn target was missed. The remaining actions were cancelled.')
        with self.lock:
            self._check_request(run, generation, cancel)
            result = {'actions': copy.deepcopy(run['action_results'])}
            run.update(status='complete', result=result,
                       response=' '.join(step['response'] for step in run['action_results']))
            return result

    def _action_reply(self, run, evidence, cancel, fallback):
        # This planner request is text-only. No action dispatcher is attached.
        reply_started = time.monotonic()
        try:
            folder = self.path / (run['id'] + '-artifacts') / 'action-reply'
            if self.direct_replies:
                report = direct_action_reply(run['message'], evidence[:2200], folder)
            else:
                report = self.planner(run['message'], {'action_report': evidence[:2200]}, folder, cancel)
            reply = report.get('response')
            if report.get('ok') and isinstance(reply, str) and reply.strip():
                return reply.strip(), 'model'
        except Exception:
            pass
        finally:
            run.setdefault('timings', {})['action_reply_s'] = round(time.monotonic() - reply_started, 4)
        return fallback, 'controller'

    def _turn(self, key, generation):
        run = self.runs[key]
        began = time.monotonic()
        run['timings'] = {}
        context = None
        tools = None
        cancel = self.cancel
        try:
            with self.lock:
                self._check_request(run, generation, cancel)
                self.conversation.control_context(run.get('control_context'))
                context = self.conversation.context()
            if SIMULATION and hasattr(self.bridge, 'available_policy_actions'):
                session = (run.get('control_context') or {}).get('control_session')
                context['policy_actions'] = self.bridge.available_policy_actions(session)
            if SIMULATION:
                # Keep obsolete CPU preflight failures in the visible transcript.
                # Exclude those no-action turns from the planner's context.
                history = context['history']
                boundaries = [i for i, message in enumerate(history) if message.get('role') == 'user']
                for start, end in reversed(list(zip(boundaries, boundaries[1:] + [len(history)]))):
                    turn = history[start:end]
                    if any(message.get('role') == 'assistant'
                           and isinstance(message.get('content'), str)
                           and message['content'].startswith((
                               'Request failed: Robot CPU temperature is unavailable',
                               'An earlier simulation request did not execute. CPU temperature does not apply'))
                           for message in turn):
                        del history[start:end]

            tools = TurnTools(self, run, generation, cancel, simulation=SIMULATION,
                              vision_enabled=direct_vision_enabled)

            planner_started = time.monotonic()
            try:
                decision = self.planner(run['message'], context, self.path / (key + '-artifacts') / 'planner',
                                        cancel, tool_handler=tools.dispatch)
            except ClarificationReady as ready:
                run['timings']['selection_s'] = round(time.monotonic() - planner_started, 4)
                # The acknowledged handoff ends this agent turn without
                # creating a control permit or action.
                with self.lock:
                    self._check_request(run, generation, cancel)
                    run.update(status='complete', response=ready.question,
                               clarification={'question': ready.question,
                                              'pending_duration_text': ready.pending_duration_text})
                    self.conversation.append_turn(run['message'], ready.question)
            except ProposalReady as ready:
                run['timings']['selection_s'] = round(time.monotonic() - planner_started, 4)
                self._finish_selected_action(run, ready, generation, cancel)
            else:
                # Includes any read-only tools and vision calls inside the agent loop.
                run['timings']['agent_turn_s'] = round(time.monotonic() - planner_started, 4)
                self._finish_planner_reply(run, decision, tools, generation, cancel)
        except Exception as exc:
            self._record_failure(run, exc, tools, generation, cancel)
        finally:
            with self.lock:
                run['timings']['total_s'] = round(time.monotonic() - began, 4)
                if generation != self.generation and run['status'] == 'complete':
                    run.update(status='cancelled', response=CANCELLED_REPLY, reply_source='controller')
                self._set_message(run)
                self.save(run)
                if self.active == key:
                    self.active = None

    def _finish_selected_action(self, run, ready, generation, cancel):
        """Run the action Hermes selected, then record its reply and tool-call history."""
        # PersistentPlanner acknowledges that the agent turn has ended before
        # execution. Its idle worker may be reused; the old agent cannot resume.
        # No successful action result is fed back into the ended loop.
        action_started = time.monotonic()
        search = 'search_target' in ready.action
        approach = 'approach_target' in ready.action
        if 'turn_direction' in ready.action:
            result = self._turn_until_visible(run, ready.action, generation, cancel)
        elif search:
            result = self._search_scene(run, ready.action, generation, cancel)
        elif approach:
            result = self._approach_scene(run, ready.action, generation, cancel)
        else:
            result = self._execute_request(run, ready.action, generation, cancel)
        run.setdefault('timings', {})['action_s'] = round(time.monotonic() - action_started, 4)
        ready.event['result'] = {'ok': True, 'executed': True, **result}
        if search or approach or 'search' in result:
            fallback = scene_reply(result.get('search', result))
        else:
            step = run['action_results'][-1]
            fallback = motion_reply(step['action'], step['result'])
        with self.lock:
            self._check_request(run, generation, cancel)
            evidence = result['stop_reason'] if approach else run['response']
            if approach and not result['arrival_verified']:
                evidence = f"Arrival at the {result['target']} was not confirmed. {evidence}"
            run.update(response=fallback, reply_source='controller')
            if SIMULATION:
                run['status'] = 'thinking'
                self.save(run)
        if SIMULATION:
            # The reply model receives recorded evidence after execution.
            reply, source = self._action_reply(run, evidence, cancel, fallback)
            with self.lock:
                self._check_request(run, generation, cancel)
                run.update(status='complete', response=reply, reply_source=source)
        with self.lock:
            if generation == self.generation:
                # Keep the actual call and its bounded execution evidence so
                # later turns learn to call tools, rather than imitate success prose.
                call_id = 'action_' + run['id']
                outcome = {'ok': True, 'executed': True, 'actions': [
                    {'action': step['action'], 'response': step['response']}
                    for step in run.get('action_results', [])]}
                if search and 'target' not in result:
                    outcome['scene_views'] = result['views']
                elif search:
                    outcome['search'] = {k: result[k] for k in ('target', 'found')}
                    if result['found']:
                        outcome['search']['view'] = result['view']
                if not search and not approach and 'search' in result:
                    outcome['search'] = result['search']
                if approach:
                    outcome['approach'] = {k: result[k] for k in
                                           ('target', 'bursts', 'forward_distance_m', 'arrival_verified')}
                action_history = [
                    {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': call_id, 'type': 'function', 'function': {
                            'name': ready.event['name'],
                            'arguments': json.dumps(ready.event['arguments'])}}]},
                    {'role': 'tool', 'tool_call_id': call_id, 'content': json.dumps(outcome)}]
                self.conversation.update(self.conversation.context()['history'] + [
                    {'role': 'user', 'content': run['message']}, *action_history,
                    {'role': 'assistant', 'content': run['response']}])

    def _finish_planner_reply(self, run, decision, tools, generation, cancel):
        """Complete a turn that ended without a physical selection, including camera chains."""
        if tools is not None and tools.selected is not None:
            raise RuntimeError('Planner did not end after selecting an action; nothing was executed')
        if tools.clarification is not None:
            raise RuntimeError('Planner did not end after selecting a clarification; nothing was executed')
        run['hermes'] = decision
        if not decision.get('ok'):
            raise RuntimeError(decision.get('error', 'Hermes did not finish'))
        if tools.chain_started:
            completed = run.get('action_results', [])
            summary = ' '.join(step['response'] for step in completed)
            last_event = run['tool_events'][-1]
            observation = ''
            if last_event['name'] == 'inspect_scene':
                camera_result = last_event.get('result', {})
                observation = camera_result.get('answer') or camera_result.get('error', '')
            arrival_note = ('Arrival was not verified.'
                            if any(step['seconds'] for step in completed) else '')
            response = ' '.join(part for part in (summary, observation, arrival_note) if part)
            if last_event['name'] == 'inspect_scene':
                fallback = scene_reply(last_event.get('result') or {})
            else:
                step = completed[-1]
                fallback = motion_reply(step['action'], step['result'])
            if SIMULATION or self.direct_replies:
                response, run['reply_source'] = self._action_reply(run, response, cancel, fallback)
                with self.lock:
                    self._check_request(run, generation, cancel)
            else:
                response, run['reply_source'] = fallback, 'controller'
            run.update(status='complete', response=response, result={'actions': completed,
                       'arrival_verified': False})
            if decision.get('messages') and decision['messages'][-1]['role'] == 'assistant':
                decision['messages'][-1]['content'] = response
        else:
            run.update(status='complete', response=decision.get('response') or 'What would you like me to do?')
            if decision.get('reply_source') == 'controller':
                run['reply_source'] = 'controller'
        with self.lock:
            if generation == self.generation:
                if decision.get('messages'):
                    self.conversation.update(decision['messages'])
                else:
                    self.conversation.append_turn(run['message'], run['response'])

    def _record_failure(self, run, exc, tools, generation, cancel):
        """Mark the turn failed or cancelled and report what was and was not executed."""
        with self.lock:
            cancelled = generation != self.generation
            completed = run.get('action_results', [])
            attempted_unknown = any(not attempt['completed'] for attempt in run.get('action_attempts', []))
            if cancelled:
                fallback = CANCELLED_REPLY
            elif attempted_unknown:
                fallback = 'Oh, I couldn’t tell how that last move went.'
            elif completed:
                fallback = 'Oh, I got partway but couldn’t finish.'
            else:
                fallback = FAILED_REPLY
            run.update(status='cancelled' if cancelled else 'failed', response=fallback,
                       reply_source='controller', error=str(exc)[-1200:])
            if getattr(exc, 'control_result', None) is not None:
                run['result'] = exc.control_result
            if getattr(exc, 'control_diagnostics', None) is not None:
                run['control_diagnostics'] = copy.deepcopy(exc.control_diagnostics)
            if tools is not None and tools.selected is not None:
                event = run['tool_events'][-1]
                event['result'] = {'ok': False, 'retryable': False, 'error': str(exc),
                                   **({'completion_unknown': True} if attempted_unknown
                                      else {'executed': bool(completed) or run.get('result', {}).get('executed', False)}),
                                   **({'actions': copy.deepcopy(completed)} if completed else {}),
                                   **({'control_result': copy.deepcopy(run['result'])} if 'result' in run else {}),
                                   **({'operator_stop': copy.deepcopy(run['operator_stop'])} if 'operator_stop' in run else {})}
            outcome = ('The last attempted action has unknown completion.' if attempted_unknown else
                       'No further action was executed.' if completed or any(
                           event.get('result', {}).get('executed') for event in run.get('tool_events', []))
                       else 'No physical action was executed.')
            report_failure = (SIMULATION or self.direct_replies) and run.get('tool_events') and not self.closing
            if report_failure:
                if cancelled:
                    evidence = 'The operator cancelled this request. Completion of the requested task was not confirmed.'
                    stop = run.get('operator_stop', {})
                    evidence += ' The duck is stopped.' if stop.get('stop_verified') else ' Physical stop is unverified.'
                else:
                    evidence = f"The request failed. {run['error']}. {outcome}"
                if attempted_unknown:
                    evidence += ' The last motion is unconfirmed.'
                if completed and not cancelled:
                    evidence += ' Recorded steps: ' + ' '.join(step['response'] for step in completed)
        if report_failure:
            # Stop has already revoked motion. Only the cancelled turn's text
            # summary gets a fresh event so it can report the interruption.
            reply, source = self._action_reply(run, evidence, threading.Event() if cancelled else cancel, fallback)
            with self.lock:
                if cancelled or generation == self.generation:
                    run.update(response=reply, reply_source=source)
                else:
                    run.update(status='cancelled', response=CANCELLED_REPLY, reply_source='controller')
        with self.lock:
            if generation == self.generation:
                self.conversation.append_turn(run['message'],
                    ('Request failed: ' + run['response'] + ' ' + outcome).rstrip())

    def confirm_action(self, payload):
        raise ValueError('Action reviews are no longer accepted. Send a new request.')

    def cancel_action(self, payload):
        raise ValueError('Action reviews are no longer accepted. Use Stop to cancel the current request.')
