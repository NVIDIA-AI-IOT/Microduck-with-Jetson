# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool selection, camera-chain budgets and the action handoff for one chat turn."""
import copy
import re
import time

from ..config import PHYSICAL_NAVIGATION
from ..agent.planner_protocol import PlannerHandoff
from ..agent.robot_tools import POSTURE_TOOLS, validate_direct_inspect, validate_direct_search, validate_tool
from .scene import CAMERA_SEARCH_MAX_MOVES, CAMERA_SEARCH_MAX_SECONDS

# Total movement a camera chain may add between observations.
CAMERA_CHAIN_MOTION_SECONDS = 5


class ProposalReady(PlannerHandoff):
    """Ends the owned model turn immediately, before another tool can be chosen."""

    def __init__(self, action, event):
        super().__init__('One action selected; end the model turn before execution')
        self.action = copy.deepcopy(action)
        self.event = event


class ClarificationReady(PlannerHandoff):
    """End a model turn with an explicit question, without selecting an action."""

    def __init__(self, question, pending_duration_text):
        super().__init__('Clarification selected; end the model turn without execution')
        self.question = question
        self.pending_duration_text = pending_duration_text


class TurnTools:
    """Enforce selection and chaining rules while the planner owns this turn."""

    def __init__(self, app, run, generation, cancel, *, simulation, vision_enabled):
        self.app = app
        self.run = run
        self.generation = generation
        self.cancel = cancel
        self.simulation = simulation
        self.vision_enabled = vision_enabled
        self.selected = self.clarification = self.last_inspection = None
        self.inspection_attempted = self.chain_started = False
        self.chain_moves = set()
        self.camera_followup_requested = bool(re.search(
            r"\b(?:camera|look|see|inspect|scan|search|watch|observe|show|describe|visible|in frame)\b"
            r"|\bwhat(?:['’]s| is) (?:ahead|in front)\b", run['message'], re.IGNORECASE))
        self.chain_deadline = time.monotonic() + min(CAMERA_SEARCH_MAX_SECONDS, app.settings.agent_timeout_seconds)

    def select(self, choice, event, *, require_context=False):
        with self.app.lock:
            self.app._check_request(self.run, self.generation, self.cancel)
            control = self.run['control_context'] if require_context else self.run.get('control_context') or {}
            self.selected = {**choice, 'control': copy.deepcopy(control)}
            self.run['selected_action'] = copy.deepcopy(self.selected)
        raise ProposalReady(self.selected, event)

    def dispatch(self, name, arguments):
        with self.app.lock:
            self.app._check_request(self.run, self.generation, self.cancel)
            if self.selected is not None:
                raise RuntimeError('One action was already selected for this request')
            if self.clarification is not None:
                raise RuntimeError('A clarification was already selected for this request')
            event = {'name': name, 'arguments': copy.deepcopy(arguments)}
            self.run.setdefault('tool_events', []).append(event)
        try:
            result = self.handle(name, arguments, event)
            event['result'] = result
            self.app.save(self.run)
            return result
        except ProposalReady:
            event['result'] = {'ok': True, 'executed': False, 'selected': True}
            self.app.save(self.run)
            raise
        except ClarificationReady as ready:
            event['result'] = {'ok': True, 'executed': False, 'clarification': True,
                               'question': ready.question,
                               'pending_duration_text': ready.pending_duration_text}
            self.app.save(self.run)
            raise
        except Exception as exc:
            event['result'] = {'ok': False, 'executed': False, 'retryable': False, 'error': str(exc)}
            self.app.save(self.run)
            raise

    def handle(self, name, arguments, event):
        if name in {'look_around', 'search_scene', 'approach_scene'}:
            if name == 'look_around' and arguments != {}:
                raise ValueError('look_around takes no arguments')
            approach = name == 'approach_scene'
            if not self.vision_enabled() or approach and not (self.simulation or PHYSICAL_NAVIGATION):
                raise RuntimeError('This visual action is unavailable for the current robot connection')
            if self.chain_started:
                raise RuntimeError('A movement chain is already active for this request')
            if self.inspection_attempted and self.last_inspection is None:
                raise RuntimeError('The preceding camera inspection did not succeed')
            target = validate_direct_search(arguments, approach=approach)
            choice = {'approach_target' if approach else 'search_target': target}
            if 'turn_direction' in arguments:
                choice['turn_direction'] = arguments['turn_direction']
            self.select(choice, event, require_context=True)
        if name == 'inspect_scene':
            if not self.vision_enabled():
                raise RuntimeError('No vision model is configured; camera questions are unavailable.')
            inspected_at = time.monotonic()
            self.inspection_attempted = True
            self.last_inspection = None
            result = self.app._inspect(self.run, validate_direct_inspect(arguments), self.generation, self.cancel)
            self.last_inspection = (inspected_at if result.get('ok')
                               and not result.get('truncated') else None)
            return result
        canonical_name = 'robot_action' if name in POSTURE_TOOLS else name
        args = validate_tool(name, arguments, self.app.settings, explicit_duration=True)
        if canonical_name == 'robot_status':
            return self.app._robot_status()
        elif canonical_name == 'robot_clarify':
            with self.app.lock:
                self.app._check_request(self.run, self.generation, self.cancel)
                self.clarification = copy.deepcopy(args)
            raise ClarificationReady(args['clarification'], args['pending_duration_text'])
        if canonical_name == 'robot_sequence':
            steps = args['actions']
            if args.get('continue_after') and self.camera_followup_requested:
                return self.camera_chain(steps)
            choice = {'actions': copy.deepcopy(steps)}
        elif canonical_name in {'robot_action', 'play_sound', 'robot_look', 'robot_follow'}:
            action = 'chirp' if canonical_name == 'play_sound' else args['action']
            if action not in self.app.ACTIONS | {'stop', 'follow_person'}:
                raise RuntimeError('This action is unavailable')
            choice = {'action': action, 'seconds': args.get('seconds')}
        else:
            raise RuntimeError('Camera work is paused. Use robot status or request a movement.')
        if self.chain_started:
            raise RuntimeError('Use one bounded step and a fresh camera check within this chain')
        self.select(choice, event)

    def camera_chain(self, steps):
        self.chain_started = True
        completed = self.run.get('action_results', [])
        total_seconds = sum(item['seconds'] or 0 for item in completed)
        angle_count = sum('target_degrees' in step for step in steps)
        if angle_count:
            timed_seconds = sum(step.get('seconds') or 0 for step in steps
                                if 'target_degrees' not in step)
            angle_budget = (CAMERA_CHAIN_MOTION_SECONDS - total_seconds - timed_seconds) / angle_count
            if angle_budget <= 0:
                raise RuntimeError('The camera chain movement budget was reached')
            steps = [{**step, 'seconds': min(step['seconds'], angle_budget)}
                     if 'target_degrees' in step else step for step in steps]
        moves = {(step['action'], step.get('target_degrees'),
                  None if 'target_degrees' in step else step.get('seconds'))
                 for step in steps}
        block_seconds = sum(step.get('seconds') or 0 for step in steps)
        if not self.vision_enabled() or time.monotonic() >= self.chain_deadline:
            raise RuntimeError('The camera chain is unavailable or its time budget expired')
        if (len(completed) + len(steps) > CAMERA_SEARCH_MAX_MOVES or moves & self.chain_moves
                or total_seconds + block_seconds > CAMERA_CHAIN_MOTION_SECONDS):
            raise RuntimeError('The camera chain movement budget was reached')
        if (completed or self.inspection_attempted) and (self.last_inspection is None
                or time.monotonic() - self.last_inspection > 5):
            raise RuntimeError('A fresh successful camera inspection is required before another step')
        first_step = len(completed)
        self.chain_moves.update(moves)
        self.last_inspection = None
        for index, step in enumerate(steps, start=first_step):
            if time.monotonic() >= self.chain_deadline:
                raise RuntimeError('The camera chain time budget expired')
            action_result = self.app._execute_selected(self.run, {**step, 'seconds': step.get('seconds'),
                'control': copy.deepcopy(self.run['control_context'])},
                self.generation, self.cancel, step_index=index, sequence=True)
            if action_result.get('angle_target_reached') is False:
                raise RuntimeError('The turn target was missed. The camera chain stopped.')
        results = self.run['action_results']
        last_result = results[-1]['result']
        return {
            'ok': True, 'executed': True,
            'response': ' '.join(item['response'] for item in results[first_step:]),
            'arrival_verified': False,
            **({'turn_feedback': last_result['turn_feedback']} if 'turn_feedback' in last_result else {}),
            'next': 'Call inspect_scene for the requested camera check before any further movement.',
        }
