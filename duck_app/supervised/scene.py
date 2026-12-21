# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera inspection and search for the supervised dashboard."""
import hashlib
import math
import time

from ..perception.approach_geometry import associate_target, visual_target_box
from ..config import PHYSICAL_NAVIGATION
from ..perception.cosmos import CosmosCancelled, CosmosError
from ..transport.direct_bridge import DirectBridge
from ..perception.tof_protocol import approach_clearance_m

# Camera searches and adaptive camera chains share these ceilings.
CAMERA_SEARCH_MAX_SECONDS = 60
CAMERA_SEARCH_MAX_MOVES = 4


class SceneActions:
    """Camera, gaze and clearance operations on an active supervised request."""

    target_location_max_age_s = 2.5

    def _inspect(self, run, args, generation, cancel, *, view=None, after=None, locate=None, tracker=None):
        """One fresh head-camera frame to the vision model. Never moves the robot or its head."""
        with self.lock:
            self._check_request(run, generation, cancel)
            run['stage'] = 'cosmos'
        started = time.monotonic()
        try:
            geometry = depth = None
            requested_at = time.monotonic()
            paired = locate and hasattr(self.bridge, 'capture_observation')
            selected = run.get('selected_action') or {}
            approaching = bool(locate and selected.get('approach_target') == locate)
            capture_options = {}
            while True:
                if paired:
                    frame, metadata, geometry, snapshot = self.bridge.capture_observation(
                        run['control_context']['control_session'], **capture_options)
                    state = snapshot['state']
                    pose_before = {'odom': state.get('odom'), 'head': state.get('head')}
                else:
                    frame, metadata = self.bridge.take_frame(**capture_options)
                finished = time.monotonic()
                capture_delay = finished - requested_at
                age = metadata.get('frame_age_ms')
                if after is None:
                    break
                reference = finished if paired and metadata.get('capture_t_ns') is not None else requested_at
                if type(age) in (float, int) and 0 <= age < (reference-after)*1000:
                    break
                direct = isinstance(self.bridge, DirectBridge) or getattr(self.bridge, 'fresh_capture_retry', False)
                wait_limit = 5. if direct else .5
                if (not (direct or approaching) or finished - started >= wait_limit
                        or type(age) not in (float, int) or not math.isfinite(age) or age < 0):
                    raise RuntimeError('No fresh camera frame arrived after the head settled')
                if direct:
                    capture_options = {'deadline': started + wait_limit}
                cancel.wait(.08)
                with self.lock:
                    self._check_request(run, generation, cancel)
                requested_at = time.monotonic()
            # Acquisition can span several rejected exposures. Age the accepted
            # image from its own timestamp when mediad paired it with a pose.
            exposure = (finished - age/1000 if paired and metadata.get('capture_t_ns') is not None
                        and isinstance(age, (int, float)) and age >= 0 else requested_at)
            capture = f'inspect-{len(run.get("tool_events", []))}'
            folder = self.path / (run['id'] + '-artifacts') / (f'{capture}-{view}' if view else capture)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'camera.jpg').write_bytes(frame)
            run['image'] = {**metadata, 'sha256': hashlib.sha256(frame).hexdigest()}
            run['timings']['capture_s'] = round(time.monotonic() - started, 4)
            analyzed = time.monotonic()
            box = location_error = None
            camera_file = folder / 'camera.jpg'
            reacquire = bool(locate and args.get('reacquire_target'))
            source = 'cosmos'
            if tracker is not None:
                box = tracker.locate(camera_file)
                result = {'answer': 'Yes' if box else 'Unconfirmed', 'model': 'opencv'}
                source = 'opencv'
            elif not reacquire:
                result = self.analyzer.analyze(camera_file, args['question'], folder, cancel)
            if tracker is None and locate and (
                    reacquire or (not result.get('truncated') and result['answer'].lower().strip(' .!') == 'yes')):
                question = (f'Locate the {locate}. Return its tight bounding box as [left,top,right,bottom] '
                            'on a 0-1000 scale. Return [] if absent.')
                location = self.analyzer.analyze(camera_file, question, folder / 'locate', cancel, bounding_box=True)
                size = location.get('source_size')
                if (location.get('truncated') or not size or size != location.get('inference_size')
                        or time.monotonic() - exposure > self.target_location_max_age_s):
                    raise RuntimeError('The target location was stale or its camera geometry could not be verified')
                try:
                    box = visual_target_box(location.get('answer'))
                except RuntimeError as exc:
                    # Another head angle can disambiguate or reveal a clipped target.
                    location_error = str(exc)
                if reacquire:
                    result = {**location, 'answer': 'Yes' if box else 'Unconfirmed'}
            if box is not None and not paired:
                location_error = 'A camera frame paired with robot pose is required to approach the target.'
                box = None
            if box is not None and geometry is not None:
                try:
                    depth = associate_target(box, metadata, snapshot, geometry, capture_delay,
                                             broad_target=approaching)
                except (KeyError, ValueError, TypeError, RuntimeError) as exc:
                    depth = {'status':'invalid_geometry','reason':str(exc)}
            if PHYSICAL_NAVIGATION and box and (run.get('selected_action') or {}).get('approach_target') == locate:
                if (metadata.get('intrinsics') or {}).get('calibrated') is not True:
                    raise RuntimeError('Physical approach requires calibrated camera intrinsics')
                if (depth or {}).get('status') not in ('measured', 'depth_ambiguous', 'no_beam_on_target'):
                    raise RuntimeError('Physical approach requires synchronized camera, robot pose and ToF geometry')
            run['timings']['tracking_s' if source == 'opencv' else 'cosmos_s'] = round(time.monotonic() - analyzed, 4)
        except CosmosCancelled:
            raise
        except (CosmosError, RuntimeError, TimeoutError, OSError, ValueError, KeyError) as exc:
            with self.lock:
                self._check_request(run, generation, cancel)
                run.pop('stage', None)
            return {'ok': False, 'error': str(exc)[-300:], 'retryable': False}
        with self.lock:
            self._check_request(run, generation, cancel)
            run.pop('stage', None)
            run['result'] = {k: result.get(k) for k in ('answer', 'truncated', 'model', 'source_image_sha256')}
        return {'ok': True, 'answer': result['answer'], 'truncated': bool(result.get('truncated')),
                **({'location_error': location_error} if location_error else {}),
                **({'target_depth': depth} if depth else {}),
                **({'bbox': box, 'image': metadata, 'pose_before': pose_before,
                    'camera_file': str(camera_file), 'box_source': source} if box is not None else {})}

    def _wait_for_search_gaze(self, run, generation, cancel, head):
        joints = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
        goal = [head.get(joint) for joint in joints]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in goal):
            raise RuntimeError('Robotd did not return a valid gaze target')
        deadline = time.monotonic() + 5
        stable_since = first_sample = None
        while time.monotonic() < deadline:
            with self.lock:
                self._check_request(run, generation, cancel)
            robot = self.bridge.status()
            if (robot.get('shared_control') or {}).get('control_session') != run['control_context']['control_session']:
                raise RuntimeError('Robot connection changed during the search')
            state = robot.get('state') or {}
            measured, stamp = state.get('head'), state.get('t')
            in_position = (isinstance(measured, list) and len(measured) == len(goal) and stamp is not None
                           and all(type(value) in (int, float) and abs(value - target) <= .09
                                   for value, target in zip(measured, goal)))
            now = time.monotonic()
            if not in_position:
                stable_since = first_sample = None
            elif stable_since is None:
                stable_since, first_sample = now, stamp
            elif now - stable_since >= .2 and stamp != first_sample:
                return now
            cancel.wait(.05)
        raise RuntimeError('Could not verify the requested head position')

    def _turn_until_visible(self, run, selection, generation, cancel):
        target = selection['search_target']
        direction = selection['turn_direction']
        # Observe while stationary so vision inference latency cannot extend a turn.
        deadline = time.monotonic() + min(CAMERA_SEARCH_MAX_SECONDS, self.settings.agent_timeout_seconds)
        seconds = min(1., self.settings.max_motion_seconds or 1.)
        result = {'target': target, 'found': False, 'turns': 0, 'views': []}
        after = None
        while True:
            view = 'current' if after is None else f'after-turn-{result["turns"]}'
            observation = self._inspect(run, {'question': f'Do you see the {target}?'}, generation,
                                        cancel, view=view, after=after)
            result['views'].append({'view': view, **observation})
            answer = observation.get('answer', '').strip().casefold().rstrip('.!')
            if not observation.get('ok') or observation.get('truncated') or answer not in ('yes', 'no'):
                response = f'I could not confirm whether the {target} was visible. I stopped the search.'
                break
            if answer == 'yes':
                result.update(found=True, view=view)
                response = (f'The {target} was already in frame. I did not turn.' if after is None else
                            f'I spotted the {target} after turning {direction} and stopped.')
                break
            if result['turns'] >= CAMERA_SEARCH_MAX_MOVES or time.monotonic() + seconds >= deadline:
                response = f'I reached the search limit without seeing the {target}.'
                break
            outcome = self._execute_selected(run, {'action': 'turn_' + direction, 'seconds': seconds,
                'control': selection['control']}, generation, cancel, step_index=result['turns'], sequence=True)
            if outcome.get('stop_verified') is not True:
                raise RuntimeError('The turn stopped without verified zero velocity; ending the search')
            result['turns'] += 1
            after = time.monotonic()
            cancel.wait(.4)
        with self.lock:
            self._check_request(run, generation, cancel)
            run.update(status='complete', result=result, response=response)
        return result

    def _search_scene(self, run, selection, generation, cancel, *, finish=True, locate=False,
                      directions=None, view_prefix='', deadline=None):
        target = selection['search_target']
        if deadline is None:
            deadline = time.monotonic() + min(CAMERA_SEARCH_MAX_SECONDS, self.settings.agent_timeout_seconds)
        if target is None:
            question = 'Describe the visible objects and surroundings in one short sentence.'
            directions = ('right', 'center', 'left')
            progress = 'Looking around.'
        else:
            question = f'Is there exactly one visible {target}?' if locate else f'Do you see the {target}?'
            directions = directions or ('current', 'right', 'center', 'left', 'down')
            progress = f'Searching for the {target}.'
        views = []
        result = {'views': views}
        if target is not None:
            result.update(target=target, found=False)
        with self.lock:
            self._check_request(run, generation, cancel)
            run.update(status='executing', response=progress, search_views=views)
            self._set_message(run)
            self.save(run)

        # Pass through center between sides. Keep each camera check separate from
        # the move and wait for the measured joints and a newer video frame.
        for view in directions:
            with self.lock:
                self._check_request(run, generation, cancel)
            if time.monotonic() >= deadline:
                break
            after = None
            if view_prefix and view == 'current':
                after = time.monotonic()
                cancel.wait(.4)
            if view != 'current':
                outcome = self._execute_selected(run, {
                    'action': 'look_' + view, 'seconds': None, 'control': selection['control'],
                }, generation, cancel, step_index=len(run.get('action_results', [])), sequence=True)
                after = self._wait_for_search_gaze(run, generation, cancel, outcome.get('head') or {})
                outcome['pose_verified'] = True
                cancel.wait(.4)
            evidence = self._inspect(run, {'question': question}, generation, cancel, view=view_prefix + view, after=after,
                                     locate=target if locate else None)
            view_result = {'view': view, **evidence}
            if target is not None:
                answer = evidence.get('answer', '').casefold().strip().rstrip(' .!')
                detection = 'unclear'
                if evidence.get('ok') and not evidence.get('truncated'):
                    detection = {'yes': 'found', 'no': 'absent'}.get(answer, 'unclear')
                    if locate and detection == 'found' and not evidence.get('bbox'):
                        detection = 'unclear'
                view_result['detection'] = detection
            if locate and view in ('current', 'center', 'down'):
                robot = self.bridge.status()
                state = robot.get('state') or {}
                head = state.get('head') or []
                if len(head) == 4 and abs(head[2]) < .10:
                    try:
                        nearest = approach_clearance_m(robot.get('tof') or {})
                    except RuntimeError:
                        nearest = None
                    view_result['forward_tof'] = {'nearest_m': nearest, 'at': time.monotonic(),
                                                  'odom': state.get('odom')}
            views.append(view_result)
            self.save(run)
            if view_result.get('detection') == 'found':
                result.update(found=True, view=view)
                break
            if not evidence.get('ok'):
                break

        if target is None:
            headings = {'right': 'To the right', 'center': 'Straight ahead', 'left': 'To the left'}
            observations = [
                f"{headings[view['view']]}: {view['answer'].strip()}"
                for view in views if view.get('ok') and not view.get('truncated') and view.get('answer', '').strip()
            ]
            if len(observations) < len(directions):
                observations.append('I couldn’t get a clear description from every view.' if observations
                                    else 'I couldn’t get a clear view from the head camera.')
                if views and views[-1].get('error'):
                    observations.append(views[-1]['error'])
            response = ' '.join(observations)
        elif result['found']:
            where = {'current': 'in the current view', 'left': 'while looking left',
                     'right': 'while looking right', 'center': 'straight ahead',
                     'down': 'while looking down', 'up': 'while looking up'}[result['view']]
            response = f'I spotted the {target} {where}.'
        elif len(views) == len(directions) and all(view['detection'] == 'absent' for view in views):
            response = f'I checked five head-camera views and didn’t see the {target}.'
        else:
            response = f'I couldn’t confirm the {target} in the views I checked.'
            if views and views[-1].get('error'):
                response += ' ' + views[-1]['error'] + '.'
        with self.lock:
            self._check_request(run, generation, cancel)
            if finish:
                run.update(status='complete', response=response, result=result)
        return result
