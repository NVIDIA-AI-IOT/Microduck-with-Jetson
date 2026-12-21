# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object approach: find the target with the head camera, then let Pollen's follower walk to it."""

import math
import time

from ..config import MODEL_PROFILE
from ..perception.approach_geometry import target_heading
from ..perception.tof_protocol import APPROACH_STOP_DISTANCE_M
from .follow import detection_packet, follow_config, object_detection_stream

# A path blocker counts as separate from the target only when it is this much nearer.
BLOCKER_BEFORE_TARGET_M = 0.06
# Head yaw beyond this means the camera is not looking along the body.
HEAD_TURNED_RAD = 0.09


class TargetApproach:
    """One request's search, follower hand-off and arrival evidence."""

    def __init__(self, app, run, selection, generation, cancel):
        self.app = app
        self.run = run
        self.selection = selection
        self.generation = generation
        self.cancel = cancel
        self.target = selection['approach_target']
        self.deadline = time.monotonic() + app.settings.agent_timeout_seconds
        self.result = {
            'target': self.target,
            'bursts': 0,
            'forward_distance_m': 0.0,
            'arrival_verified': False,
        }

    def execute(self):
        config = follow_config()
        if config is None:
            raise RuntimeError('Object approach needs Pollen’s follower, which this robot connection does not provide')
        search = self.app._search_scene(
            self.run,
            {**self.selection, 'search_target': self.target},
            self.generation,
            self.cancel,
            finish=False,
            locate=True,
            deadline=self.deadline,
        )
        self.result['search'] = search
        self.reason = 'I couldn’t locate a single matching object in the head-camera views.'
        if search['views'] and search['views'][-1].get('error'):
            self.reason = search['views'][-1]['error']
        if search['found']:
            self.follow_object(config, search['views'][-1])
        return self.finish()

    def follow_object(self, config, first):
        """Give Pollen fresh target detections and end the one-shot request at its standoff."""
        samples = self.result['follower_samples'] = []
        self.result['controller'] = 'pollen_follow'
        use_tracker = MODEL_PROFILE.name == 'jetson-hil'
        if use_tracker and abs(first['pose_before']['head'][2]) > HEAD_TURNED_RAD:
            # With the tracker, Pollen keeps the head still while it steers the body toward the
            # target, so a target found with the head turned drifts out of the fixed view.
            first = self.face_target(first)
            if first is None:
                return
        image = first['image']
        start = time.monotonic()
        last_seen = start
        origin = first['pose_before']['odom']['position']
        settled_since = None
        settled_position = None
        previous_blocker = False
        self.reason = 'The time limit was reached before arrival could be verified.'
        if use_tracker:
            from .target_tracker import TargetTracker
            tracker = TargetTracker(first['camera_file'], first['bbox'])
        with object_detection_stream(config, image, track_head=False if use_tracker else None) as publish:
            try:
                self.act('follow_person')
                while time.monotonic() < self.deadline:
                    with self.app.lock:
                        self.app._check_request(self.run, self.generation, self.cancel)
                    before = time.monotonic()
                    question = {'question': f'Is there exactly one visible {self.target}?'}
                    if use_tracker and tracker is None:
                        question['reacquire_target'] = True
                    view = self.app._inspect(
                        self.run, question, self.generation, self.cancel, locate=self.target,
                        view=f'follow-{len(samples)}', tracker=tracker if use_tracker else None)
                    if use_tracker:
                        if not view.get('bbox'):
                            tracker = None
                        elif tracker is None:
                            tracker = TargetTracker(view['camera_file'], view['bbox'])
                    now = time.monotonic()
                    state = self.app.bridge.status()['state']
                    follow = state.get('follow')
                    if not follow:
                        raise RuntimeError('Pollen stopped following before arrival')
                    image = view.get('image', image)
                    packet = detection_packet(view, image, now - before)
                    exposure = before - image.get('frame_age_ms', 0) / 1000
                    if now - exposure >= 1.5:
                        packet['objects'] = []
                    publish(packet, exposure)
                    position = state['odom']['position']
                    travel = math.dist(origin[:2], position[:2])
                    self.result['forward_distance_m'] = travel
                    self.result['bursts'] = int(travel > .01)
                    depth = view.get('target_depth') or {}
                    distance = depth.get('target_m')
                    if distance is not None:
                        self.result['last_target_range_m'] = distance
                    applied = (state.get('move') or {}).get('applied')
                    samples.append({'elapsed_s': now - start, 'observation': view, 'packet': packet,
                                    'follow': follow, 'odom': state['odom'], 'applied': applied})
                    target = follow.get('target_m')
                    blocker = depth.get('path_blocker')
                    distinct_blocker = bool(blocker and blocker['beak_gap_m'] <= APPROACH_STOP_DISTANCE_M
                                            and distance is not None and blocker['ahead_m'] < distance - BLOCKER_BEFORE_TARGET_M)
                    if (blocker and blocker['ahead_m'] <= APPROACH_STOP_DISTANCE_M
                            or distinct_blocker and previous_blocker):
                        self.reason = 'The distance sensor saw an obstruction ahead.'
                        break
                    previous_blocker = distinct_blocker
                    visible = bool(packet['objects'])
                    if visible:
                        last_seen = now
                    if now - last_seen > 3:
                        self.reason = 'I lost sight of the target before confirming arrival.'
                        break
                    stop_m = follow.get('stop_m')
                    near = (visible and target and stop_m and follow.get('age_ms', 9999) < 700
                            and math.hypot(*target) <= stop_m + .035
                            and (distance is None or distance <= stop_m + .05))
                    if near:
                        if settled_since is None or math.dist(settled_position, position[:2]) > .005:
                            settled_since = now
                            settled_position = position[:2]
                        if now - settled_since >= .5:
                            self.result['arrival_verified'] = True
                            self.reason = (f'Pollen settled near the {self.target} with a follower-estimated '
                                           f'range of {math.hypot(*target) * 100:.1f} cm.')
                            break
                    else:
                        settled_since = None
            finally:
                stopped = self.app.bridge.finish(self.app.bridge.begin('stop'))
                self.result['follower_stop'] = stopped
                if not stopped.get('stop_verified'):
                    raise RuntimeError('Could not verify that the follower stopped')

    def face_target(self, sighting):
        """Turn the body toward a target seen with the head turned, ending with the head forward."""
        heading = target_heading(sighting)
        yaw = sighting['pose_before']['odom']['yaw']
        turn = self.act(
            'turn_left' if heading > 0 else 'turn_right',
            seconds=min(6, self.app.settings.angle_turn_limit or 6),
            target_degrees=max(5., abs(math.degrees(heading))),
            # Hold the gaze on the target's heading; it ends straight ahead of the turned body.
            gaze_heading=math.remainder(yaw + heading, math.tau),
            stop_on_proximity=True,
        )
        if turn.get('stop_verified') is not True:
            self.reason = 'I couldn’t verify that the turn toward the target stopped.'
            return None
        turned = time.monotonic()
        view = self.app._inspect(
            self.run, {'question': f'Is there exactly one visible {self.target}?'}, self.generation, self.cancel,
            view='facing-target', after=turned, locate=self.target)
        self.result['facing_view'] = view
        if not view.get('bbox'):
            self.reason = f'I lost sight of the {self.target} after turning toward it.'
            return None
        return view

    def act(self, action, **params):
        if time.monotonic() >= self.deadline:
            raise RuntimeError('The approach time limit was reached')
        return self.app._execute_selected(
            self.run,
            {'action': action, 'seconds': None, 'control': self.selection['control'], **params},
            self.generation,
            self.cancel,
            step_index=len(self.run.get('action_results', [])),
            sequence=True,
        )


    def finish(self):
        bursts = self.result['bursts']
        self.result['stop_reason'] = self.reason
        if bursts:
            count = 'one walking segment' if bursts == 1 else f'{bursts} walking segments'
            response = (
                f'I walked toward the {self.target} in {count}. Odometry estimated '
                f'{self.result["forward_distance_m"] * 100:.0f} cm of forward travel. {self.reason}'
            )
        else:
            response = (
                self.reason
                if self.result['arrival_verified']
                else f'I could not start walking toward the {self.target}. {self.reason}'
            )
        with self.app.lock:
            self.app._check_request(self.run, self.generation, self.cancel)
            self.run.update(status='complete', result=self.result, response=response)
        return self.result
