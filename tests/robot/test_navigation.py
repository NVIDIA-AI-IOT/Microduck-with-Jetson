# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from duck_app.perception.approach_geometry import associate_target, lane_profile, target_heading
from duck_app.supervised.navigation import TargetApproach
from duck_app.supervised.target_tracker import TargetTracker


@pytest.fixture
def approach():
    app = Mock(lock=RLock(), settings=SimpleNamespace(agent_timeout_seconds=60, max_motion_seconds=2.5))
    cancel = Mock()
    cancel.wait.return_value = False
    return TargetApproach(app, {}, {"approach_target": "cup", "control": {}}, 0, cancel)


def test_approach_refuses_without_pollens_follower(approach, monkeypatch):
    monkeypatch.setattr("duck_app.supervised.navigation.follow_config", lambda: None)
    with pytest.raises(RuntimeError, match="follower"):
        approach.execute()
    approach.app._search_scene.assert_not_called()


def test_target_tracker_follows_a_unique_patch_and_rejects_a_double_match(tmp_path):
    image = tmp_path / "frame.png"
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    cv2.rectangle(frame, (61, 51), (79, 69), (50, 110, 220), -1)
    patch = frame[48:72, 58:82].copy()
    cv2.imwrite(str(image), frame)
    tracker = TargetTracker(image, (58 / 160, 48 / 120, 82 / 160, 72 / 120))

    frame[:] = 100
    frame[42:66, 66:90] = patch
    cv2.imwrite(str(image), frame)
    box = tracker.locate(image)
    assert box == pytest.approx((69 / 160, 45 / 120, 88 / 160, 64 / 120))
    assert all(type(edge) is float for edge in box)  # robotd camera geometry uses native numbers.

    frame[42:66, 42:66] = patch
    cv2.imwrite(str(image), frame)
    assert tracker.locate(image) is None


def test_blocker_needs_two_returns_close_in_three_dimensions():
    state = {"imu": {"quat": [1., 0., 0., 0.]},
             "odom": {"yaw": 0., "position": [0., 0., .12]}}
    separated = {12: (.54, .02, 0.), 13: (.54, .04, .10)}
    assert lane_profile(separated, state, 0.)["blocker"] is None
    confirmed = lane_profile({**separated, 13: (.55, .04, 0.)}, state, 0.)["blocker"]
    assert confirmed["beak_gap_m"] == pytest.approx(.36)


def test_target_range_measures_the_target_surface_inside_the_box(monkeypatch):
    monkeypatch.setattr("duck_app.perception.approach_geometry.tof_points", lambda *_: {
        27: (.80, -.02, .05), 28: (.81, .02, .05), 29: (1.20, .30, .05),
    })
    monkeypatch.setattr("duck_app.perception.approach_geometry.project_point",
                        lambda point, *_, **__: (.5 + point[1], .5))
    zones = [{"kind": "no_target"} for _ in range(64)]
    for index, distance in [(27, .80), (28, .81), (29, 1.20)]:
        zones[index] = {"kind": "range", "distance_m": distance}
    robot = {
        "state": {
            "t_ns": 1,
            "odom": {"position": [.35, 0., .12], "yaw": 0.},
            "imu": {"quat": [1., 0., 0., 0.]},
            "frames": {"camera": {"pos": [0., 0., 0.], "quat": [1., 0., 0., 0.]}},
        },
        "tof": {"available": True, "robot_t_ns": 1, "receive_age_s": 0., "zones": zones, "seq": 1},
        "shared_control": {"telemetry_age_s": 0.},
    }
    box = [.4, .4, .6, .6]
    image = {"rotation": 0, "frame_age_ms": 0, "raw_width": 640, "raw_height": 360,
             "intrinsics": {"calibrated": True, "width": 640, "height": 360}}
    model = {"tof_beams": [(1., 0., 0.)] * 64}

    depth = associate_target(box, image, robot, model, 0.)

    assert depth["status"] == "measured"
    assert depth["target_m"] == pytest.approx(.805)


def test_tracked_follow_first_faces_a_target_seen_with_the_head_turned(approach):
    # The search found the target in the right-hand view (head yaw -0.47 rad). With the
    # tracker, Pollen keeps the head still, so the body turns to face it before following.
    sighting = {
        "bbox": [.40, .45, .60, .60],
        "image": {"intrinsics": {"calibrated": True, "width": 640, "height": 360, "fx": 420, "fy": 420}},
        "pose_before": {"head": [0., .13, -.47, 0.], "odom": {"position": [0., 0., .12], "yaw": .3}},
    }
    approach.app.settings.angle_turn_limit = 15
    approach.app._execute_selected.return_value = {"stop_verified": True}
    facing = {**sighting, "bbox": [.42, .46, .58, .60], "pose_before": {"head": [0.] * 4, "odom": sighting["pose_before"]["odom"]}}
    approach.app._inspect.return_value = facing

    assert approach.face_target(sighting) is facing
    selection = approach.app._execute_selected.call_args.args[1]
    assert selection["action"] == "turn_right"
    assert selection["target_degrees"] == pytest.approx(abs(math.degrees(target_heading(sighting))))
    assert selection["gaze_heading"] == pytest.approx(.3 + target_heading(sighting))

    approach.app._inspect.return_value = {"ok": True, "bbox": None}
    assert approach.face_target(sighting) is None
    assert "after turning toward it" in approach.reason
