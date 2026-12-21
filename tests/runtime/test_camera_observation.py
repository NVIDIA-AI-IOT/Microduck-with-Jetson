# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import math
from threading import RLock
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from duck_app.supervised.live_settings import load_settings
from duck_app.transport import direct_transport
from duck_app.transport.direct_bridge import DirectBridge
from duck_app.transport.direct_transport import DirectTransport

START = 8_000_000_000


def state(t, x, yaw):
    q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    pose = {'pos': [x, 0, 0], 'quat': q}
    return {'t_ns': t, 't': t / 1e9 - 2., 'joints': [x, -x],
            'imu': {'quat': q, 'gyro': [0, 0, x]},
            'odom': {'position': [x, 0, .12], 'yaw': yaw},
            'frames': {'camera': pose, 'tof': pose}, 'skeleton': [pose]}


def peer():
    t = DirectTransport('127.0.0.1', 'duck-a', lambda _: None, load_settings(), clock=lambda: 20.)
    t.receive({'kind': 'identity', 'robot': {'serial': 'duck-a', 'simulated': direct_transport.SIMULATION}})
    t.receive({'kind': 'connected'})
    t.receive({'kind': 'video_info', 'info': {'width': 64, 'height': 36, 'rotate': 90,
               'intrinsics': {'fx': 40, 'fy': 40, 'cx': 32, 'cy': 18, 'calibrated': True}}})
    t.receive({'kind': 'tof_subscription', 'result': {'accepted': True, 'rows': 8, 'cols': 8,
               'sensor': 'sim' if direct_transport.SIMULATION else 'VL53L5CX'}})
    return t


def add_state(t, at_ms, x, deg):
    t.receive({'kind': 'telemetry', 'sampled_at': 20., 'state_age_s': 0.,
               'state': state(START + at_ms * 1_000_000, x, math.radians(deg))})


def test_selects_native_camera_and_independent_depth_poses():
    t = peer()
    add_state(t, 0, 0., 179)
    add_state(t, 100, .1, -179)
    add_state(t, 100, .9, -150)  # Repeated source stamp must not overwrite the first sample.
    assert len(t.capture_states) == 2
    t.receive({'kind': 'tof_frame', 'sampled_at': 20., 'frame_age_s': .01,
               'frame': {'seq': 1, 't_ns': START + 25_000_000, 'rows': 8, 'cols': 8,
                         'distance_mm': [100] * 64, 'status': [5] * 64}})
    s, age = t.capture_snapshot(t.session, START + 50_000_000)
    assert s['state']['t_ns'] == START + 50_000_000
    assert s['state']['joints'] == pytest.approx([.05, -.05])
    assert s['state']['frames']['camera']['pos'][0] == pytest.approx(.05)
    assert s['state']['odom']['position'][0] == pytest.approx(.05)
    assert abs(s['state']['odom']['yaw']) == pytest.approx(math.pi)
    assert abs(s['state']['imu']['quat'][3]) == pytest.approx(1.)
    assert s['tof']['available'] and s['tof']['robot_t_ns'] == START + 25_000_000
    assert s['tof_state']['frames']['tof']['pos'][0] == pytest.approx(.025)
    assert s['state_bracket_ns'] == (START, START + 100_000_000)
    assert age == pytest.approx(.05)
    with pytest.raises(RuntimeError, match='already observed'):
        t.capture_snapshot(t.session, START + 50_000_000)


def test_missing_old_or_discontinuous_pose_does_not_reuse_latest():
    t = peer()
    add_state(t, 0, 0., 0)
    add_state(t, 200, .1, 0)
    with pytest.raises(RuntimeError, match='No matching'):
        t.capture_snapshot(t.session, START + 40_000_000)
    assert not t.capture_snapshot(t.session, START + 200_000_000)[0]['tof']['available']
    add_state(t, 600, .1, 0)
    with pytest.raises(RuntimeError, match='stale'):
        t.capture_snapshot(t.session, START + 220_000_000)
    old = t.session
    t.invalidate('changed')
    with pytest.raises(RuntimeError, match='changed'):
        t.capture_snapshot(old, START + 600_000_000)
    assert not t.capture_states and not t.capture_depths


def test_native_stream_pairs_selected_producer_pixels_and_stamp():
    import threading
    t = peer()
    add_state(t, 0, 0, 0)
    add_state(t, 100, .1, 0)
    b = DirectBridge.__new__(DirectBridge)
    b.transport, b.closed = t, False
    b._geometry = Mock(return_value={'skeleton': []})
    cap = START + 40_000_000
    img = Image.new('RGB', (64, 36), (24, 102, 85))
    t.camera_peer_id = 'selected-peer'
    b.native_camera = Mock(read=AsyncMock(return_value=(cap, 64, 36, 192, img.tobytes())))
    b.loop = asyncio.new_event_loop()
    thread = threading.Thread(target=b.loop.run_forever)
    thread.start()
    try:
        pic, meta, geom, snap = b.capture_observation(t.session)
        b.native_camera.read.assert_awaited_once_with('selected-peer')
        assert Image.open(io.BytesIO(pic)).size == (36, 64) and geom == {'skeleton': []}
        assert meta['raw_width'] == 64 and meta['rotation'] == 90 and meta['capture_t_ns'] == cap
        assert meta['frame_age_ms'] == 60 and snap['state']['t_ns'] == cap
        b.native_camera.read.return_value = (cap, 36, 64, 108, img.tobytes())
        with pytest.raises(RuntimeError, match='dimensions differ'):
            b.capture_observation(t.session)
    finally:
        b.loop.call_soon_threadsafe(b.loop.stop)
        thread.join()
        b.loop.close()


def test_direct_bridge_records_events_and_clears_stale_health():
    b = DirectBridge.__new__(DirectBridge)
    b.lock, b.info, b.transport = RLock(), {}, Mock()
    b._event({'kind': 'telemetry', 'state': {'policy': 'stand'}})
    b._event({'kind': 'health_error', 'error': 'stale'})
    assert b.info == {'state': {'policy': 'stand'}, 'last_error': 'stale'}
    b.transport.clear_health.assert_called_once_with()


def test_backend_camera_metrics_do_not_depend_on_a_laptop_video_peer():
    t = peer()
    add_state(t, 0, 0., 0.)
    b = DirectBridge.__new__(DirectBridge)
    b.lock, b.info, b.transport = RLock(), {}, t
    b.camera = Mock()
    b.camera.status.return_value = {'camera_host': '127.0.0.1', 'camera_signal_port': 8443,
                                   'camera_live': False, 'video_live': False, 'fps': 0,
                                   'camera_epoch': 42, 'video': {}}
    # Video metadata alone proves no decoded frame has arrived.
    assert not b.status()['camera_live']
    t.receive({'kind': 'video_status', 'sampled_at': 20., 'frame_age_s': .1,
               'sequence': 8, 'width': 36, 'height': 64, 'fps': 15.})
    status = b.status()
    assert status['camera_live'] and status['video_live']
    assert status['fps'] == 15. and status['video'] == {'width': 36, 'height': 64}
    assert status['frame_age_seconds'] == pytest.approx(.1)
    assert status['camera_transport'] == 'backend_webrtc'
    assert status['camera_signal'] == 'unverified'  # Receipt does not prove physical provenance.
    assert status['camera_epoch'] == t.session
    assert status['camera_host'] == '127.0.0.1' and status['camera_signal_port'] == 8443
    assert status['connected']  # Camera liveness never gates the control connection.
    t.clock = lambda: 21.1
    add_state(t, 100, 0., 0.)
    t.state_at = 21.1
    status = b.status()
    assert not status['camera_live'] and status['fps'] == 0
    assert status['connected']
    t.invalidate('disconnected', disconnected=True)
    assert not b.status()['video_live'] and b.status()['video'] == {}


def test_backend_video_metrics_include_queue_age_and_ignore_replayed_reports():
    t = peer()
    report = {'kind': 'video_status', 'sampled_at': 20., 'frame_age_s': 2.,
              'sequence': 8, 'width': 36, 'height': 64, 'fps': 15.}
    t.receive(report)
    assert not t.camera_status()['camera_live']
    # Replaying the same frame with a new receipt cannot make it fresh.
    t.receive({**report, 'frame_age_s': 0.})
    assert not t.camera_status()['camera_live']
    t.receive({**report, 'sequence': 9, 'frame_age_s': .01})
    assert t.camera_status()['camera_live']
    t.receive({**report, 'sequence': 10, 'fps': float('nan')})
    assert not t.camera_status()['camera_live'] and t.connected
    t.receive({**report, 'sequence': 11, 'frame_age_s': .01})
    t.receive({'kind': 'identity', 'robot': {'serial': 'duck-a', 'simulated': direct_transport.SIMULATION}})
    assert not t.camera_status()['camera_live']
