# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nano-owned stock connection for one bounded action per user request."""
import asyncio
import base64
import binascii
import copy
import os
import io
import threading
import time

from PIL import Image

from .browser_camera import BrowserCamera, MAX_JPEG_BYTES
from ..config import SIGNAL_PORT
from .native_camera import NativeCamera
from .direct_transport import FRAME_MAX_SIDE, DirectTransport, FrameNotReady
from ..supervised.controller import Controller
from ..supervised.follow import follow_config, set_follow
from ..supervised.live_settings import load_settings


class DirectBridge:
    def __init__(self, host, serial, settings=None, *, transport_factory=DirectTransport):
        self.settings = settings or load_settings()
        self.camera = BrowserCamera(host, serial)
        self.lock = threading.RLock()
        self.info = {'connected': False, 'host': host, 'error': 'Connecting directly from Orin Nano'}
        self.transport = transport_factory(host, serial, self._event, self.settings)
        self.controller = Controller(self.transport, self._event, settings=self.settings)
        self.follow_session = None
        self.follow_stop = None
        self.native_camera = NativeCamera(host, SIGNAL_PORT, os.environ.get('DUCK_CAMERA_RECEIVER_IMAGE'))
        self.loop = asyncio.new_event_loop()
        self.closed = False
        self.command_lock = threading.Lock()
        self.command_epoch = 0
        self.started = threading.Event()
        self.viewer_at = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.started.wait(2)

    def heartbeat_viewer(self):
        self.viewer_at = time.monotonic()

    def _event(self, event):
        if event['kind'] == 'health_error':
            self.transport.clear_health()
        with self.lock:
            kind = event['kind']
            if kind == 'connection':
                self.info.update({k: v for k, v in event.items() if k != 'kind'})
                if event.get('connected'):
                    self.info.pop('error', None)
                else:
                    self.info.pop('state', None)
                    self.info.pop('health', None)
            elif kind == 'identity':
                for key in ('state', 'health', 'policies'):
                    self.info.pop(key, None)
                self.info['robot'] = event['robot']
            elif kind == 'telemetry':
                self.info['state'] = event['state']
            elif kind == 'health':
                self.info.update(health=event['health'], policies=event['policies'])
            elif kind in {'health_error', 'stop_error'}:
                self.info['last_error'] = event['error']
            elif kind == 'action_event':
                self.info['action_event'] = event

    async def _watch_viewer(self):
        stopped = False
        while not self.closed:
            viewer_lost = time.monotonic() - self.viewer_at > 4
            if self.follow_session is not None and (
                    viewer_lost or not self.controller.connected or self.transport.session != self.follow_session):
                try:
                    await asyncio.wrap_future(self.begin('stop'))
                except Exception as exc:
                    self._event({'kind': 'stop_error', 'error': str(exc)})
            lost = self.controller.active and viewer_lost
            if not lost:
                stopped = False
            if lost and not stopped:
                stopped = True
                self.controller.generation += 1
                token = self.transport.lease
                self.transport.invalidate('Viewer disconnected', rotate_session=False)
                try:
                    if hasattr(self.transport, 'cancel_owned'):
                        await self.transport.cancel_owned()
                    else:
                        await self.transport.revoke(token, 'Viewer disconnected')
                except Exception as exc:
                    self._event({'kind': 'stop_error', 'error': str(exc)})
            await asyncio.sleep(.1)

    def control_poll(self, payload):
        raise RuntimeError('The robot connects directly from Orin Nano; browser control is disabled')

    def _geometry(self, session):
        if self.transport.session != session:
            raise RuntimeError('Robot connection changed while reading camera geometry')
        if getattr(self, '_geometry_session', None) != session:
            future = asyncio.run_coroutine_threadsafe(self.controller.read('robot.model'), self.loop)
            model = future.result(3)
            if self.transport.session != session:
                raise RuntimeError('Robot connection changed while reading camera geometry')
            self._target_geometry = model
            self._geometry_session = session
        return self._target_geometry

    def available_policy_actions(self, session):
        if self.closed or not session or self.transport.session != session:
            return []
        future = asyncio.run_coroutine_threadsafe(self.controller.available_policy_actions(), self.loop)
        try:
            actions = future.result(5)
        except (RuntimeError, OSError, TimeoutError):
            future.cancel()
            return []
        return actions if self.transport.session == session else []

    def capture_observation(self, session, *, deadline=None):
        """Capture one native still and match its source timestamp to same-session robot poses."""
        deadline = time.monotonic() + 5. if deadline is None else deadline
        geometry = self._geometry(session)
        attempts = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('No fresh native camera exposure arrived within five seconds')
            try:
                attempts += 1
                jpeg, meta, model, snapshot = self._capture_once(session, geometry, min(2.5, remaining))
                meta['capture_attempts'] = attempts
                return jpeg, meta, model, snapshot
            except (FrameNotReady, TimeoutError, ConnectionError, asyncio.IncompleteReadError) as exc:
                remaining = deadline - time.monotonic()
                if remaining <= .05:
                    raise TimeoutError(f'Fresh camera capture timed out: {exc}') from exc
                time.sleep(min(.08, remaining))

    def _capture_once(self, session, geometry, timeout):
        with self.transport.lock:
            if self.closed or self.transport.session != session or not self.transport.connected:
                raise RuntimeError('Robot connection changed before camera capture')
            if not self.transport._ready():
                raise FrameNotReady('Waiting for fresh camera pose telemetry')
            info = self.transport.video_info
            if not isinstance(info, dict) or not isinstance(info.get('intrinsics'), dict):
                raise RuntimeError('The connected camera has no calibrated video geometry')
            width, height, rotation = info.get('width'), info.get('height'), info.get('rotate', 0)
            if (type(width) is not int or type(height) is not int or min(width, height) <= 0
                    or type(rotation) is not int or rotation % 360 not in (0, 90, 180, 270)):
                raise RuntimeError('Invalid connected camera dimensions or rotation')
            rotation %= 360
            intrinsics = {**info['intrinsics'], 'width': width, 'height': height}

            peer = self.transport.camera_peer_id
            if not isinstance(peer, str) or not peer:
                raise FrameNotReady('Waiting for the selected camera producer')

        future = asyncio.run_coroutine_threadsafe(self.native_camera.read(peer), self.loop)
        try:
            sample = future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise
        if sample is None:
            raise FrameNotReady('Waiting for a native WebRTC timestamp')
        stamp, raw_width, raw_height, stride, pixels = sample
        if (raw_width, raw_height) != (width, height):
            raise RuntimeError('Native video dimensions differ from the selected camera geometry')
        frame = Image.frombytes('RGB', (width, height), pixels, 'raw', 'RGB', stride)
        if rotation:
            frame = frame.rotate(-rotation, expand=True)
        frame.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        frame.save(output, format='JPEG', quality=85)
        jpeg = output.getvalue()
        display_size = frame.size
        if len(jpeg) > MAX_JPEG_BYTES:
            raise RuntimeError('Native camera JPEG exceeds the size limit')
        snapshot, age = self.transport.capture_snapshot(session, stamp)
        # Estimated age at return, relative to the newest robot-clock state and
        # that state's local receipt age. It does not measure one-way network latency.
        meta = {'source': 'direct_webrtc', 'capture_t_ns': stamp,
                'width': display_size[0], 'height': display_size[1],
                'raw_width': width, 'raw_height': height, 'rotation': rotation,
                'intrinsics': intrinsics, 'frame_age_ms': round(age * 1000)}
        return jpeg, meta, geometry, snapshot

    def take_frame(self, *, deadline=None):
        """One fresh JPEG from the robot's own video track. Read-only; never moves the head."""
        if self.closed:
            raise RuntimeError('Application closed')
        session = self.transport.session
        deadline = time.monotonic() + 5. if deadline is None else deadline
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('No fresh WebRTC camera frame arrived within five seconds')
            if self.closed or self.transport.session != session:
                raise RuntimeError('Robot connection changed during camera capture')
            future = asyncio.run_coroutine_threadsafe(
                self.transport._request('__frame', timeout=min(2.5, remaining)), self.loop)
            try:
                result = future.result(remaining)
            except TimeoutError:
                future.cancel()
            except RuntimeError as exc:
                if not any(reason in str(exc) for reason in ('No camera frames from the robot', 'Robot camera frames are stale')):
                    raise
            else:
                if self.transport.session != session:
                    raise RuntimeError('Robot connection changed during camera capture')
                break
            time.sleep(min(.08, max(0., deadline-time.monotonic())))
        try:
            jpeg = base64.b64decode(result['jpeg_base64'], validate=True)
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise RuntimeError('Robot camera returned an invalid frame') from exc
        if not 4 <= len(jpeg) <= MAX_JPEG_BYTES or jpeg[:2] != b'\xff\xd8':
            raise RuntimeError('Robot camera returned an invalid frame')
        metadata = {k: result[k] for k in ('width', 'height', 'raw_width', 'raw_height', 'rotation', 'frame_age_ms')
                    if isinstance(result.get(k), (int, float))}
        if isinstance(result.get('intrinsics'), dict):
            metadata['intrinsics'] = result['intrinsics']
        return jpeg, {**metadata, 'source': 'direct_webrtc'}

    def capture_view(self, name, cancel):
        raise RuntimeError('Camera work is paused')

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.tasks = [self.loop.create_task(coro) for coro in
                      (self.controller.observe(), self.controller.poll_health(),
                       self.transport.monitor(), self._watch_viewer())]
        self.started.set()
        self.loop.run_forever()
        tasks = asyncio.all_tasks(self.loop)
        for task in tasks:
            task.cancel()
        self.loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        self.loop.run_until_complete(self.native_camera.close())
        self.loop.run_until_complete(self.transport.close())
        self.loop.run_until_complete(self.loop.shutdown_default_executor())
        self.loop.close()

    def status(self):
        with self.lock:
            result = copy.deepcopy(self.info)
        control = self.transport.capabilities()
        result.update(self.camera.status())
        # The laptop observer can be hidden behind the RTX scene. Report the
        # backend decoder used by vision, rather than requiring a second stream.
        result.update(self.transport.camera_status())
        result.update(connected=control['available'], shared_control=control,
                      control_transport=control['transport'], camera_required=False,
                      movement_requires_user_confirmation=False,
                      viewpoints={'views': []}, tof=self.transport.tof_status())
        # The inherited observer drops its display cache when telemetry is late.
        # Health instead expires from its own RPC receipt and connection session.
        result.pop('health', None)
        result.update(self.transport.health_status(control['control_session']))
        if not control['available']:
            result.pop('state', None)
        return result

    def begin(self, action, seconds=None, control=None):
        if self.closed:
            raise RuntimeError('Application closed')
        if action not in {'status', 'stop'}:
            raise RuntimeError('Physical actions require a new user request')
        with self.command_lock:
            if action == 'stop':
                if self.follow_stop is not None and not self.follow_stop.done():
                    return self.follow_stop
                # Invalidate queued work synchronously, before the event loop
                # gets to either coroutine. Running controller work also sees
                # cancellation at its next guard. Operator Stop and the fenced
                # lease release stop the robot; the revoked action cannot mutate it.
                self.transport.invalidate('Stopped by user', rotate_session=False)
                self.command_epoch += 1
                self.controller.generation += 1
                config_path = follow_config()
                if config_path is not None:
                    self.follow_session = None
                    self.follow_stop = asyncio.run_coroutine_threadsafe(self._stop_with_follow(config_path), self.loop)
                    return self.follow_stop
            return asyncio.run_coroutine_threadsafe(self.controller.action(action), self.loop)

    async def _wait_for_follow(self, enabled, since, *, session=None, settle_until=0):
        deadline = since + (10 if enabled else 2.5)
        while time.monotonic() < deadline:
            if session is not None and self.transport.session != session:
                raise RuntimeError('Robot connection changed while enabling following')
            if session is not None and self.follow_session != session:
                raise RuntimeError('Stopped while enabling following')
            state = self.controller.state
            state_at = self.controller.state_at
            if state and self.controller.connected and state_at > since and time.monotonic() - state_at < self.settings.telemetry_max_age_seconds:
                follow = state.get('follow')
                if not enabled and follow is None and state_at >= settle_until:
                    return {'enabled': False}
                if enabled and isinstance(follow, dict):
                    camera = follow.get('camera') or ''
                    if '; not running:' in camera:
                        raise RuntimeError(camera)
                    if camera.startswith('looking at '):
                        return {**follow, 'enabled': True}
            await asyncio.sleep(.05)
        raise RuntimeError('Robotd did not confirm that following was ' + ('enabled' if enabled else 'disabled'))

    async def _stop_with_follow(self, config_path):
        try:
            was_observed = (self.controller.state or {}).get('follow') is not None
            # A physical duck's settings change over SSH; keep the event loop serving telemetry.
            was_enabled = await asyncio.to_thread(set_follow, config_path, False)
            if was_enabled or was_observed:
                since = time.monotonic()
                # A cancellation before the first on-state sample can race a
                # Pollen config read. Give its one-second reload loop time to see off.
                settle_until = since + 1.5 if not was_observed else since
                await self._wait_for_follow(False, since, settle_until=settle_until)
        finally:
            result = await self.controller.action('stop')
        return {**result, 'follow': {'enabled': False}}

    async def _start_follow(self, session, command_epoch):
        try:
            follow = await self._wait_for_follow(True, time.monotonic(), session=session)
            with self.command_lock:
                if command_epoch != self.command_epoch:
                    raise RuntimeError('Stopped while enabling following')
            return {'follow': follow}
        except (Exception, asyncio.CancelledError) as exc:
            if self.follow_session == session:
                try:
                    await asyncio.wrap_future(self.begin('stop'))
                except Exception as cleanup:
                    raise RuntimeError(f'{exc}. Follow cleanup could not be verified: {cleanup}') from cleanup
            raise

    async def _authorized(self, action, seconds, control, command_epoch, target_degrees=None, stop_on_proximity=False, gaze_heading=None):
        options = {'target_degrees': target_degrees} if target_degrees is not None else {}
        gaze = {'gaze_heading': gaze_heading} if gaze_heading is not None else {}
        with self.command_lock:
            if command_epoch != self.command_epoch:
                raise RuntimeError('Stopped before action execution')
            if self.closed or time.monotonic() - self.viewer_at > 4:
                raise RuntimeError('Dashboard disconnected; action cancelled')
            if self.controller.active:
                raise RuntimeError('Another action is active')
            if self.follow_stop is not None and not self.follow_stop.done():
                raise RuntimeError('Wait for the current stop to finish')
            config_path = follow_config()
            if action == 'follow_person':
                if (config_path is None or self.transport.session != control['control_session']
                        or self.settings.execution_mode != 'supervised'):
                    raise RuntimeError('Chat follow controls are unavailable for this robot connection')
                state = self.controller.check(self.controller.generation)
                if state.get('policy') not in {'walk', 'stand'}:
                    raise RuntimeError('Stand up before starting to follow')
                set_follow(config_path, True)
                self.follow_session = control['control_session']
            elif self.follow_session is not None or (
                    config_path is not None and (self.controller.state or {}).get('follow') is not None):
                raise RuntimeError('Stop following before requesting another movement')
            else:
                self.transport.authorize(action, seconds, control['control_session'], **options, **gaze)
        if action == 'follow_person':
            return await self._start_follow(control['control_session'], command_epoch)
        if stop_on_proximity:
            options['stop_on_proximity'] = stop_on_proximity
        return await self.controller.action(action, seconds, control=control, **options)

    def begin_authorized(self, action, seconds, control, *, target_degrees=None, stop_on_proximity=False, gaze_heading=None):
        control = copy.deepcopy(control)
        control.pop('proposal_id', None)
        with self.command_lock:
            return asyncio.run_coroutine_threadsafe(
                self._authorized(action, seconds, control, self.command_epoch, target_degrees, stop_on_proximity, gaze_heading), self.loop)

    def finish(self, future, timeout=35):
        try:
            return future.result(timeout)
        except TimeoutError:
            if future.done():
                raise
            with self.command_lock:
                self.transport.invalidate('Robot response timed out', rotate_session=False)
                self.command_epoch += 1
                self.controller.generation += 1
            # Keep the caller busy until the bounded controller cleanup drains.
            # Cancellation of concurrent.futures.Future would report done too early.
            try:
                result = future.result()
            except BaseException as exc:
                error = TimeoutError('Robot response timed out; completion is unknown')
                error.control_result = getattr(exc, 'control_result', None)
                raise error from exc
            error = TimeoutError('Robot response timed out; completion is unknown')
            error.control_result = result
            raise error

    def close(self):
        if self.closed:
            return
        with self.command_lock:
            self.closed = True
            self.command_epoch += 1
            self.controller.generation += 1
        self.camera.close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(8)
