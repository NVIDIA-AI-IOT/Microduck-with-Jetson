# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent stock MicroDuck WebRTC peer; newline JSON IPC and on-demand camera frames.

Run with the Jetson's Playwright Python environment. The application authorizes
actions; this process independently enforces expiring RPCs, a pinned identity,
fresh telemetry, a lease watchdog, and the approved movement duration.
"""
import argparse
import asyncio
import contextlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from duck_app.config import SIM_POLICY_ACTIONS
from duck_app.supervised.live_settings import load_settings
from duck_app.perception.tof_protocol import FORWARD_BRAKE
from duck_app.transport import direct_transport
from duck_app.transport.direct_transport import FRAME_MAX_SIDE, LOOK_TARGETS

READS = direct_transport.READS | {'robot.subscribe'}
MUTATIONS = direct_transport.PHYSICAL | {'robot.stop'}
INTERNAL = direct_transport.PEER_INTERNAL


PEER_JS = (Path(__file__).with_name('peer.js')).read_text(encoding='utf-8')


def emit(value):
    print(json.dumps(value, separators=(',', ':'), allow_nan=False), flush=True)


def validate_request(request, *, simulation=False):
    if not isinstance(request, dict) or set(request) - {'id', 'method', 'params', 'deadline', 'token'}:
        raise ValueError('Invalid IPC request')
    if not isinstance(request.get('id'), str) or not 1 <= len(request['id']) <= 128:
        raise ValueError('Invalid request ID')
    method, params, deadline = request.get('method'), request.get('params', {}), request.get('deadline')
    if method not in READS | MUTATIONS | INTERNAL or not isinstance(params, dict):
        raise ValueError('Unsupported RPC')
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= time.monotonic():
        raise ValueError('RPC expired before dispatch')
    if deadline - time.monotonic() > 3.1:
        raise ValueError('RPC expiry exceeds protocol limit')
    if method in {'robot.model', 'robot.health', 'robot.policies', 'robot.skills', 'robot.stop', 'robot.init', '__frame'} and params:
        raise ValueError('RPC takes no parameters')
    if method == 'robot.subscribe' and (set(params) != {'hz'} or type(params['hz']) is not int or params['hz'] not in (10, 50)):
        raise ValueError('Unsupported telemetry rate')
    if method == 'robot.enable' and params != {'on': True, 'toggle': False}:
        raise ValueError('Only explicit motor enable is allowed')
    if method == 'robot.do':
        skills = ('sit_toggle', *SIM_POLICY_ACTIONS) if simulation else ('sit_toggle',)
        if set(params) != {'skill'} or params['skill'] not in skills:
            raise ValueError('Only approved robot skills are allowed')
    if method == 'robot.pose' and (set(params) != {'active'} or params['active'] is not False):
        raise ValueError('Only body-pose deactivation is allowed')
    if method == 'robot.sound' and params != {'tag': 'chirp'}:
        raise ValueError('Only a short chirp is allowed')
    if method == 'robot.look':
        if (set(params) != {'x', 'y', 'z', 'neck_pitch'}
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in params.values())):
            raise ValueError('Invalid gaze target')
        if params not in LOOK_TARGETS.values():
            raise ValueError('Only supported stock gaze directions are allowed')
    if method == 'robot.move':
        if set(params) != {'vx', 'vy', 'vyaw'} or any(type(v) not in (float, int) or not math.isfinite(v) for v in params.values()):
            raise ValueError('Invalid velocity')
    if method in MUTATIONS - {'robot.stop'} and not isinstance(request.get('token'), str):
        raise ValueError('Physical RPC requires lease token')
    return {**request, 'params': params}


async def run(host, serial, *, signal_port=8443, web_port=8080, simulation=False, state_hz=10):
    settings = load_settings()
    from playwright.async_api import async_playwright
    playwright = browser = page = None
    disconnected = asyncio.Event()
    nonce = secrets.token_hex(24)
    tasks = set()
    used_ids = set()
    try:
        playwright = await async_playwright().start()
        # Playwright's bundled Chromium may lack the robot's H.264 decoder; Chrome has it.
        chrome = os.environ.get('DUCK_DIRECT_CHROME')
        browser = await playwright.chromium.launch(headless=True, args=['--no-sandbox'], timeout=5000,
                                                   **({'executable_path': chrome} if chrome else {}))
        context = await browser.new_context(service_workers='block')
        origin = f'http://{host}:{web_port}/'
        navigation_allowed = True

        async def route_request(route):
            nonlocal navigation_allowed
            request = route.request
            if navigation_allowed and request.url == origin and request.is_navigation_request() and request.resource_type == 'document':
                navigation_allowed = False
                await route.continue_()
            else:
                await route.abort()

        await context.route('**/*', route_request)
        await context.add_init_script("""(() => {
          const constructors = Object.freeze({WebSocket, RTCPeerConnection});
          Object.defineProperty(window, '__directPeerConstructors', {value: constructors});
          for (const key of ['WebSocket', 'RTCPeerConnection']) Object.defineProperty(window, key, {
            value: function () {throw new Error('Automatic page connections disabled');}, writable: false, configurable: false});
        })();""")
        page = await context.new_page()
        page.on('pageerror', lambda e: print(str(e)[:1000], file=sys.stderr, flush=True))
        await page.goto(origin, wait_until='domcontentloaded', timeout=5000)
        await page.set_content('<!doctype html><title>MicroDuck direct control</title>')

        def peer_event(supplied_nonce, event):
            if supplied_nonce != nonce or not isinstance(event, dict):
                return
            if event.get('kind') in {'telemetry', 'tof_frame', 'video_status'}:
                is_tof = event['kind'] == 'tof_frame'
                is_video = event['kind'] == 'video_status'
                received = event.pop('received_wall_ms', None)
                if type(received) not in (int, float) or not math.isfinite(received):
                    if is_video:
                        return
                    if is_tof:
                        emit({'kind': 'tof_error', 'error': 'Invalid ToF receipt timestamp'})
                    else:
                        emit({'kind': 'disconnected', 'error': 'Invalid telemetry receipt timestamp'})
                        disconnected.set()
                    return
                age_s = max(0, time.time() - received / 1000)
                if is_tof or is_video:
                    event['frame_age_s'] = age_s
                else:
                    event['state_age_s'] = event['age_s'] = age_s
                event['sampled_at'] = time.monotonic()
            emit(event)
            if event.get('kind') == 'disconnected':
                disconnected.set()

        await page.expose_function('__directPeerEmit', peer_event)
        await asyncio.wait_for(page.evaluate(PEER_JS, {'host': host, 'serial': serial, 'nonce': nonce,
                                                                  'signal_port': signal_port, 'simulation': simulation,
                                                                  'approvedSkills': SIM_POLICY_ACTIONS if simulation else (),
                                                                  'state_hz': state_hz,
                                                                  'sim_tof_telemetry_only': os.environ.get('DUCK_SIM_TOF_TELEMETRY_ONLY') == '1',
                                                                  'frame_max_side': FRAME_MAX_SIDE,
                                                                  'limits': {
                                                                      'reads': sorted(READS), 'mutations': sorted(MUTATIONS),
                                                                      'forward_brake': FORWARD_BRAKE,
                                                                      **{key: getattr(settings, key) for key in (
                                                                          'telemetry_max_age_seconds', 'approval_heartbeat_seconds',
                                                                          'approval_expiry_grace_seconds')}}}), 23)

        async def handle(request):
            request_id = request.get('id') if isinstance(request, dict) else None
            try:
                request = validate_request(request, simulation=simulation)
                if request_id in used_ids:
                    raise ValueError('Request ID already used; never replay an RPC')
                used_ids.add(request_id)
                remaining = request['deadline'] - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('RPC expired before dispatch')
                envelope = {**request, 'expires_ms': (time.time() + remaining) * 1000}
                result = await asyncio.wait_for(page.evaluate('(request) => window.__directPeerRequest(request)', envelope), remaining + .1)
                emit({'kind': 'reply', 'id': request_id, 'result': result})
            except Exception as error:
                emit({'kind': 'reply', 'id': request_id, 'error': str(error)[-1500:]})

        # Linux Pipe reader avoids a blocking stdin thread surviving EOF/cleanup.
        reader = asyncio.StreamReader(limit=65536)
        await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        while not disconnected.is_set():
            read = asyncio.create_task(reader.readline())
            lost = asyncio.create_task(disconnected.wait())
            done, pending = await asyncio.wait({read, lost}, return_when=asyncio.FIRST_COMPLETED)
            for item in pending:
                item.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if lost in done:
                break
            line = read.result()
            if not line:
                break
            try:
                request = json.loads(line)
            except (ValueError, UnicodeDecodeError) as error:
                emit({'kind': 'reply', 'id': None, 'error': str(error)})
                continue
            if len(tasks) >= 32:
                emit({'kind': 'reply', 'id': request.get('id'), 'error': 'Too many pending IPC requests'})
                continue
            task = asyncio.create_task(handle(request))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if page:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(page.evaluate('() => window.__directPeerClose?.()'), 1)
        if browser:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(browser.close(), 2)
        if playwright:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(playwright.stop(), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True, type=ipaddress.IPv4Address)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--signal-port', type=int, default=8443)
    parser.add_argument('--web-port', type=int, default=8080)
    parser.add_argument('--simulation', action='store_true')
    parser.add_argument('--state-hz', type=int, choices=(10,50), default=10)
    args = parser.parse_args()
    if not (1 <= args.signal_port <= 65535 and 1 <= args.web_port <= 65535):
        parser.error('Robot ports must be between 1 and 65535')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', args.serial):
        parser.error('Invalid expected robot serial')
    try:
        asyncio.run(run(str(args.host), args.serial, signal_port=args.signal_port,
                        web_port=args.web_port, simulation=args.simulation, state_hz=args.state_hz))
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        emit({'kind': 'disconnected', 'error': str(error)[-1500:]})
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
