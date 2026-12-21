# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One reusable, isolated Hermes process with a fresh agent for every request.

The worker never executes media/robot tools. Requests remain sequential; an
interrupted request is failed and the owned process is discarded, never replayed.
"""
from __future__ import annotations

import atexit
from contextlib import suppress
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import threading
import time
import uuid

from ..config import ROOT, HERMES_PYTHON, LLM_MODEL, LLM_URL, MIN_AVAILABLE_MEMORY_MIB, memory
from .planner_protocol import PlannerHandoff

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class PlannerCancelled(RuntimeError):
    pass


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def _rss_mib(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return round(int(line.split()[1]) / 1024, 2)
    except (OSError, ValueError):
        pass
    return None


class PersistentPlanner:
    def __init__(self, *, worker_script, request_validator, base_url=LLM_URL, model=LLM_MODEL,
                 python=HERMES_PYTHON, root=ROOT, timeout_s=100, minimum_available_mib=MIN_AVAILABLE_MEMORY_MIB, memory_reader=memory):
        if timeout_s <= 0 or minimum_available_mib < MIN_AVAILABLE_MEMORY_MIB:
            raise ValueError(f'Use a positive deadline and a memory guard of at least {MIN_AVAILABLE_MEMORY_MIB} MiB.')
        self.base_url, self.model = base_url, model
        self.python, self.root = str(python), Path(root)
        self.worker_script = Path(worker_script)
        self.timeout_s, self.minimum_available_mib = timeout_s, minimum_available_mib
        self.memory_reader = memory_reader
        self.request_validator = request_validator
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._process = None
        self._log = None
        self._buffer = b''
        self._ready = False
        self._busy = False
        self._requests = 0
        atexit.register(self.close)

    def _guard(self, cancel, deadline):
        if cancel.is_set():
            raise PlannerCancelled('Tool selection cancelled.')
        if self._closed.is_set():
            raise PlannerCancelled('Tool worker was shut down.')
        if time.monotonic() > deadline:
            raise RuntimeError('Qwen tool selection timed out.')
        if self.memory_reader()['available_mib'] < self.minimum_available_mib:
            raise RuntimeError(f'Tool selection stopped below {self.minimum_available_mib:g} MiB available memory.')

    def _start(self, folder):
        if self._process is not None and self._process.poll() is None:
            return False
        self._stop()
        self._log = (folder / 'worker-stderr.log').open('ab', buffering=0)
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1',
               'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
        env.pop('DUCK_REQUEST_TRACE_PATH', None)
        try:
            self._process = subprocess.Popen(
                [self.python, str(self.worker_script), '--serve'], cwd=self.root,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                bufsize=0, start_new_session=True, env=env)
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            self._buffer = b''
            self._ready = False
            return True
        except BaseException:
            self._stop()
            raise

    def _write(self, payload, cancel, deadline):
        process = self._process
        pending = memoryview(payload)
        while pending:
            self._guard(cancel, deadline)
            if process.poll() is not None:
                raise RuntimeError('Tool worker exited before accepting the request; see worker-stderr.log.')
            if select.select([], [process.stdin], [], .1)[1]:
                try:
                    size = os.write(process.stdin.fileno(), pending)
                    pending = pending[size:]
                except BlockingIOError:
                    continue

    def _read(self, cancel, deadline):
        process = self._process
        while True:
            self._guard(cancel, deadline)
            if b'\n' in self._buffer:
                line, self._buffer = self._buffer.split(b'\n', 1)
                return json.loads(line)
            if process.poll() is not None:
                raise RuntimeError('Tool worker exited without a response; see stderr.log and worker-stderr.log.')
            if select.select([process.stdout], [], [], .1)[0]:
                try:
                    chunk = os.read(process.stdout.fileno(), 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    raise RuntimeError('Tool worker closed its response stream.')
                self._buffer += chunk
                if len(self._buffer) > MAX_RESPONSE_BYTES:
                    raise RuntimeError('Tool worker response exceeded the size limit.')

    def __call__(self, prompt, context, folder, cancel, *, tool_handler=None):
        started = time.monotonic()
        deadline = started + self.timeout_s
        request = self.request_validator({'prompt': prompt, 'context': context,
                                    'base_url': self.base_url, 'model': self.model})
        # Guard cancellation while waiting for another caller. Never cancel the
        # process serving somebody else's request merely because this waiter stops.
        while not self._lock.acquire(timeout=.1):
            self._guard(cancel, deadline)
        acquired = time.monotonic()
        handoff_acknowledged = False
        try:
            self._guard(cancel, deadline)
            self._busy = True
            folder = Path(folder).resolve()
            folder.mkdir(parents=True, exist_ok=True)
            _atomic_json(folder / 'request.json', request)
            (folder / 'stderr.log').touch()
            spawn_started = time.monotonic()
            cold = self._start(folder)
            spawn_s = time.monotonic() - spawn_started
            envelope_id = uuid.uuid4().hex
            envelope = {'id': envelope_id, 'request': request,
                        'trace_path': str(folder / 'api-trace.json'),
                        'log_path': str(folder / 'stderr.log')}
            self._write((json.dumps(envelope, ensure_ascii=False) + '\n').encode(), cancel, deadline)
            received = self._read(cancel, deadline)
            call_ids = set()
            while isinstance(received, dict) and received.get('kind') == 'tool_request':
                self._guard(cancel, deadline)
                call_id = received.get('call_id')
                if received.get('id') != envelope_id or not isinstance(call_id, str) or call_id in call_ids:
                    raise RuntimeError('Invalid or repeated tool request; no action replayed')
                call_ids.add(call_id)
                if tool_handler is None:
                    result = {'ok': False, 'error': 'Tool execution is unavailable for this request'}
                else:
                    try:
                        result = tool_handler(received['name'], received['arguments'])
                    except PlannerHandoff as handoff:
                        # End only this selection turn, then wait for the fresh
                        # agent to unwind and close. No action is executed and
                        # no successful tool result enters its model loop.
                        stop = {'id': envelope_id, 'call_id': call_id, 'kind': 'end_turn'}
                        self._write((json.dumps(stop) + '\n').encode(), cancel, deadline)
                        ended = self._read(cancel, deadline)
                        if ended != {'id': envelope_id, 'call_id': call_id, 'kind': 'turn_ended'}:
                            raise RuntimeError('Tool worker did not acknowledge the selected turn ending; no action executed')
                        self._guard(cancel, deadline)
                        metrics = {'transport': 'persistent_subprocess', 'worker_pid': self._process.pid,
                                   'worker_reused': not cold, 'spawn_s': round(spawn_s, 4),
                                   'queue_s': round(acquired - started, 4),
                                   'elapsed_s': round(time.monotonic() - started, 4),
                                   'worker_rss_mib': _rss_mib(self._process.pid)}
                        _atomic_json(folder / 'handoff.json', {
                            **stop, 'acknowledged': True, 'handoff': type(handoff).__name__,
                            'planner_metrics': metrics})
                        handoff.planner_metrics = metrics
                        self._requests += 1
                        self._ready = True
                        handoff_acknowledged = True
                        raise
                if isinstance(result, dict) and result.get('terminal') is True:
                    # The tool result is already in the dashboard audit. End
                    # this owned worker turn before it can reload an exhausted
                    # runtime eight times. Do not infer this from error wording.
                    _atomic_json(folder / 'terminal-tool-result.json', {
                        'call_id': call_id, 'name': received['name'], 'result': result})
                    raise RuntimeError(result.get('error', 'Tool runtime cannot continue'))
                self._guard(cancel, deadline)
                answer = {'id': envelope_id, 'call_id': call_id, 'result': result}
                self._write((json.dumps(answer) + '\n').encode(), cancel, deadline)
                received = self._read(cancel, deadline)
            self._guard(cancel, deadline)
            if not isinstance(received, dict) or received.get('id') != envelope_id:
                raise RuntimeError('Tool worker response did not match this request.')
            response = received.get('response')
            if not isinstance(response, dict) or type(response.get('ok')) is not bool:
                raise RuntimeError('Tool worker returned an invalid response.')
            self._requests += 1
            self._ready = True
            response['planner_metrics'] = {
                'transport': 'persistent_subprocess', 'worker_pid': self._process.pid,
                'worker_reused': not cold, 'spawn_s': round(spawn_s, 4),
                'queue_s': round(acquired - started, 4),
                'elapsed_s': round(time.monotonic() - started, 4),
                'worker_rss_mib': _rss_mib(self._process.pid),
            }
            response.update(worker_reused=not cold, worker_pid=self._process.pid,
                            worker_elapsed_s=response.get('elapsed_seconds'),
                            controller_elapsed_s=response['planner_metrics']['elapsed_s'])
            _atomic_json(folder / 'response.json', response)
            if response.get('error_type'):
                # A runtime/bootstrap exception can leave imported global state
                # partially initialized. A rejected model proposal has no
                # error_type and can safely use a fresh agent in this worker.
                self._stop()
            return response
        except PlannerHandoff:
            if not handoff_acknowledged:
                self._stop()
            raise
        except BaseException:
            # A timed-out/cancelled worker may still be generating a late answer.
            # Reap it before permitting the next caller; never replay its request.
            self._stop()
            raise
        finally:
            self._busy = False
            self._lock.release()

    def status(self):
        process = self._process
        alive = process is not None and process.poll() is None
        return {'transport': 'persistent_subprocess', 'ready': bool(alive and self._ready),
                'running': bool(alive and self._busy), 'pid': process.pid if alive else None,
                'completed_requests': self._requests,
                'rss_mib': _rss_mib(process.pid) if alive else None}

    def _stop(self, *, graceful=False):
        process, self._process = self._process, None
        self._ready = False
        self._buffer = b''
        if process is not None:
            try:
                if graceful and process.poll() is None:
                    process.stdin.close()
                    # EOF lets the idle interpreter release its temporary
                    # homes and logging resources. No generation is replayed.
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=2)
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            finally:
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        stream.close()
        if self._log is not None:
            self._log.close()
            self._log = None

    def close(self):
        self._closed.set()
        with self._lock:
            self._stop(graceful=True)
        atexit.unregister(self.close)
