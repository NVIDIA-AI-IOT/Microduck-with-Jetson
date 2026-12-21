# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned resident native process with bounded, identity-checked JSONL requests.

The process retains engines only. Each request supplies its own image, prompt,
output paths and random ID; failed requests are never replayed automatically.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import subprocess
import threading
import time
import uuid

from ..agent.request_trace import atomic_trace


class ResidentError(RuntimeError): pass
class ResidentCancelled(ResidentError): pass
class ResidentLowMemory(ResidentError): pass
class ResidentTimeout(ResidentError): pass


class ResidentRuntime:
    def __init__(self, executable, engine_dir, vision_dir, cwd, environment, *, memory_reader,
                 stop_process, min_available_kb, max_extra_swap_kb, idle_timeout_s=60):
        if not math.isfinite(idle_timeout_s) or idle_timeout_s < 0:
            raise ValueError('Resident idle timeout must be nonnegative and finite; zero keeps the runtime resident.')
        self.executable = Path(executable)
        self.engine_dir, self.vision_dir, self.cwd = map(Path, (engine_dir, vision_dir, cwd))
        self.environment = environment
        self.memory_reader, self.stop_process = memory_reader, stop_process
        self.min_available_kb, self.max_extra_swap_kb = min_available_kb, max_extra_swap_kb
        self.idle_timeout_s = idle_timeout_s
        self.lock = threading.RLock()
        self.process = None
        self.reply_fd = None
        self.reply_buffer = b''
        self.log_handle = None
        self.log_path = None
        self.command = None
        self.runtime_id = None
        self.ready = None
        self.busy = False
        self.last_used = None
        self.start_baseline = None
        self.watch_stop = None
        self.last_unload_reason = None
        self.sequence = 0

    def status(self):
        with self.lock:
            loaded = self.process is not None and self.process.poll() is None and self.ready is not None
            return {'mode': 'resident', 'loaded': loaded, 'busy': self.busy,
                    'pid': self.process.pid if loaded else None,
                    'runtime_id': self.runtime_id if loaded else None,
                    'idle_timeout_s': self.idle_timeout_s,
                    'idle_seconds': round(time.monotonic()-self.last_used, 3) if loaded and self.last_used and not self.busy else 0,
                    'last_unload_reason': self.last_unload_reason}

    def unload(self, reason='explicit unload', *, only_idle_process=None):
        with self.lock:
            if only_idle_process is not None and (self.process is not only_idle_process or self.busy):
                return False
            process = self.process
            if process is None:
                return False
            self.last_unload_reason = reason
            if self.watch_stop:
                self.watch_stop.set()
            self.stop_process(process)
            if process.stdin:
                process.stdin.close()
            if self.reply_fd is not None:
                os.close(self.reply_fd)
            if self.log_handle:
                self.log_handle.close()
            self.process = None
            self.reply_fd = None
            self.reply_buffer = b''
            self.log_handle = None
            self.ready = None
            return True

    def _watch_idle(self, process, stop):
        while not stop.wait(.25):
            with self.lock:
                if self.process is not process or process.poll() is not None:
                    return
                if self.busy:
                    continue
                elapsed = time.monotonic() - (self.last_used or time.monotonic())
                baseline = self.start_baseline
            try:
                current = self.memory_reader()
                reason = None
                if current['MemAvailable'] < self.min_available_kb:
                    reason = 'idle memory headroom guard'
                elif baseline['SwapFree'] - current['SwapFree'] > self.max_extra_swap_kb:
                    reason = 'idle swap growth guard'
                elif self.idle_timeout_s > 0 and elapsed >= self.idle_timeout_s:
                    reason = 'idle timeout'
                if reason and self.unload(reason, only_idle_process=process):
                    return
            except Exception:
                self.unload('idle memory monitor failed', only_idle_process=process)
                return

    def _guard(self, cancel, deadline, sample):
        if cancel.is_set():
            raise ResidentCancelled('Image analysis was cancelled.')
        if time.monotonic() >= deadline:
            raise ResidentTimeout('Image analysis timed out; its resident process was stopped.')
        current = self.memory_reader()
        sample(current)
        if (current['MemAvailable'] < self.min_available_kb
                or self.start_baseline['SwapFree'] - current['SwapFree'] > self.max_extra_swap_kb):
            raise ResidentLowMemory('Image analysis stopped to preserve system memory.')
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                raise ResidentError('Resident Cosmos exited or was unloaded before completing this request.')

    def _packet(self, cancel, deadline, sample):
        while True:
            self._guard(cancel, deadline, sample)
            with self.lock:
                if b'\n' in self.reply_buffer:
                    raw, self.reply_buffer = self.reply_buffer.split(b'\n', 1)
                    try:
                        reply = json.loads(raw)
                    except (ValueError, UnicodeError) as exc:
                        raise ResidentError('Resident Cosmos returned invalid protocol JSON.') from exc
                    if not isinstance(reply, dict):
                        raise ResidentError('Resident Cosmos returned an invalid protocol message.')
                    return reply
                fd = self.reply_fd
            try:
                readable, _, _ = select.select([fd], [], [], .05)
                if readable:
                    data = os.read(fd, 65536)
                    if not data:
                        raise ResidentError('Resident Cosmos closed its completion channel.')
                    with self.lock:
                        self.reply_buffer += data
                        if len(self.reply_buffer) > 65536:
                            raise ResidentError('Resident Cosmos exceeded the protocol size limit.')
            except (OSError, ValueError, TypeError) as exc:
                raise ResidentError('Resident Cosmos completion channel was closed.') from exc

    def _launch(self, artifact, baseline):
        if not self.executable.is_file():
            raise ResidentError('The resident Cosmos executable is missing; build native/build_cosmos_resident.py or select cold mode.')
        with self.lock:
            if self.process is not None:
                self.unload('previous process exited')
            self.runtime_id = uuid.uuid4().hex
            self.start_baseline = dict(baseline)
            self.sequence = 0
            read_fd, write_fd = os.pipe()
            os.set_blocking(read_fd, False)
            self.log_path = artifact / 'resident-runtime.log'
            self.log_handle = self.log_path.open('ab', buffering=0)
            self.command = [str(self.executable), '--engineDir', str(self.engine_dir),
                            '--multimodalEngineDir', str(self.vision_dir), '--runtimeId', self.runtime_id,
                            '--protocolFd', str(write_fd), '--parentPid', str(os.getpid())]
            try:
                self.process = subprocess.Popen(self.command, cwd=self.cwd, env=self.environment,
                    stdin=subprocess.PIPE, stdout=self.log_handle, stderr=subprocess.STDOUT,
                    pass_fds=(write_fd,))
            except Exception:
                os.close(read_fd)
                self.log_handle.close()
                self.log_handle = None
                raise
            finally:
                os.close(write_fd)
            self.reply_fd = read_fd
            self.reply_buffer = b''
            self.ready = None
            self.watch_stop = threading.Event()
            threading.Thread(target=self._watch_idle, args=(self.process, self.watch_stop), daemon=True).start()

    def _operation_baseline(self, cancel, deadline, sample):
        if cancel.is_set():
            raise ResidentCancelled('Image analysis was cancelled.')
        if time.monotonic() >= deadline:
            raise ResidentTimeout('Image analysis timed out; its resident process was stopped.')
        baseline = self.memory_reader()
        sample(baseline)
        if baseline['MemAvailable'] < self.min_available_kb:
            raise ResidentLowMemory('Not enough free memory to start image analysis.')
        return baseline

    def _ensure_ready(self, artifact, baseline, cancel, deadline, sample, invocation, operation):
        """Load once and verify readiness, without submitting any image or generation."""
        with self.lock:
            cold = self.process is None or self.process.poll() is not None or self.ready is None
        if cold:
            self._launch(artifact, baseline)
        with self.lock:
            process, runtime_id = self.process, self.runtime_id
            operation.update(cold_start=cold, process=process, runtime_id=runtime_id,
                             log_path=self.log_path,
                             log_offset=0 if cold else self.log_path.stat().st_size)
            invocation.update(command=list(self.command), cwd=str(self.cwd), process_pid=process.pid,
                              runtime_id=runtime_id, cold_start=cold, state='starting' if cold else 'ready',
                              startup_command_reused=not cold)
        atomic_trace(artifact / 'invocation.json', invocation)
        if cold:
            ready = self._packet(cancel, deadline, sample)
            if ready.get('type') != 'ready' or ready.get('runtime_id') != runtime_id or ready.get('pid') != process.pid:
                raise ResidentError('Resident Cosmos startup identity did not match.')
            with self.lock:
                self.ready = ready
        self._guard(cancel, deadline, sample)

    def _runtime_metadata(self, operation):
        cold = operation['cold_start']
        return {'cold_start': cold, 'runtime_id': operation['runtime_id'],
                'process_pid': operation['process'].pid, 'command': list(self.command),
                'runtime_sequence': self.sequence,
                'native_initialization_s': self.ready.get('initialization_ms', 0)/1000 if cold else 0,
                'runtime_retained': True, 'runtime_idle_timeout_s': self.idle_timeout_s,
                'execution_mode': 'resident', 'request_transport': 'native_process_jsonl',
                'initialization_allocator_trim': self.ready.get('allocator_trim') if cold else None}

    def _finish_operation(self, artifact, operation):
        log_path = operation.get('log_path')
        if log_path and log_path.exists():
            try:
                with log_path.open('rb') as log:
                    log.seek(operation['log_offset'])
                    (artifact / 'cosmos.log').write_bytes(log.read(512*1024))
            except OSError:
                pass
        with self.lock:
            self.busy = False
            self.last_used = time.monotonic()

    def prepare(self, artifact, cancel, deadline, sample=None):
        """Load engines and verify startup only; no request, answer, or sequence increment."""
        artifact = Path(artifact)
        artifact.mkdir(parents=True, exist_ok=True)
        if sample is None:
            sample = lambda current: None
        invocation = {'schema_version': 1, 'transport': 'native_process', 'protocol': 'jsonl',
                      'execution_mode': 'resident', 'operation': 'prepare', 'state': 'preparing'}
        operation = {}
        with self.lock:
            if self.busy:
                raise ResidentError('Resident Cosmos is already processing a request.')
            self.busy = True
        try:
            baseline = self._operation_baseline(cancel, deadline, sample)
            self._ensure_ready(artifact, baseline, cancel, deadline, sample, invocation, operation)
            invocation.update(state='prepared', startup=self.ready, runtime_sequence=self.sequence)
            atomic_trace(artifact / 'invocation.json', invocation)
            return {'operation': 'prepare', 'prepared': True, **self._runtime_metadata(operation)}
        except Exception:
            invocation['state'] = 'failed'
            try:
                atomic_trace(artifact / 'invocation.json', invocation)
            finally:
                self.unload('preparation failed or cancelled')
            raise
        finally:
            self._finish_operation(artifact, operation)

    def execute(self, input_path, output_path, profile_path, artifact, cancel, deadline, sample, binding):
        """Return only after a matching completion; errors unload and cannot be replayed."""
        input_path, output_path, profile_path, artifact = map(Path, (input_path, output_path, profile_path, artifact))
        request_id = uuid.uuid4().hex
        invocation = {'schema_version': 1, 'transport': 'native_process', 'protocol': 'jsonl',
                      'execution_mode': 'resident', 'request_id': request_id,
                      'input_file': str(input_path), 'output_file': str(output_path),
                      'profile_file': str(profile_path), 'state': 'preparing', **binding}
        operation = {}
        with self.lock:
            if self.busy:
                raise ResidentError('Resident Cosmos is already processing a request.')
            self.busy = True
        try:
            baseline = self._operation_baseline(cancel, deadline, sample)
            if output_path.exists() or profile_path.exists():
                raise ResidentError('Output artifacts already exist; refusing a replay.')
            self._ensure_ready(artifact, baseline, cancel, deadline, sample, invocation, operation)
            process, runtime_id = operation['process'], operation['runtime_id']
            packet = {'runtime_id': runtime_id, 'request_id': request_id, 'input_file': str(input_path),
                      'output_file': str(output_path), 'profile_file': str(profile_path)}
            invocation.update(state='submitted', request=packet)
            atomic_trace(artifact / 'invocation.json', invocation)
            process.stdin.write((json.dumps(packet)+'\n').encode())
            process.stdin.flush()
            completed = self._packet(cancel, deadline, sample)
            if completed.get('runtime_id') != runtime_id or completed.get('request_id') != request_id:
                raise ResidentError('Resident Cosmos completion does not match this request.')
            if completed.get('type') != 'completed':
                raise ResidentError(str(completed.get('error') or 'Resident Cosmos request failed.'))
            if any(completed.get(key) != value for key, value in packet.items()):
                raise ResidentError('Resident Cosmos completion paths do not match this request.')
            if type(completed.get('runtime_sequence')) is not int or completed['runtime_sequence'] != self.sequence + 1:
                raise ResidentError('Resident Cosmos returned a stale or out-of-order response.')
            self.sequence = completed['runtime_sequence']
            invocation.update(state='completed', completion=completed)
            atomic_trace(artifact / 'invocation.json', invocation)
            return {**self._runtime_metadata(operation), 'request_id': request_id,
                    'native_inference_s': completed.get('inference_ms', 0)/1000,
                    'request_allocator_trim': completed.get('allocator_trim')}
        except Exception:
            invocation['state'] = 'failed'
            try:
                atomic_trace(artifact / 'invocation.json', invocation)
            finally:
                self.unload('request failed or cancelled')
            raise
        finally:
            self._finish_operation(artifact, operation)
