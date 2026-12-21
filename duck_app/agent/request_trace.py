# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded request evidence recorded separately from frequently-polled run state.

Headers and process environments are never recorded. JSON credential fields and
URL credentials are redacted; ordinary messages and tool arguments remain visible.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import zlib

MAX_TRACE_BYTES = 1024 * 1024
_SECRET_KEYS = {'authorization', 'proxy_authorization', 'api_key', 'apikey',
                'access_token', 'refresh_token', 'password', 'passwd', 'client_secret',
                'cookie', 'set_cookie', 'headers', 'default_headers', 'extra_headers'}


def redact(value):
    if isinstance(value, dict):
        return {str(key): ('[redacted]' if str(key).lower().replace('-', '_') in _SECRET_KEYS
                           else redact(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f'<{type(value).__name__}>'


def safe_endpoint(url):
    parsed = urlsplit(str(url))
    host = parsed.hostname or ''
    if ':' in host:
        host = '[' + host + ']'
    if parsed.port is not None:
        host += ':' + str(parsed.port)
    query = [(key, '[redacted]' if key.lower().replace('-', '_') in _SECRET_KEYS else value)
             for key, value in parse_qsl(parsed.query, keep_blank_values=True)]
    return urlunsplit((parsed.scheme, host, parsed.path, urlencode(query), ''))


def atomic_trace(path, value):
    """Store only sanitized JSON. Failure to observe must not alter inference."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(redact(value), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        temporary.replace(path)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _decode_body(raw, content_type='', encoding=''):
    try:
        if encoding == 'gzip':
            raw = gzip.decompress(raw)
        elif encoding == 'deflate':
            raw = zlib.decompress(raw)
        if len(raw) > MAX_TRACE_BYTES:
            return {'unavailable_reason': 'Decoded response exceeds the trace size limit.'}
        text = raw.decode('utf-8')
        if 'text/event-stream' in content_type:
            events = []
            for line in text.splitlines():
                if not line.startswith('data:'):
                    continue
                payload = line[5:].strip()
                if payload == '[DONE]':
                    events.append('[DONE]')
                else:
                    try:
                        events.append(json.loads(payload))
                    except ValueError:
                        events.append({'unparsed_data': payload})
            return {'format': 'server_sent_events', 'events': redact(events)}
        try:
            return {'format': 'json', 'body': redact(json.loads(text))}
        except ValueError:
            return {'format': 'text', 'body': text}
    except (ValueError, OSError, UnicodeError, zlib.error):
        return {'unavailable_reason': 'Response bytes could not be decoded as complete UTF-8 content.'}


class HttpRequestTrace:
    """Observe httpx requests and response bytes without modifying their payloads."""
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.lock = threading.RLock()
        self.value = {'schema_version': 1, 'transport': 'http', 'state': 'pending',
                      'capture_point': 'HTTP transport; response body as consumed by Hermes',
                      'redaction': 'Headers are omitted; credential fields and URL credentials are redacted.',
                      'requests': []}
        self._last_save = 0.0
        self.save(force=True)

    def save(self, *, force=False):
        with self.lock:
            stamp = time.monotonic()
            if self.path and (force or stamp - self._last_save >= .2):
                atomic_trace(self.path, self.value)
                self._last_save = stamp

    def record_request(self, method, url, raw):
        with self.lock:
            item = {'request_number': len(self.value['requests']) + 1,
                    'time': datetime.now(timezone.utc).isoformat(), 'method': method,
                    'endpoint': safe_endpoint(url), 'state': 'awaiting_response',
                    'body': redact(json.loads(raw)) if len(raw) <= MAX_TRACE_BYTES else None}
            if item['body'] is None:
                item['request_unavailable_reason'] = 'Request exceeds the trace size limit.'
            self.value['requests'].append(item)
            self.save(force=True)
            return item

    def record_response(self, item, status, raw, content_type='', encoding=''):
        with self.lock:
            item['response'] = {'status_code': status, 'content_type': content_type,
                                **_decode_body(raw, content_type, encoding)}
            item['state'] = 'response_received'
            self.save(force=True)

    def install(self, client):
        if not self.path:
            return client
        http_client = getattr(client, '_client', None)
        hooks = getattr(http_client, 'event_hooks', None)
        if not isinstance(hooks, dict):
            return client
        if any(getattr(hook, '_duck_request_trace', False) for hook in hooks.get('request', [])):
            return client
        def on_request(request):
            try:
                # Observe only chat requests, not capability/health probes.
                if request.method != 'POST' or not request.url.path.rstrip('/').endswith('/chat/completions'):
                    return
                request.extensions['duck_trace_item'] = self.record_request(
                    request.method, request.url, request.content)
            except Exception:
                # Instrumentation failure must not change an inference request.
                return
        on_request._duck_request_trace = True
        def on_response(response):
            try:
                item = response.request.extensions.get('duck_trace_item')
                if item is None:
                    return
                item['response'] = {'status_code': response.status_code,
                                    'content_type': response.headers.get('content-type', '')}
                content_type = item['response']['content_type']
                encoding = response.headers.get('content-encoding', '')
                item['state'] = 'receiving_response'
                if response.is_stream_consumed:
                    self.record_response(item, response.status_code, response.content, content_type)
                    return
                import httpx
                original = response.stream
                owner = self
                class ObservedStream(httpx.SyncByteStream):
                    def __init__(self):
                        self.buffer = bytearray()
                        self.total_bytes = 0
                        self.finished = False
                    def __iter__(self):
                        try:
                            for chunk in original:
                                self.total_bytes += len(chunk)
                                room = MAX_TRACE_BYTES - len(self.buffer)
                                self.buffer.extend(chunk[:max(0, room)])
                                self.record(False)
                                yield chunk
                            self.finished = True
                        finally:
                            self.record(True)
                    def record(self, force):
                        with owner.lock:
                            item['response']['received_bytes'] = self.total_bytes
                            if self.total_bytes > MAX_TRACE_BYTES:
                                item['response'].update(unavailable_reason='Response exceeds the trace size limit.', truncated=True)
                            else:
                                item['response'].update(_decode_body(bytes(self.buffer), content_type, encoding))
                            # OpenAI's SSE consumer stops at [DONE] without
                            # exhausting the transport iterator. Record protocol
                            # completion from consumed bytes; never read ahead.
                            done_marker = (item['response'].get('format') == 'server_sent_events'
                                           and '[DONE]' in item['response'].get('events', []))
                            item['response']['completion_marker_observed'] = done_marker
                            item['response']['iterator_exhausted'] = self.finished
                            item['response']['stream_complete'] = self.finished or done_marker
                            if self.finished or done_marker:
                                item['state'] = 'response_received'
                            owner.save(force=force)
                    def close(self):
                        try:
                            original.close()
                        finally:
                            self.record(True)
                response.stream = ObservedStream()
                self.save(force=True)
            except Exception:
                return
        http_client.event_hooks = {**hooks, 'request': [*hooks.get('request', []), on_request],
                                   'response': [*hooks.get('response', []), on_response]}
        return client

    def finish(self, response=None, error=None):
        with self.lock:
            self.value['state'] = 'recorded' if self.value['requests'] else 'unavailable'
            if response is not None:
                # This is the actual structured worker result, not a second generation.
                self.value['application_result'] = redact(response)
            if error:
                self.value['error'] = str(error)
            if not self.value['requests']:
                self.value['unavailable_reason'] = 'No outgoing chat-completion request was observed.'
            self.save(force=True)


def model_timing_metrics(trace):
    """Read actual llama.cpp timing metadata; never equate wall time with GPU time."""
    observed = []
    for request in trace.value.get('requests', []):
        response = request.get('response', {})
        candidates = [response.get('body')] + response.get('events', [])
        timings = [item['timings'] for item in candidates
                   if isinstance(item, dict) and isinstance(item.get('timings'), dict)]
        if not timings:
            continue
        last = timings[-1]
        values = [last.get('prompt_ms'), last.get('predicted_ms')]
        if all(type(value) in (int, float) and value >= 0 for value in values):
            observed.append(sum(values) / 1000)
    return {'model_inference_s': round(sum(observed), 4) if observed else None,
            'model_timing_requests': len(observed)}
