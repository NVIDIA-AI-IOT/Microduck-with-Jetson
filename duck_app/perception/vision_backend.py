# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image questions through the model profile's vlm role.

``openai-chat-vision`` sends one image per request to an OpenAI-compatible
chat server (for example vLLM serving Cosmos3-Edge). ``native-trt`` keeps the
Jetson's TensorRT Edge-LLM adapter. Both expose the CosmosAnalyzer contract:
``prepare``, ``analyze``, ``runtime_status``, ``available`` and ``close``.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from .. import models
from .cosmos import (MAX_IMAGE_PIXELS, MAX_QUESTION_BYTES, CosmosAnalyzer, CosmosCancelled,
                     CosmosError, build_visual_prompt)

_THINK = re.compile(r'<think>.*?</think>', re.S)


class NoVision:
    """Stands in when the profile has no vlm role; image questions fail clearly."""

    def runtime_status(self):
        return {'mode': 'none', 'loaded': False, 'busy': False}

    def available(self):
        return False

    def prepare(self, work_dir, cancel):
        return {'status': 'disabled', 'prepared': False, 'reason': 'No vlm role in the model profile'}

    def analyze(self, image_path, question, work_dir, cancel, *, context='', bounding_box=False):
        raise CosmosError('No vision model is configured in the active model profile.')

    def unload(self, reason='explicit unload'):
        return {'unloaded': False}

    def close(self):
        pass


def make_analyzer(profile=None, **native_options):
    """The analyzer for the profile's vlm role. native_options apply only to native-trt."""
    profile = profile or models.active_profile()
    role = profile.role('vlm')
    if role is None:
        return NoVision()
    if role.api == 'openai-chat-vision':
        return OpenAIVisionAnalyzer(role)
    if role.get('cosmos_root'):
        native_options['cosmos_root'] = profile.expand(role.get('cosmos_root'))
    return CosmosAnalyzer(**native_options)


class OpenAIVisionAnalyzer:
    """One bounded image request at a time against an OpenAI image-chat server."""

    def __init__(self, role, *, timeout_s: float | None = None):
        if role.api != 'openai-chat-vision':
            raise ValueError('The vlm role must use openai-chat-vision.')
        self.role = role
        self.timeout_s = float(role.get('timeout_s', 60.0) if timeout_s is None else timeout_s)
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError('Vision timeout_s must be positive and finite.')
        self.max_image_side = int(role.get('max_image_side', 768))
        self.max_tokens = int(role.get('max_tokens', 256))
        self.jpeg_quality = int(role.get('jpeg_quality', 90))
        self._lock = threading.Lock()
        self._state = {'mode': 'server', 'loaded': False, 'busy': False, 'model': role.model}

    def runtime_status(self):
        return dict(self._state)

    def available(self) -> bool:
        return models.healthy(self.role)

    def unload(self, reason='explicit unload'):
        return {'unloaded': False, 'reason': 'server-owned model'}

    def close(self):
        pass

    def prepare(self, work_dir: Path, cancel: threading.Event) -> dict[str, Any]:
        """Confirm the server is up and serves this model; one tiny image warms the vision path."""
        started = time.monotonic()
        try:
            if self.role.model not in models.served_models(self.role):
                raise CosmosError(f'{self.role.model} is not served at {self.role.base_url}.')
            warm = io.BytesIO()
            Image.new('RGB', (64, 64), (128, 128, 128)).save(warm, format='JPEG')
            self._complete(self._messages(warm.getvalue(), 'What colour is this image?'), 8, cancel)
        except Exception as exc:
            self._state['loaded'] = False
            if isinstance(exc, CosmosError | CosmosCancelled):
                raise
            raise CosmosError(f'Vision server unavailable: {exc}') from exc
        self._state['loaded'] = True
        return {'status': 'ready', 'prepared': True, 'model': self.role.model,
                'elapsed_s': round(time.monotonic() - started, 3)}

    def _prepare_image(self, source: Path) -> tuple[bytes, dict[str, Any]]:
        if not source.is_file():
            raise CosmosError('The requested image does not exist.')
        if source.stat().st_size > 20 * 1024 * 1024:
            raise CosmosError('The image must be no larger than 20 MiB.')
        try:
            with Image.open(source) as opened:
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise CosmosError('The image must contain no more than 16 million pixels.')
                if min(opened.size) < 16:
                    raise CosmosError('The image is too small to inspect.')
                original = list(opened.size)
                frame = ImageOps.exif_transpose(opened).convert('RGB')
                frame.thumbnail((self.max_image_side, self.max_image_side), Image.Resampling.LANCZOS)
                encoded = io.BytesIO()
                frame.save(encoded, format='JPEG', quality=self.jpeg_quality)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise CosmosError('The supplied file could not be decoded as an image.') from exc
        return encoded.getvalue(), {'source_size': original, 'inference_size': list(frame.size),
                                    'image_preprocessing': f'EXIF orientation; RGB; fit within {self.max_image_side}px; JPEG'}

    @staticmethod
    def _messages(jpeg: bytes, prompt: str):
        url = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
        return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                             {'type': 'text', 'text': prompt}]}]

    def _complete(self, messages, max_tokens, cancel, *, bounding_box=False):
        body = {'model': self.role.model, 'messages': messages, 'max_tokens': max_tokens,
                **self.role.get('sampling', {})}
        if bounding_box:
            schema = {'anyOf': [
                {'type': 'array', 'maxItems': 0, 'items': {'type': 'integer'}},
                {'type': 'array', 'minItems': 4, 'maxItems': 4,
                 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000}},
            ]}
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'target_box', 'strict': True, 'schema': schema}}
        if self.role.get('thinking') is not None:
            body['chat_template_kwargs'] = {'enable_thinking': bool(self.role.get('thinking'))}
        request = urllib.request.Request(self.role.base_url + '/chat/completions', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json', **models.request_headers(self.role)}, method='POST')
        outcome = {}

        def send():
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
                    outcome['reply'] = json.loads(reply.read(1024 * 1024))
            except urllib.error.HTTPError as exc:
                outcome['error'] = CosmosError(f'Vision server returned HTTP {exc.code}: '
                                               + exc.read(1000).decode('utf-8', 'replace'))
            except (OSError, ValueError) as exc:
                outcome['error'] = CosmosError(f'Vision server unavailable: {exc}')

        worker = threading.Thread(target=send, daemon=True)
        worker.start()
        while worker.is_alive():
            worker.join(0.1)
            if cancel.is_set():
                raise CosmosCancelled('Image analysis was cancelled.')
        if 'error' in outcome:
            raise outcome['error']
        try:
            choice = outcome['reply']['choices'][0]
            return choice['message']['content'], choice.get('finish_reason'), outcome['reply'].get('usage')
        except (KeyError, IndexError, TypeError) as exc:
            raise CosmosError('Vision server returned an invalid response.') from exc

    def analyze(self, image_path: Path, question: str, work_dir: Path, cancel: threading.Event,
                *, context: str = '', bounding_box=False) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Please provide a question about the image.')
        question = question.strip()
        if not isinstance(context, str) or len(context.encode('utf-8')) > 8192:
            raise ValueError('Conversation context must be bounded text.')
        if len(question.encode('utf-8')) > MAX_QUESTION_BYTES:
            raise ValueError('Please shorten the image question to at most 320 UTF-8 bytes.')
        if cancel.is_set():
            raise CosmosCancelled('Image analysis was cancelled.')
        started = time.monotonic()
        while not self._lock.acquire(timeout=0.1):
            if cancel.is_set():
                raise CosmosCancelled('Image analysis was cancelled while waiting.')
            if time.monotonic() - started >= self.timeout_s:
                raise CosmosError('Timed out waiting for the previous image analysis.')
        self._state['busy'] = True
        try:
            run_dir = Path(work_dir).resolve() / ('vision-' + uuid.uuid4().hex[:12])
            run_dir.mkdir(parents=True)
            jpeg, image = self._prepare_image(Path(image_path))
            (run_dir / 'inference-image.jpg').write_bytes(jpeg)
            fields = build_visual_prompt(question, context, 0, bounding_box=bounding_box)
            prompt = fields.pop('prompt')
            limit = 8 if fields['answer_mode'] == 'binary' else self.max_tokens
            raw, finish, usage = self._complete(self._messages(jpeg, prompt), limit, cancel, bounding_box=bounding_box)
            answer = _THINK.sub('', raw or '').strip()
            if not answer:
                raise CosmosError('The vision model returned an empty answer.')
            self._state['loaded'] = True
            result = {'answer': answer, 'raw_output': raw, 'finish_reason': finish, 'truncated': finish == 'length',
                      'model': self.role.model, 'runtime': 'OpenAI image chat', 'execution_mode': 'server',
                      'question': question, 'prompt': prompt, 'max_generate_tokens': limit, 'usage': usage,
                      'artifacts_dir': str(run_dir), **image, **fields,
                      'source_image_sha256': hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
                      'inference_image_sha256': hashlib.sha256(jpeg).hexdigest(),
                      'elapsed_s': round(time.monotonic() - started, 3)}
            (run_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            return result
        finally:
            self._state['busy'] = False
            self._lock.release()
