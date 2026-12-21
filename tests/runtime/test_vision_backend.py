# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise image-chat over HTTP against the Edge-LLM 0.12.1 API contract.

These checks do not require model weights or claim to exercise TensorRT inference.
The server's strict request fields, image transport and response shape follow
NVIDIA/TensorRT-Edge-LLM v0.12.1, server/api/protocol.py and routes.py.
"""
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading

from PIL import Image
import pytest

from duck_app.models import Role
from duck_app.perception.cosmos import CosmosError
from duck_app.perception.vision_backend import OpenAIVisionAnalyzer


@contextmanager
def vision_server(*, model='cosmos3-edge-int4', content='A small red box.',
                  finish='stop', status=200, health_status=200, api_key=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body):
            encoded = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if api_key and self.headers.get('Authorization') != 'Bearer ' + api_key:
                self.reply(401, {})
                return
            if self.path == '/health':
                self.reply(health_status, {'status': 'healthy', 'model': model})
            elif self.path == '/v1/models':
                self.reply(200, {'object': 'list', 'data': [
                    {'id': model, 'object': 'model', 'max_model_len': 2048}]})
            else:
                self.reply(404, {})

        def do_POST(self):
            if api_key and self.headers.get('Authorization') != 'Bearer ' + api_key:
                self.reply(401, {})
                return
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            # Edge-LLM rejects unknown fields, including llama.cpp's repeat_penalty.
            allowed = {'model', 'messages', 'max_tokens', 'temperature', 'top_p', 'top_k',
                       'repetition_penalty', 'chat_template_kwargs', 'response_format'}
            if self.path != '/v1/chat/completions' or set(body) - allowed:
                self.reply(400, {'error': {'message': 'Unsupported request fields'}})
            elif status != 200:
                self.reply(status, {'error': {'message': 'Engine request failed'}})
            else:
                self.reply(200, {'model': model, 'choices': [{'index': 0, 'message': {
                    'role': 'assistant', 'content': content, 'reasoning_content': 'Private model reasoning'},
                    'finish_reason': finish}], 'usage': {'prompt_tokens': 260, 'completion_tokens': 8}})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    role = Role('vlm', 'openai-chat-vision', 'cosmos3-edge-int4',
                f'http://127.0.0.1:{server.server_port}/v1', settings={
                    'max_image_side': 512, 'max_tokens': 128, 'timeout_s': 180,
                    'thinking': False, 'sampling': {'temperature': 0, 'top_k': 1,
                                                   'top_p': 1, 'repetition_penalty': 1.0}})
    try:
        yield OpenAIVisionAnalyzer(role), requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def camera_image(tmp_path):
    path = tmp_path / 'camera.png'
    Image.new('RGB', (1280, 720), (200, 20, 20)).save(path)
    return path


def test_edge_server_health_identity_warmup_and_camera_request(tmp_path, camera_image):
    with vision_server() as (analyzer, requests):
        assert analyzer.available()
        assert analyzer.prepare(tmp_path, threading.Event())['prepared']
        result = analyzer.analyze(camera_image, 'Describe the scene.', tmp_path, threading.Event())
    warmup, request = requests
    assert warmup['max_tokens'] == 8
    assert request['model'] == 'cosmos3-edge-int4'
    assert request['chat_template_kwargs'] == {'enable_thinking': False}
    assert request['max_tokens'] == 128
    image_item = request['messages'][0]['content'][0]
    assert image_item['type'] == 'image_url'
    prefix, encoded = image_item['image_url']['url'].split(',', 1)
    assert prefix == 'data:image/jpeg;base64'
    image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
    assert image.size == (512, 288)
    assert result['answer'] == 'A small red box.'
    assert result['usage']['prompt_tokens'] == 260
    assert result['truncated'] is False
    assert analyzer.timeout_s == 180


def test_edge_server_wrong_model_is_rejected_before_warmup(tmp_path):
    with vision_server(model='another-model') as (analyzer, requests):
        with pytest.raises(CosmosError, match='is not served'):
            analyzer.prepare(tmp_path, threading.Event())
        assert not requests
        assert not analyzer.runtime_status()['loaded']


def test_bounding_box_uses_json_schema_and_preserves_truncation(tmp_path, camera_image):
    with vision_server(content='[100,200,300,400]', finish='length') as (analyzer, requests):
        result = analyzer.analyze(camera_image, 'Where is the red box?', tmp_path,
                                  threading.Event(), bounding_box=True)
    request = requests[0]
    assert request['response_format']['type'] == 'json_schema'
    schema = request['response_format']['json_schema']['schema']
    assert [option['maxItems'] for option in schema['anyOf']] == [0, 4]
    assert result['answer'] == '[100,200,300,400]'
    assert result['truncated'] is True


def test_reasoning_only_reply_is_not_treated_as_visual_evidence(tmp_path, camera_image):
    with vision_server(content=None) as (analyzer, _):
        with pytest.raises(CosmosError, match='empty answer'):
            analyzer.analyze(camera_image, 'Describe the scene.', tmp_path, threading.Event())


def test_server_error_is_propagated_without_fallback_answer(tmp_path, camera_image):
    with vision_server(status=503) as (analyzer, _):
        with pytest.raises(CosmosError, match='HTTP 503.*Engine request failed'):
            analyzer.analyze(camera_image, 'Describe the scene.', tmp_path, threading.Event())


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_invalid_vision_timeout_is_rejected(timeout):
    role = Role('vlm', 'openai-chat-vision', 'cosmos', 'http://127.0.0.1:18200/v1',
                settings={'timeout_s': timeout})
    with pytest.raises(ValueError, match='positive and finite'):
        OpenAIVisionAnalyzer(role)


@pytest.mark.parametrize('root_setting', ['{model_dir}/native runtime', '/opt/cosmos-runtime'])
def test_legacy_vision_profile_expands_operator_runtime_path(tmp_path, monkeypatch, root_setting):
    from unittest.mock import Mock
    from duck_app import models
    from duck_app.perception import vision_backend

    profile_file = tmp_path / 'models.json'
    profile_file.write_text(json.dumps({'roles': {'vlm': {
        'api': 'native-trt', 'model': 'legacy-test', 'cosmos_root': root_setting}}}))
    profile = models.load_profile(str(profile_file), environ={'DUCK_MODEL_DIR': str(tmp_path)})
    constructor = Mock()
    monkeypatch.setattr(vision_backend, 'CosmosAnalyzer', constructor)
    assert vision_backend.make_analyzer(profile) is constructor.return_value
    constructor.assert_called_once_with(cosmos_root=root_setting.replace('{model_dir}', str(tmp_path)))


def test_generic_authenticated_vision_server_needs_no_health_route(tmp_path, camera_image, monkeypatch):
    from dataclasses import replace
    monkeypatch.setenv('VISION_TEST_KEY', 'test-only-key')
    with vision_server(model='independent-vlm', health_status=404, api_key='test-only-key') as (analyzer, requests):
        analyzer.role = replace(analyzer.role, model='independent-vlm', settings={
            'api_key_env': 'VISION_TEST_KEY'})
        assert analyzer.available()
        assert analyzer.prepare(tmp_path, threading.Event())['prepared']
        result = analyzer.analyze(camera_image, 'What is visible?', tmp_path, threading.Event())
        assert result['model'] == 'independent-vlm'
        assert result['answer'] == 'A small red box.'
        assert all('chat_template_kwargs' not in request for request in requests)
        monkeypatch.delenv('VISION_TEST_KEY')
        assert not analyzer.available()
