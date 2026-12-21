# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configurable vision services must not inherit Cosmos launch requirements."""
import json
from pathlib import Path

import pytest

from duck_app import models
from scripts import configure_vlm


def options(*extra):
    return configure_vlm.parser().parse_args([
        '--base-url', 'http://127.0.0.1:19000/v1', '--model', 'my-vision-model', *extra])


def test_external_vlm_preserves_planner_and_needs_no_cosmos_files(tmp_path):
    original = models.load_profile('jetson-hil', environ={})
    result = configure_vlm.configure(options('--base-profile', 'jetson-hil'), root=tmp_path)
    profile = models.load_profile(str(result), environ={})
    assert profile.role('llm') == original.role('llm')
    assert profile.services['llm'] == original.services['llm']
    assert profile.role('vlm').model == 'my-vision-model'
    assert profile.role('vlm').service is None
    assert profile.role('vlm').base_url == 'http://127.0.0.1:19000/v1'
    assert 'vision' not in profile.services
    assert 'thinking' not in profile.role('vlm').settings
    assert 'sampling' not in profile.role('vlm').settings
    assert (tmp_path / 'data/model-profile').read_text() == 'data/vlm-profile.json\n'
    assert not (tmp_path / 'data/jetson-runtime').exists()


def test_configure_rejects_invalid_endpoint_without_changing_selection(tmp_path):
    result = configure_vlm.configure(options(), root=tmp_path)
    before = result.read_bytes()
    for url in ('http://192.0.2.1:8000/v1', 'http://127.0.0.1:8000',
                'http://user:secret@127.0.0.1:8000/v1'):
        with pytest.raises(models.ProfileError):
            configure_vlm.configure(options('--base-url', url, '--replace'), root=tmp_path)
        assert result.read_bytes() == before
        assert (tmp_path / 'data/model-profile').read_text() == 'data/vlm-profile.json\n'


def test_remote_endpoint_and_environment_key_are_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv('TEST_VISION_KEY', 'private-test-key')
    result = configure_vlm.configure(options('--base-url', 'https://vision.example/v1',
        '--allow-remote', '--api-key-env', 'TEST_VISION_KEY'), root=tmp_path)
    role = models.load_profile(str(result), environ={}).role('vlm')
    assert models.request_headers(role) == {'Authorization': 'Bearer private-test-key'}
    assert 'private-test-key' not in result.read_text()
    monkeypatch.delenv('TEST_VISION_KEY')
    with pytest.raises(models.ProfileError, match='Set TEST_VISION_KEY'):
        models.request_headers(role)


def test_reconfiguration_requires_explicit_replace_and_keeps_shared_service(tmp_path):
    original = models.load_profile('jetson-hil', environ={})
    data = json.loads(original.path.read_text())
    data['roles']['vlm']['service'] = 'llm'
    base = tmp_path / 'base.json'
    base.write_text(json.dumps(data))
    result = configure_vlm.configure(options('--base-profile', str(base)), root=tmp_path)
    with pytest.raises(ValueError, match='already exists'):
        configure_vlm.configure(options(), root=tmp_path)
    profile = models.load_profile(str(result), environ={})
    assert 'llm' in profile.services
    saved = json.loads(result.read_text())
    saved['roles']['llm']['model'] = 'custom-planner'
    result.write_text(json.dumps(saved))
    configure_vlm.configure(options('--replace', '--model', 'replacement-model'), root=tmp_path)
    updated = models.load_profile(str(result), environ={})
    assert updated.role('vlm').model == 'replacement-model'
    assert updated.role('llm').model == 'custom-planner'
