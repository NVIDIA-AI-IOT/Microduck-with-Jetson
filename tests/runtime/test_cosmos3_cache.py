# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prevent stale or changed TensorRT artifacts from being accepted at launch."""

import json
from pathlib import Path
import runpy

import pytest


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/models/cosmos3_runtime.py'))


@pytest.fixture
def prepared(tmp_path):
    checkpoint = tmp_path / 'models/cosmos3-edge-int4'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'config.json').write_text(json.dumps({'model_type': 'cosmos3_edge'}))
    (checkpoint / 'hf_quant_config.json').write_text(json.dumps({'quantization': {'quant_algo': 'W4A16_AWQ'}}))
    (checkpoint / 'model.safetensors').write_bytes(b'fixture weights')
    files = [dict(path=name, sha256=digest, size=(checkpoint / name).stat().st_size)
             for name, digest in MODULE['inventory'](checkpoint).items()]
    (checkpoint / 'microduck-cosmos3.json').write_text(json.dumps(dict(
        schema_version=1, model_id='cosmos3-edge-int4',
        source=dict(repo='nvidia/Cosmos3-Edge', revision=MODULE['SOURCE_REVISION']),
        runtime=dict(version='0.12.1'), precision=dict(language='int4_awq'), files=files)))
    host = dict(edge_llm='0.12.1', tensorrt='10.16.2.10', device='Orin Nano')
    cache = MODULE['cache_directory'](tmp_path, host)
    bundle = cache / 'engines/model/profile'
    bundle.mkdir(parents=True)
    (bundle / 'llm.engine').write_bytes(b'fixture compiled engine')
    marker = cache / 'microduck-prepared.json'
    record = dict(environment=host, build_profile=MODULE['BUILD_PROFILE'],
                  bundle=str(bundle.relative_to(cache)),
                  checkpoint_files=MODULE['inventory'](checkpoint),
                  engine_files=MODULE['inventory'](bundle))
    marker.write_text(json.dumps(record))
    return checkpoint, cache, marker, host


def test_checkpoint_rejects_unquantized_or_policy_model(prepared):
    checkpoint, *_ = prepared
    MODULE['check_checkpoint'](checkpoint)
    quant = checkpoint / 'hf_quant_config.json'
    original = quant.read_text()
    quant.write_text(json.dumps({'quantization': {'quant_algo': 'FP8'}}))
    with pytest.raises(ValueError, match='INT4 AWQ'):
        MODULE['check_checkpoint'](checkpoint)
    quant.write_text(original)
    (checkpoint / 'transformer').mkdir()
    (checkpoint / 'transformer/config.json').write_text('{}')
    with pytest.raises(ValueError, match='reasoning-only'):
        MODULE['check_checkpoint'](checkpoint)


@pytest.mark.parametrize('changed', ['checkpoint', 'engine', 'runtime', 'escape'])
def test_changed_artifact_or_platform_is_rejected(prepared, changed):
    checkpoint, cache, marker, host = prepared
    bundle = MODULE['verify_manifest'](*prepared)
    if changed == 'checkpoint':
        (checkpoint / 'model.safetensors').write_bytes(b'corrupted weights')
    elif changed == 'engine':
        (bundle / 'llm.engine').write_bytes(b'corrupted engine')
    elif changed == 'runtime':
        host = host | {'tensorrt': '11.4.1'}
    else:
        record = json.loads(marker.read_text())
        record['bundle'] = '../other-model'
        marker.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        MODULE['verify_manifest'](checkpoint, cache, marker, host)


def test_symlinks_cannot_substitute_verified_artifacts(prepared, tmp_path):
    checkpoint, *_ = prepared
    target = tmp_path / 'outside'
    target.write_bytes(b'weights')
    path = checkpoint / 'model.safetensors'
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(ValueError, match='regular files'):
        MODULE['inventory'](checkpoint)


def test_sdk_or_platform_change_uses_a_different_engine_cache(tmp_path):
    old = MODULE['cache_directory'](tmp_path, dict(edge_llm='0.12.1', tensorrt='10.16.2.10'))
    new = MODULE['cache_directory'](tmp_path, dict(edge_llm='0.12.1', tensorrt='11.4.1'))
    assert old != new


def test_launch_command_uses_the_prepared_cache_and_stays_local(tmp_path):
    runtime = tmp_path / 'runtime with spaces'
    cache = runtime / 'cosmos3-cache/platform'
    cmd = MODULE['serve_command'](runtime, cache)
    assert cmd[0] == str(runtime / 'trtedge-venv/bin/trtedge')
    assert cmd[2] == str(runtime / 'models/cosmos3-edge-int4')
    assert cmd[cmd.index('--host') + 1] == '127.0.0.1'
    assert cmd[cmd.index('--cache-dir') + 1] == str(cache)
    assert cmd[cmd.index('--max-batch-size') + 1] == '1'
    assert '--allowed-local-media-path' not in cmd


def test_artifact_root_cannot_be_a_symlink(prepared, tmp_path):
    checkpoint, *_ = prepared
    alias = tmp_path / 'checkpoint-alias'
    alias.symlink_to(checkpoint, target_is_directory=True)
    with pytest.raises(ValueError, match='regular artifact directory'):
        MODULE['inventory'](alias)


@pytest.mark.parametrize('marker_state', ['missing', 'damaged'])
def test_prepare_never_blesses_an_existing_unverified_bundle(prepared, monkeypatch, marker_state):
    import sys
    import types

    checkpoint, cache, marker, host = prepared
    bundle = cache / json.loads(marker.read_text())['bundle']
    if marker_state == 'missing':
        marker.unlink()
    else:
        (bundle / 'llm.engine').write_bytes(b'changed engine')
    api = types.ModuleType('tensorrt_edgellm.server.runtime.engine_build')
    api.BuildOptions = lambda **kwargs: kwargs
    api.bundle_cache_path = lambda *args: str(bundle)
    api._is_ready = lambda *args: True  # Upstream only checks filenames/configs.
    def must_not_build(*args):
        raise AssertionError('Unverified cache must be rejected before upstream can adopt it')
    api.prepare_model = must_not_build
    monkeypatch.setitem(sys.modules, api.__name__, api)
    monkeypatch.setitem(MODULE['main'].__globals__, 'environment', lambda: host)
    with pytest.raises(ValueError, match='unverified engine bundle'):
        MODULE['main'](['prepare', '--runtime', str(checkpoint.parents[1])])
    assert (bundle / 'llm.engine').is_file()
    if marker_state == 'missing':
        assert not marker.exists()
