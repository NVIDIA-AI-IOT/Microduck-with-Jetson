#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare and serve the pinned Cosmos3 reasoner on the target Jetson.

Engine compilation belongs to setup, before Nemotron consumes shared memory.
The normal launcher only accepts a verified cache built on this device. This
module deliberately uses the cache API from the pinned Edge-LLM release so
preparation and ``trtedge serve`` agree on the checkpoint and build profile.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys


EDGE_VERSION = '0.12.1'
MODEL_NAME = 'cosmos3-edge-int4'
SOURCE_REVISION = '09e9b1216e26fbd0e7e3e8472b0b5e5953335c81'
BUILD_PROFILE = dict(max_input_len=2048, max_kv_cache_capacity=2304,
                     max_batch_size=1, max_image_tokens=512,
                     max_image_tokens_per_image=512)
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inventory(folder):
    """Hash distributable inputs/outputs, excluding download bookkeeping."""
    if folder.is_symlink():
        raise ValueError(f'Use a regular artifact directory, not a symbolic link: {folder}')
    result = {}
    for path in sorted(folder.rglob('*')):
        relative = path.relative_to(folder)
        if any(part.startswith('.') for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f'Use regular files in the prepared model/cache: {path}')
        if path.is_file():
            result[str(relative)] = sha256(path)
    if not result:
        raise ValueError(f'Empty artifact directory: {folder}')
    return result


def check_checkpoint(checkpoint):
    path = checkpoint / 'config.json'
    if not path.is_file():
        raise ValueError(
            f'Missing Cosmos3 INT4 checkpoint: {path}. Run bash scripts/prepare_cosmos3.sh '
            'on Jetson as described in docs/cosmos3-edge.md.')
    config = json.loads(path.read_text())
    if config.get('model_type') != 'cosmos3_edge':
        raise ValueError('Expected a Cosmos3-Edge reasoning checkpoint, not a GGUF or another model.')
    quant_path = checkpoint / 'hf_quant_config.json'
    quant = (json.loads(quant_path.read_text()).get('quantization', {})
             if quant_path.is_file() else config.get('quantization_config', {}))
    if quant.get('quant_algo') not in {'W4A16_AWQ', 'INT4_AWQ'}:
        raise ValueError('Expected the prepared INT4 AWQ checkpoint; refusing an FP16 build on Nano.')
    if not list(checkpoint.glob('*.safetensors')):
        raise ValueError('Missing packed INT4 safetensors in the checkpoint.')
    # serve builds every declared component. Do not accidentally build the
    # separate video-generation/action-policy towers on an 8 GB Nano.
    if any((checkpoint / name / 'config.json').exists() for name in ('transformer', 'vae')):
        raise ValueError('Use the reasoning-only checkpoint, without policy/generation components.')
    manifest = checkpoint / 'microduck-cosmos3.json'
    if not manifest.is_file():
        raise ValueError('Missing Cosmos3 preparation manifest; use scripts/prepare_cosmos3.sh.')
    evidence = json.loads(manifest.read_text())
    if (evidence.get('schema_version') != 1 or evidence.get('model_id') != MODEL_NAME
            or evidence.get('source', {}).get('repo') != 'nvidia/Cosmos3-Edge'
            or evidence.get('source', {}).get('revision') != SOURCE_REVISION
            or evidence.get('runtime', {}).get('version') != EDGE_VERSION
            or evidence.get('precision', {}).get('language') != 'int4_awq'):
        raise ValueError('Cosmos3 provenance does not match the pinned preparation recipe.')
    expected = {}
    for entry in evidence.get('files', []):
        relative = Path(entry['path'])
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                or any(part.startswith('.') for part in relative.parts)
                or str(relative) in expected or relative.name == manifest.name):
            raise ValueError('Invalid or duplicate Cosmos3 manifest path.')
        path = checkpoint / relative
        if not path.is_file() or path.stat().st_size != entry['size']:
            raise ValueError(f'Missing or incomplete prepared checkpoint file: {relative}')
        expected[str(relative)] = entry['sha256']
    actual = inventory(checkpoint)
    actual.pop(manifest.name, None)
    if not expected or actual != expected:
        raise ValueError('Prepared Cosmos3 checkpoint checksums differ; recopy or regenerate the checkpoint.')


def environment():
    installed = version('tensorrt-edgellm')
    if installed != EDGE_VERSION:
        raise ValueError(f'Expected TensorRT Edge-LLM {EDGE_VERSION}, found {installed}; rerun runtime setup.')
    if platform.machine() != 'aarch64':
        raise ValueError('Build and serve these engines on the target Jetson Orin Nano (aarch64).')
    import tensorrt
    if not tensorrt.__version__.startswith('10.16.'):
        raise ValueError(f'Expected JetPack TensorRT 10.16, found {tensorrt.__version__}.')
    release = Path('/etc/nv_tegra_release')
    device = Path('/proc/device-tree/model')
    return dict(edge_llm=installed, tensorrt=tensorrt.__version__,
                machine=platform.machine(), python=platform.python_version(),
                tegra=release.read_text().strip(), device=device.read_text().rstrip('\0'))


def verify_manifest(checkpoint, cache, marker, expected_environment):
    if not marker.is_file():
        raise ValueError('Cosmos engines are not prepared. Run bash scripts/setup_jetson.sh first.')
    record = json.loads(marker.read_text())
    if record.get('environment') != expected_environment or record.get('build_profile') != BUILD_PROFILE:
        raise ValueError('Cosmos runtime/platform/profile changed; rerun preparation on this Jetson.')
    relative = Path(record['bundle'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Invalid Cosmos engine cache path.')
    bundle = cache / relative
    if record.get('checkpoint_files') != inventory(checkpoint):
        raise ValueError('Cosmos checkpoint changed; rerun preparation before launching.')
    if record.get('engine_files') != inventory(bundle):
        raise ValueError('Cosmos engine cache changed; rebuild the affected cache before launching.')
    return bundle


def cache_directory(runtime, host):
    identity = hashlib.sha256(json.dumps(host, sort_keys=True).encode()).hexdigest()[:16]
    return runtime / 'cosmos3-cache' / identity


def serve_command(runtime, cache):
    command = [str(runtime / 'trtedge-venv/bin/trtedge'), 'serve',
               str(runtime / 'models' / MODEL_NAME), '--cache-dir', str(cache),
               '--host', '127.0.0.1', '--port', '18200', '--served-model-name', MODEL_NAME]
    for key, value in BUILD_PROFILE.items():
        command.extend(['--' + key.replace('_', '-'), str(value)])
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate', 'prepare', 'check', 'serve'))
    parser.add_argument('--runtime', type=Path,
                        default=Path(os.environ.get('HIL_HOME', ROOT / 'data/jetson-runtime')))
    args = parser.parse_args(argv)
    runtime = args.runtime.expanduser().resolve()
    checkpoint = runtime / 'models' / MODEL_NAME
    check_checkpoint(checkpoint)
    if args.action == 'validate':
        return
    host = environment()
    cache = cache_directory(runtime, host)
    marker = cache / 'microduck-prepared.json'
    from tensorrt_edgellm.server.runtime.engine_build import (
        BuildOptions, _is_ready, bundle_cache_path, prepare_model)
    options = BuildOptions(**BUILD_PROFILE)
    if args.action == 'prepare':
        expected = Path(bundle_cache_path(str(checkpoint), str(cache), options))
        previous_error = None
        if marker.exists():
            try:
                bundle = verify_manifest(checkpoint, cache, marker, host)
                if bundle == expected and _is_ready(str(checkpoint), str(bundle), options):
                    print(f'Cosmos3 engines already verified: {bundle}')
                    return
            except (OSError, ValueError, KeyError) as exc:
                previous_error = exc
        # Upstream readiness checks filenames and profiles, not our content
        # hashes. Never sign an existing unverified bundle as a fresh build,
        # including when its local preparation marker was lost or deleted.
        if expected.exists() or expected.is_symlink():
            detail = f'{previous_error} ' if previous_error else ''
            raise ValueError(f'{detail}An unverified engine bundle already exists. '
                             f'Move it aside and rerun preparation: {expected}')
        available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 5 * 1024 * 1024:
            raise ValueError('Engine compilation needs at least 5 GiB available RAM. Stop model/demo services, '
                             'then rerun setup. Compilation is separate from normal HIL startup.')
        prepared = prepare_model(str(checkpoint), str(cache), options)
        bundle = Path(prepared.bundle_dir)
        if not _is_ready(str(checkpoint), str(bundle), options):
            raise ValueError('TensorRT did not produce a complete engine bundle.')
        record = dict(environment=host, build_profile=BUILD_PROFILE,
                      bundle=str(bundle.relative_to(cache)),
                      checkpoint_files=inventory(checkpoint), engine_files=inventory(bundle))
        temporary = marker.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(marker)
        print(f'Cosmos3 engines built on this Jetson: {bundle}')
        return
    bundle = verify_manifest(checkpoint, cache, marker, host)
    expected = Path(bundle_cache_path(str(checkpoint), str(cache), options))
    if bundle != expected or not _is_ready(str(checkpoint), str(bundle), options):
        raise ValueError('Cosmos engine cache is incompatible; rerun preparation before launching.')
    if args.action == 'check':
        print(f'Cosmos3 INT4 and TensorRT Edge-LLM {EDGE_VERSION} cache verified.')
        return
    command = serve_command(runtime, cache)
    os.execv(command[0], command)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise SystemExit(f'Cosmos3 setup: {exc}') from exc
