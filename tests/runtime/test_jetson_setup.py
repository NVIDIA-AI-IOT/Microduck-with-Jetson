# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installer integrity and repeatability checks without network or host installs."""
import hashlib
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/setup_jetson.sh'


@pytest.fixture
def installation(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    commands = tmp_path / 'commands'
    commands.mkdir()
    env = {
        **os.environ,
        'HOME': str(home),
        'HIL_HOME': str(tmp_path / 'runtime with spaces'),
        'PATH': f'{commands}:{os.defpath}',
        'GIT_CONFIG_GLOBAL': '/dev/null',
        'GIT_CONFIG_SYSTEM': '/dev/null',
    }
    return env, commands


def function(name, *args, env, cwd=None):
    return subprocess.run(
        ['bash', '-c', 'source "$1"; shift; "$@"', 'installer-test', str(SCRIPT), name, *map(str, args)],
        env=env, cwd=cwd, text=True, capture_output=True,
    )


def command(path, body):
    path.write_text('#!/bin/bash\nset -eu\n' + body)
    path.chmod(0o755)


def test_help_and_failed_check_do_not_create_runtime_or_install(installation, tmp_path):
    env, commands = installation
    command(commands / 'uname', 'printf "x86_64\\n"\n')
    command(commands / 'sudo', 'touch "$HOME/unexpected-install"; exit 99\n')
    help_result = subprocess.run(['bash', SCRIPT, '--help'], env=env, cwd=tmp_path, text=True, capture_output=True)
    assert help_result.returncode == 0
    assert '--check' in help_result.stdout
    check = subprocess.run(['bash', SCRIPT, '--check'], env=env, cwd=tmp_path, text=True, capture_output=True)
    assert check.returncode != 0
    assert 'Run this script on the Jetson' in check.stderr
    assert not Path(env['HIL_HOME']).exists()
    assert not (Path(env['HOME']) / 'unexpected-install').exists()
    assert not (Path(env['HOME']) / '.config').exists()


def test_missing_runtime_check_does_not_create_files(installation, tmp_path):
    env, _ = installation
    result = function('check_runtime', env=env, cwd=tmp_path)
    assert result.returncode != 0
    assert 'Missing executable' in result.stderr
    assert not Path(env['HIL_HOME']).exists()


@pytest.mark.parametrize('active_unit', ['ssh.service', 'ssh.socket', 'neither'])
def test_ssh_check_accepts_service_or_socket_activation(installation, active_unit):
    env, commands = installation
    env['ACTIVE_SSH_UNIT'] = active_unit
    command(commands / 'systemctl', '''
[[ $1 == is-active && $2 == --quiet ]] || exit 99
[[ $3 == "$ACTIVE_SSH_UNIT" ]]
''')
    result = function('check_ssh', env=env)
    assert (result.returncode == 0) == (active_unit != 'neither')
    if active_unit == 'neither':
        assert 'Enable workstation access' in result.stderr


@pytest.fixture
def downloader(installation, tmp_path):
    env, commands = installation
    data = tmp_path / 'download-data'
    data.write_bytes(b'verified model bytes')
    log = tmp_path / 'download-log'
    env.update(DOWNLOAD_DATA=str(data), DOWNLOAD_LOG=str(log))
    command(commands / 'curl', '''
output=
while (( $# )); do
    if [[ $1 == --output ]]; then shift; output=$1; fi
    shift
done
cat "$DOWNLOAD_DATA" > "$output"
printf 'download\n' >> "$DOWNLOAD_LOG"
''')
    return env, data, log


def test_verified_download_is_atomic_and_reuses_matching_file(downloader, tmp_path):
    env, data, log = downloader
    target = tmp_path / 'model with spaces.gguf'
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    first = function('download_verified', 'https://example.invalid/model', digest, target, env=env)
    assert first.returncode == 0, first.stderr
    assert target.read_bytes() == data.read_bytes()
    assert not target.with_suffix('.gguf.part').exists()
    second = function('download_verified', 'https://example.invalid/model', digest, target, env=env)
    assert second.returncode == 0, second.stderr
    assert log.read_text().splitlines() == ['download']


def test_download_checksum_failure_never_installs_model(downloader, tmp_path):
    env, _, _ = downloader
    target = tmp_path / 'model.gguf'
    result = function('download_verified', 'https://example.invalid/model', '0' * 64, target, env=env)
    assert result.returncode != 0
    assert 'Checksum mismatch' in result.stderr
    assert not target.exists()
    assert not target.with_suffix('.gguf.part').exists()


def test_existing_unexpected_model_is_not_overwritten(downloader, tmp_path):
    env, data, log = downloader
    target = tmp_path / 'model.gguf'
    target.write_bytes(b'user supplied model')
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    result = function('download_verified', 'https://example.invalid/model', digest, target, env=env)
    assert result.returncode != 0
    assert 'unexpected checksum' in result.stderr
    assert target.read_bytes() == b'user supplied model'
    assert not log.exists()


def git(directory, *args, env):
    return subprocess.check_output(['git', '-C', str(directory), *args], env=env, text=True).strip()


def test_pinned_source_accepts_only_expected_patch_and_preserves_other_edits(installation, tmp_path):
    env, _ = installation
    origin = tmp_path / 'upstream'
    origin.mkdir()
    git(origin, 'init', env=env)
    source = origin / 'source.txt'
    source.write_text('original\nsecond\n')
    git(origin, 'add', 'source.txt', env=env)
    git(origin, '-c', 'user.name=Setup Test', '-c', 'user.email=setup@example.invalid',
        'commit', '-m', 'fixture', env=env)
    revision = git(origin, 'rev-parse', 'HEAD', env=env)
    source.write_text('patched\nsecond\n')
    patch = tmp_path / 'expected.patch'
    patch.write_text(git(origin, 'diff', env=env) + '\n')
    git(origin, 'restore', 'source.txt', env=env)
    checkout = tmp_path / 'runtime source'
    args = (checkout, origin, revision, patch)
    first = function('prepare_source', *args, env=env)
    assert first.returncode == 0, first.stderr
    second = function('prepare_source', *args, env=env)
    assert second.returncode == 0, second.stderr
    assert (checkout / 'source.txt').read_text() == 'patched\nsecond\n'
    (checkout / 'source.txt').write_text('patched\nuser edit\n')
    rejected = function('prepare_source', *args, env=env)
    assert rejected.returncode != 0
    assert 'Local changes' in rejected.stderr
    assert (checkout / 'source.txt').read_text() == 'patched\nuser edit\n'


def test_source_with_unexpected_origin_is_preserved(installation, tmp_path):
    env, _ = installation
    checkout = tmp_path / 'source'
    checkout.mkdir()
    git(checkout, 'init', env=env)
    git(checkout, 'remote', 'add', 'origin', '/some/other/source', env=env)
    result = function('prepare_source', checkout, '/expected/source', '0' * 40, env=env)
    assert result.returncode != 0
    assert 'Unexpected source origin' in result.stderr
    assert git(checkout, 'remote', 'get-url', 'origin', env=env) == '/some/other/source'



def test_source_upgrade_adds_second_patch_idempotently_and_preserves_edits(installation, tmp_path):
    env, _ = installation
    origin = tmp_path / 'upstream'
    origin.mkdir()
    git(origin, 'init', env=env)
    source = origin / 'source.txt'
    source.write_text('original\nsecond\n')
    git(origin, 'add', 'source.txt', env=env)
    git(origin, '-c', 'user.name=Setup Test', '-c', 'user.email=setup@example.invalid',
        'commit', '-m', 'fixture', env=env)
    revision = git(origin, 'rev-parse', 'HEAD', env=env)
    source.write_text('patched\nsecond\n')
    first_patch = tmp_path / 'first.patch'
    first_patch.write_text(git(origin, 'diff', env=env) + '\n')
    git(origin, 'add', 'source.txt', env=env)
    source.write_text('patched\nupdated second\n')
    second_patch = tmp_path / 'second.patch'
    second_patch.write_text(git(origin, 'diff', env=env) + '\n')
    git(origin, 'reset', '--hard', 'HEAD', env=env)
    checkout = tmp_path / 'runtime source'
    base_args = (checkout, origin, revision)
    assert function('prepare_source', *base_args, first_patch, env=env).returncode == 0
    for _ in range(2):
        result = function('prepare_source', *base_args, first_patch, second_patch, env=env)
        assert result.returncode == 0, result.stderr
        assert (checkout / 'source.txt').read_text() == 'patched\nupdated second\n'
    # A fresh install applies the complete series, including dependent same-file patches.
    fresh = function('prepare_source', tmp_path / 'fresh', origin, revision,
                     first_patch, second_patch, env=env)
    assert fresh.returncode == 0, fresh.stderr
    assert (tmp_path / 'fresh/source.txt').read_text() == 'patched\nupdated second\n'
    (checkout / 'source.txt').write_text('patched\nuser edit\n')
    rejected = function('prepare_source', *base_args, first_patch, second_patch, env=env)
    assert rejected.returncode != 0
    assert 'Local changes' in rejected.stderr
    assert (checkout / 'source.txt').read_text() == 'patched\nuser edit\n'


def test_pollen_patch_marker_rejects_old_and_mismatched_bundles(installation, tmp_path):
    env, _ = installation
    bundle = tmp_path / 'pollen bundle'
    bundle.mkdir()
    missing = function('check_pollen_patch_identity', bundle, env=env)
    assert missing.returncode != 0
    assert 'Rerun setup' in missing.stderr
    recorded = function('record_pollen_patch_identity', bundle, env=env)
    assert recorded.returncode == 0, recorded.stderr
    identity = function('pollen_patch_identity', env=env).stdout
    assert (bundle / 'patches.sha256').read_text() == identity
    assert function('check_pollen_patch_identity', bundle, env=env).returncode == 0
    for invalid in (identity.splitlines()[0] + '\n', 'different patch hashes\n'):
        (bundle / 'patches.sha256').write_text(invalid)
        rejected = function('check_pollen_patch_identity', bundle, env=env)
        assert rejected.returncode != 0
        assert 'Rerun setup' in rejected.stderr
        assert (bundle / 'patches.sha256').read_text() == invalid


def test_backend_check_succeeds_without_any_cosmos_runtime(installation):
    env, commands = installation
    runtime = Path(env['HIL_HOME'])
    revision = (SCRIPT.parents[1] / 'sim/pollen/pollen-revision').read_text().strip()
    bundle = runtime / 'pollen' / revision
    (bundle / 'emotions').mkdir(parents=True)
    hermes = runtime / 'hermes-agent'
    hermes.mkdir()
    (hermes / 'run_agent.py').touch()
    for relative in ['venv/bin/python', 'planner-venv/bin/python', 'vulkan/llama-server',
                     *[f'pollen/{revision}/bin/{name}' for name in ['robotd', 'tofd', 'configd', 'mediad']]]:
        binary = runtime / relative
        binary.parent.mkdir(parents=True, exist_ok=True)
        command(binary, 'printf "NVIDIA backend dependency stub\\n"\n')
    command(commands / 'gst-inspect-1.0', 'exit 0\n')
    # Substitute only backend system checks; any invocation of a Cosmos
    # environment still fails because no such executable or checkpoint exists.
    probe = r'''source "$1"
check_pollen_patch_identity() { :; }
matches_hash() { :; }
check_ssh() { :; }
/usr/bin/python3() { cat >/dev/null; }
check_runtime
'''
    result = subprocess.run(['bash', '-c', probe, 'backend-test', str(SCRIPT)],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'Jetson dependencies verified' in result.stdout
    assert not (runtime / 'trtedge-venv').exists()
    assert not (runtime / 'models/cosmos3-edge-int4').exists()
