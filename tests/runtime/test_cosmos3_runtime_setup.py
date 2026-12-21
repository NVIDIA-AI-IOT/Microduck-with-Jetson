# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guard platform package selection without modifying the machine running tests."""
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/setup_cosmos3_runtime.sh'


@pytest.fixture
def installation(tmp_path):
    commands = tmp_path / 'commands'
    commands.mkdir()
    env = dict(os.environ, PATH=f'{commands}:{os.defpath}', HIL_HOME=str(tmp_path / 'runtime with spaces'))
    (commands / 'sudo').write_text('#!/bin/bash\nexit 99\n')
    (commands / 'sudo').chmod(0o755)
    return env, commands


def function(name, env):
    return subprocess.run(['bash', '-c', 'source "$1"; "$2"', 'setup-test', str(SCRIPT), name],
                          env=env, capture_output=True, text=True)


def test_help_and_failed_platform_check_leave_runtime_absent(installation):
    env, commands = installation
    (commands / 'uname').write_text('#!/bin/bash\nprintf "x86_64\\n"\n')
    (commands / 'uname').chmod(0o755)
    result = subprocess.run(['bash', SCRIPT, '--help'], env=env, capture_output=True, text=True)
    assert result.returncode == 0
    assert '0.12.1' in result.stdout
    result = subprocess.run(['bash', SCRIPT, '--check'], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Run this installer on Jetson' in result.stderr
    assert not Path(env['HIL_HOME']).exists()


@pytest.mark.parametrize('installed,allowed', [('', True), ('10.16.2.10-1+cuda13.2', True),
                                               ('11.4.1.31-1+cuda13.4', False)])
def test_installer_rejects_mixed_tensor_rt_versions(installation, installed, allowed):
    env, commands = installation
    env['INSTALLED_VERSION'] = installed
    query = commands / 'dpkg-query'
    query.write_text('#!/bin/bash\nif [[ -z $INSTALLED_VERSION ]]; then exit 1; fi\n'
                     'printf "installed %s" "$INSTALLED_VERSION"\n')
    query.chmod(0o755)
    result = function('cosmos_check_package_versions', env)
    assert (result.returncode == 0) == allowed
    if not allowed:
        assert 'Resolve the platform mismatch' in result.stderr
    assert not Path(env['HIL_HOME']).exists()


def test_missing_runtime_check_does_not_install_or_create_directories(installation):
    env, _ = installation
    result = function('cosmos_check_runtime', env)
    assert result.returncode != 0
    assert 'Missing runtime' in result.stderr
    assert not Path(env['HIL_HOME']).exists()


def test_platform_binding_links_are_narrow_idempotent_and_preserve_existing_files(installation, tmp_path):
    env, _ = installation
    source, target = tmp_path / 'platform', tmp_path / 'venv-site'
    source.mkdir()
    target.mkdir()
    names = ['tensorrt', 'tensorrt-10.16.2.10.dist-info']
    for name in names + ['unrelated_scipy']:
        (source / name).mkdir()
    args = ['bash', '-c', 'source "$1"; cosmos_link_platform_bindings "$2" "$3"',
            'bindings-test', str(SCRIPT), str(source), str(target)]
    for _ in range(2):
        result = subprocess.run(args, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    assert sorted(item.name for item in target.iterdir()) == sorted(names)
    assert all((target / name).resolve() == source / name for name in names)
    (target / 'tensorrt').unlink()
    (target / 'tensorrt').mkdir()
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Refusing to replace' in result.stderr
    assert not (target / 'tensorrt').is_symlink()
