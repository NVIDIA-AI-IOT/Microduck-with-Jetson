# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check setup discovery and pre-launch preparation without contacting a Jetson."""
import json
import shlex
import subprocess
from types import SimpleNamespace

import pytest

from scripts import hil_remote

COMMIT = 'a' * 40
POLLEN = 'b' * 40


def make_checkout(root):
    launcher = root / 'deploy/hil/start-jetson.sh'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('#!/bin/bash\n')
    revision = root / 'sim/pollen/pollen-revision'
    revision.parent.mkdir(parents=True)
    revision.write_text(POLLEN + '\n')
    return root


@pytest.fixture
def jetson_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(home / '.config'))
    monkeypatch.delenv('HIL_HOME', raising=False)
    monkeypatch.setattr(hil_remote.subprocess, 'check_output', lambda *args, **kwargs: COMMIT + '\n')
    return home


def register(home, checkout, runtime):
    registry = home / '.config/microduck/hil.json'
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps({'checkout': str(checkout), 'runtime': str(runtime)}))
    return registry


def test_discovery_prefers_registered_clone_and_remembers_custom_runtime(jetson_home):
    root = make_checkout(jetson_home / "projects/Duck's checkout")
    runtime = jetson_home / 'large disk/runtime'
    register(jetson_home, root, runtime)
    make_checkout(jetson_home / 'microduck-hil/app')
    info = hil_remote.inspect_installation()
    assert info['checkout'] == str(root)
    assert info['runtime'] == str(runtime)
    assert info['revision'] == COMMIT
    assert info['policies'] == str(runtime / 'pollen' / POLLEN / 'policies')


def test_explicit_checkout_does_not_reuse_another_clones_runtime(jetson_home):
    old = make_checkout(jetson_home / 'old')
    register(jetson_home, old, jetson_home / 'old-runtime')
    root = make_checkout(jetson_home / 'new checkout')
    runtime = root / 'data/jetson-runtime'
    runtime.mkdir(parents=True)
    info = hil_remote.inspect_installation('new checkout')
    assert info['checkout'] == str(root)
    assert info['runtime'] == str(runtime)


@pytest.mark.parametrize('directory', ['Microduck-with-Jetson', 'microduck-hil/app'])
def test_unregistered_standard_and_legacy_checkout_are_found(jetson_home, directory):
    root = make_checkout(jetson_home / directory)
    info = hil_remote.inspect_installation()
    assert info['checkout'] == str(root)
    assert info['runtime'] == str(jetson_home / 'microduck-hil')


def test_explicit_runtime_override_takes_precedence(jetson_home, monkeypatch):
    root = make_checkout(jetson_home / 'Microduck-with-Jetson')
    register(jetson_home, root, jetson_home / 'registered')
    monkeypatch.setenv('HIL_HOME', str(jetson_home / 'override'))
    assert hil_remote.inspect_installation()['runtime'] == str(jetson_home / 'override')


def test_malformed_registry_fails_instead_of_using_a_different_clone(jetson_home):
    make_checkout(jetson_home / 'Microduck-with-Jetson')
    registry = register(jetson_home, 'unused', 'unused')
    registry.write_text('not JSON')
    with pytest.raises(RuntimeError, match='Invalid Jetson setup registration'):
        hil_remote.inspect_installation()


def test_explicit_checkout_can_recover_from_a_stale_registry(jetson_home):
    root = make_checkout(jetson_home / 'Microduck-with-Jetson')
    registry = register(jetson_home, 'unused', 'unused')
    registry.write_text('not JSON')
    assert hil_remote.inspect_installation(str(root))['checkout'] == str(root)


def test_missing_installation_is_actionable(jetson_home):
    with pytest.raises(RuntimeError, match='Run setup_jetson.sh'):
        hil_remote.inspect_installation()


def test_unsafe_pollen_revision_is_rejected(jetson_home):
    root = make_checkout(jetson_home / 'Microduck-with-Jetson')
    (root / 'sim/pollen/pollen-revision').write_text('../../outside')
    with pytest.raises(RuntimeError, match='Invalid Pollen revision'):
        hil_remote.inspect_installation()


def install_info(tmp_path):
    root = make_checkout(tmp_path / 'local checkout')
    remote = tmp_path / "remote with $dollars and 'quotes'"
    runtime = remote / 'data/jetson-runtime'
    return root, {'checkout': str(remote), 'runtime': str(runtime), 'revision': COMMIT,
                  'pollen_revision': POLLEN, 'policies': str(runtime / 'pollen' / POLLEN / 'policies')}


def test_revision_mismatch_prevents_checks_and_policy_copy(tmp_path, monkeypatch):
    root, info = install_info(tmp_path)
    info['revision'] = 'c' * 40
    calls = []
    monkeypatch.setattr(hil_remote, 'remote_call', lambda *args, **kwargs: calls.append(args) or info)
    monkeypatch.setattr(hil_remote.subprocess, 'check_output', lambda *args, **kwargs: COMMIT)
    monkeypatch.setattr(hil_remote.subprocess, 'run', lambda *args, **kwargs: pytest.fail('must not transfer'))
    with pytest.raises(RuntimeError, match='Repository revisions differ'):
        hil_remote.prepare_jetson(['ssh'], 'jetson@host', root, tmp_path / 'policies')
    assert [call[2] for call in calls] == ['inspect']


def test_failed_dependency_check_prevents_policy_copy(tmp_path, monkeypatch):
    root, info = install_info(tmp_path)
    def remote_call(ssh, destination, action, *args, **kwargs):
        if action == 'prepare':
            raise subprocess.CalledProcessError(1, 'check')
        return info
    monkeypatch.setattr(hil_remote, 'remote_call', remote_call)
    monkeypatch.setattr(hil_remote.subprocess, 'check_output', lambda *args, **kwargs: COMMIT)
    monkeypatch.setattr(hil_remote.subprocess, 'run', lambda *args, **kwargs: pytest.fail('must not transfer'))
    with pytest.raises(subprocess.CalledProcessError):
        hil_remote.prepare_jetson(['ssh'], 'jetson@host', root, tmp_path / 'policies')


def test_prepare_transfers_with_protected_arguments_then_checks_policy_paths(tmp_path, monkeypatch):
    root, info = install_info(tmp_path)
    steps = []
    def remote_call(ssh, destination, action, *args, **kwargs):
        steps.append(action)
        if action == 'inspect':
            return info
        assert args == (info['checkout'], info['runtime'])
    def run(command, **kwargs):
        steps.append('rsync')
        assert command[:3] == ['rsync', '-a', '--protect-args']
        assert shlex.split(command[4]) == ['ssh', '-S', '/tmp/control path']
        assert command[-1] == 'jetson@host:' + info['policies'] + '/'
        assert command[-2] == str(tmp_path / 'policy cache') + '/'
        assert kwargs == {'check': True}
    monkeypatch.setattr(hil_remote, 'remote_call', remote_call)
    monkeypatch.setattr(hil_remote.subprocess, 'check_output', lambda *args, **kwargs: COMMIT)
    monkeypatch.setattr(hil_remote.subprocess, 'run', run)
    result = hil_remote.prepare_jetson(['ssh', '-S', '/tmp/control path'], 'jetson@host', root, tmp_path / 'policy cache')
    assert result == info
    assert steps == ['inspect', 'prepare', 'rsync', 'verify']


def test_ssh_command_preserves_shell_characters_as_arguments(monkeypatch):
    path = "/home/jetson/duck's checkout; $(touch /tmp/not-executed)"
    def run(command, **kwargs):
        assert command[:2] == ['ssh', 'jetson@host']
        assert shlex.split(command[2]) == ['python3', '-', 'inspect', path]
        assert 'def inspect_installation' in kwargs['input']
        return SimpleNamespace(stdout='{"checkout":"ok"}')
    monkeypatch.setattr(hil_remote.subprocess, 'run', run)
    assert hil_remote.remote_call(['ssh'], 'jetson@host', 'inspect', path, capture=True) == {'checkout': 'ok'}


def test_non_json_login_output_is_reported(monkeypatch):
    monkeypatch.setattr(hil_remote.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout='Welcome!\n{}'))
    with pytest.raises(RuntimeError, match='SSH login output'):
        hil_remote.remote_call(['ssh'], 'jetson@host', 'inspect', capture=True)
