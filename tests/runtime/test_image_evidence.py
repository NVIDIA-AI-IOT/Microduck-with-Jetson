# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate evidence collection and failure handling without a Docker daemon."""
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts import collect_image_evidence as evidence


IMAGE_ID = 'sha256:' + 'a' * 64
PACKAGE_ROWS = (b'libgstreamer1.0-0:amd64\t1.24.2-1\tamd64\tgstreamer1.0\t1.24.2-1\tinstalled\n'
                b'old-package\t1\tamd64\told-source\t1\tconfig-files\n')


@pytest.fixture
def docker(monkeypatch):
    calls = []
    scripts = {
        evidence.PACKAGES: 'packages', evidence.LICENSES: 'licenses',
        evidence.GSTREAMER: 'gstreamer', evidence.FFMPEG: 'ffmpeg',
        evidence.SOURCES: 'source-bundles', evidence.SOURCE_HASHES: 'source-checksums',
    }
    outputs = {
        'image': json.dumps({'Id': IMAGE_ID, 'RepoDigests': ['example@' + IMAGE_ID],
                             'RepoTags': ['example:local'], 'Architecture': 'amd64',
                             'Os': 'linux', 'Created': '2026-01-01T00:00:00Z',
                             'RootFSLayers': ['sha256:' + 'b' * 64]}).encode(),
        'packages': PACKAGE_ROWS,
        'licenses': b'packaged copyright archive bytes',
        'gstreamer': b'Plugin Details:\n  Name webrtc\n  License MPL-2.0\n',
        'ffmpeg': b'configuration: --enable-gpl\nLicense: GPL version 2 or later\n',
        'source-bundles': b'archives with source, build-info.json, local.patch and SHA256SUMS',
        'source-checksums': b'pollen-microduck.tar.gz: OK\ngst-plugin-webrtc.tar.gz: OK\n',
    }
    failures, timeouts, containers, cleanup_failures = {}, set(), {}, set()

    def run(command, **kwargs):
        calls.append(command)
        if command[:3] == ['docker', 'rm', '--force']:
            name = containers[command[-1]]
            if name in cleanup_failures:
                return SimpleNamespace(returncode=1, stderr='Docker daemon unavailable')
            # Docker --rm normally removed our completed container already.
            return SimpleNamespace(returncode=1, stderr='Error: No such container: ' + command[-1])
        if command[:3] == ['docker', 'image', 'inspect']:
            assert command[-1] == 'example:local'
            assert command[3:5] == ['--format', evidence.IMAGE_FORMAT]
            name = 'image'
        else:
            assert command[:2] == ['docker', 'run']
            name = scripts[command[-1].removeprefix('set -eu\n')]
            containers[command[command.index('--name') + 1]] = name
        kwargs['stdout'].write(outputs[name])
        if name in timeouts:
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        code = failures.get(name, 0)
        if code:
            kwargs['stderr'].write(f'{name} failed: {code}'.encode())
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(evidence.subprocess, 'run', run)
    return SimpleNamespace(calls=calls, outputs=outputs, failures=failures, timeouts=timeouts,
                           containers=containers, cleanup_failures=cleanup_failures)


def collect(tmp_path, docker):
    output = tmp_path / 'private-evidence'
    code = evidence.main(['example:local', '--output', str(output), '--timeout', '9'])
    return code, output, json.loads((output / 'report.json').read_text())


def test_collects_exact_image_sources_packages_and_notices_without_claiming_clearance(tmp_path, docker):
    code, output, report = collect(tmp_path, docker)

    assert code == 0 and report['collection_succeeded'] is True
    assert report['evidence_complete'] is False and report['legal_approval'] == 'not_assessed'
    assert report['gaps'] and report['image']['Id'] == IMAGE_ID
    assert report['package_count'] == 1
    packages = json.loads((output / 'os-packages.json').read_text())
    assert packages == [{'package': 'libgstreamer1.0-0:amd64', 'version': '1.24.2-1',
                         'architecture': 'amd64', 'source_package': 'gstreamer1.0',
                         'source_version': '1.24.2-1', 'status': 'installed'}]
    for name in ('licenses', 'gstreamer', 'ffmpeg', 'source-bundles', 'source-checksums'):
        step = report['steps'][name]
        assert (output / step['output']).read_bytes() == docker.outputs[name]
        assert step['sha256'] == hashlib.sha256(docker.outputs[name]).hexdigest()
    assert output.stat().st_mode & 0o777 == 0o700

    commands = [command for command in docker.calls if command[:2] == ['docker', 'run']]
    assert len(commands) == 6
    for command in commands:
        for flag in ('--rm', '--pull=never', '--network=none', '--read-only', '--cap-drop=ALL',
                     '--security-opt=no-new-privileges', '--user=65534:65534'):
            assert flag in command
        assert command[command.index('--entrypoint') + 1:] == ['/bin/sh', IMAGE_ID, '-c', command[-1]]
        assert '--mount' not in command and '-v' not in command and '--privileged' not in command
    assert len({command[command.index('--name') + 1] for command in commands}) == 6
    removals = [command[-1] for command in docker.calls if command[:3] == ['docker', 'rm', '--force']]
    assert set(removals) == set(docker.containers)


def test_missing_local_image_is_reported_without_pulling_or_running_it(tmp_path, docker):
    docker.failures['image'] = 1
    code, _, report = collect(tmp_path, docker)

    assert code == 1 and report['steps']['image']['returncode'] == 1
    assert report['collection_succeeded'] is False
    assert len(docker.calls) == 1
    assert any('skipped' in gap for gap in report['gaps'])


@pytest.mark.parametrize('failed_step', ['packages', 'licenses', 'source-checksums'])
def test_command_failures_propagate_and_preserve_partial_evidence(tmp_path, docker, failed_step):
    docker.failures[failed_step] = 42
    code, output, report = collect(tmp_path, docker)

    assert code == 1 and report['collection_succeeded'] is False
    failed = report['steps'][failed_step]
    assert failed['status'] == 'failed' and failed['returncode'] == 42
    assert (output / failed['partial_output']).read_bytes() == docker.outputs[failed_step]
    assert 'output' not in failed
    assert any(failed_step in gap for gap in report['gaps'])
    assert report['steps']['gstreamer']['status'] == 'collected'


def test_absent_optional_tools_and_old_image_source_bundles_are_explicit_gaps(tmp_path, docker):
    for name in ('gstreamer', 'ffmpeg', 'source-bundles', 'source-checksums'):
        docker.failures[name] = 77
    code, _, report = collect(tmp_path, docker)

    assert code == 0 and report['collection_succeeded'] is True
    assert report['evidence_complete'] is False
    for name in ('gstreamer', 'ffmpeg', 'source-bundles', 'source-checksums'):
        assert report['steps'][name]['status'] == 'unavailable'
        assert any(name in gap for gap in report['gaps'])


def test_timeout_removes_only_the_owned_inspection_container_and_fails(tmp_path, docker):
    docker.timeouts.add('packages')
    code, _, report = collect(tmp_path, docker)

    assert code == 1 and report['steps']['packages']['status'] == 'failed'
    assert 'timed out' in report['steps']['packages']['error']
    package_container = next(name for name, step in docker.containers.items() if step == 'packages')
    assert ['docker', 'rm', '--force', package_container] in docker.calls


def test_cleanup_failure_is_not_hidden_by_successful_inventory(tmp_path, docker):
    docker.cleanup_failures.add('licenses')
    code, _, report = collect(tmp_path, docker)

    assert code == 1
    assert report['steps']['licenses']['status'] == 'failed'
    assert 'daemon unavailable' in report['steps']['licenses']['cleanup_error']


@pytest.mark.parametrize('rows', [b'bad\tcolumns\n', b'old\t1\tamd64\told\t1\tconfig-files\n'])
def test_malformed_or_empty_installed_package_inventory_fails(tmp_path, docker, rows):
    docker.outputs['packages'] = rows
    code, _, report = collect(tmp_path, docker)

    assert code == 1 and report['steps']['packages']['status'] == 'failed'
    assert 'error' in report['steps']['packages']


@pytest.mark.parametrize('identity', [[], {'Id': 'not-an-image-id'}])
def test_invalid_image_identity_cannot_become_a_container_argument(tmp_path, docker, identity):
    docker.outputs['image'] = json.dumps(identity).encode()
    code, _, report = collect(tmp_path, docker)

    assert code == 1 and report['steps']['image']['status'] == 'failed'
    assert len(docker.calls) == 1


def test_output_cannot_overwrite_existing_evidence_or_live_inside_checkout(tmp_path, docker):
    existing = tmp_path / 'existing'
    existing.mkdir()
    marker = existing / 'report.json'
    marker.write_text('keep existing evidence')
    for target in (existing, evidence.ROOT / 'image-evidence'):
        with pytest.raises(SystemExit) as exc:
            evidence.main(['example:local', '--output', str(target)])
        assert exc.value.code == 2
    assert marker.read_text() == 'keep existing evidence'
    assert not docker.calls
