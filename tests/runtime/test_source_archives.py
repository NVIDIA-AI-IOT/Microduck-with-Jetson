# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected source delivery must preserve reproducibility and reject required AGPL."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('archive_rust_source', ROOT / 'sim/pollen/archive-rust-source.py')
ARCHIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ARCHIVE)
REGISTRY = 'registry+https://github.com/rust-lang/crates.io-index'


def git(source, *arguments):
    return subprocess.run(['git', '-C', str(source), *arguments], check=True, capture_output=True)


def commit_fixture(source):
    git(source, 'init', '-q')
    git(source, 'add', '.')
    git(source, '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture')


def package(source, name, license_name='Apache-2.0', dependencies=''):
    directory = source / name
    (directory / 'src').mkdir(parents=True)
    (directory / 'src/lib.rs').write_text('pub fn value() -> u32 { 42 }\n')
    (directory / 'Cargo.toml').write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\nlicense = "{license_name}"\n{dependencies}')


def encoded_lock(packages):
    return ('version = 4\n\n' + ''.join('[[package]]\n' + ''.join(
        f'{json.dumps(key)} = {ARCHIVE.toml_value(value)}\n' for key, value in package.items()) + '\n'
        for package in packages)).encode()


def fixture_metadata(source, include_dependencies=False):
    root_manifest = tomllib.loads((source / 'Cargo.toml').read_text())
    members = root_manifest['workspace']['members']
    packages = []
    for name in members:
        manifest = source / name / 'Cargo.toml'
        item = tomllib.loads(manifest.read_text())['package']
        packages.append({**item, 'id': f'path+{manifest.parent}#{item["name"]}@{item["version"]}',
                         'manifest_path': str(manifest), 'source': None})
    member_ids = [item['id'] for item in packages]
    defaults = root_manifest['workspace'].get('default-members', members)
    default_ids = [item['id'] for item in packages if Path(item['manifest_path']).parent.name in defaults]
    if include_dependencies:
        packages.extend({'name': item['name'], 'version': item['version'], 'source': item['source'],
                         'id': f'{item["source"]}#{item["name"]}@{item["version"]}',
                         'manifest_path': str(source / 'vendor' / f'{item["name"]}-{item["version"]}' / 'Cargo.toml')}
                        for item in tomllib.loads((source / 'Cargo.lock').read_text())['package'] if item.get('source'))
    return {'workspace_root': str(source), 'packages': packages, 'workspace_members': member_ids,
            'workspace_default_members': default_ids}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source = tmp_path / 'checkout'
    source.mkdir()
    (source / 'Cargo.toml').write_text('[workspace]\nmembers = ["app", "helper", "unused"]\ndefault-members = ["app"]\nresolver = "2"\n')
    package(source, 'app', dependencies='[dependencies]\nhelper = { path = "../helper" }\n')
    package(source, 'helper')
    package(source, 'unused', 'AGPL-3.0-only')
    packages = [{'name': 'app', 'version': '0.1.0', 'dependencies': ['helper', 'dependency']},
                {'name': 'helper', 'version': '0.1.0'},
                {'name': 'dependency', 'version': '1.2.3', 'source': REGISTRY, 'checksum': 'a' * 64},
                {'name': 'unused', 'version': '0.1.0', 'dependencies': ['agpl-dependency']},
                {'name': 'agpl-dependency', 'version': '3.4.0', 'source': REGISTRY, 'checksum': 'b' * 64}]
    (source / 'Cargo.lock').write_bytes(encoded_lock(packages))
    (source / 'LICENSE').write_text('fixture upstream license\n')
    (source / 'deleted.rs').write_text('// removed by our patch\n')
    (source / '.gitignore').write_text('/target/\n/secret-token\n')
    commit_fixture(source)
    (source / 'app/src/lib.rs').write_text('// locally patched source\n')
    (source / 'deleted.rs').unlink()
    (source / 'secret-token').write_text('untracked credential must not be archived')
    (source / 'target').mkdir()
    (source / 'target/binary').write_bytes(b'not source')
    calls = []
    actual_run = ARCHIVE.run

    def fake_tools(*arguments, cwd):
        if arguments[0] == 'git':
            return actual_run(*arguments, cwd=cwd)
        calls.append(arguments)
        if arguments[:2] == ('cargo', 'vendor'):
            for dependency in tomllib.loads((cwd / 'Cargo.lock').read_text())['package']:
                if not dependency.get('source'):
                    continue
                directory = cwd / 'vendor' / f'{dependency["name"]}-{dependency["version"]}'
                directory.mkdir(parents=True)
                license_name = 'AGPL-3.0' if dependency['name'] == 'agpl-dependency' else 'MIT'
                (directory / 'Cargo.toml').write_text(f'[package]\nname="{dependency["name"]}"\nversion="{dependency["version"]}"\nlicense="{license_name}"\n')
                (directory / 'LICENSE').write_text('dependency license\n')
                (directory / '.cargo-checksum.json').write_text('{"files": {}}\n')
            return b'[source.crates-io]\nreplace-with = "vendored-sources"\n[source.vendored-sources]\ndirectory = "vendor"\n'
        if arguments[:2] == ('cargo', 'metadata'):
            if '--no-deps' not in arguments and '--locked' not in arguments:
                # Simulate Cargo pruning records for workspace members removed
                # from the manifest. Production Cargo performs actual resolution.
                metadata = fixture_metadata(cwd)
                lock = ARCHIVE.lock_packages((cwd / 'Cargo.lock').read_bytes())
                keep = ARCHIVE.lock_closure(lock, [ARCHIVE.package_key(item) for item in metadata['packages']])
                (cwd / 'Cargo.lock').write_bytes(encoded_lock([item for key, item in lock.items() if key in keep]))
            if '--offline' in arguments:
                assert '--locked' in arguments
                assert (cwd / '.cargo/config.toml').is_file()
            return json.dumps(fixture_metadata(cwd, '--no-deps' not in arguments)).encode()
        return b'toolchain fixture\n'

    monkeypatch.setattr(ARCHIVE, 'run', fake_tools)
    return source, tmp_path / 'evidence', calls


def test_bundle_excludes_unrelated_agpl_preserves_patches_notices_and_pins(workspace):
    source, output, calls = workspace
    result = ARCHIVE.archive('test-component', source, output, ['build', '--locked', '-p', 'app', '--release'])
    with result.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert (output / 'SHA256SUMS').read_text() == f'{digest}  {result.name}\n'
    with tarfile.open(result) as bundle:
        names = bundle.getnames()
        assert not any(name.startswith('test-component/source/' + part) for name in names
                       for part in ('secret-token', 'deleted.rs', 'target', 'unused/', 'vendor/agpl-dependency'))
        assert not any('/.git/' in name for name in names)
        assert bundle.extractfile('test-component/source/app/src/lib.rs').read() == b'// locally patched source\n'
        assert bundle.extractfile('test-component/source/LICENSE').read() == b'fixture upstream license\n'
        assert bundle.extractfile('test-component/source/vendor/dependency-1.2.3/LICENSE').read() == b'dependency license\n'
        assert b'locally patched source' in bundle.extractfile('test-component/local.patch').read()
        assert b'unused' in bundle.extractfile('test-component/packaging.patch').read()
        assert bundle.extractfile('test-component/original-Cargo.lock').read() == (source / 'Cargo.lock').read_bytes()
        assert bundle.extractfile('test-component/original-Cargo.toml').read() == (source / 'Cargo.toml').read_bytes()
        metadata = json.load(bundle.extractfile('test-component/build-info.json'))
        assert metadata['schema_version'] == 2
        assert metadata['selected_packages'] == ['app']
        assert metadata['retained_workspace_members'] == ['app', 'helper']
        assert metadata['removed_workspace_members'] == ['unused']
        assert metadata['build_argv'] == ['cargo', 'build', '--locked', '-p', 'app', '--release']
        assert metadata['offline_rebuild_argv'][-1] == '--offline'
        scoped_lock = bundle.extractfile('test-component/source/Cargo.lock').read()
        assert metadata['cargo_lock_sha256'] == hashlib.sha256(scoped_lock).hexdigest()
        assert metadata['original_cargo_lock_sha256'] == hashlib.sha256((source / 'Cargo.lock').read_bytes()).hexdigest()
        assert {item['name'] for item in json.load(bundle.extractfile('test-component/source-dependencies.json'))['packages']} == {'app', 'helper', 'dependency'}
    assert ('cargo', 'vendor', '--locked', '--versioned-dirs', 'vendor') in calls
    assert not (source / 'vendor').exists()
    assert (source / 'secret-token').exists()
    assert (source / 'unused/Cargo.toml').exists()


@pytest.mark.parametrize('kind', ['selected', 'transitive', 'license-file'])
def test_required_agpl_fails_without_publishing_or_redacting(workspace, kind):
    source, output, _ = workspace
    if kind == 'selected':
        arguments = ['build', '--locked', '-p', 'unused']
    else:
        arguments = ['build', '--locked', '-p', 'app']
        if kind == 'transitive':
            lock = tomllib.loads((source / 'Cargo.lock').read_text())
            lock['package'][0]['dependencies'].append('agpl-dependency')
            (source / 'Cargo.lock').write_bytes(encoded_lock(lock['package']))
        else:
            manifest = source / 'app/Cargo.toml'
            manifest.write_text(manifest.read_text().replace('license = "Apache-2.0"', 'license-file = "COPYING"'))
            (source / 'app/COPYING').write_text('GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007\n')
            git(source, 'add', 'app/COPYING')
    with pytest.raises(ValueError, match='AGPL'):
        ARCHIVE.archive('test-component', source, output, arguments)
    assert not list(output.iterdir())
    assert 'AGPL' in (source / 'unused/Cargo.toml').read_text()


def test_nested_workspace_inherited_agpl_is_not_misattributed_to_root(workspace):
    source, output, _ = workspace
    nested = source / 'app/tests/nested'
    nested.mkdir(parents=True)
    (nested / 'Cargo.toml').write_text('[workspace]\nmembers=["child"]\n[workspace.package]\nlicense="AGPL-3.0-only"\n')
    package(nested, 'child')
    child = nested / 'child/Cargo.toml'
    child.write_text(child.read_text().replace('license = "Apache-2.0"', 'license.workspace = true'))
    git(source, 'add', 'app/tests')
    with pytest.raises(ValueError, match='AGPL'):
        ARCHIVE.archive('test-component', source, output, ['build', '--locked', '-p', 'app'])
    assert not list(output.iterdir())


def test_multiple_explicit_roots_remain_in_rebuild_arguments(workspace):
    source, output, _ = workspace
    result = ARCHIVE.archive('test-component', source, output, ['build', '--locked', '-p', 'app', '--package=helper'])
    with tarfile.open(result) as bundle:
        info = json.load(bundle.extractfile('test-component/build-info.json'))
        assert info['selected_packages'] == ['app', 'helper']
        assert info['offline_rebuild_argv'] == ['cargo', 'build', '--locked', '-p', 'app', '--package=helper', '--offline']


@pytest.mark.parametrize('mutation', ['version', 'checksum', 'member'])
def test_resolution_cannot_change_locked_versions_checksums_or_members(workspace, monkeypatch, mutation):
    source, output, _ = workspace
    previous = ARCHIVE.run

    def change_resolution(*arguments, cwd):
        result = previous(*arguments, cwd=cwd)
        if arguments == ('cargo', 'metadata', '--format-version=1'):
            if mutation == 'member':
                metadata = json.loads(result)
                metadata['workspace_members'].pop()
                return json.dumps(metadata).encode()
            contents = (cwd / 'Cargo.lock').read_text()
            contents = contents.replace('1.2.3', '1.2.4') if mutation == 'version' else contents.replace('a' * 64, 'c' * 64)
            (cwd / 'Cargo.lock').write_text(contents)
        return result

    monkeypatch.setattr(ARCHIVE, 'run', change_resolution)
    with pytest.raises(ValueError, match='changed'):
        ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    assert not list(output.iterdir())


def test_vendor_failure_publishes_no_archive_or_checksum(workspace, monkeypatch):
    source, output, _ = workspace
    previous = ARCHIVE.run

    def fail_vendor(*arguments, cwd):
        if arguments[:2] == ('cargo', 'vendor'):
            raise subprocess.CalledProcessError(1, arguments)
        return previous(*arguments, cwd=cwd)

    monkeypatch.setattr(ARCHIVE, 'run', fail_vendor)
    with pytest.raises(subprocess.CalledProcessError):
        ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    assert not list(output.iterdir())


def test_source_symlinks_cannot_pull_external_files_into_bundle(workspace):
    source, output, _ = workspace
    (source / 'escape').symlink_to('/etc/passwd')
    git(source, 'add', 'escape')
    with pytest.raises(ValueError, match='symlink escapes'):
        ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    assert not list(output.iterdir())


def test_untracked_source_requires_explicit_inclusion_in_snapshot(workspace):
    source, output, calls = workspace
    addition = source / 'new_module.rs'
    addition.write_text('// new source supplied by a future patch\n')
    with pytest.raises(ValueError, match='Untracked source inputs'):
        ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    assert not output.exists()
    assert not calls
    git(source, 'add', 'new_module.rs')
    result = ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    with tarfile.open(result) as bundle:
        assert bundle.extractfile('test-component/source/new_module.rs').read() == addition.read_bytes()
        assert b'new_module.rs' in bundle.extractfile('test-component/local.patch').read()


@pytest.mark.parametrize('upstream_config', [
    '[net]\ngit-fetch-with-cli = true\n',
    '[alias]\nboard = "zigbuild --release --target aarch64-unknown-linux-gnu.2.31"\n',
])
def test_upstream_cargo_configuration_survives_vendoring(workspace, upstream_config):
    source, output, _ = workspace
    configuration = source / '.cargo/config.toml'
    configuration.parent.mkdir()
    configuration.write_text(upstream_config)
    git(source, 'add', '.cargo/config.toml')
    result = ARCHIVE.archive('test-component', source, output, ['build', '--locked'])
    with tarfile.open(result) as bundle:
        assert bundle.extractfile('test-component/upstream-cargo-config.toml').read().decode() == upstream_config
        merged = tomllib.loads(bundle.extractfile('test-component/source/.cargo/config.toml').read().decode())
        for name, value in tomllib.loads(upstream_config).items():
            assert merged[name] == value
        assert merged['source']['vendored-sources']['directory'] == 'vendor'
    assert configuration.read_text() == upstream_config


def test_ambiguous_lock_dependency_is_rejected():
    packages = {('root', '1', ''): {'dependencies': ['duplicate']},
                ('duplicate', '1', ''): {}, ('duplicate', '2', ''): {}}
    with pytest.raises(ValueError, match='Ambiguous'):
        ARCHIVE.lock_closure(packages, [('root', '1', '')])


def test_toml_transform_preserves_dotted_keys_features_and_targets():
    document = tomllib.loads('''
[workspace]
members = ["a"]
[workspace.dependencies]
serde = { version = "1", features = ["derive"] }
[target.'cfg(unix)'.dependencies]
libc = "0.2"
[[bin]]
name = "first"
path = "first.rs"
[[bin]]
name = "second"
path = "second.rs"
''')
    assert tomllib.loads(ARCHIVE.encode_manifest(document).decode()) == document


@pytest.mark.skipif(not shutil.which('cargo'), reason='Real offline rebuild fixture requires Cargo')
def test_real_cargo_scoped_archive_rebuilds_offline_with_multiple_roots(tmp_path):
    """Exercise Cargo itself: an unrelated AGPL member must leave no payload."""
    source = tmp_path / 'checkout'
    source.mkdir()
    (source / 'Cargo.toml').write_text('[workspace]\nmembers = ["app", "helper", "unused"]\nresolver = "2"\n')
    package(source, 'helper')
    package(source, 'app', dependencies='[dependencies]\nhelper = { path = "../helper" }\n')
    (source / 'app/src/lib.rs').write_text('pub fn value() -> u32 { helper::value() }\n')
    package(source, 'unused', 'AGPL-3.0-only')
    (source / 'LICENSE').write_text('shared notice retained verbatim\n')
    (source / '.gitignore').write_text('/target/\n')
    arguments = ['build', '--locked', '--release', '-p', 'app', '-p', 'helper']
    subprocess.run(['cargo', 'generate-lockfile', '--offline'], cwd=source, check=True)
    subprocess.run(['cargo', *arguments, '--offline'], cwd=source, check=True)
    commit_fixture(source)
    original_lock = (source / 'Cargo.lock').read_bytes()
    result = ARCHIVE.archive('test-component', source, tmp_path / 'output', arguments)
    extracted = tmp_path / 'extracted'
    with tarfile.open(result) as bundle:
        bundle.extractall(extracted, filter='data')
    scoped = extracted / 'test-component/source'
    assert not (scoped / 'unused').exists()
    assert b'unused' not in (scoped / 'Cargo.lock').read_bytes()
    assert (extracted / 'test-component/original-Cargo.lock').read_bytes() == original_lock
    assert (scoped / 'LICENSE').read_text() == 'shared notice retained verbatim\n'
    assert not (scoped / 'target').exists()
    info = json.loads((extracted / 'test-component/build-info.json').read_text())
    subprocess.run(info['offline_rebuild_argv'], cwd=scoped, check=True)
    assert (scoped / 'target/release/libapp.rlib').is_file()
    assert (scoped / 'target/release/libhelper.rlib').is_file()
