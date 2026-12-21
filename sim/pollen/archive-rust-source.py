#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain selected, pinned Cargo packages and their complete locked sources.

Run after the recorded build, before deleting its source checkout or Cargo cache.
The selected packages' conservative dependency closure includes optional, test and
platform dependencies. Unrelated workspace packages are not distributed. This is
source evidence for these Rust builds, not a complete image SBOM.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib


def run(*arguments, cwd):
    return subprocess.check_output(arguments, cwd=cwd)


def package_key(package):
    return package['name'], package['version'], (package.get('source') or '')


def lock_packages(contents):
    packages = tomllib.loads(contents.decode()).get('package', [])
    result = {package_key(package): package for package in packages}
    if not result or len(result) != len(packages):
        raise ValueError('Cargo.lock must contain uniquely identified packages.')
    return result


def lock_closure(packages, roots):
    """Traverse all locked edges, without guessing ambiguous package identities."""
    seen, pending = set(), list(roots)
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        if key not in packages:
            raise ValueError(f'Selected package is absent from Cargo.lock: {key}')
        seen.add(key)
        for dependency in packages[key].get('dependencies', []):
            match = re.fullmatch(r'([^ ]+)(?: ([^ ]+))?(?: \((.+)\))?', dependency)
            if not match:
                raise ValueError(f'Unsupported Cargo.lock dependency: {dependency}')
            name, version, source = match.groups()
            matches = [candidate for candidate in packages if candidate[0] == name
                       and (version is None or candidate[1] == version)
                       and (source is None or candidate[2] == source)]
            if len(matches) != 1:
                raise ValueError(f'Ambiguous or missing locked dependency: {dependency}')
            pending.append(matches[0])
    return seen


def selected_packages(metadata, arguments):
    """Support explicit package selections and Cargo's normal default members."""
    members = {item['id']: item for item in metadata['packages']
               if item['id'] in metadata['workspace_members']}
    selections = []
    index = 1
    while index < len(arguments):
        argument = arguments[index]
        if argument in ('--workspace', '--all', '--exclude', '--manifest-path', '--lockfile-path') or any(
                argument.startswith(prefix + '=') for prefix in ('--exclude', '--manifest-path', '--lockfile-path')):
            raise ValueError(f'Build selection needs an explicit packaging plan: {argument}')
        if argument in ('-p', '--package'):
            index += 1
            if index >= len(arguments):
                raise ValueError(f'Missing package selection after {argument}')
            selections.append(arguments[index])
        elif argument.startswith('--package='):
            selections.append(argument.split('=', 1)[1])
        elif argument.startswith('-p') and len(argument) > 2:
            selections.append(argument[2:])
        index += 1
    if not selections:
        defaults = metadata.get('workspace_default_members', [])
        if not defaults or any(item not in members for item in defaults):
            raise ValueError('Record explicit -p selections for this workspace.')
        return [members[item] for item in defaults]
    roots = []
    for selection in selections:
        matches = [item for item in members.values()
                   if selection in (item['name'], f"{item['name']}@{item['version']}")]
        if len(matches) != 1:
            raise ValueError(f'Unsupported or ambiguous package selection: {selection}')
        if matches[0] not in roots:
            roots.append(matches[0])
    return roots


def toml_value(value):
    """Encode parsed Cargo manifest values, including quoted/dotted table keys.

    Inline tables preserve TOML semantics without an additional packaging-tool
    dependency. The original, human-formatted manifest is retained separately.
    """
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return '[' + ', '.join(toml_value(item) for item in value) + ']'
    if isinstance(value, dict):
        return '{ ' + ', '.join(f'{toml_value(key)} = {toml_value(item)}' for key, item in value.items()) + ' }'
    raise ValueError(f'Unsupported Cargo manifest value: {type(value).__name__}')


def encode_manifest(manifest):
    encoded = ''.join(f'{toml_value(key)} = {toml_value(value)}\n' for key, value in manifest.items())
    if tomllib.loads(encoded) != manifest:
        raise ValueError('Cargo manifest transformation did not preserve TOML semantics.')
    return encoded.encode()


def scope_workspace(snapshot, arguments, original_lock):
    metadata = json.loads(run('cargo', 'metadata', '--locked', '--no-deps', '--format-version=1', cwd=snapshot))
    if Path(metadata['workspace_root']).resolve() != snapshot.resolve():
        raise ValueError('Cargo workspace root must be the source checkout root.')
    roots = selected_packages(metadata, arguments)
    packages = lock_packages(original_lock)
    closure = lock_closure(packages, [package_key(item) for item in roots])
    retained, removed = [], []
    members = {item['id']: item for item in metadata['packages']}
    for member_id in metadata['workspace_members']:
        member = members[member_id]
        directory = Path(member['manifest_path']).resolve().parent
        if not directory.is_relative_to(snapshot):
            raise ValueError(f'Workspace package escapes the source checkout: {member["name"]}')
        relative = directory.relative_to(snapshot)
        (retained if package_key(member) in closure else removed).append(relative)
    for directory in removed:
        if any(kept.is_relative_to(directory) for kept in retained):
            raise ValueError(f'Cannot remove a package containing retained packages: {directory}')
    original_manifest = (snapshot / 'Cargo.toml').read_bytes()
    manifest = tomllib.loads(original_manifest.decode())
    if removed and 'workspace' not in manifest:
        raise ValueError('Multiple packages require an explicit workspace manifest.')
    if 'workspace' in manifest:
        manifest['workspace']['members'] = sorted(str(path) for path in retained if path != Path('.'))
        # A selected -p build does not need unrelated default members. Keep the
        # same default selection for builds that originally omitted -p.
        manifest['workspace']['default-members'] = sorted(str(Path(item['manifest_path']).parent.relative_to(snapshot))
                                                          for item in roots)
        (snapshot / 'Cargo.toml').write_bytes(encode_manifest(manifest))
    for directory in sorted(removed, key=lambda path: len(path.parts), reverse=True):
        if (snapshot / directory).exists():
            shutil.rmtree(snapshot / directory)

    # Resolve the reduced workspace using the existing lock, never generate a new
    # unconstrained lock. Cargo can remove edges enabled only by removed members.
    scoped_metadata = json.loads(run('cargo', 'metadata', '--format-version=1', cwd=snapshot))
    scoped_lock = (snapshot / 'Cargo.lock').read_bytes()
    scoped_packages = lock_packages(scoped_lock)
    for key, package in scoped_packages.items():
        if key not in closure or package.get('checksum') != packages[key].get('checksum'):
            raise ValueError(f'Scoped Cargo.lock changed a pinned package or checksum: {key}')
    lock_closure(scoped_packages, [package_key(item) for item in roots])
    expected_members = {package_key(item) for item in members.values()
                        if item['id'] in metadata['workspace_members'] and package_key(item) in closure}
    actual_members = {package_key(item) for item in scoped_metadata['packages']
                      if item['id'] in scoped_metadata['workspace_members']}
    if actual_members != expected_members:
        raise ValueError('Cargo changed the retained workspace membership.')
    # All path dependencies must live in the archive. Metadata also covers path
    # packages which are explicitly excluded from workspace membership.
    for package in scoped_metadata['packages']:
        if package.get('source') is None and not Path(package['manifest_path']).resolve().is_relative_to(snapshot):
            raise ValueError(f'Path dependency escapes the source checkout: {package["name"]}')
    return original_manifest, scoped_lock, roots, retained, removed


def inherited_license_value(snapshot, manifest_path, package, field):
    value = package.get(field)
    if not isinstance(value, dict) or not value.get('workspace'):
        return value, manifest_path.parent
    explicit_workspace = package.get('workspace')
    if explicit_workspace:
        candidates = [(manifest_path.parent / explicit_workspace).resolve()]
    else:
        candidates = [manifest_path.parent, *manifest_path.parent.parents]
    for directory in candidates:
        if not directory.is_relative_to(snapshot):
            break
        candidate = directory / 'Cargo.toml'
        if candidate.is_file():
            workspace = tomllib.loads(candidate.read_text()).get('workspace')
            if workspace is not None:
                inherited = workspace.get('package', {}).get(field)
                if not isinstance(inherited, str):
                    raise ValueError(f'Unresolved inherited {field}: {manifest_path.relative_to(snapshot)}')
                return inherited, directory
    raise ValueError(f'Unresolved inherited {field}: {manifest_path.relative_to(snapshot)}')


def license_inventory(snapshot):
    """Reject AGPL assignments, retaining all notices rather than redacting them.

    License-text compatibility discussions are not license declarations. A
    license-file-only crate with the AGPL title is an assignment and is rejected.
    """
    inventory = []
    for path in sorted(snapshot.rglob('Cargo.toml')):
        manifest = tomllib.loads(path.read_text())
        package = manifest.get('package')
        if not package:
            continue
        license_name, _ = inherited_license_value(snapshot, path, package, 'license')
        license_file, license_base = inherited_license_value(snapshot, path, package, 'license-file')
        if license_name and (not isinstance(license_name, str) or re.search(r'AGPL|Affero', license_name, re.IGNORECASE)):
            raise ValueError(f'AGPL or unsupported license declaration in retained source: {path.relative_to(snapshot)}: {license_name}')
        if license_file:
            if not isinstance(license_file, str):
                raise ValueError(f'Unsupported license-file declaration: {path.relative_to(snapshot)}')
            notice = (license_base / license_file).resolve(strict=True)
            if not notice.is_relative_to(snapshot):
                raise ValueError(f'License file escapes the source archive: {license_file}')
            if re.search(r'^\s*GNU AFFERO GENERAL PUBLIC LICENSE\s*$', notice.read_text(), re.IGNORECASE | re.MULTILINE):
                raise ValueError(f'AGPL license file in retained source: {notice.relative_to(snapshot)}')
        inventory.append({'manifest': str(path.relative_to(snapshot)), 'name': package.get('name'),
                          'version': package.get('version'), 'license': license_name, 'license_file': license_file})
    return inventory


def archive(component, source, output, build_arguments):
    if not re.fullmatch(r'[a-z][a-z0-9-]*', component):
        raise ValueError('Component must contain lowercase letters, digits and hyphens.')
    source = source.resolve(strict=True)
    if not (source / 'Cargo.lock').is_file():
        raise ValueError('A Cargo.lock is required for the built workspace.')
    if not build_arguments or build_arguments[0] != 'build' or '--locked' not in build_arguments:
        raise ValueError('Record the cargo build arguments, including build and --locked.')
    if run('git', 'ls-files', '--others', '--exclude-standard', '-z', cwd=source):
        raise ValueError('Untracked source inputs must be added to Git or explicitly ignored before packaging.')
    revision = run('git', 'rev-parse', 'HEAD', cwd=source).decode().strip()
    lock = (source / 'Cargo.lock').read_bytes()
    entries = run('git', 'ls-files', '--stage', '-z', cwd=source).split(b'\0')
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f'{component}-{revision}.tar.gz'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite existing source archive: {destination}')

    with tempfile.TemporaryDirectory(prefix='.source-', dir=output) as temporary:
        stage = Path(temporary)
        bundle = stage / component
        snapshot = bundle / 'source'
        snapshot.mkdir(parents=True)
        for entry in filter(None, entries):
            details, name = entry.split(b'\t', 1)
            mode, _blob, index = details.split()
            if index != b'0' or mode == b'160000':
                raise ValueError('Unmerged files or submodules need an explicit source packaging plan.')
            relative = Path(name.decode())
            if relative.is_absolute() or '..' in relative.parts or '.git' in relative.parts:
                raise ValueError(f'Unsafe tracked source path: {relative}')
            origin, target = source / relative, snapshot / relative
            if not origin.exists() and not origin.is_symlink():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if origin.is_symlink():
                linked = origin.readlink()
                if linked.is_absolute() or not origin.resolve().is_relative_to(source):
                    raise ValueError(f'Source symlink escapes the checkout: {relative}')
                target.symlink_to(linked)
            else:
                shutil.copy2(origin, target)
        if (snapshot / 'Cargo.lock').read_bytes() != lock:
            raise ValueError('The built Cargo.lock must be tracked and unchanged during packaging.')
        if (snapshot / 'vendor').exists():
            raise ValueError('An existing vendor directory needs an explicit packaging plan.')
        config = snapshot / '.cargo/config.toml'
        if (snapshot / '.cargo/config').exists():
            raise ValueError('Legacy .cargo/config needs an explicit vendor configuration merge.')
        original_config = config.read_bytes() if config.exists() else b''
        if 'source' in tomllib.loads(original_config.decode()):
            raise ValueError('Existing Cargo source overrides need an explicit vendor configuration merge.')

        original_manifest, scoped_lock, roots, retained, removed = scope_workspace(snapshot, build_arguments, lock)
        # Early failure for a selected AGPL workspace member; repeat after vendor
        # so registry/git dependencies and nested source manifests are covered.
        license_inventory(snapshot)
        vendor_configuration = run('cargo', 'vendor', '--locked', '--versioned-dirs', 'vendor', cwd=snapshot)
        (bundle / 'vendor-config.toml').write_bytes(vendor_configuration)
        (bundle / 'upstream-cargo-config.toml').write_bytes(original_config)
        config.parent.mkdir(exist_ok=True)
        config.write_bytes(original_config + b'\n# Sources retained with this build.\n' + vendor_configuration)
        inventory = license_inventory(snapshot)
        run('cargo', 'metadata', '--locked', '--offline', '--format-version=1', cwd=snapshot)
        if (source / 'Cargo.lock').read_bytes() != lock or (snapshot / 'Cargo.lock').read_bytes() != scoped_lock:
            raise ValueError('Cargo.lock changed while preparing the source archive.')
        (bundle / 'local.patch').write_bytes(run('git', 'diff', '--binary', 'HEAD', '--', cwd=source))
        (bundle / 'original-Cargo.toml').write_bytes(original_manifest)
        (bundle / 'original-Cargo.lock').write_bytes(lock)
        packaging_diff = ''
        for name, original in [('Cargo.toml', original_manifest), ('Cargo.lock', lock)]:
            packaging_diff += ''.join(difflib.unified_diff(original.decode().splitlines(keepends=True),
                                                         (snapshot / name).read_text().splitlines(keepends=True),
                                                         fromfile=f'a/{name}', tofile=f'b/{name}'))
        (bundle / 'packaging.patch').write_text(packaging_diff)
        (bundle / 'source-dependencies.json').write_text(json.dumps({'scope': 'All Cargo package manifests retained in the source archive, including optional, development and platform dependencies; not a compiled dependency SBOM.', 'packages': inventory}, indent=2) + '\n')
        metadata = {
            'schema_version': 2,
            'component': component,
            'source_revision': revision,
            'original_cargo_lock_sha256': hashlib.sha256(lock).hexdigest(),
            'cargo_lock_sha256': hashlib.sha256(scoped_lock).hexdigest(),
            'selected_packages': [item['name'] for item in roots],
            'retained_workspace_members': sorted(str(path) for path in retained),
            'removed_workspace_members': sorted(str(path) for path in removed),
            'build_argv': ['cargo', *build_arguments],
            'offline_rebuild_argv': ['cargo', *build_arguments, '--offline'],
            'rustc': run('rustc', '--version', '--verbose', cwd=source).decode().strip(),
            'cargo': run('cargo', '--version', cwd=source).decode().strip(),
            'scope': 'Selected tracked patched packages, shared workspace files and their Cargo-vendored locked dependencies; excludes unrelated workspace package directories, system libraries, toolchain and external artifacts.',
        }
        (bundle / 'build-info.json').write_text(json.dumps(metadata, indent=2) + '\n')
        candidate = stage / destination.name
        with tarfile.open(candidate, 'w:gz') as stream:
            stream.add(bundle, arcname=component)
        with candidate.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        candidate.replace(destination)
        with (output / 'SHA256SUMS').open('a') as stream:
            stream.write(f'{digest}  {destination.name}\n')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component')
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('build_arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.build_arguments
    if arguments[:1] == ['--']:
        arguments = arguments[1:]
    print(archive(args.component, args.source, args.output, arguments))


if __name__ == '__main__':
    main()
