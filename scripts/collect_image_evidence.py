#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect partial release evidence from an existing local Debian/Ubuntu image.

Only fixed inventory commands run: the image's entrypoint is overridden, pulls
and container networking are disabled, and the image filesystem is read-only.
Output stays in a new private directory outside this repository. This is not a
complete SBOM, a source-compliance assessment, or a release approval.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
IMAGE_FORMAT = ('{"Id":{{json .Id}},"RepoDigests":{{json .RepoDigests}},'
                '"RepoTags":{{json .RepoTags}},"Architecture":{{json .Architecture}},'
                '"Os":{{json .Os}},"Created":{{json .Created}},'
                '"RootFSLayers":{{json .RootFS.Layers}}}')
PACKAGE_COLUMNS = ('package', 'version', 'architecture', 'source_package', 'source_version', 'status')
PACKAGES = r"dpkg-query -W -f='${binary:Package}\t${Version}\t${Architecture}\t${source:Package}\t${source:Version}\t${db:Status-Status}\n'"
LICENSES = r"""
test -d /usr/share/doc
find -L /usr/share/doc -type f \( -iname copyright -o -iname 'copying*' -o -iname 'license*' -o -iname 'licence*' \) -print0 > /tmp/license-files
if [ -d /usr/share/common-licenses ]; then
    find -L /usr/share/common-licenses -type f -print0 >> /tmp/license-files
fi
test -s /tmp/license-files
tar --create --gzip --dereference --file=- --null --verbatim-files-from --files-from=/tmp/license-files
"""
GSTREAMER = """
command -v gst-inspect-1.0 >/dev/null 2>&1 || exit 77
gst-inspect-1.0 --version
gst-inspect-1.0 --print-all
gst-inspect-1.0 --print-blacklist
"""
FFMPEG = """
command -v ffmpeg >/dev/null 2>&1 || exit 77
ffmpeg -version
ffmpeg -buildconf
ffmpeg -L
"""
SOURCES = """
test -d /usr/share/microduck/source || exit 77
tar -C /usr/share/microduck --create --gzip --file=- source
"""
SOURCE_HASHES = """
test -f /usr/share/microduck/source/SHA256SUMS || exit 77
cd /usr/share/microduck/source
sha256sum --check SHA256SUMS
"""
REMAINING_GAPS = [
    'This inventory is not a complete SBOM or an OSRB/legal release approval.',
    'Base-image provenance and the final distributed image/archive digest require separate build evidence.',
    'Python/Rust dependency closures, models, inherited layers and files outside packaged notices require separate review.',
    'OS package source archives and source-delivery/relinking obligations are not resolved by this inventory.',
    'Codec/patent rights, source-bundle completeness and the intended distribution require separate assessment.',
    'GStreamer output describes inspectable plugins; inspect its diagnostics and blacklist for unavailable plugins.',
]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def container_command(image_id, script, name):
    return ['docker', 'run', '--rm', '--pull=never', '--name', name,
            '--network=none', '--read-only', '--cap-drop=ALL',
            '--security-opt=no-new-privileges', '--pids-limit=128', '--user=65534:65534',
            '--tmpfs', '/tmp:rw,nosuid,nodev,noexec,size=64m',
            '-e', 'HOME=/tmp', '-e', 'GST_REGISTRY=/tmp/gstreamer-registry.bin',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void',
            '--entrypoint', '/bin/sh', image_id, '-c', 'set -eu\n' + script]


def run_step(report, output, name, command, filename, timeout, *, optional=False, container=None):
    destination = output / filename
    partial = destination.with_name(destination.name + '.partial')
    stderr = output / (name + '.stderr.txt')
    step = {'status': 'failed', 'command': command, 'stderr': stderr.name}
    report['steps'][name] = step
    try:
        with partial.open('wb') as out, stderr.open('wb') as err:
            result = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
        step['returncode'] = result.returncode
        if result.returncode == 0:
            partial.replace(destination)
            step.update(status='collected', output=destination.name, sha256=digest(destination))
        elif optional and result.returncode == 77:
            step['status'] = 'unavailable'
            partial.unlink()
            report['gaps'].append(f'{name}: optional tool, source directory or manifest is absent from this image.')
        else:
            step['partial_output'] = partial.name
            report['gaps'].append(f'{name}: command failed with exit {result.returncode}; inspect {stderr.name}.')
    except (OSError, subprocess.TimeoutExpired) as exc:
        step.update(error=str(exc), partial_output=partial.name)
        report['gaps'].append(f'{name}: {type(exc).__name__}; collection failed.')
    finally:
        if container:
            # A timed-out Docker client can leave its command running in the daemon.
            # Only remove the randomly named container owned by this inventory step.
            try:
                cleanup = subprocess.run(['docker', 'rm', '--force', container],
                                         capture_output=True, text=True, timeout=30, check=False)
                if cleanup.returncode and 'No such container' not in cleanup.stderr:
                    raise RuntimeError(cleanup.stderr.strip() or f'Docker cleanup exit {cleanup.returncode}')
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                step.update(status='failed', cleanup_error=str(exc), container=container)
                report['gaps'].append(f'{name}: inspection-container cleanup failed; inspect the recorded container name.')
    return step


def collect(image, output, *, timeout=300):
    output = Path(output).expanduser().resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError('Choose a private evidence directory outside the repository.')
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'requested_image': image,
              'collection_succeeded': False, 'evidence_complete': False, 'legal_approval': 'not_assessed',
              'steps': {}, 'gaps': list(REMAINING_GAPS)}
    try:
        inspection = run_step(report, output, 'image',
                              ['docker', 'image', 'inspect', '--format', IMAGE_FORMAT, image],
                              'image.json', timeout)
        if inspection['status'] != 'collected':
            report['gaps'].append('Package, notice, plugin and source inventories were skipped because image inspection failed.')
            return report
        try:
            identity = json.loads((output / 'image.json').read_text())
            if not isinstance(identity, dict) or not re.fullmatch(r'sha256:[0-9a-f]{64}', identity.get('Id', '')):
                raise ValueError('Docker did not return a valid immutable image ID.')
        except (OSError, ValueError, TypeError) as exc:
            inspection.update(status='failed', error=str(exc))
            report['gaps'].append('Invalid image identity; no inspection containers were started.')
            return report
        report['image'] = identity
        if not identity.get('RepoDigests'):
            report['gaps'].append('No registry RepoDigest is available; only the local immutable image ID is recorded.')
        steps = [
            ('packages', PACKAGES, 'os-packages.tsv', False),
            ('licenses', LICENSES, 'packaged-notices.tar.gz', False),
            ('gstreamer', GSTREAMER, 'gstreamer-inspect.txt', True),
            ('ffmpeg', FFMPEG, 'ffmpeg-build-license.txt', True),
            ('source-bundles', SOURCES, 'microduck-source-bundles.tar.gz', True),
            ('source-checksums', SOURCE_HASHES, 'source-checksums.txt', True),
        ]
        for name, script, filename, optional in steps:
            container = 'microduck-evidence-' + uuid.uuid4().hex
            run_step(report, output, name, container_command(identity['Id'], script, container),
                     filename, timeout, optional=optional, container=container)
        if report['steps']['packages']['status'] == 'collected':
            try:
                packages = []
                for line in (output / 'os-packages.tsv').read_text().splitlines():
                    values = line.split('\t')
                    if len(values) != len(PACKAGE_COLUMNS):
                        raise ValueError('Unexpected dpkg-query column count.')
                    if values[-1] == 'installed':
                        packages.append(dict(zip(PACKAGE_COLUMNS, values)))
                if not packages:
                    raise ValueError('No installed Debian packages were reported.')
                (output / 'os-packages.json').write_text(json.dumps(packages, indent=2) + '\n')
                report['package_count'] = len(packages)
                report['package_columns'] = PACKAGE_COLUMNS
                if any(not p['source_package'] or not p['source_version'] for p in packages):
                    report['gaps'].append('Some installed packages lack source-package or source-version metadata.')
            except (OSError, ValueError) as exc:
                report['steps']['packages'].update(status='failed', error=str(exc))
                report['gaps'].append('The dpkg package inventory could not be interpreted.')
        report['collection_succeeded'] = all(step['status'] != 'failed' for step in report['steps'].values())
        return report
    finally:
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', help='Image name or ID already present in the selected Docker daemon; never pulled')
    parser.add_argument('--output', type=Path, required=True, help='New private directory outside the checkout')
    parser.add_argument('--timeout', type=float, default=300, help='Seconds allowed per inventory command (default: 300)')
    args = parser.parse_args(argv)
    if not args.image.strip() or args.image.startswith('-') or args.timeout <= 0:
        parser.error('Use a nonempty image name and a positive timeout.')
    try:
        report = collect(args.image, args.output, timeout=args.timeout)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({'report': str(args.output.expanduser().resolve() / 'report.json'),
                      'collection_succeeded': report['collection_succeeded'],
                      'evidence_complete': False, 'legal_approval': 'not_assessed',
                      'gaps': len(report['gaps'])}))
    return 0 if report['collection_succeeded'] else 1


if __name__ == '__main__':
    sys.exit(main())
