# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record or verify the model files a profile uses (config/model-assets.json).

Each top-level directory under the profile's model_dir is one Hugging Face repo
(nvidia/<directory>). --verify checks sizes and SHA-256 after a copy, e.g. to a Jetson.

    .venv/bin/python scripts/models/model_assets.py --write   [--model-profile rtx-pro]
    .venv/bin/python scripts/models/model_assets.py --verify  [--model-profile rtx-spark]
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / 'config/model-assets.json'
MANIFEST_PROFILES = ('rtx-pro', 'rtx-spark')
DIRECTORIES = ('NVIDIA-Nemotron-3.5-Bolt-E4B-4GB', 'Cosmos3-Edge')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def files(model_dir, directory):
    # Hidden entries are Hugging Face download caches, not model files.
    return sorted(p for p in (model_dir / directory).rglob('*')
                  if p.is_file() and not any(part.startswith('.') for part in p.relative_to(model_dir).parts))


def write(model_dir, directories):
    existing = json.loads(MANIFEST.read_text())['files'] if MANIFEST.exists() else []
    entries = [entry for entry in existing if entry['path'].split('/')[0] not in directories]
    for directory in directories:
        found = files(model_dir, directory)
        if not found:
            raise SystemExit(f'No files under {model_dir / directory}')
        entries += [{'path': str(p.relative_to(model_dir)), 'repo': 'nvidia/' + directory,
                     'size_bytes': p.stat().st_size, 'sha256': sha256(p)} for p in found]
    MANIFEST.write_text(json.dumps({
        'schema_version': 1,
        'description': 'Model files used by the rtx-pro and rtx-spark profiles, relative to model_dir.',
        'total_bytes': sum(e['size_bytes'] for e in entries), 'files': entries}, indent=2) + '\n')
    print(f'{len(entries)} files written to {MANIFEST}')


def verify(model_dir, directories):
    entries = [e for e in json.loads(MANIFEST.read_text())['files'] if e['path'].split('/')[0] in directories]
    missing = set(directories) - {e['path'].split('/')[0] for e in entries}
    if missing:
        print(f'No manifest entries for {", ".join(sorted(missing))}', file=sys.stderr)
        return 1
    if not entries:
        print('No model files selected for verification', file=sys.stderr)
        return 1
    problems = []
    for entry in entries:
        path = model_dir / entry['path']
        if not path.is_file():
            problems.append(f'missing {entry["path"]}')
        elif path.stat().st_size != entry['size_bytes'] or sha256(path) != entry['sha256']:
            problems.append(f'checksum mismatch {entry["path"]}')
    print('\n'.join(problems) or f'{len(entries)} files verified under {model_dir}')
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--model-profile')
    parser.add_argument('--only', nargs='+', choices=DIRECTORIES, help='verify a subset of directories')
    args = parser.parse_args()
    from duck_app.models import load_profile
    profile = load_profile(args.model_profile)
    if profile.name not in MANIFEST_PROFILES and (args.write or not args.only):
        parser.error(f'No full checksum manifest for profile {profile.name}. '
                     f'Covered profiles: {", ".join(MANIFEST_PROFILES)}.')
    model_dir = Path(profile.model_dir).expanduser()
    if args.write:
        return write(model_dir, DIRECTORIES)
    return verify(model_dir, set(args.only or DIRECTORIES))


if __name__ == '__main__':
    sys.exit(main())
