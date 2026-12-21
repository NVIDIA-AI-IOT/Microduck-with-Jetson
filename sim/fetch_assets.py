# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch pinned public assets for the office café."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

DATA = Path(__file__).with_name('data')


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected


def download(item, root):
    path = root / item['path']
    if matches(path, item['sha256']):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(item['url'], timeout=120) as response:
                    shutil.copyfileobj(response, output)
            except OSError as error:
                raise RuntimeError(f"Download failed: {item['url']}: {error}") from error
        if not matches(temporary, item['sha256']):
            raise RuntimeError(f"Checksum mismatch: {item['url']}")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def prepare_scene(root):
    from pxr import Sdf, Usd, UsdUtils

    # The bundled USDZ supplies the room. Copy only the floor props and materials.
    source = Sdf.Layer.FindOrOpen(str(DATA / 'cafe_layout.usda'))
    layout = Sdf.Layer.CreateAnonymous()
    Sdf.PrimSpec(layout, 'World', Sdf.SpecifierDef, 'Xform')
    for path in ('/World/Pickup', '/World/RedBox', '/World/Materials'):
        Sdf.CopySpec(source, path, layout, path)
    UsdUtils.ModifyAssetPaths(layout, lambda path: str(root / path) if path != 'OmniPBR.mdl' else path)
    stage = Usd.Stage.Open(layout)
    if errors := stage.GetCompositionErrors():
        raise RuntimeError(f'Could not compose the office café: {errors}')
    with tempfile.NamedTemporaryFile(dir=root, suffix='.usdc', delete=False) as output:
        pending = Path(output.name)
    try:
        if not stage.Flatten().Export(str(pending)):
            raise RuntimeError('Could not export the office café')
        pending.replace(root / 'cafe_scene_flat.usdc')
    finally:
        pending.unlink(missing_ok=True)


def cache_root(cache=None):
    """Return the manifest and the cache folder versioned by the manifest, layout and this fetcher."""
    manifest_bytes = (DATA / 'assets.json').read_bytes()
    version = hashlib.sha256(manifest_bytes + (DATA / 'cafe_layout.usda').read_bytes()
                             + Path(__file__).read_bytes()).hexdigest()[:16]
    cache = Path(cache) if cache else Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'microduck/native-cafe'
    return json.loads(manifest_bytes), (cache / f'office-{version}').resolve()


def verify_cache(cache=None):
    """Check a prepared cache without downloading, creating or rewriting anything."""
    manifest, root = cache_root(cache)
    for item in manifest['files']:
        path = root / item['path']
        if not path.is_file():
            raise SystemExit(f'Missing cached asset: {path}. Run setup without --check.')
        if not matches(path, item['sha256']):
            raise SystemExit(f'Cached asset checksum mismatch: {path}. Run setup without --check to repair it.')
    scene = root / 'cafe_scene_flat.usdc'
    if not scene.is_file() or not scene.stat().st_size:
        raise SystemExit(f'Missing prepared scene: {scene}. Run setup without --check.')
    for name in ('Start.png', 'CafeSign.png'):
        path = root / 'textures' / name
        if not path.is_file() or path.read_bytes() != (DATA / name).read_bytes():
            raise SystemExit(f'Missing or changed scene label: {path}. Run setup without --check.')
    return root


def ensure_assets(cache=None):
    manifest, root = cache_root(cache)
    root.mkdir(parents=True, exist_ok=True)
    print(f'Native office café assets: {root}', file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda item: download(item, root), manifest['files']))
    textures = root / 'textures'
    textures.mkdir(exist_ok=True)
    for name in ('Start.png', 'CafeSign.png'):
        shutil.copyfile(DATA / name, textures / name)
    if not (root / 'cafe_scene_flat.usdc').exists():
        prepare_scene(root)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, help='Override the normal XDG cache root')
    parser.add_argument('--scene', choices=('office',), help=argparse.SUPPRESS)
    parser.add_argument('--print-path', choices=('assets', 'policies'), help='Print only the requested resolved path')
    parser.add_argument('--verify', action='store_true', help='Check the prepared cache without changing it')
    args = parser.parse_args()
    if args.verify:
        print('Verified asset cache:', verify_cache(args.cache_dir))
        raise SystemExit
    assets = ensure_assets(args.cache_dir)
    paths = {'assets': assets, 'policies': assets / 'runtime/policies/current'}
    if args.print_path:
        print(paths[args.print_path])
    else:
        print(f'ASSETS={assets}\nPOLICIES={paths["policies"]}')
