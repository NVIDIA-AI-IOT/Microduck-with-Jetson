#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select an independently served vision model without installing model runtimes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duck_app import models


def configure(args, root=ROOT):
    output = root / 'data/vlm-profile.json'
    base_name = args.base_profile or (str(output) if args.replace and output.is_file() else 'jetson-backend')
    base = models.load_profile(base_name, env_overrides=False)
    data = json.loads(base.path.read_text())
    old_service = (data['roles'].get('vlm') or {}).get('service')
    role = {
        'api': 'openai-chat-vision', 'base_url': args.base_url, 'model': args.model,
        'context_check': 'openai-models', 'max_tokens': args.max_tokens,
        'max_image_side': args.max_image_side, 'timeout_s': args.timeout,
    }
    if args.allow_remote:
        role['allow_remote'] = True
    if args.api_key_env:
        role['api_key_env'] = args.api_key_env
    data['roles']['vlm'] = role
    # Do not retain a model-specific launcher or its sampling/template options.
    # A service shared with another role must remain available to that role.
    if old_service and not any((r or {}).get('service') == old_service for r in data['roles'].values()):
        data.get('services', {}).pop(old_service, None)
    data['name'] = 'jetson-vlm'
    data['description'] = 'Microduck with an independently managed vision API'
    selection = root / 'data/model-profile'
    if output.exists() and not args.replace:
        raise ValueError('data/vlm-profile.json already exists; use --replace to update its VLM settings.')
    if output.is_symlink() or selection.is_symlink():
        raise ValueError('Local profile and selection must be regular files, not symbolic links.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.vlm-', dir=output.parent) as temporary:
        candidate = Path(temporary) / 'profile.json'
        candidate.write_text(json.dumps(data, indent=2) + '\n')
        models.load_profile(str(candidate), env_overrides=False)
        chosen = Path(temporary) / 'selection'
        chosen.write_text('data/vlm-profile.json\n')
        os.replace(candidate, output)
        os.replace(chosen, selection)
    return output


def check():
    # A real image request verifies more than /models can: image input and chat.
    from duck_app.perception.vision_backend import make_analyzer
    profile = models.load_profile()
    role = profile.role('vlm')
    if role is None or role.api != 'openai-chat-vision':
        raise ValueError('Select a profile with an openai-chat-vision role first.')
    analyzer = make_analyzer(profile)
    try:
        with tempfile.TemporaryDirectory(prefix='microduck-vlm-check-') as directory:
            result = analyzer.prepare(Path(directory), threading.Event())
        print(f'Vision API ready: {role.model} at {role.base_url} ({result["elapsed_s"]} s)')
    finally:
        analyzer.close()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base-url', help='OpenAI-compatible vision API, including /v1')
    cli.add_argument('--model', help='Exact model ID from the server\'s /v1/models')
    cli.add_argument('--base-profile', help='Keep this profile\'s planner settings (initial default: jetson-backend; updates reuse the local profile)')
    cli.add_argument('--allow-remote', action='store_true', help='Allow a vision endpoint on another host')
    cli.add_argument('--api-key-env', help='Environment variable containing the API key; never put the key in a profile')
    cli.add_argument('--max-tokens', type=int, default=200)
    cli.add_argument('--max-image-side', type=int, default=704)
    cli.add_argument('--timeout', type=float, default=180)
    cli.add_argument('--replace', action='store_true', help='Replace an existing local VLM profile')
    cli.add_argument('--check', action='store_true', help='Check the selected endpoint with one small image request; write no configuration')
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.check:
        if args.base_url or args.model or args.replace:
            cli.error('--check is separate from configuration')
        check()
        return
    if not args.base_url or not args.model:
        cli.error('provide --base-url and --model, or use --check')
    import math
    if args.max_tokens <= 0 or not 16 <= args.max_image_side <= 4096 or not math.isfinite(args.timeout) or args.timeout <= 0:
        cli.error('use positive token/time limits and an image side between 16 and 4096 pixels')
    output = configure(args)
    print(f'Selected {output}. Start your vision server, then run this script with --check using the app Python environment.')
    if os.environ.get('DUCK_MODEL_PROFILE'):
        print('DUCK_MODEL_PROFILE is set and overrides data/model-profile; unset it to use this selection.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f'Vision setup: {exc}') from exc
