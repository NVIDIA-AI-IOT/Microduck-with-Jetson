# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the shared simulation robotd settings for the host running Pollen."""
import argparse
import json
from pathlib import Path

import tomllib

TEMPLATE = Path(__file__).with_name('robotd.toml')


def add_follow_option(parser):
    parser.add_argument('--follow', choices=('person', 'duck'), help='Enable Pollen native following for this launch')


def render_config(*, follow=None, runtime=Path('/runtime'), bundle=None):
    text = TEMPLATE.read_text()
    if bundle is not None:
        config = tomllib.loads(text)
        for slot, original in config['policy'].items():
            if not isinstance(original, str) or original == 'none':
                continue
            path = bundle / 'policies' / Path(original).name
            if not path.is_file():
                raise FileNotFoundError(f'Missing {slot} policy: {path}')
            text = text.replace(json.dumps(original), json.dumps(str(path), ensure_ascii=False))
        for original, path in [(config['emotions']['dir'], bundle / 'emotions'),
                               (config['theremin']['socket'], runtime / 'tof.sock')]:
            text = text.replace(json.dumps(original), json.dumps(str(path), ensure_ascii=False))
    if follow or bundle is not None:
        if follow and follow not in ('person', 'duck'):
            raise ValueError('Follow target must be person or duck')
        frame_socket = json.dumps(str(runtime / 'frame.sock'), ensure_ascii=False)
        enabled = json.dumps(bool(follow))
        target = follow or 'person'
        # The template ends with its [follow] tuning; these keys join that table.
        text += f'enabled = {enabled}\ntarget = "{target}"\nsocket = {frame_socket}\n'
    return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('runtime', type=Path)
    add_follow_option(parser)
    args = parser.parse_args()
    if args.follow:
        detector = Path('/opt/robot/detector') / args.follow / 'current' / f'{args.follow}_detect.onnx'
        if not detector.is_file():
            parser.error(f'Missing follow detector {detector}. See deploy/hil/README.md.')
    (args.runtime / 'robotd.toml').write_text(render_config(
        follow=args.follow, runtime=args.runtime, bundle=args.bundle))
