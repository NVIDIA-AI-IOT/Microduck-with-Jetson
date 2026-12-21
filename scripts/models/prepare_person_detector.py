#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the ONNX Model Zoo SSD-MobileNetV1 person adapter for Pollen.

The original graph is unchanged between input/output adapter nodes. The output
bundle retains its exact upstream model cards and license declarations, including
the MIT/Apache metadata discrepancy; this tool does not grant release approval.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

REVISION = 'c5cae0f1942c8d7727372c7b1f6b485aa39e4421'
HF_REVISION = '019281f3fcb151a90e491f3b2f0273f9f31bd6be'
MODEL_SHA256 = 'b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058'
ADAPTED_SHA256 = '3ac4ad8dd912a35aff8bbccf3f692a3ddf3d3315a89250df24645718c5ac7ccc'
GITHUB = f'https://raw.githubusercontent.com/onnx/models/{REVISION}'
HF = f'https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12'
ASSETS = {
    'upstream/ssd_mobilenet_v1_12.onnx': (
        f'{HF}/resolve/{HF_REVISION}/ssd_mobilenet_v1_12.onnx', MODEL_SHA256),
    'upstream/README.github.md': (
        f'{GITHUB}/validated/vision/object_detection_segmentation/ssd-mobilenetv1/README.md',
        '704f45bc488116c79ace056b534aa927401d1807d353670f644240fa8a45a92b'),
    'upstream/README.huggingface.md': (
        f'{HF}/raw/{HF_REVISION}/README.md',
        '72dddcbffb5fd2bdda7916295964085d8652583e00c4d37c5bf6b53f5bd2f9f4'),
    'upstream/LICENSE.apache-2.0.txt': (
        f'{GITHUB}/LICENSE',
        'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
    'upstream/LICENSE.mit-template.txt': (
        'https://raw.githubusercontent.com/spdx/license-list-data/v3.26.0/text/MIT.txt',
        '6d7c9e9d7d12c8d3753bdb24417b84819ba4d6c2f025c37948113d86dc81eef9'),
}
SIDE = 320


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f'Missing or checksum-mismatched file: {path}')


def adapt_model(model):
    """Wrap an SSD graph; keep RGB, convert boxes to Pollen's pixel coordinates."""
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh

    if [v.name for v in model.graph.input] != ['inputs']:
        raise ValueError('Expected the pinned SSD model input named inputs')
    if {v.name for v in model.graph.output} != {
        'detection_boxes', 'detection_classes', 'detection_scores', 'num_detections'
    }:
        raise ValueError('Unexpected SSD model outputs')
    original_nodes = list(model.graph.node)
    constants = []
    def constant(name, value, dtype=np.float32):
        name = 'microduck_' + name
        constants.append(nh.from_array(np.asarray(value, dtype=dtype), name=name))
        return name
    scale = constant('scale', 255.)
    half = constant('half', .5)
    side = constant('side', float(SIDE))
    one = constant('person_class', 1.)
    indices = constant('detection_indices', np.arange(100, dtype=np.float32)[None, :])
    sentinel = constant('pixel_sentinel', [[[SIDE], [0.], [0.], [0.], [0.]]])
    def node(op, ins, out, **attrs):
        return h.make_node(op, ins, [out], name='microduck_' + out, **attrs)
    pre = [
        node('Transpose', ['images'], 'microduck_nhwc', perm=[0, 2, 3, 1]),
        node('Mul', ['microduck_nhwc', scale], 'microduck_scaled'),
        node('Round', ['microduck_scaled'], 'microduck_rounded'),
        node('Cast', ['microduck_rounded'], 'inputs', to=T.UINT8),
    ]
    post = []
    for name, index in [('top', 0), ('left', 1), ('bottom', 2), ('right', 3)]:
        idx = constant(name + '_index', index, np.int64)
        post.append(node('Gather', ['detection_boxes', idx], 'microduck_' + name, axis=2))
    post += [
        node('Add', ['microduck_left', 'microduck_right'], 'microduck_sum_x'),
        node('Add', ['microduck_top', 'microduck_bottom'], 'microduck_sum_y'),
        node('Mul', ['microduck_sum_x', half], 'microduck_cx'),
        node('Mul', ['microduck_sum_y', half], 'microduck_cy'),
        node('Sub', ['microduck_right', 'microduck_left'], 'microduck_w'),
        node('Sub', ['microduck_bottom', 'microduck_top'], 'microduck_h'),
        node('Equal', ['detection_classes', one], 'microduck_is_person'),
        node('Less', [indices, 'num_detections'], 'microduck_valid'),
        node('And', ['microduck_is_person', 'microduck_valid'], 'microduck_keep'),
        node('Cast', ['microduck_keep'], 'microduck_mask', to=T.FLOAT),
        node('Mul', ['detection_scores', 'microduck_mask'], 'microduck_person_scores'),
    ]
    rows = []
    for name in ['cx', 'cy', 'w', 'h']:
        pixel = 'microduck_' + name + '_pixels'
        row = 'microduck_' + name + '_row'
        post += [node('Mul', ['microduck_' + name, side], pixel),
                 node('Unsqueeze', [pixel], row, axes=[1])]
        rows.append(row)
    post += [node('Unsqueeze', ['microduck_person_scores'], 'microduck_score_row', axes=[1]),
             node('Concat', rows + ['microduck_score_row'], 'microduck_detections', axis=1),
             node('Concat', ['microduck_detections', sentinel], 'detections', axis=2)]
    # Pollen distinguishes pixels from fractions by max(cx)>4. A zero-score
    # pixel sentinel keeps this correct even when every real box is empty/tiny.
    del model.graph.node[:]
    model.graph.node.extend(pre + original_nodes + post)
    model.graph.initializer.extend(constants)
    del model.graph.input[:]
    model.graph.input.append(h.make_tensor_value_info('images', T.FLOAT, [1, 3, SIDE, SIDE]))
    del model.graph.output[:]
    model.graph.output.append(h.make_tensor_value_info('detections', T.FLOAT, [1, 5, 101]))
    model.doc_string += '\nModified by NVIDIA: RGB input and person-only Pollen output adapter; weights unchanged.'
    onnx.checker.check_model(model)
    return model


def check_bundle(root: Path) -> dict:
    """Verify the prepared bundle offline, without model/runtime dependencies."""
    manifest = json.loads((root / 'provenance.json').read_text())
    if manifest.get('schema_version') != 1 or manifest.get('source_sha256') != MODEL_SHA256:
        raise ValueError('Unrecognized detector provenance')
    if manifest.get('converter_sha256') != sha256(Path(__file__)):
        raise ValueError('Bundle was prepared with a different converter; review before preparing again')
    expected_files = set(ASSETS) | {'person_detect.onnx'}
    if set(manifest.get('files', {})) != expected_files:
        raise ValueError('Incomplete detector provenance file list')
    for name, (_, expected) in ASSETS.items():
        if manifest['files'][name] != expected:
            raise ValueError(f'Unexpected upstream checksum in provenance: {name}')
        require_hash(root / name, expected)
    if manifest['files']['person_detect.onnx'] != ADAPTED_SHA256:
        raise ValueError('Unexpected prepared-model checksum in provenance')
    if manifest.get('source_urls') != {name: url for name, (url, _) in ASSETS.items()}:
        raise ValueError('Unexpected upstream source URLs in provenance')
    require_hash(root / 'person_detect.onnx', ADAPTED_SHA256)
    return manifest


def prepare(root: Path) -> dict:
    if root.exists():
        # An existing unrecognized/legacy model must never be overwritten.
        return check_bundle(root)
    import numpy as np
    import onnx
    import onnxruntime as ort

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.person-detector-', dir=root.parent) as temp:
        stage = Path(temp) / 'bundle'
        (stage / 'upstream').mkdir(parents=True)
        for name, (url, expected) in ASSETS.items():
            with urllib.request.urlopen(url, timeout=120) as response, (stage / name).open('wb') as output:
                shutil.copyfileobj(response, output)
            require_hash(stage / name, expected)
        model = adapt_model(onnx.load(stage / 'upstream/ssd_mobilenet_v1_12.onnx'))
        onnx.save(model, stage / 'person_detect.onnx')
        require_hash(stage / 'person_detect.onnx', ADAPTED_SHA256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(stage / 'person_detect.onnx'), options,
                                       providers=['CPUExecutionProvider'])
        output = session.run(None, {'images': np.zeros((1, 3, SIDE, SIDE), np.float32)})[0]
        if output.shape != (1, 5, 101) or not np.isfinite(output).all():
            raise ValueError('Prepared detector failed CPU output validation')
        manifest = {
            'schema_version': 1,
            'source_sha256': MODEL_SHA256,
            'source_repository_revision': REVISION,
            'source_mirror_revision': HF_REVISION,
            'converter_sha256': sha256(Path(__file__)),
            'dependencies': {name: importlib.metadata.version(name) for name in ('onnx', 'onnxruntime', 'numpy')},
            'input': {'name': 'images', 'shape': [1, 3, SIDE, SIDE], 'dtype': 'float32', 'color': 'RGB', 'range': [0, 1]},
            'output': {'name': 'detections', 'shape': [1, 5, 101], 'rows': ['cx_pixels', 'cy_pixels', 'width_pixels', 'height_pixels', 'person_score']},
            'modifications': 'Input layout/range conversion; person class 1 selection; valid-count masking; pixel box conversion; zero-score sentinel. Learned weights unchanged.',
            'license_evidence': 'GitHub model README declares MIT; official Hugging Face metadata and ONNX repository license declare Apache-2.0. Both model cards and license texts are retained. MIT text is the unmodified SPDX template, not an invented copyright notice. This discrepancy is not resolved by the converter; release review must assess the upstream terms.',
            'source_urls': {name: url for name, (url, _) in ASSETS.items()},
            'files': {name: sha256(stage / name) for name in [*ASSETS, 'person_detect.onnx']},
        }
        (stage / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
        stage.rename(root)
    return check_bundle(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='Verify an existing bundle offline without modifying it')
    args = parser.parse_args()
    try:
        result = check_bundle(args.output_dir) if args.check else prepare(args.output_dir)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f'Person detector preparation failed: {error}\n')
    print(f'Verified {args.output_dir / "person_detect.onnx"}')
    print(f'SHA256: {result["files"]["person_detect.onnx"]}')


if __name__ == '__main__':
    main()
