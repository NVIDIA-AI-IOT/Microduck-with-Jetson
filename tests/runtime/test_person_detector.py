# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Person adapter semantics and artifact integrity without external model downloads."""
import importlib.util
import io
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/models/prepare_person_detector.py'
spec = importlib.util.spec_from_file_location('prepare_person_detector', SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_unknown_existing_directory_is_not_overwritten(tmp_path, monkeypatch):
    existing = tmp_path / 'legacy'
    existing.mkdir()
    model = existing / 'person_detect.onnx'
    model.write_bytes(b'previous model')
    monkeypatch.setattr(prep.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('No network allowed'))
    with pytest.raises(FileNotFoundError):
        prep.prepare(existing)
    assert model.read_bytes() == b'previous model'
    assert list(existing.iterdir()) == [model]


def bundle(tmp_path, monkeypatch):
    source = tmp_path / 'source.bin'
    source.write_bytes(b'original model')
    model = tmp_path / 'person_detect.onnx'
    model.write_bytes(b'adapted model')
    assets = {'source.bin': ('https://example.invalid/pinned', prep.sha256(source))}
    monkeypatch.setattr(prep, 'ASSETS', assets)
    monkeypatch.setattr(prep, 'ADAPTED_SHA256', prep.sha256(model))
    manifest = {
        'schema_version': 1, 'source_sha256': prep.MODEL_SHA256,
        'converter_sha256': prep.sha256(SCRIPT),
        'files': {'source.bin': prep.sha256(source), 'person_detect.onnx': prep.sha256(model)},
        'source_urls': {'source.bin': assets['source.bin'][0]},
    }
    (tmp_path / 'provenance.json').write_text(json.dumps(manifest))
    return manifest


def test_check_is_offline_and_does_not_modify_bundle(tmp_path, monkeypatch):
    manifest = bundle(tmp_path, monkeypatch)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(prep.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('No network allowed'))
    assert prep.check_bundle(tmp_path) == manifest
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize('change', ['source', 'model', 'converter', 'source_url', 'missing_record', 'model_and_record'])
def test_check_rejects_modified_artifacts_and_provenance(tmp_path, monkeypatch, change):
    manifest = bundle(tmp_path, monkeypatch)
    if change == 'source':
        (tmp_path / 'source.bin').write_bytes(b'wrong weights')
    elif change in ('model', 'model_and_record'):
        (tmp_path / 'person_detect.onnx').write_bytes(b'different model')
        if change == 'model_and_record':
            manifest['files']['person_detect.onnx'] = prep.sha256(tmp_path / 'person_detect.onnx')
    elif change == 'converter':
        manifest['converter_sha256'] = 'wrong'
    elif change == 'source_url':
        manifest['source_urls']['source.bin'] = 'https://example.invalid/unpinned'
    else:
        del manifest['files']['source.bin']
    (tmp_path / 'provenance.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        prep.check_bundle(tmp_path)


def test_download_checksum_failure_leaves_no_partial_bundle(tmp_path, monkeypatch):
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    monkeypatch.setattr(prep.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'corrupted download'))
    with pytest.raises(ValueError, match='checksum'):
        prep.prepare(tmp_path / 'new-bundle')
    assert not list(tmp_path.iterdir())


def synthetic_ssd():
    np = pytest.importorskip('numpy')
    onnx = pytest.importorskip('onnx')
    h, T = onnx.helper, onnx.TensorProto
    # Scores derive from the red input channel, so the test also catches input
    # layout/range/color mistakes rather than testing only constant outputs.
    boxes = np.tile(np.array([.25, .1, .75, .5], np.float32), (1, 100, 1))
    classes = np.ones((1, 100), np.float32)
    classes[0, 1] = 2  # Non-person must be filtered, even with a high score.
    constants = [
        onnx.numpy_helper.from_array(boxes, 'detection_boxes'),
        onnx.numpy_helper.from_array(classes, 'detection_classes'),
        onnx.numpy_helper.from_array(np.array([2.], np.float32), 'num_detections'),
        onnx.numpy_helper.from_array(np.array(0, np.int64), 'red_channel'),
        onnx.numpy_helper.from_array(np.array(255., np.float32), 'scale'),
        onnx.numpy_helper.from_array(np.array([1, 100], np.int64), 'score_shape'),
    ]
    nodes = [h.make_node('Gather', ['inputs', 'red_channel'], ['red'], axis=3),
             h.make_node('Cast', ['red'], ['red_float'], to=T.FLOAT),
             h.make_node('ReduceMean', ['red_float'], ['red_mean'], keepdims=0),
             h.make_node('Div', ['red_mean', 'scale'], ['score']),
             h.make_node('Expand', ['score', 'score_shape'], ['detection_scores'])]
    graph = h.make_graph(nodes, 'synthetic_ssd',
                         [h.make_tensor_value_info('inputs', T.UINT8, [1, 320, 320, 3])],
                         [h.make_tensor_value_info('detection_boxes', T.FLOAT, [1, 100, 4]),
                          h.make_tensor_value_info('detection_classes', T.FLOAT, [1, 100]),
                          h.make_tensor_value_info('detection_scores', T.FLOAT, [1, 100]),
                          h.make_tensor_value_info('num_detections', T.FLOAT, [1])], constants)
    return h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid('', 12)])


def test_adapter_matches_pollen_contract_and_filters_only_valid_people():
    np = pytest.importorskip('numpy')
    ort = pytest.importorskip('onnxruntime')
    model = prep.adapt_model(synthetic_ssd())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    image = np.empty((1, 3, 320, 320), dtype=np.float32)
    image[:, 0] = 64 / 255
    image[:, 1] = 128 / 255
    image[:, 2] = 192 / 255
    result = session.run(None, {'images': image})[0]
    assert session.get_inputs()[0].name == 'images'
    assert result.shape == (1, 5, 101)
    np.testing.assert_allclose(result[0, :4, 0], [96, 160, 128, 160], atol=1e-5)
    assert result[0, 4, 0] == pytest.approx(64 / 255)
    assert np.count_nonzero(result[0, 4]) == 1  # Class 2 and out-of-count entries excluded.
    np.testing.assert_array_equal(result[0, :, -1], [320, 0, 0, 0, 0])
    # Pollen's decoder uses max(cx)>4 to select pixel coordinates.
    assert result[0, 0].max() > 4


def test_adapter_rejects_unexpected_source_contract():
    model = synthetic_ssd()
    model.graph.input[0].name = 'other_model'
    with pytest.raises(ValueError, match='input'):
        prep.adapt_model(model)
