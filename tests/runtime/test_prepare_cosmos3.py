# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard the producer-to-runtime checkpoint contract without loading a GPU."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.models import prepare_cosmos3 as preparation


class CosmosPreparationTests(unittest.TestCase):
    def test_decoder_namespace_and_mlp_names_match_direct_builder(self):
        cases = {
            "model.language_model.layers.0.mlp.fc1.weight": "model.layers.0.mlp.up_proj.weight",
            "model.language_model.layers.27.mlp.fc2.pre_quant_scale": "model.layers.27.mlp.down_proj.pre_quant_scale",
            "model.language_model.layers.0.self_attn.q_proj.weight_scale": "model.layers.0.self_attn.q_proj.weight_scale",
            "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
        }
        for source, expected in cases.items():
            self.assertEqual(preparation.canonical_name(source), expected)

    def test_visual_and_lm_head_names_are_preserved(self):
        for name in ("model.visual.encoder.layers.0.mlp.fc1.weight",
                     "model.visual.embeddings.patch_embedding.weight",
                     "model.projector.linear_fc1.weight", "lm_head.weight"):
            self.assertEqual(preparation.canonical_name(name), name)

    def test_quantization_exclusions_follow_renamed_decoder(self):
        original = {"exclude_modules": ["model.language_model.embed_tokens", "model.visual*"],
                    "quantized_layers": {"model.language_model.layers.0.mlp.fc1": {"quant_algo": "W4A16_AWQ"}}}
        converted = preparation.canonical_metadata(original)
        self.assertEqual(converted["exclude_modules"], ["model.embed_tokens", "model.visual*"])
        self.assertIn("model.layers.0.mlp.up_proj", converted["quantized_layers"])
        self.assertIn("model.language_model.layers.0.mlp.fc1", original["quantized_layers"])

    def test_ambiguous_metadata_and_wrong_precision_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "collision"):
            preparation.canonical_metadata({"model.layers.0.mlp.up_proj": 1,
                                            "model.language_model.layers.0.mlp.fc1": 2})
        for quant in ({"quant_algo": "FP16"}, {"quant_algo": "W4A16_AWQ", "kv_cache_quant_algo": "FP8"}):
            with self.assertRaises(ValueError):
                preparation.validate_quantization({"quantization": quant})
        preparation.validate_quantization({"quantization": {"quant_algo": "W4A16_AWQ", "kv_cache_quant_algo": None}})

    def test_cached_source_requires_exact_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_bytes(b"expected")
            digest = hashlib.sha256(b"expected").hexdigest()
            with patch.object(preparation, "SOURCE_SHA256", {"config.json": digest}):
                preparation.verify_source(root)
                (root / "config.json").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    preparation.verify_source(root)

    def test_large_zram_does_not_replace_required_disk_swap(self):
        memory = "MemTotal: 7727244 kB\nMemAvailable: 5800000 kB\nSwapTotal: 20971520 kB\n"
        swaps = ["Filename Type Size Used Priority\n/dev/zram0 partition 18874368 0 5\n/swapfile file 2097152 0 -2\n"]
        def read(path, *args, **kwargs):
            return memory if str(path) == "/proc/meminfo" else swaps[0]
        with patch.object(preparation.platform, "machine", return_value="aarch64"), \
                patch.object(preparation.Path, "exists", return_value=True), \
                patch.object(preparation.Path, "read_text", new=read):
            with self.assertRaisesRegex(ValueError, "disk-backed swap"):
                preparation.check_jetson_memory()
            swaps[0] = ("Filename Type Size Used Priority\n"
                        "/var/lib/microduck/cosmos3-preparation.swap file 16777212 0 -3\n")
            preparation.check_jetson_memory()

    def test_vendor_wheel_exception_does_not_hide_other_dependency_errors(self):
        known = "nvidia-cusparselt-cu13 0.8.1 is not supported on this platform"
        wheel = SimpleNamespace(version="0.8.1", read_text=lambda _: "Tag: py3-none-manylinux2014_sbsa\n")
        with patch.object(preparation.platform, "machine", return_value="aarch64"), \
                patch.object(preparation.importlib.metadata, "version", side_effect=lambda name: preparation.TOOL_VERSIONS[name]), \
                patch.object(preparation.importlib.metadata, "distribution", return_value=wheel):
            for output in ("another-package 1.0 requires missing-dependency, which is not installed.",
                           known + "\nanother-package 1.0 is not supported on this platform"):
                result = SimpleNamespace(returncode=1, stdout=output, stderr="")
                with patch.object(preparation.subprocess, "run", return_value=result):
                    with self.assertRaises(RuntimeError):
                        preparation.check_dependencies()
            result = SimpleNamespace(returncode=1, stdout=known + "\n", stderr="")
            with patch.object(preparation.subprocess, "run", return_value=result):
                preparation.check_dependencies()
                with patch.object(preparation.platform, "machine", return_value="x86_64"):
                    with self.assertRaises(RuntimeError):
                        preparation.check_dependencies()

    def test_prepared_artifact_rejects_changes_and_different_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["model.safetensors", "config.json", "hf_quant_config.json", "tokenizer.json",
                     "tokenizer_config.json", "chat_template.jinja", "upstream/README.md", "upstream/MMMU-README.md"]
            records = []
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
                records.append({"path": name, "size": 7, "sha256": preparation.sha256(path)})
            samples = [{"id": "sample0"}]
            metadata = {
                "schema_version": 1, "model_id": "cosmos3-edge-int4", "tools": preparation.TOOL_VERSIONS,
                "source": {"repo": preparation.MODEL_REPO, "revision": preparation.MODEL_REVISION, "license": "OpenMDW-1.1"},
                "precision": preparation.PRECISION,
                "runtime": {"name": "tensorrt-edgellm", "version": preparation.RUNTIME_VERSION},
                "calibration": {"dataset": preparation.DATASET_REPO, "revision": preparation.DATASET_REVISION,
                                "split": "validation", "num_samples": 1, "seed": 0, "samples_included": False,
                                "memory_profile": {"direct_cuda_load": True, "max_image_tokens": 256, "logits_to_keep": 1, "batch_size": 1},
                                "license_status": "not_declared_in_mirror_card", "samples": samples,
                                "samples_sha256": hashlib.sha256(json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()).hexdigest()},
                "files": records,
            }
            preparation.write_json(root / "microduck-cosmos3.json", metadata)
            preparation.verify_prepared(root, preparation.TOOL_VERSIONS, 1)
            with self.assertRaisesRegex(ValueError, "calibration num_samples"):
                preparation.verify_prepared(root, preparation.TOOL_VERSIONS, 2)
            metadata["calibration"]["memory_profile"]["max_image_tokens"] = 512
            preparation.write_json(root / "microduck-cosmos3.json", metadata)
            with self.assertRaisesRegex(ValueError, "calibration memory_profile"):
                preparation.verify_prepared(root, preparation.TOOL_VERSIONS, 1)
            metadata["calibration"]["memory_profile"]["max_image_tokens"] = 256
            preparation.write_json(root / "microduck-cosmos3.json", metadata)
            (root / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                preparation.verify_prepared(root, preparation.TOOL_VERSIONS, 1)
            metadata["files"][0]["path"] = "../outside"
            preparation.write_json(root / "microduck-cosmos3.json", metadata)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                preparation.verify_prepared(root, preparation.TOOL_VERSIONS, 1)


if __name__ == "__main__":
    unittest.main()
