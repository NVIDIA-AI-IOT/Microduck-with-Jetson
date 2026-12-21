#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional Nano memory helper: prepare Cosmos3 for Edge-LLM's server.

The model and calibration data retain their upstream licenses. This program
does not grant permission to distribute the resulting model or engine bundle.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path, PurePosixPath
import shutil
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "nvidia/Cosmos3-Edge"
MODEL_REVISION = "09e9b1216e26fbd0e7e3e8472b0b5e5953335c81"
DATASET_REPO = "lmms-lab/MMMU"
DATASET_REVISION = "364f2e2eb107b36e07ff4c5a15f5947a759cef47"
RUNTIME_VERSION = "0.12.1"
TOOL_VERSIONS = {
    "tensorrt-edgellm": RUNTIME_VERSION,
    "transformers": "5.16.1",
    "torch": "2.13.0",
    "nvidia-modelopt": "0.45.0",
    "safetensors": "0.8.0",
    "datasets": "5.0.0",
}
PRECISION = {"language": "int4_awq", "lm_head": "float16", "vision": "float16",
             "embedding": "float16", "kv_cache": "float16"}
SOURCE_SHA256 = {
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": "116134e5492c514df79a2f07214e577c397aa961387dbe1c5dda488e7994ff6b",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": "3b4c0aafe2705c900ac7bc743085a8e9e09c906624331bc2baa21e172e5d48e4",
    "vision_encoder/model.safetensors": "2180ad739ecc96b5c1e9386892d3c5c08bfa42b9cdab9aabc53b028671db89b3",
    "chat_template.jinja": "7120ee6666468d4e9b2dc11e133ac5c2fa765fa5907706bf0f906270aa5510c8",
    "config.json": "ffb75b654e65d10e337ea07f20ac4eadc3775dd22c9a8194c87c3b68df5c8f5f",
    "generation_config.json": "b953ca6943f16fec3084c80138c8c61bd32181074b1a721afe95f43d715f5fab",
    "model.safetensors.index.json": "ee48f9da9fbab206b6d2902eb109a842dde7b1347f5716a177f0be00968acf33",
    "preprocessor_config.json": "111a151f82088f4e15cb4d488c5db0e9c481ae46ec8cf146d734ac62d13a57d6",
    "processor_config.json": "7444d3780a8ed0b11d850292fa54407cfd1f389c101d111090289da354b13333",
    "special_tokens_map.json": "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b",
    "tokenizer.json": "4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c",
    "tokenizer_config.json": "85577f01be64ea03ee9aacc0536088e47b96971e4aff21e0aa604900b1410386",
    "video_preprocessor_config.json": "9cada8c04cb57ea22ff44984b8307a63c626c608e84a130c1f2e7fe134efc6d4",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_source(source: Path) -> None:
    """Never quantize an unrelated/stale local snapshot under the pinned ID."""
    for name, expected in SOURCE_SHA256.items():
        path = source / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Source checksum mismatch: {path}. Use the pinned public snapshot.")
        print(f"Verified source: {name}", flush=True)


def canonical_name(name: str) -> str:
    """Match the 0.12.1 Cosmos direct builder, without repacking any weights.

    Transformers names the reasoner model.language_model and the relu2 MLP
    fc1/fc2. Edge-LLM's direct builder names these model and up_proj/down_proj.
    Attention q/k/v/o projections and vision HWC patch weights stay unchanged.
    """
    if name.startswith("model.language_model."):
        name = "model." + name.removeprefix("model.language_model.")
        name = name.replace(".mlp.fc1", ".mlp.up_proj")
        name = name.replace(".mlp.fc2", ".mlp.down_proj")
    return name


def canonical_metadata(value):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            mapped = canonical_name(key)
            if mapped in out:
                raise ValueError(f"Quantization metadata key collision: {mapped}")
            out[mapped] = canonical_metadata(item)
        return out
    if isinstance(value, list):
        return [canonical_metadata(item) for item in value]
    if isinstance(value, str):
        return canonical_name(value)
    return value


def validate_quantization(config: dict) -> None:
    quant = config.get("quantization", config)
    if quant.get("quant_algo") not in ("W4A16_AWQ", "INT4_AWQ"):
        raise ValueError("Expected a ModelOpt W4A16_AWQ checkpoint; refusing an FP16 fallback.")
    if quant.get("kv_cache_quant_algo") is not None:
        raise ValueError("This preparation profile requires unquantized KV cache.")


def verify_prepared(output: Path, versions: dict, num_samples: int) -> None:
    """Allow repeat setup only for a complete, unchanged, matching artifact."""
    manifest = output / "microduck-cosmos3.json"
    if manifest.is_symlink():
        raise ValueError("The output manifest must not be a symlink.")
    metadata = json.loads(manifest.read_text())
    expected = {
        "schema_version": 1, "model_id": "cosmos3-edge-int4",
        "source": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "license": "OpenMDW-1.1"},
        "precision": PRECISION,
        "runtime": {"name": "tensorrt-edgellm", "version": RUNTIME_VERSION},
        "tools": versions,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Existing output has a different {key}; choose a new --output.")
    calibration = metadata.get("calibration", {})
    for key, value in {"dataset": DATASET_REPO, "revision": DATASET_REVISION,
                       "split": "validation", "num_samples": num_samples, "seed": 0,
                       "memory_profile": {"direct_cuda_load": True, "max_image_tokens": 256, "logits_to_keep": 1, "batch_size": 1},
                       "samples_included": False,
                       "license_status": "not_declared_in_mirror_card"}.items():
        if calibration.get(key) != value:
            raise ValueError(f"Existing output has different calibration {key}; choose a new --output.")
    samples = calibration.get("samples", [])
    digest = hashlib.sha256(json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if len(samples) != num_samples or digest != calibration.get("samples_sha256"):
        raise ValueError("Existing output calibration sample record is incomplete or changed.")
    listed = set()
    for record in metadata.get("files", []):
        name = record["path"]
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or name in listed:
            raise ValueError(f"Unsafe or duplicate output manifest path: {name}")
        listed.add(name)
        path = output / relative
        component = output
        for part in relative.parts:
            component = component / part
            if component.is_symlink():
                raise ValueError(f"Output file must not be a symlink: {name}")
        if not path.is_file() or path.stat().st_size != record["size"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Existing output checksum mismatch: {name}")
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != listed | {"microduck-cosmos3.json"}:
        raise ValueError("Existing output contains missing or unrecorded files.")
    required = {"model.safetensors", "config.json", "hf_quant_config.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja", "upstream/README.md", "upstream/MMMU-README.md"}
    if not required.issubset(listed):
        raise ValueError("Existing output is missing required model or provenance files.")


def convert_checkpoint(raw: Path, destination: Path) -> dict:
    """Rename only decoder keys; leave ModelOpt's packed bytes/scales intact."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    quant_config = json.loads((raw / "hf_quant_config.json").read_text())
    validate_quantization(quant_config)
    tensors = {}
    quantized_linears = 0
    for shard in sorted(raw.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as data:
            for old_name in data.keys():
                name = canonical_name(old_name)
                if name in tensors:
                    raise ValueError(f"Checkpoint tensor key collision: {name}")
                tensor = data.get_tensor(old_name)
                if name.startswith(("model.visual.", "model.projector.")) and tensor.dtype != torch.float16:
                    raise ValueError(f"Vision tensor must remain FP16: {name} ({tensor.dtype})")
                if name.endswith(".weight") and tensor.dtype == torch.uint8:
                    quantized_linears += 1
                tensors[name] = tensor
    expected = 28 * 6  # Historical Orin profile keeps the output head FP16.
    if quantized_linears != expected:
        raise ValueError(f"Expected {expected} INT4 matrices, found {quantized_linears}.")
    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        if key not in tensors:
            raise ValueError(f"Required reasoner tensor missing: {key}")
    if tensors["lm_head.weight"].dtype != torch.float16:
        raise ValueError("Output head must remain FP16.")
    if tensors["model.embed_tokens.weight"].dtype != torch.float16:
        raise ValueError("Token embeddings must remain FP16.")
    save_file(tensors, destination / "model.safetensors", metadata={"format": "pt"})
    for path in sorted(raw.iterdir()):
        if path.is_file() and path.suffix in (".json", ".jinja") and not path.name.endswith(".index.json"):
            if path.name in ("config.json", "hf_quant_config.json"):
                write_json(destination / path.name, canonical_metadata(json.loads(path.read_text())))
            else:
                shutil.copy2(path, destination / path.name)
    return {"quantized_linear_count": quantized_linears, "tensor_count": len(tensors)}


def installed_tool_versions() -> dict:
    actual_versions = {name: importlib.metadata.version(name) for name in TOOL_VERSIONS}
    for name, expected in TOOL_VERSIONS.items():
        if actual_versions[name].split("+")[0] != expected:
            raise ValueError(f"{name} must be {expected}, found {actual_versions[name]}; use scripts/prepare_cosmos3.sh.")
    return actual_versions


def check_dependencies():
    installed_tool_versions()
    result = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    output = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        print(output)
        return
    # NVIDIA's 0.8.1 wheel is published as manylinux2014_aarch64 but its
    # internal WHEEL file uses manylinux2014_sbsa. Keep the vendor metadata
    # untouched, acknowledge that single packaging diagnostic, and reject
    # every other missing/conflicting/unsupported dependency.
    known = 'nvidia-cusparselt-cu13 0.8.1 is not supported on this platform'
    if platform.machine() == 'aarch64' and output == known:
        dist = importlib.metadata.distribution('nvidia-cusparselt-cu13')
        tags = [line for line in (dist.read_text('WHEEL') or '').splitlines() if line.startswith('Tag:')]
        if dist.version == '0.8.1' and tags == ['Tag: py3-none-manylinux2014_sbsa']:
            print('Warning: NVIDIA cuSparseLt 0.8.1 has an incorrect ARM wheel tag; '
                  'its package metadata is unchanged. Continuing with CUDA validation.', file=sys.stderr)
            return
    raise RuntimeError(output or 'pip check failed without a diagnostic')



def check_jetson_memory() -> None:
    """Check resources before importing PyTorch or allocating model memory."""
    if platform.machine() != "aarch64" or not Path("/etc/nv_tegra_release").exists():
        return
    memory = {line.split()[0].rstrip(":"): int(line.split()[1])
              for line in Path("/proc/meminfo").read_text().splitlines()
              if len(line.split()) >= 2 and line.split()[1].isdigit()}
    if memory["MemAvailable"] < 5 * 1024**2:
        raise ValueError("Cosmos preparation needs at least 5 GiB available RAM. Stop Nemotron, "
                         "Cosmos and other model workloads, then retry.")
    disk_swap_kib = sum(int(parts[2]) for line in Path("/proc/swaps").read_text().splitlines()[1:]
                        if len(parts := line.split()) >= 3 and not parts[0].startswith("/dev/zram"))
    # A nominal 16 GiB swap file loses a page to its header; allow 1 MiB
    # of bookkeeping so a correctly sized file passes the resource check.
    if memory["MemTotal"] < 12 * 1024**2 and disk_swap_kib + 1024 < 16 * 1024**2:
        raise ValueError("On an 8 GB Jetson, enable at least 16 GiB disk-backed swap on NVMe "
                         "before preparation (zram does not count); see docs/cosmos3-edge.md#memory-and-swap.")


def prepare(args) -> None:
    if not args.output.expanduser().exists():
        check_jetson_memory()
    from huggingface_hub import hf_hub_download
    import torch

    actual_versions = installed_tool_versions()
    output = args.output.expanduser().resolve()
    if output.exists():
        if args.source:
            verify_source(args.source.resolve())
        verify_prepared(output, actual_versions, args.num_samples)
        print(f"Verified existing INT4 reasoner: {output}", flush=True)
        return
    if not torch.cuda.is_available():
        raise ValueError("AWQ calibration needs a working CUDA GPU on this host.")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve() if args.source else work / "source"
    if args.source is None:
        for name in SOURCE_SHA256:
            hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=source)
    verify_source(source)
    # A local cached README can change independently of the model; retain the
    # exact upstream card/notices from the pinned public revision instead.
    upstream_docs = {}
    for name in ("README.md", "BIAS.md", "EXPLAINABILITY.md", "PRIVACY.md", "SAFETY.md"):
        upstream_docs[name] = Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION))

    calibration = {"dataset": DATASET_REPO, "revision": DATASET_REVISION,
                   "split": "validation", "num_samples": args.num_samples, "seed": 0,
                   "memory_profile": {"direct_cuda_load": True, "max_image_tokens": 256, "logits_to_keep": 1, "batch_size": 1}}
    request = {"source_revision": MODEL_REVISION, "calibration": calibration, "tools": actual_versions}
    raw = work / "awq"
    marker = work / "awq-complete.json"
    cached = json.loads(marker.read_text()) if marker.is_file() else {}
    if cached.get("request") == request:
        samples = cached["samples"]
        print("Reusing completed AWQ preparation with the same source and calibration.", flush=True)
    else:
        if raw.exists():
            raise ValueError(f"Incomplete or different preparation at {raw}; use a new --work-dir.")
        from datasets import load_dataset
        import modelopt.torch.quantization as mtq
        from tensorrt_edgellm.quantization import quantize_and_export
        from tensorrt_edgellm.quantization.quantization_configs import append_quant_cfg_entries

        samples = []

        def pinned_mmmu():
            rows = load_dataset(DATASET_REPO, revision=DATASET_REVISION,
                                split="validation", streaming=True)
            for row in rows:
                image = next((row.get(field) for field in ("image", *(f"image_{n}" for n in range(1, 8)))
                              if row.get(field) is not None), None)
                question = row.get("question") or ""
                if image is not None and question:
                    rgb = image.convert("RGB")
                    samples.append({"id": row["id"], "image_size": list(rgb.size),
                                    "image_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                                    "question_sha256": hashlib.sha256(question.encode()).hexdigest()})
                    yield image, question

        torch.manual_seed(0)
        # The upstream visual exclusion is model.visual*, which does not cover
        # Cosmos's separate model.projector. Add a ModelOpt exclusion explicitly
        # so the complete image encoder/projector path stays FP16 on Orin.
        original_recipe = copy.deepcopy(mtq.INT4_AWQ_CFG)
        append_quant_cfg_entries(mtq.INT4_AWQ_CFG, [
            {"quantizer_name": "*model.projector.*", "enable": False},
        ])
        try:
            try:
                from .cosmos3_low_memory import low_memory_profile
            except ImportError:
                from cosmos3_low_memory import low_memory_profile
            with low_memory_profile():
                quantize_and_export(str(source), str(raw), quantization="int4_awq",
                                    image_dataset=pinned_mmmu,
                                    num_samples=args.num_samples, dtype="fp16", device="cuda")
        finally:
            mtq.INT4_AWQ_CFG.clear()
            mtq.INT4_AWQ_CFG.update(original_recipe)
        if len(samples) != args.num_samples:
            raise ValueError(f"Expected {args.num_samples} calibration samples, observed {len(samples)}.")
        write_json(marker, {"request": request, "samples": samples})

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        conversion = convert_checkpoint(raw, stage)
        docs = stage / "upstream"
        docs.mkdir()
        for name, path in upstream_docs.items():
            shutil.copy2(path, docs / name)
        dataset_card = hf_hub_download(DATASET_REPO, "README.md", repo_type="dataset",
                                       revision=DATASET_REVISION)
        shutil.copy2(dataset_card, docs / "MMMU-README.md")
        calibration["license_status"] = "not_declared_in_mirror_card"
        calibration["samples_included"] = False
        calibration["samples"] = samples
        calibration["samples_sha256"] = hashlib.sha256(
            json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        (stage / "README.md").write_text(
            "# Cosmos3-Edge INT4 AWQ reasoner\n\n"
            f"Derived locally from [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}/tree/{MODEL_REVISION}).\n"
            "Language projections use ModelOpt INT4 AWQ; the visual encoder, "
            "projector, output head and embeddings remain FP16. This bundle excludes the generation/policy stack.\n\n"
            "The model retains its upstream OpenMDW 1.1 terms. See [the original model card](upstream/README.md) "
            "and accompanying upstream documents. The repository's Apache-2.0 source license does not replace model terms.\n\n"
            "Prepared for TensorRT Edge-LLM 0.12.1. Build engines on the target Jetson. "
            "INT4 accuracy and full-stack memory use must be validated for the deployment. "
            "See microduck-cosmos3.json for provenance, tool versions and file checksums.\n")
        files = [{"path": path.relative_to(stage).as_posix(), "sha256": sha256(path), "size": path.stat().st_size}
                 for path in sorted(stage.rglob("*")) if path.is_file()]
        write_json(stage / "microduck-cosmos3.json", {
            "schema_version": 1, "model_id": "cosmos3-edge-int4",
            "source": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "license": "OpenMDW-1.1"},
            "precision": PRECISION,
            "runtime": {"name": "tensorrt-edgellm", "version": RUNTIME_VERSION},
            "calibration": calibration, "tools": actual_versions,
            "conversion": conversion, "files": files,
        })
        os.rename(stage, output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Prepared INT4 reasoner: {output}", flush=True)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, help="Reuse a local official snapshot after SHA256 verification; otherwise download the pinned public revision.")
    runtime = Path(os.environ.get("HIL_HOME", REPO_ROOT / "data/jetson-runtime")).expanduser()
    cli.add_argument("--output", type=Path, default=runtime / "models/cosmos3-edge-int4", help="New checkpoint directory (default: data/jetson-runtime/models/cosmos3-edge-int4; respects HIL_HOME).")
    cli.add_argument("--check-environment", action="store_true", help="Check installed preparation dependencies without loading or preparing a model.")
    cli.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/cosmos3-export/preparation", help="Source/calibration work directory; completed matching quantization is reusable.")
    cli.add_argument("--num-samples", type=int, choices=range(1, 129), default=128, metavar="1..128", help="MMMU calibration images (default: 128).")
    return cli


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.check_environment:
        check_dependencies()
    else:
        prepare(arguments)
