# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound memory during the pinned Cosmos3-Edge AWQ preparation recipe.

These scoped hooks adapt Edge-LLM 0.12.1's generic quantizer. They do not edit
installed packages or change the ModelOpt AWQ search algorithm. The output
head stays FP16, so computing final-token logits still runs every decoder
activation required to calibrate the 168 attention/MLP projections.
"""
from contextlib import contextmanager

PROFILE = {"direct_cuda_load": True, "max_image_tokens": 256,
           "logits_to_keep": 1, "batch_size": 1}


@contextmanager
def low_memory_profile():
    import gc
    import importlib
    import torch
    from modelopt.torch.quantization.extensions import get_cuda_ext
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    quantizer = importlib.import_module("tensorrt_edgellm.quantization.quantize")
    original_load = quantizer._load_model
    original_batches = quantizer._multimodal_calib_dataloader
    original_calibrate = quantizer._calibrate_multimodal

    # A cold CUDA extension build needs considerable host RAM. Complete it
    # before the FP16 model occupies the shared CPU/GPU memory on Jetson.
    print("Preparing the AWQ CUDA extension before loading model weights...", flush=True)
    get_cuda_ext(raise_if_failed=True)

    def load(model_dir, dtype="fp16", device="cuda"):
        if dtype != "fp16" or device != "cuda":
            raise ValueError("The Cosmos3 memory profile requires FP16 on CUDA.")
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, **quantizer._tokenizer_kwargs(model_dir))
        processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        print("Streaming Cosmos3 weights directly to CUDA...", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.float16, device_map={"": "cuda"},
            low_cpu_mem_usage=True, trust_remote_code=True,
            **quantizer._aliased_config_kwargs(model_dir))
        if model.config.model_type != "cosmos3_edge":
            raise ValueError("The memory profile only supports Cosmos3-Edge.")
        if any(p.device.type != "cuda" or p.dtype != torch.float16 for p in model.parameters()):
            raise ValueError("Expected all model parameters loaded as FP16 on CUDA.")
        model.eval()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if model.config.architectures is None:
            model.config.architectures = [type(model).__name__]
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Model loaded: {torch.cuda.memory_allocated() / 2**20:.0f} MiB CUDA allocations.", flush=True)
        return model, tokenizer, processor

    def image_batches(processor, *args, **kwargs):
        # Cosmos uses area bounds in `size`; generic max_pixels kwargs do not
        # reliably override its native image processor. 16x16 patches merged
        # 2x2 give at most 262144 / 1024 = 256 image tokens.
        previous_size = processor.image_processor.size
        processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 262144}
        try:
            batches = original_batches(processor, *args, **kwargs)
        finally:
            # The smaller cap is only for calibration, not serving.
            processor.image_processor.size = previous_size
        counts = []
        for batch in batches:
            grid = batch.get("image_grid_thw")
            if grid is None:
                raise ValueError("Calibration image grid metadata is missing.")
            tokens = int(grid.prod(dim=-1).sum().item()) // 4
            if not 0 < tokens <= PROFILE["max_image_tokens"]:
                raise ValueError(f"Calibration image token limit exceeded: {tokens}.")
            if batch["input_ids"].shape[0] != 1:
                raise ValueError("Calibration requires a batch size of one.")
            counts.append(tokens)
        if not counts:
            raise ValueError("No usable calibration images.")
        print(f"Calibration: {len(counts)} images, {min(counts)}–{max(counts)} image tokens each.", flush=True)
        return batches

    pass_number = 0

    def calibrate(model, batches):
        nonlocal pass_number
        pass_number += 1
        for index, batch in enumerate(batches, 1):
            inputs = {
                key: value.to(device=model.device, dtype=torch.float16 if value.is_floating_point() else value.dtype)
                if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            inputs.update(use_cache=False, logits_to_keep=1)
            with torch.no_grad():
                output = model(**inputs)
                if output.logits.shape[1] != 1 or not torch.isfinite(output.logits).all():
                    raise ValueError("Calibration requires finite final-token logits.")
            del output, inputs
            if index == 1 or index % 8 == 0 or index == len(batches):
                print(f"Calibration pass {pass_number}: {index}/{len(batches)}", flush=True)

    try:
        quantizer._load_model = load
        quantizer._multimodal_calib_dataloader = image_batches
        quantizer._calibrate_multimodal = calibrate
        yield
    finally:
        quantizer._load_model = original_load
        quantizer._multimodal_calib_dataloader = original_batches
        quantizer._calibrate_multimodal = original_calibrate
        gc.collect()
        torch.cuda.empty_cache()
