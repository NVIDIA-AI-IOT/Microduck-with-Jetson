#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export_home=${COSMOS_EXPORT_HOME:-"$repo/data/cosmos3-export"}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec python3 "$repo/scripts/models/prepare_cosmos3.py" --help
fi
# Native ModelOpt extensions need the compiler and Ninja on a fresh Jetson.
if [[ $(uname -m) == aarch64 && -r /etc/nv_tegra_release ]]; then
    missing=()
    for package in python3.12-venv build-essential ninja-build; do
        [[ $(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null || true) == installed ]] || missing+=("$package")
    done
    if (( ${#missing[@]} )); then
        sudo apt-get update
        sudo apt-get install -y "${missing[@]}"
    fi
fi
# Keep a cold CUDA-extension build from competing for all host RAM.
export MAX_JOBS=${MAX_JOBS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$export_home"
python3 -m venv "$export_home/venv"
python="$export_home/venv/bin/python"
export PATH="$export_home/venv/bin:$PATH"
"$python" -m pip install --upgrade pip
# Install the base Edge-LLM wheel plus explicit export dependencies. Its [tools]
# extra pins Transformers 5.14.1, which predates native Cosmos3-Edge loading.
"$python" -m pip install \
    'tensorrt-edgellm==0.12.1' 'torch==2.13.0' 'torchvision==0.28.0' \
    'transformers==5.16.1' 'nvidia-modelopt==0.45.0' 'datasets==5.0.0' \
    'einops==0.8.2' 'peft==0.19.1' 'safetensors==0.8.0' \
    'onnx==1.19.0' 'onnxscript==0.7.1' 'onnx-graphsurgeon==0.6.1' \
    'tqdm==4.69.0' 'soundfile==0.14.0' 'librosa==0.11.0' \
    'tiktoken==0.13.0' 'accelerate==1.16.0' 'ninja==1.13.2' backoff httpx
"$python" "$repo/scripts/models/prepare_cosmos3.py" --check-environment
exec "$python" "$repo/scripts/models/prepare_cosmos3.py" "$@"
