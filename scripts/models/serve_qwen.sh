#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# App-owned launch profile; no extra model downloads or auxiliary model caches.
set -euo pipefail
usage() {
    echo 'Usage: serve_qwen.sh [2b|0.8b] [--q8] [--model FILE] [--context TOKENS]'
    echo 'Models default to data/jetson-runtime/models, or DUCK_MODEL_DIR.'
    echo 'Uses llama-server on PATH, or the DUCK_LLAMA_SERVER executable.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
size="${1:-2b}"
if (($#)); then shift; fi
case "$size" in
  2b|0.8b) ;;
  *) usage >&2; exit 2 ;;
esac
quantization=Q4_0
model=''
context="${DUCK_LLM_CONTEXT:-${DUCK_QWEN_CONTEXT:-4096}}"
while (($#)); do
  case "$1" in
    --q8)
      [[ $size == 0.8b ]] || { echo '--q8 requires the 0.8b profile.' >&2; exit 2; }
      quantization=Q8_0; shift ;;
    --model|--context)
      (($# >= 2)) && [[ -n $2 && $2 != --* ]] || { echo "$1 requires a value." >&2; exit 2; }
      if [[ $1 == --model ]]; then model=$2; else context=$2; fi
      shift 2 ;;
    *) echo 'Unsupported profile option.' >&2; usage >&2; exit 2 ;;
  esac
done
[[ $context =~ ^[1-9][0-9]*$ ]] || { echo 'Context must be a positive token count.' >&2; exit 2; }
model_dir="${DUCK_MODEL_DIR:-$repo_root/data/jetson-runtime/models}"
model="${model:-$model_dir/Qwen3.5-${size^^}-${quantization}.gguf}"
[[ -f $model ]] || { echo "Missing Qwen model: $model. Set DUCK_MODEL_DIR or pass --model." >&2; exit 1; }
server="${DUCK_LLAMA_SERVER:-llama-server}"
command -v -- "$server" >/dev/null 2>&1 || { echo 'llama-server was not found. Add it to PATH or set DUCK_LLAMA_SERVER.' >&2; exit 1; }
# The launcher selects the context required by the configured planner.
# Keep the same four-checkpoint bound; 8192 reproduces the old spacing.
checkpoint_step="${DUCK_QWEN_CHECKPOINT_MIN_STEP:-${LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT:-0}}"
case "$checkpoint_step" in
  0|256|512|8192) ;;
  *) echo 'Checkpoint spacing must be 0, 256, 512, or 8192.' >&2; exit 2 ;;
esac
# Large freed host checkpoint buffers can return to the OS independently.
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
exec "$server" -m "$model" \
 --alias "qwen3.5-$size" --host 127.0.0.1 --port 18080 \
 -ngl 99 -c "$context" -np 1 -t 4 -b 256 -ub 64 -fa on --load-mode none \
 --jinja --chat-template-kwargs '{"enable_thinking":false}' --reasoning-format deepseek \
 --ctx-checkpoints 4 --checkpoint-min-step "$checkpoint_step" --cache-ram 0 --no-cache-prompt --cors-origins localhost --offline
