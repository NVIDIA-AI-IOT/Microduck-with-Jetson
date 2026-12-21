<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Optional: Cosmos3-Edge with TensorRT Edge-LLM

Use this guide only if you choose **Cosmos3-Edge** as your VLM. Microduck connects
to its image-chat API in the same way as another model. The main Jetson installer
does not install or require Cosmos, TensorRT Edge-LLM, or this guide's helper.
For another model, follow [VLM setup](vlm-setup.md).

The application uses Cosmos's reasoning/image-understanding component, not its
separate generation or action-policy components. A prepared INT4 checkpoint
avoids quantization; TensorRT engines must still match the target device/runtime.

## Choose a preparation path

| Starting point | Path |
| --- | --- |
| Compatible, tested INT4 reasoning checkpoint | Skip quantization; proceed to [serve and connect](#serve-and-connect) |
| Original source model on a machine with sufficient GPU/RAM | Follow NVIDIA's quantization workflow below, then validate the exported checkpoint with the selected runtime |
| Original source model on an 8 GB Orin Nano | Use the [optional Nano helper](#optional-nano-memory-helper), which includes the memory adaptations tested on this device |

### Official quantization command

Follow NVIDIA's [installation](https://nvidia.github.io/TensorRT-Edge-LLM/0.12.1/user_guide/getting_started/installation.html)
and [quantization guide](https://nvidia.github.io/TensorRT-Edge-LLM/0.12.1/user_guide/features/quantization.html)
for the quantization environment. The upstream entry point for INT4 AWQ is:

```sh
trtedge quantize llm \
  --model-dir /path/to/Cosmos3-Edge \
  --output-dir /path/to/new-int4-checkpoint \
  --quantization int4_awq --image-dataset mmmu --num-samples 128
```

Use the downloaded `nvidia/Cosmos3-Edge` source checkpoint for `--model-dir`.
The quantizer uses NVIDIA ModelOpt. `trtedge serve` is a separate command; it
does not perform this AWQ calibration. See the upstream
[Cosmos model guide](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/wam/cosmos3.html)
for model-specific support in your chosen release.

This stock command is a reference to the upstream interface, **not the validated
8 GB Nano recipe**. Our plain loading path exhausted Nano GPU memory. The tested
helper below also normalizes the exported decoder tensor names for the pinned
0.12.1 builder. A raw upstream export has not been validated end-to-end here;
check tensor-layout compatibility and image accuracy before serving it. Do not
assume that renaming a directory creates a compatible checkpoint.

## Serve and connect

Install a runtime matching your target device using NVIDIA's installation guide.
On the tested Nano platform, the optional installer below installs **only**
TensorRT Edge-LLM and its matching TensorRT packages:

```sh
bash scripts/setup_cosmos3_runtime.sh
```

It requires JetPack 7.2 / L4T R39.2, Ubuntu 24.04, CUDA 13.2 and platform TensorRT
10.16.2.10, and installs Edge-LLM 0.12.1 in a separate environment. It does not
quantize weights or start servers.

With a compatible INT4 reasoning checkpoint, run the official server on Jetson.
Replace the checkpoint path; the cache below is separate from the optional
launcher-managed cache:

```sh
data/jetson-runtime/trtedge-venv/bin/trtedge serve /path/to/int4-checkpoint \
  --cache-dir data/cosmos3-server-cache \
  --host 127.0.0.1 --port 18200 --served-model-name cosmos3-edge-int4 \
  --max-input-len 2048 --max-kv-cache-capacity 2304 --max-batch-size 1 \
  --max-image-tokens 512 --max-image-tokens-per-image 512
```

The first run builds engines, so keep Nemotron and other models stopped until
compilation finishes. Later launches reuse compatible cached engines. Keep
this terminal open. Do not run two servers on port 18200.

In another terminal in the Jetson checkout, connect Microduck:

```sh
python3 scripts/configure_vlm.py \
  --base-url http://127.0.0.1:18200/v1 --model cosmos3-edge-int4
data/jetson-runtime/venv/bin/python scripts/configure_vlm.py --check
```

Add `--replace` if updating an existing local VLM profile. Complete
[Jetson backend setup](jetson-setup.md) first to obtain its application Python
environment. This API path accepts a compatible checkpoint without requiring a
Microduck preparation manifest. The server is independently managed and remains
running after HIL exits. Continue with [connect and launch](../deploy/hil/README.md)
and compare camera answers with Robot POV.

## Optional Nano memory helper

This is the tested on-device route for **Orin Nano 8 GB**. It uses the official
Edge-LLM quantizer with scoped loading/calibration adaptations, not an alternative
AWQ algorithm. It is not invoked by the backend installer or generic VLM setup.

| Component | Tested version or requirement |
| --- | --- |
| Source model | [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge/tree/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81), revision `09e9b1216e26fbd0e7e3e8472b0b5e5953335c81` |
| Tools | Edge-LLM 0.12.1, ModelOpt 0.45.0, PyTorch 2.13.0, Transformers 5.16.1 |
| Host | JetPack 7.2 / L4T R39.2, Ubuntu 24.04, CUDA 13.2 |
| Available RAM | At least 5 GiB before preparation/building |
| Disk-backed swap | At least 16 GiB on NVMe; zram is not a substitute |
| Storage | At least 50 GB free for packages, source weights, intermediate checkpoints and engines, plus swap |

Vision, the projector, embeddings, output head and KV cache stay FP16; the
168 language attention/MLP projections use INT4 AWQ. The helper pins source and
calibration revisions, verifies hashes, records provenance and preserves model
notices. Its separate Python environment does not replace the app environment.

### Memory and swap

Quantization starts from full-precision weights and needs more memory than
serving an already-quantized model. Check the device before starting:

```sh
free -h
swapon --show
df -h .
```

If active disk-backed swap is below 16 GiB (exclude `/dev/zram*` entries), the following creates an additional **16 GiB**
NVMe swap file on the standard ext4 Jetson installation. It refuses to overwrite
an existing file and does not change boot configuration:

```sh
sudo bash <<'SH'
set -eu
swap=/var/lib/microduck/cosmos3-preparation.swap
install -d -m 700 /var/lib/microduck
if [ -e "$swap" ]; then
    echo "Swap file already exists: $swap. Inspect swapon --show before reusing it." >&2
    exit 1
fi
install -m 600 /dev/null "$swap"
fallocate -l 16G "$swap"
mkswap "$swap"
swapon "$swap"
SH
```

The extra swap remains active until reboot or until explicitly disabled. To
reuse this already-created file for a later preparation after reboot:

```sh
sudo swapon /var/lib/microduck/cosmos3-preparation.swap
```

Swap provides room for CPU data and compiler processes; the GPU still needs
physical RAM. The preparation script also streams weights directly onto CUDA,
bounds each calibration image to 256 tokens, and computes final-token logits
while running all decoder activations. It compiles the ModelOpt CUDA extension
before loading the model and defaults to one compiler job.

### Prepare the checkpoint

From the Jetson checkout, with model services stopped:

```sh
bash scripts/prepare_cosmos3.sh
```

The helper downloads the original model on Jetson; no workstation copy is
needed. It calibrates with 128 MMMU validation images and writes directly to
`data/jetson-runtime/models/cosmos3-edge-int4/`. `HIL_HOME` changes the runtime
location. `data/cosmos3-export/venv/` contains the preparation environment.

A measured first preparation took **27.2 minutes**, including about five minutes
of native CUDA extension compilation. Engine compilation took another **3.7
minutes**. These are one-device measurements, not guaranteed durations.
Subsequent launches reuse the prepared checkpoint and engine cache; quantization
is not repeated for every dashboard session.

To use an existing original snapshot or a separate output/work directory:

```sh
bash scripts/prepare_cosmos3.sh --source /path/to/original/Cosmos3-Edge \
  --output /path/to/new-checkpoint --work-dir /path/to/new-preparation
```

Existing matching output is verified before reuse. Incomplete or different
artifacts are preserved and rejected. The helper also converts the decoder
names to the layout used by the pinned runtime without repacking INT4 weights.
Two live camera checks passed with Nemotron resident; a full accuracy evaluation
or long-running reliability test is still separate from preparation.

Use this checkpoint with [the official server above](#serve-and-connect), or
choose the launcher-managed option below.

### Optional: let Microduck start the Cosmos server

For a checkpoint produced by this helper, install the runtime and explicitly
prepare/verify its engine cache **before** starting other models:

```sh
bash scripts/setup_cosmos3_runtime.sh
data/jetson-runtime/trtedge-venv/bin/python scripts/models/cosmos3_runtime.py prepare
data/jetson-runtime/trtedge-venv/bin/python scripts/models/cosmos3_runtime.py check
printf '%s\n' jetson-hil > data/model-profile
```

Use your `HIL_HOME` path instead of `data/jetson-runtime` if customized. Unset
`DUCK_MODEL_PROFILE` if it overrides the saved selection. The bundled
`jetson-hil` profile starts official `trtedge serve` from the verified cache and
stops the server when the session ends, unless it reused an already running
compatible server. This profile retains its Nano-specific serving defaults.

Only this managed Cosmos wrapper requires `microduck-cosmos3.json` and checks
the pinned model/cache hashes. Generic API connections do not require those
files. An **unverified engine bundle** is preserved: move the specific directory
reported in the error outside `cosmos3-cache/`, then retry. Keep the checkpoint
and any known-working engine cache.

<a id="1-prepare-int4-weights-on-jetson"></a>
<a id="2-build-and-check-the-jetson-runtime"></a>
<a id="3-launch-and-verify-a-camera-request"></a>

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Not enough available RAM or swap | Stop running models and follow [Memory and swap](#memory-and-swap). Swap alone does not replace the bounded-memory loading/calibration path. |
| First run pauses at CUDA extension compilation | Let the native build finish; later runs reuse the local compiler cache. Install a working CUDA toolkit and compiler if it reports an error. |
| cuSparseLt 0.8.1 ARM wheel-tag warning | The vendor wheel's internal tag says `sbsa` although its published filename is `aarch64`. Setup explicitly allows only this exact packaging diagnostic and leaves vendor metadata unchanged; other dependency errors fail setup. CUDA execution is validated by preparation. |
| PyTorch warns about the published SM87 support list | This pinned wheel emits that warning on Orin. Check the actual CUDA preparation/inference results; the warning itself is not evidence that quantization succeeded. |
| Existing checkpoint has different precision or calibration metadata | Preserve it and prepare into a new output/work directory. Do not edit its provenance to bypass validation. |

## Source and model terms

This repository contains setup code, not model weights or compiled engines.
Downloaded models and generated artifacts retain their applicable terms; see
[third-party notices](../THIRD-PARTY-NOTICES.md#models-retrieved-for-hil).
Keep release scope separate from locally built model/runtime bundles.

The upstream [versioned server guide](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/v0.12.1/docs/source/user_guide/examples/server.md)
describes the HTTP API. The [guided-decoding guide](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/v0.12.1/docs/source/user_guide/features/guided-decoding.md)
describes JSON-schema support used for bounding-box responses.
