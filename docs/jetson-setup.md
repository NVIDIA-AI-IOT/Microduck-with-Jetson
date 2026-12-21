<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Jetson backend setup

Install Hermes, the Nemotron planner, dashboard, and Pollen robot services on
Jetson. Vision is configured separately through an OpenAI-compatible image-chat
API. The installer does not require Cosmos weights, TensorRT, an engine cache,
or a running VLM server.

## Before you start

The tested platform is Jetson Orin Nano with **JetPack 7.2 / L4T R39.2**,
aarch64 Ubuntu 24.04, CUDA 13.2, and working NVIDIA Vulkan drivers. The camera
runtime uses GStreamer 1.24.2. Setup does not install a Jetson OS image or replace
the NVIDIA driver. Other platforms need their own validation.

You need Git, Internet access, sudo permission for system packages, and storage
for Python environments, Rust builds and planner weights. Make Jetson reachable
from the workstation over SSH. Stop competing model workloads before native
builds. Memory, swap, storage and engine requirements for your chosen VLM are
specified by its own setup guide; they are not prerequisites for this installer.

## Clone and install

Run in **Bash on Jetson**:

```sh
git clone https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson.git
cd Microduck-with-Jetson
bash scripts/setup_jetson.sh
```

Use your existing checkout if already cloned. The script:

1. Checks the platform and Vulkan device, then installs compiler, Python,
   camera and SSH dependencies.
2. Creates the application environment and installs its headless browser.
3. Installs the pinned Hermes checkout and Python environment.
4. Downloads llama.cpp and the pinned Nemotron weights, checking their hashes.
5. Builds the GStreamer WebRTC plugin and pinned Pollen services.
6. Checks the installation and registers the checkout for the HIL launcher.

Runtime files are stored in `data/jetson-runtime/` and ignored by Git. Set
`HIL_HOME` to use another runtime directory; substitute that path in commands
below. Installation includes downloads and native builds, so keep the terminal
open until it finishes. Reruns reuse verified downloads and completed builds.
The installer does not start models, Hermes, or the robot controller.

## Check the backend installation

```sh
bash scripts/setup_jetson.sh --check
```

This checks the application, planner and robot dependencies without downloading
or installing. It does not contact or validate your VLM. To finish an interrupted
installation, rerun `bash scripts/setup_jetson.sh`.

Walking policies are transferred from the workstation during
[connect and launch](../deploy/hil/README.md).

## Select your vision model

Follow [VLM setup](vlm-setup.md) to start a compatible image-chat server and
configure its URL and model ID. Use the optional
[Cosmos3-Edge / TensorRT Edge-LLM guide](cosmos3-edge.md) if you choose Cosmos;
its INT4 preparation and Nano memory helper are separate from this installer.

```sh
python3 scripts/configure_vlm.py \
  --base-url http://127.0.0.1:18200/v1 --model YOUR_VLM_MODEL_ID
data/jetson-runtime/venv/bin/python scripts/configure_vlm.py --check
```

Replace the example with your actual endpoint and the model ID returned by
`/v1/models`. The check sends one small image to verify the API. The saved
selection applies to both simulated and physical ducks. Hermes still sees the
robot's POV, independently of the dashboard's selected display camera.

The default planner remains Nemotron E2B Q4_K_M through llama.cpp/Vulkan,
with a 65,536-token context, memory-mapped weights, quantized KV cache and CPU
expert offload. Changing the VLM does not change those planner settings.
See [model profiles](model-profiles.md) for additional customization.

## Next: connect and launch

Complete [workstation setup](workstation-setup.md), then follow
[Connect and run HIL](../deploy/hil/README.md) from the workstation. For a real
robot, follow [Physical Microduck setup](supervised-control.md).

## Troubleshooting

| Problem | Action |
| --- | --- |
| NVIDIA Vulkan device is missing | Repair the NVIDIA driver supplied with your Jetson OS; the Vulkan loader alone is insufficient |
| Backend installation check fails | Resolve its first error and rerun setup; a VLM checkpoint is not required |
| Vision connection or model ID fails | Follow [VLM checks](vlm-setup.md#verify-and-launch); start the external server before HIL |
| Native build runs out of memory | Stop competing workloads and check RAM and disk-backed swap before retrying |
| Model checksum fails | Resolve the incomplete or mismatched download; do not change the expected hash |
| Dependency checkout has local edits | Preserve or resolve them before rerunning; setup does not reset them |
| Workstation cannot reach Jetson | Check the address, SSH service, account and network route |
