<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Workstation setup

Set up Isaac Sim 6.2.0 and the Microduck office café environment on the RTX workstation.
Run the commands below in **Bash on the workstation**. The application and
models are installed separately using the [Jetson guide](jetson-setup.md).

## Before you start

Use x86-64 Ubuntu 24.04 with an Isaac Sim 6.2-compatible NVIDIA RTX GPU and
driver. Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/)
and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and make Docker available to your normal user account. See the
[Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html)
for the supported GPU and driver environment.

You also need Git, Internet access, sudo permission for system packages, and
disk space for the Isaac image and assets. Review the
[Isaac Sim license](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/)
before launching the simulator.

The office café scene is included in the repository. The setup script
downloads the public Isaac Lab MicroDuck USD, scene dependencies, and Pollen
policies. See the [asset guide](../sim/data/README.md)
for sources and terms.

## Clone and set up

```sh
git clone https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson.git
cd Microduck-with-Jetson
bash scripts/setup_workstation.sh
```

If you already cloned the repository, run only the setup command from that
checkout. You can clone into any directory; the script locates the repository
from its own location.

The script:

1. Checks the host platform, NVIDIA driver, and Docker access.
2. Installs the host tools, then puts the scene tools and ONNX Runtime for Pollen’s walking policy in the repository’s `.venv`.
3. Pulls `nvcr.io/nvidia/isaac-sim:6.2.0` and runs a temporary GPU check.
4. Downloads the robot USD model, scene materials, textures, and walking
   policies from the pinned manifest, verifies them, and prepares the café cache.

It prepares the environment and exits. The simulator starts in the final
[connect and launch step](../deploy/hil/README.md).

The browser view and robot camera use RTX rendering, including when
the workstation runs without a desktop. The first launch can take longer while
Isaac Sim compiles shaders. Later launches reuse the Kit cache at
`${XDG_CACHE_HOME:-$HOME/.cache}/microduck/kit-6.2`; set `DUCK_SIM_KIT_CACHE`
before launching to choose another writable cache directory. The cache is
shared with the desktop viewport and persists after the container exits.

The asset manifest uses public HTTPS downloads. A download or checksum
failure stops setup; see the
[asset guide](../sim/data/README.md) to resolve it
before launch.

## Check or repeat setup

From the checkout, check the existing installation without installing or
downloading anything:

```sh
bash scripts/setup_workstation.sh --check
```

To finish an interrupted installation, rerun `bash scripts/setup_workstation.sh`.
It reuses the existing environment and verified cache. Use the same Linux
account for setup and launch. Keep `XDG_CACHE_HOME` consistent if you customize it.

## Drive the simulated duck from Pollen’s console

After workstation setup, follow [Start the stock console](../sim/README.md#start-the-stock-console)
to run the office scene and drive it in your browser.

## Next: Jetson, then connect

Follow [Jetson setup](jetson-setup.md) to install the application, then
[VLM setup](vlm-setup.md) to connect your chosen vision model. Model preparation
is separate from workstation setup.

When both hosts are ready, follow [Connect and run HIL](../deploy/hil/README.md)
from the workstation. Later sessions reuse the installed tools, verified assets,
and selected model services.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| NVIDIA GPU is unavailable | Check the workstation driver and Isaac Sim hardware requirements |
| Docker is unavailable or access is denied | Install Docker, start it, and configure access for your user |
| Container GPU check fails | Check NVIDIA Container Toolkit and driver compatibility |
| Asset download fails | Resolve the source-access or checksum error using the asset guide, then rerun setup |
| Installation was interrupted | Rerun the setup command; resolve the first reported failure before continuing |

For camera, connection, and runtime logs, use [HIL troubleshooting](../deploy/hil/README.md#troubleshoot-the-connection).
