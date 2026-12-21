<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation

Start with the [project README](../README.md) for the hardware-in-the-loop
architecture and a short demo. Install both hosts, select a vision API, then
connect and launch:

| Order | Guide | Result |
| --- | --- | --- |
| 1 | [Workstation setup](workstation-setup.md) | `setup_workstation.sh`: Isaac Sim 6.2.0 and verified robot, scene, and policy assets |
| 2 | [Jetson setup](jetson-setup.md) | `setup_jetson.sh`: Hermes, planner, dashboard, camera runtime, and Pollen services |
| 3 | [VLM setup](vlm-setup.md) | Connect a vision API using its URL and model ID; verify image input |
| 4 | [Connect and run HIL](../deploy/hil/README.md) | Automatic checkout discovery, revision check, policy transfer, and launch; live verification |

Each host guide starts with `git clone`, `cd Microduck-with-Jetson`, and its setup command.
After the first setup, use [Launch the simulation](../deploy/hil/README.md#launch-the-simulation)
for subsequent sessions.

## Operation and development

| Resource | Purpose |
| --- | --- |
| [HIL troubleshooting](../deploy/hil/README.md#troubleshoot-the-connection) | Startup, model, camera, and controller diagnostics |
| [Remote viewing](../deploy/hil/README.md#view-from-a-windows-laptop) | Dashboard and both camera views through one laptop SSH tunnel |
| [Robot connections](robot-provider-api.md) | Choose Isaac Sim or Physical Microduck; developer API reference |
| [Simulation reference](../sim/README.md) | Body, camera, ToF, scene, and control integration |
| [Simulation assets](../sim/data/README.md) | Download manifest, cache, access requirements, and provenance |
| [Physical Microduck setup](supervised-control.md) | Native Jetson launcher, configured model services, physical robot settings, and gamepad bring-up |
| [Model profiles](model-profiles.md) | Model roles, endpoint configuration, and service ownership |
| [Cosmos3-Edge with TensorRT Edge-LLM](cosmos3-edge.md) | Optional model-specific quantization/serving recipe and Nano memory helper |
| [Following detectors](detectors.md) | Prepare the person model with its license/provenance bundle and connect optional detectors |
| [Developer reference](repository.md) | Source layout, control flow, evaluation entry point, and generated files |
| [Skills guide](../skills/README.md) | Agent instructions and robot tools |
| [Licensing](licensing.md) | Source notices and third-party attribution |
| [Third-party notices](../THIRD-PARTY-NOTICES.md) | Current HIL software, models, assets, and their terms |
| [Release evidence](release-evidence.md) | Artifact scope, environment inventories, and unresolved reviews |
