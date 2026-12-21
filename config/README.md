<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MicroDuck configuration

Simulated runs use [simulation-control.json](simulation-control.json) for
robot settings, and physical runs use [physical-control.json](physical-control.json).
Jetson launchers select `DUCK_MODEL_PROFILE`, then the saved `data/model-profile`,
then [jetson-backend.json](models/jetson-backend.json). Complete
[VLM setup](../docs/vlm-setup.md) to select a vision server.
The [jetson-hil.json](models/jetson-hil.json) profile is the optional Cosmos3-Edge recipe.
See the [HIL guide](../deploy/hil/README.md) for launch commands and the
[model profile guide](../docs/model-profiles.md) for other developer profiles.

| Files | When to use them |
| --- | --- |
| [simulation-control.json](simulation-control.json), [physical-control.json](physical-control.json), [live-control.json](live-control.json) | Complete control settings for Isaac Sim, the physical-robot preset, and the default preview mode respectively. The launcher loads exactly one file, so a change that applies to every mode must be made in each. |
| [models/](models/) | Pick a profile for your machine with `--model-profile`. The [model profile guide](../docs/model-profiles.md) describes the options and how to add one. |
| [hermes-live.yaml](hermes-live.yaml), [hermes-supervised.yaml](hermes-supervised.yaml) | Agent runtime presets loaded by the application. |
| [model-assets.json](model-assets.json) | Checksums used by the model verification tool for developer profiles. |

The launcher creates `data/` in the checkout as needed for logs, chat runs,
captures, and local settings. Git ignores these files.
