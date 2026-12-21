<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Microduck with Jetson

Control a simulated Microduck with an AI assistant running on NVIDIA Jetson.
[NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim) supplies the robot
body, camera, and sensors on an RTX workstation. Jetson Orin Nano runs
[Hermes Agent](https://github.com/NousResearch/hermes-agent), NVIDIA Nemotron,
a configurable vision-language model (VLM), the robot controller, and the browser dashboard.

This is a **hardware-in-the-loop (HIL)** setup: the Jetson processes simulated
sensor data and sends motion commands back to Isaac Sim. You need a Jetson and
an RTX workstation; a physical Microduck is not required. The same application
also supports a [physical Microduck](docs/supervised-control.md), using its
onboard camera and sensors.

[Workstation setup](docs/workstation-setup.md) ·
[Jetson setup](docs/jetson-setup.md) ·
[Connect and run HIL](deploy/hil/README.md) ·
[Documentation](docs/README.md)

![Microduck HIL dashboard: vision questions, expanded tool activity, and a right turn with outside and robot camera views](images/hil-dashboard.gif)

Actual dashboard recording with Isaac Sim on an RTX workstation and Hermes on
Jetson Orin Nano. The preview asks vision questions from the outside view and
Robot POV, expands **Tool activity**, then requests a right turn. Hermes always
uses the robot camera, regardless of the displayed view. No added audio or effects.
[Outside-view screenshot](images/hil-outside-pov.png) ·
[Robot-POV screenshot](images/hil-robot-pov.png) ·
[Recording details](images/README.md)

To drive the simulated duck directly from Pollen’s browser console on a single
RTX workstation, start with the [standalone Isaac Sim guide](sim/README.md).

## What you can do

- **Talk to the agent:** use text chat to request actions and ask questions.
- **See through the duck's camera:** ask the configured VLM about the current view.
- **Control movement:** look in different directions, sit, stand, walk, and turn.
- **Watch the result:** view the head camera, 8×8 time-of-flight (ToF) grid,
  conversation, and tool activity. Switch between Robot POV and the RTX-rendered
  outside views of the simulation.
- **Interrupt an action:** press **Stop** in the dashboard during movement.

## Architecture

![Microduck with Jetson: Hermes, language and vision models, and robot services on Jetson connected to Isaac Sim on an RTX workstation](images/microduck-with-jetson.png)

[View the scalable diagram](images/microduck-with-jetson.svg).

Example HIL deployment with Nemotron E2B and Cosmos3-Edge INT4 running on Jetson.
The vision model and endpoint are configurable; see [VLM setup](docs/vlm-setup.md).

| Computer | Runs |
| --- | --- |
| **RTX workstation** | Isaac Sim 6.2.0 with Newton, café scene, simulated sensors, HIL launcher |
| **Jetson Orin Nano** | Hermes, Nemotron E2B, vision API client, dashboard, Pollen services |

Nemotron plans and selects tools. Camera questions use the VLM endpoint and
model ID configured on Jetson; the API can be local or explicitly configured on
another host. Hermes always sends the connected robot's POV.
Follow [VLM setup](docs/vlm-setup.md) to connect a compatible image-chat server.
[Cosmos3-Edge with TensorRT Edge-LLM](docs/cosmos3-edge.md) is an optional,
separate recipe, including a memory helper for preparing INT4 weights on Nano.

## Requirements

- **Workstation:** x86-64 Ubuntu 24.04 with an NVIDIA RTX GPU and a driver compatible
  with Isaac Sim 6.2.0, Docker, and NVIDIA Container Toolkit. The
  [workstation guide](docs/workstation-setup.md) includes installation links
  and GPU-container checks.
- **Jetson:** Jetson Orin Nano with JetPack 7.2 / L4T R39.2, aarch64 Ubuntu 24.04,
  CUDA 13.2, and working NVIDIA Vulkan drivers. The camera runtime uses
  GStreamer 1.24.2. Your chosen VLM has its own runtime and memory requirements.
- **Network:** Internet access for installation, SSH from the workstation to
  Jetson, and browser access to the dashboard. For laptop viewing, one SSH
  tunnel carries the dashboard and its camera views.
- **Assets:** the robot model, café scene dependencies, and walking policies
  listed in the [asset manifest](sim/data/README.md).

The office café scene is included in the repository. Setup downloads and
verifies the public Isaac Lab MicroDuck USD and Pollen walking policies.

## External materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Setup

Prepare each computer once, then connect and launch from the workstation.
Both setup scripts locate the repository automatically, so you can use a normal
clone in your preferred directory. Use the same repository revision on both hosts.

### 1. Set up the Isaac Sim workstation

Run on the **workstation**:

```sh
git clone https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson.git
cd Microduck-with-Jetson
bash scripts/setup_workstation.sh
```

The script prepares the Python environment, pulls Isaac Sim 6.2.0, checks GPU
access, downloads and verifies the robot model and policies, and prepares the
bundled office café scene. See [Workstation setup](docs/workstation-setup.md)
for platform prerequisites.

### 2. Set up the Jetson backend

Run on **Jetson**:

```sh
git clone https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson.git
cd Microduck-with-Jetson
bash scripts/setup_jetson.sh
```

This installs the application, Hermes, the Nemotron planner, camera runtime,
and Pollen services. It does not install or prepare a vision model.
See [Jetson setup](docs/jetson-setup.md) for platform requirements and checks.

Next, follow [VLM setup](docs/vlm-setup.md) to start a compatible vision server
and select its endpoint. For example, replace the URL and model ID below with
those reported by your server:

```sh
python3 scripts/configure_vlm.py \
  --base-url http://127.0.0.1:18200/v1 --model YOUR_VLM_MODEL_ID
data/jetson-runtime/venv/bin/python scripts/configure_vlm.py --check
```

Already using Cosmos3-Edge? The [Cosmos guide](docs/cosmos3-edge.md) covers
TensorRT Edge-LLM quantization, serving, and the optional Nano memory helper.
No workstation checkpoint-copy step is required by the application setup.

If you already cloned on either computer, run its setup script from that checkout.
Both scripts can be rerun after an interrupted installation. Add `--check` to
inspect an existing setup without installing or downloading anything.

### 3. Connect and launch

After both setup scripts succeed, run from the **workstation checkout**.
Replace `jetson@JETSON_IP` with your Jetson SSH username and address:

```sh
python3 scripts/jetson_hil.py jetson@JETSON_IP
```

The launcher connects over SSH, finds the Jetson checkout, checks that the
repository revisions match, transfers the walking policies, and starts the
simulator and Jetson backend.

Keep the terminal open and visit [the dashboard](http://127.0.0.1:8778/) in a
workstation browser. Wait for ready models and controller, a live head camera,
and an updating ToF grid. **Isaac Sim** opens the perspective view; choose
**Robot POV** in the camera selector to see through the duck's camera.
**Connect** offers **Isaac Sim** and **Physical Microduck**, using the connections
prepared during setup. An unconfigured physical duck is shown as unavailable.
The [connection guide](deploy/hil/README.md) covers first-run verification,
remote laptop viewing, and troubleshooting.

## Try the demo

Start with the duck standing on clear floor and check **Tool activity** after
each request.

| Prompt or action | Expected behavior |
| --- | --- |
| “What do you see in front of you?” | A reply based on a fresh camera image |
| “Look left, then look forward.” | The head reaches each requested position in sequence |
| “Sit down.”, then “Stand up.” | Each posture change completes |
| “Turn right 20 degrees.” | The duck turns, stops, and reports the measured result |
| “Walk forward for 1 second.” | A bounded walk followed by a stop |
| Press **Stop** during movement | The current movement is interrupted |

Keep the dashboard open during movement; loss of its heartbeat cancels motion.
Use **Ctrl+C** in the workstation launch terminal to end the HIL session.
The [run guide](deploy/hil/README.md) also covers scene reset, logs, and troubleshooting.

## Office café scene

The duck starts in the office aisle with a blue ball, green cube, and red cone
for camera questions and bounded movement. Ask “What objects are in front of
you?” or “Look left, then look forward.” The current dashboard connection does
not expose following or approach-to-object tools. Native detector experiments
are documented separately under [Optional policies](deploy/hil/README.md#optional-policies).

## License

NVIDIA-authored source files are licensed under [Apache-2.0](LICENSE).
Third-party software, models, and simulation assets retain their own terms.
See [NOTICE](NOTICE), [third-party notices](THIRD-PARTY-NOTICES.md), the
[licensing guide](docs/licensing.md), and the
[asset provenance notes](sim/data/README.md).
Contributions use [DCO sign-off](CONTRIBUTING.md). Maintainers should follow
[release evidence](docs/release-evidence.md) for the actual distribution scope.
