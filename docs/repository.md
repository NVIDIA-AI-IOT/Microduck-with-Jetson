<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Developer reference

Use the [project README](../README.md#setup) for setup and the
[documentation index](README.md) for the operating guides. This page describes
where to change the implementation and how its components fit together.

## Source layout

| Directory | Purpose |
| --- | --- |
| `duck_app/` | Environment and paths in `config.py`, model profiles in `models.py`, and the ToF guard in `tof_guard.py` |
| `duck_app/dashboard/` | Live server in `server.py`, chat and run lifecycle in `app.py`, API routes in `http.py`, and conversation history in `session.py` |
| `duck_app/agent/` | Hermes hosts Nemotron, exposes tool schemas, records model requests, and composes replies |
| `duck_app/supervised/` | Tool dispatch, control settings in `live_settings.py`, gait and head-motion verification, camera search, and navigation |
| `duck_app/perception/` | Cosmos vision backends, ToF decoding, and camera geometry for object approach |
| `duck_app/providers/` | Robot connection service, HTTP client, saved connection settings, and two-choice discovery |
| `duck_app/transport/` | Direct WebRTC control, robot camera capture, and observation timing. |
| `plugins/microduck/` | Main Hermes tool plugin; skill sources are packaged from `skills/` |
| [`config/`](../config/README.md) | Runtime profiles, operator-setting defaults, and asset manifests |
| `static/` | Dashboard page (`live.html`, `live.css`), startup and chat (`live.js`), the camera viewer (`live_camera.js`), the browser-transport relay (`stock_control.js`), and tool activity and telemetry modules in `live/` |
| `scripts/` | Host setup, the workstation agent demo (`demo.py`), Jetson HIL launch (`jetson_hil.py`, `hil_remote.py`), and application and model launch (`launch.py`) |
| `scripts/evaluation/` | Model tool-selection evaluation |
| `scripts/models/` | Model verification, checkpoint and detector preparation, and serving helpers |
| `native/` | Cosmos native runtime adapter source and build helpers |
| `tests/` | Offline regression cases grouped by app, control, robot, and runtime |
| `data/` | Generated local logs, chat runs, captures, and operator settings |
| `docs/` | Setup, deployment, and source guides |
| `skills/` | Operating and debugging skill sources |
| [`deploy/hil/`](../deploy/hil/README.md) | Jetson HIL launch, session management, and connection troubleshooting |
| [`sim/`](../sim/README.md) | Standalone Pollen console launcher in `launch.py`, the Isaac entry point `native_body.py` with the Newton body and sensors in `isaac/`, Pollen services in `pollen/`, and the café asset manifest in `data/` with its downloader `fetch_assets.py` |

Use `snake_case` for Python files and packages and `kebab-case` for guide names. Use the owning package to give short filenames context, as in `dashboard/http.py` and `perception/cosmos.py`. Put runnable model utilities and evaluations in the corresponding `scripts/` subdirectory.

## Running and evaluating the application

The [HIL guide](../deploy/hil/README.md) covers the two-host launch. Use the
[simulation guide](../sim/README.md) for Pollen's workstation console and
[model profiles](model-profiles.md) for model services and custom launch settings.

To evaluate a model's tool choices through Hermes using simulated tools, use
[eval_live_agent.py](../scripts/evaluation/eval_live_agent.py) as
shown in the [model evaluation instructions](model-profiles.md#checks).

## How the simulated duck is controlled

The dashboard sends a chat turn to the [planner host](../duck_app/agent/hermes_host.py).
The configured language model proposes a tool call. The
[supervised dispatcher](../duck_app/supervised/dispatch.py) checks its arguments
and sends a bounded action through the [robot provider](../duck_app/providers/).
The provider controls Pollen over its native connection and returns completion
or stopping evidence. The result goes back to Hermes for the chat reply.

The provider keeps control and camera access independent of the browser's
selected display view. Hermes captures Robot POV; the dashboard can also show
an advertised outside camera. Robot telemetry comes from the connected provider,
while host telemetry describes the computer running Hermes. The
[connection guide](robot-provider-api.md) describes discovery and switching.

The native controller sends `robot.move` for bounded motion and ends with
`robot.stop`. It reads odometry and joint feedback from streamed `robot.state`.
The head camera and 8×8 ToF stream arrive through Pollen's media service. Isaac
supplies the body and sensors for HIL; a physical duck supplies them in physical
mode. Existing navigation and follower code is retained for native experiments,
but the current provider does not expose agent-driven following or approach.

## Versioned and external assets

Downloaded model weights, built TensorRT engines, compiled adapters, credentials,
conversations, captured user frames, logs, and raw evaluation outputs stay
outside Git. Generated runtime files belong in the ignored `data/` directory.
Model and asset source pins, hashes, and terms are recorded in the
[third-party notices](../THIRD-PARTY-NOTICES.md) and
[asset guide](../sim/data/README.md).
