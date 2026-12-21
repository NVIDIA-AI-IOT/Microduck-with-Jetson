<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Connect and run Jetson HIL

Connect the RTX workstation's Isaac simulation to the agent, models, dashboard,
and Pollen robot services on Jetson Orin Nano.

Complete both installations before using this page:

1. [Workstation setup](../../docs/workstation-setup.md): clone, Isaac Sim 6.2.0
   with Newton, and verified scene, robot, and policy assets.
2. [Jetson setup](../../docs/jetson-setup.md): clone, Hermes, planner, camera
   runtime, and compiled Pollen services.
3. [VLM setup](../../docs/vlm-setup.md): start your chosen image-chat server,
   select its URL/model ID on Jetson, and verify an image request.

This page covers the connection between those installations, first launch,
live verification, and subsequent sessions. Use Bash for the Linux commands.
No physical robot is required.

**On this page:** [Connect](#connect-the-two-computers) ·
[Launch](#launch-the-simulation) · [Remote viewing](#view-from-a-windows-laptop) ·
[Troubleshooting](#troubleshoot-the-connection)

## Connect the two computers

Use the same repository revision on both hosts.

The workstation must be able to reach Jetson over SSH. The launcher can use
your existing SSH key or ask for the account password. Verify the Jetson's host
key on the first connection. The SSH server must allow command execution and
TCP/Unix-socket forwarding.

## Launch the simulation

Run from the **workstation checkout**, replacing the SSH username and address:

```sh
python3 scripts/jetson_hil.py jetson@JETSON_IP
```

The launcher prepares the connection before starting Isaac:

1. Finds the checkout recorded by the Jetson setup script.
2. Compares the workstation and Jetson repository commits.
3. Checks the Jetson installation and transfers the verified walking policies.
4. Verifies the controller configuration, then starts Isaac and the Jetson backend.

Resolve any setup or revision error before retrying. The launcher does not pull
or change repository revisions for you. For a different checkout, pass
`--jetson-checkout /absolute/path/to/Microduck-with-Jetson`.

Keep the terminal open. The dashboard listens on Jetson's loopback interface;
the launcher forwards it to workstation port 8778. Open
[the dashboard](http://127.0.0.1:8778/) in a workstation browser. Provider camera
images use this same dashboard connection.

For later sessions, run the same launch command. The Jetson launcher reads
`DUCK_MODEL_PROFILE`, then `data/model-profile`. With neither set,
`jetson-backend` runs with vision disabled until you configure a VLM.
Independently managed VLM servers must already be
running and are left running when HIL exits. The optional
[Cosmos recipe](../../docs/cosmos3-edge.md) also supports launcher-owned serving
from a verified engine cache.
Repeat setup only when an installation needs repair or dependencies have
changed. Do not start a separate Isaac container manually; the HIL launcher
owns the simulator and session reset.

The launcher opens the office café scene. The aisle includes a blue ball,
green cube, and red cone for camera questions and search.

### Verify the running demo

Open [the dashboard](http://127.0.0.1:8778/) in the **workstation browser**.
Startup prints the dashboard address before all components are ready.
After model loading and controller initialization, keep the tab open and confirm:

1. The connected robot is `sim-duck-a`, with an updating ToF grid and a live
   RTX-rendered perspective view.
2. Selecting **Robot POV** shows the onboard camera; selecting **Perspective**
   returns to the outside view.
3. “What do you see?” produces a camera-grounded reply.
4. “Look left, then look forward” reaches both head positions in sequence.
5. “Sit down” and “Stand up” complete, then “Turn right 20 degrees” reports
   its measured result and “Walk forward for 1 second” moves and stops the duck
   on clear floor. Check **Tool activity** for each result.
6. **Stop** interrupts an active movement.

Loss of the dashboard heartbeat cancels movement. **Dashboard options → Reset
scene and chat…** restores the scene and visible chat while keeping the dashboard
and model services up. Ctrl+C in the workstation launch terminal stops the HIL
session.

### View from a Windows laptop

Keep the HIL launcher running on the workstation. In a separate Windows
PowerShell window, replace `USER@WORKSTATION` with your workstation SSH address.
The workstation must accept SSH connections; if needed, install and enable
its [OpenSSH server](https://documentation.ubuntu.com/server/how-to/security/openssh-server/)
before opening the tunnel:

```powershell
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:8778:127.0.0.1:8778 USER@WORKSTATION
```

Enter the workstation account password if prompted. Leave that PowerShell
window open, then visit [the dashboard](http://127.0.0.1:8778/) on
the laptop. Robot POV and advertised spectator cameras are proxied through the
dashboard; the laptop does not need a direct media route to Jetson.
`localhost` refers to the computer running the browser. If the browser reports
connection refused, first confirm this tunnel is still running on the laptop.
Keep local port **8778**; forwarding the dashboard to another local port fails
its host check.

For the separate orbit-and-zoom Isaac viewer, also forward port 8877 and open
the authenticated URL from the workstation session's `body/viewer.json`, under
the launch directory printed in the terminal. Opening port 8877 without that
URL's token returns an access error. This separate viewer is optional; the
embedded dashboard cameras work through port 8778 alone.

### Select a robot connection and camera

Select **Connect** above the camera and choose one of two options:

- **Isaac Sim** — the simulated duck, with the perspective view selected initially.
- **Physical Microduck** — the onboard camera of a configured physical duck.

Choose **Connect** to apply the selection. There are no API URL or key fields.
An option without a configured connection is shown as not connected. Complete
its setup first, and keep the selected robot service running.

Camera views and robot readings switch together. **Hermes always uses the
selected duck's Robot POV**. Jetson readings still describe the host running
Hermes. Switching stops the current robot and refreshes the same dashboard
address with a new chat. Launcher-owned model services remain running.

The existing laptop dashboard tunnel carries these camera views. Keep its local
and remote dashboard ports the same (`8778` for HIL).
See [robot connections](../../docs/robot-provider-api.md) for setup details and
the separate developer API reference.

## Optional policies

<details>
<summary>Optional: install a person or duck detector</summary>

The current provider API does not expose agent-driven following or approach.
Detector preparation remains available for native experiments and requires
weights in addition to the normal Jetson setup.
Use the [detector guide](../../docs/detectors.md) to prepare the supported
SSD-MobileNetV1 person model, retain its license/provenance bundle, and
[install it for Jetson HIL](../../docs/detectors.md#install-it-for-jetson-hil).
That guide also covers launch options, separately supplied duck models, and
the terms that remain applicable to historical or custom models.

</details>

<details>
<summary>Optional: connect a physical duck</summary>

The [physical direct-control guide](../../docs/supervised-control.md) reuses the
Jetson installation with a real duck. It covers the native `--physical` launcher,
robot identity, camera prerequisites, supported controls, dashboard access, and gamepad
bring-up. Isaac Sim is not used in that mode.

</details>

## Troubleshoot the connection

- **Jetson checkout is not found.** Complete Jetson setup or pass `--jetson-checkout`
  with its actual path. The setup script records the checkout when installation succeeds.
- **Repository revisions differ.** Bring both checkouts to the same published commit,
  preserving local edits, then rerun setup if dependencies changed.
- **Installation check fails.** Rerun the reported host setup script and resolve its
  first error before launching again.
- **Dashboard does not load.** Check the app and model logs printed by the
  launcher. Stop any previous HIL session using the same ports.
- **Dashboard loads with no camera.** Open **Connect**, select **Isaac Sim** or
  **Physical Microduck**, and check that the selected setup is running. Check
  the robot camera logs if needed; no separate laptop WebRTC tunnel is needed.
- **Provider connection change is refused.** Stop must be verified after an
  attempted action before switching. Restore the current provider's connection
  and retry Stop; do not assume an unreachable robot has stopped.
- **The duck won’t move.** Check the connection to `sim-duck-a`, then open
  **Tool activity** to see the result of the last command.

### Ports and diagnostics

| Host | Ports used by HIL |
| --- | --- |
| Workstation | 7801 body, 7901 camera feed, 8877 viewport, 8443 signaling tunnel, 8778 dashboard tunnel; optional 8807 state trace |
| Jetson | 27801 body tunnel, 27901 camera tunnel, 8877 viewport tunnel, 8443 signaling, 28081 robot web service, 8778 dashboard, 18080 planner; VLM port selected in its profile (18200 in the Cosmos example) |

Set `DUCK_SIM_TRACE=1` in the workstation launch environment to enable the
optional state-trace endpoint on port 8807. It is off by default.

The launcher prints workstation logs under `data/hil-runs/<timestamp>/` and
a Jetson session directory under `/tmp/duck-hil-*`. Begin with workstation
`body.log` for Isaac failures and Jetson `robotd.log` or `mediad.log` for
controller and camera failures. Model and dashboard output appears in the
launch terminal and the application logs.

On Jetson, `pgrep -ax robotd` should show `--sim 127.0.0.1:27801`. Use
`ss -ntp` to check the established connection. If motion is unexpected, open
**Tool activity** and check the movement feedback and stop result. Check that
camera frames and ToF sequence numbers advance during the run.

If `tegrastats` is installed on Jetson, the runtime directory contains
`tegrastats.log`. It samples CPU, memory, swap, GPU, and temperature once a
second. Use the chat timestamps to line up the samples with startup and actions.

The HIL launcher limits glibc allocator arenas in the Jetson media daemon to
reduce memory retained after browser reconnections. Its defaults are
`MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=131072`; existing values in the
Jetson launch environment take precedence. These defaults apply only to
`mediad`, leaving model servers unchanged. Keep the application's 512 MiB
available-memory guard enabled when measuring the complete stack.

With a robot provider, camera images are proxied through the dashboard; the
laptop does not open an extra native WebRTC peer. Robot control and vision use
the provider-owned connection. The footer reports that robot camera stream.

### Agent response timing

Hermes keeps its Python worker loaded between requests and creates a fresh agent
for each turn. After selecting a movement or asking for clarification, the worker
acknowledges that the agent and its tool threads have stopped before the
controller continues. Cancellation, a deadline, low memory, or a failed handoff
still discards that worker; the following request may need a cold start.

Request records separate `selection_s`, `action_s`, and `action_reply_s` so the
movement duration is not mistaken for language-model latency. For read-only
requests, `agent_turn_s` includes model generation and any status or vision tools.
Planner artifacts contain worker reuse and timing details; a completed selection
writes `handoff.json`. A warm worker avoids repeated Hermes initialization, but
model prompt processing and generation still take time.

### Camera and ToF timing

HIL uses Pollen WebRTC timestamps for camera-guided actions. The Jetson
receiver uses system Python and PyGObject. It reads pixels and timestamps
from the same decoded frame and pairs the frame with `robotd` telemetry. A
missing timestamp or stale pose blocks the observation. Pollen stamps each
image as it enters the media pipeline, so Isaac and Jetson can use separate clocks.
