<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robot connections and developer API

## Choose Isaac Sim or Physical Microduck

1. Start the [HIL application](../deploy/hil/README.md), or use the
   [physical robot setup](supervised-control.md).
2. Open **Connect** above the camera.
3. Choose **Isaac Sim** or **Physical Microduck**, then select **Connect**.

No API URL or key is needed in the dashboard. The application keeps connection
settings from setup. An option without a configured connection says it is not
connected yet; complete that robot's setup first. Previously configured services
must still be running and reachable to switch to them.

Isaac Sim opens the perspective view when available. Physical Microduck opens
its onboard camera. Robot readings switch with the connection, and **Hermes
always uses the selected robot's POV**, even while you display a simulation
spectator view. Jetson readings continue to describe the host running Hermes.

Changing connections stops the current robot, refreshes this same dashboard
address, and starts a new chat. Launcher-owned model services stay running;
application-owned vision engines may reload. If an attempted action has an
unknown stopping outcome, the connection change is refused.

## Advanced: developer API

The following sections are for developers integrating a separate robot service.
The normal two-option dashboard does not require these settings. A provider
exposes a physical or simulated Microduck through the same HTTP contract, while
Hermes and its language and vision models remain on the application host.

### Start a standalone provider

Use a checkout and Python environment prepared by the setup guides. The machine
running the provider must reach the robot's native control and camera services.
No language or vision model is loaded by the provider itself.

For a physical robot, replace the address and serial with the values discovered
on your robot. Enter a private API key when prompted, then keep this terminal
running:

```bash
read -r -s -p 'Choose a Robot API key: ' DUCK_PROVIDER_API_KEY
printf '\n'
test -n "$DUCK_PROVIDER_API_KEY" || { echo 'An API key is required.'; exit 1; }
export DUCK_PROVIDER_API_KEY
DUCK_LIVE_SETTINGS=config/physical-control.json \
python -m duck_app.providers.service \
  --robot-host 192.168.1.50 --robot-serial YOUR_ROBOT_SERIAL \
  --mode physical --listen 192.168.1.20 --port 8890
```

`--listen` is the provider machine's private address, not the robot's address.
Leave it out for a loopback-only provider and use a tunnel from the application
host. Keep the bearer key within a trusted network or an encrypted tunnel;
plain HTTP does not encrypt it. Stop the old controller before assigning this
provider ownership of the same robot.

The reference provider currently supports `stock_direct` transport. Coordinated
SSH control is not supported by this provider API.

For an already running Isaac-backed native endpoint, use `--mode simulation`,
its verified simulated serial, and the endpoint's `--signal-port` and
`--web-port`. Use `config/simulation-control.json`. To offer the external RTX
views, supply `--scene-view-file /path/to/isaac-viewer.json`, the launch record
created by the workstation setup. The existing HIL launcher supplies these
values automatically.

To start Hermes against an existing provider instead of a native robot address:

```bash
read -r -s -p 'Robot API key: ' DUCK_ROBOT_PROVIDER_API_KEY
printf '\n'
test -n "$DUCK_ROBOT_PROVIDER_API_KEY" || { echo 'An API key is required.'; exit 1; }
export DUCK_ROBOT_PROVIDER_API_KEY
python scripts/launch.py --provider-url http://192.168.1.20:8890/v1 \
  --model-profile YOUR_MODEL_PROFILE
```

Choose an installed profile from the [model guide](model-profiles.md). The launcher
starts or reuses its configured model services. The selected provider is saved
in `data/robot-provider.json` (permissions `0600`); set `DUCK_PROVIDER_CONFIG` to
use another private configuration file. Do not commit this file or provider
ready records, which contain credentials.

### Implement a provider

The interface is **Microduck Robot API v1**, not the OpenAI model API and not a
raw video stream. Implement the complete control contract before advertising a
robot as controllable. The reference server is
[`duck_app/providers/service.py`](../duck_app/providers/service.py); message
validation and bounded HTTP calls are in
[`protocol.py`](../duck_app/providers/protocol.py). The Hermes adapter is
[`client.py`](../duck_app/providers/client.py).

All requests use `Authorization: Bearer <key>`. JSON responses carry
`instance_id`, `robot_id`, and `robot: {id, name, mode}`. Use a new instance ID
on every provider restart and keep robot identity fixed for that instance.
Discovery uses `schema: "microduck.provider.v1"` and advertises `capabilities`,
`cameras`, `agent_camera_id`, and `default_camera_id`. Mode is `physical` or
`simulation`. The agent camera is `robot`, with `kind: "robot_pov"` and
`agent_input: true`; other cameras are display-only.

| Endpoint relative to `/v1` | Purpose |
| --- | --- |
| `GET /provider` | Discover identity, cameras, and supported bounded actions. |
| `GET /status` | Read telemetry and its freshness; does not renew operator ownership. |
| `POST /sessions` | Acquire an expiring operator session. |
| `POST /sessions/{id}/heartbeat` | Renew ownership with an increasing sequence number. |
| `DELETE /sessions/{id}` | Stop and release the operator session. |
| `POST /read/status` | Collect current native status evidence for an agent request. |
| `POST /actions` | Reserve a unique action ID and obtain a short-lived ticket; no movement yet. |
| `POST /actions/{id}/execute` | Commit that ticket once, bound to the current robot and control session. |
| `GET /actions/{id}` | Observe its result without re-executing it. |
| `POST /stop` | Cancel pending work and return verified native stopping evidence. |
| `POST /cameras/robot/capture` | Capture fresh POV for Hermes, optionally paired with pose and depth. |
| `GET /cameras/{id}/frame` | Read a display-only JPEG with provider, robot, and camera identity headers. |
| `POST /cameras/select` | Select an advertised display view without changing Hermes's camera. |

Mutations include provider/robot identity and, after session acquisition, the
operator session. Session acquisition takes a unique `client_id`; heartbeats
must begin before an action can be reserved. Actions also
include the current native control session, manual-control epoch, unique
operation ID, and bounded action arguments. The reference service expires the
operator after three seconds without its heartbeat and expires uncommitted
action tickets after three seconds. Status and image reads never act as motion
heartbeats. A lost action response is reconciled by its ID and stopped; it is
never blindly retried. Unknown stopping outcomes prevent further movement.

The first version supports bounded posture, walking, turning, head movement,
chirp, status, Stop, fresh vision, and optional paired observations. Physical
turns are timed; simulation providers additionally support measured angle turns.
Following,
approach-to-object, and arbitrary policy execution are not exposed through this
provider API yet. Tool availability follows the provider's advertised actions.
Simulation-only permissions must never carry over to a physical robot.

Bounded walks stop automatically when their duration ends. Ask, for example,
“Walk forward for one second.” To interrupt an action, press **Stop** or send
“Stop” as a separate message; do not combine Stop with a movement request.

The reference service bounds request sizes and keeps a non-evicting ledger of
1,024 action IDs per process. It rejects new actions when that ledger fills;
stop the robot, restart the provider, and relaunch the dashboard with the same
`--provider-url` to discover the new instance. A running dashboard that previously
attempted actions will not silently bypass its old provider's Stop verification
after that provider restarts.
