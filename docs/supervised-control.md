<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Physical duck: direct control

Run Hermes, the configured model services, and the dashboard on Jetson and connect them to a
physical Microduck's Pollen services. This uses the same application backend as
[HIL](../deploy/hil/README.md), with the real robot providing its body and sensors.
Isaac Sim is not needed for this mode.

## Set up and launch on Jetson

Complete [Jetson setup](jetson-setup.md) first. On Jetson, open the repository
checkout and replace `DUCK_IP` and `DUCK_SERIAL` with the physical duck's verified
IPv4 address and serial:

```sh
bash deploy/hil/start-jetson.sh --physical DUCK_IP DUCK_SERIAL
```

The launcher uses the installed Jetson runtime, the model profile selected on
Jetson, and `stock_direct` control. Complete [VLM setup](vlm-setup.md) before
launching; its selection applies to physical and simulated ducks. This command
does not start a simulator. It uses
[physical-control.json](../config/physical-control.json), or
`data/operator-live-control.json` if that operator-owned file already exists.
Runs are saved under provider and connection subdirectories of
`data/physical-runs/<serial>/`.

The dashboard listens on Jetson's loopback port 8765. Open it on Jetson, or run
this tunnel on the computer where you will use the browser:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 jetson@JETSON_IP
```

Then open [the dashboard](http://127.0.0.1:8765/). Keep the dashboard tab and launch
terminal open. Robot camera images travel through this dashboard tunnel; the
laptop does not need a separate route to the duck's WebRTC media endpoints.
The provider on Jetson still needs that route. Ctrl+C in the Jetson launch
terminal stops the app and the model processes it started.

## Available actions

Start with a status request and confirm the connected robot's identity. The
native physical launcher enables the following tools when their required robot
services and model roles are available:

| Request | Execution |
| --- | --- |
| Status or distance readings | Fresh robot condition and ToF telemetry |
| Sit, stand, chirp, or look in a direction | Stock posture, sound, or gaze APIs with completion checks |
| Walk for a stated duration | Bounded velocity commands followed by a verified stop |
| Turn left or right for a stated duration | Bounded angular velocity followed by verified stopping |
| Inspect or search the scene | The configured vision model uses fresh head-camera images |

Capabilities depend on the selected profile and transport. Camera tools need
`stock_direct`, a native planner, and a configured `vlm` role. The compact
planner does not expose them. The current provider API supports `stock_direct`
control and timed physical turns; coordinated SSH control, physical angle turns,
object approach, following, and arbitrary policy execution are not exposed.
Simulation providers can advertise measured angle turns. See
[model profiles](model-profiles.md) before changing these settings.

Hermes can select one to four ordered actions. Each step rechecks control,
telemetry, and health; a failure or Stop cancels the remaining steps. Timed
requests use the user's stated duration, and requests without one use the
operator's bounded defaults. Head directions use the stock gaze API and wait
for measured settling.

### Object approach and following

These controls are not exposed by the current robot provider API. Existing
follower and detector integration code remains in the repository for native
experiments; installing a detector does not enable these dashboard tools.
See the [Robot API guide](robot-provider-api.md) for the supported interface
and the [detector guide](detectors.md) for model preparation.

## Control and interruption

The Jetson connects to the duck over its stock WebRTC control API. The browser
shows the dashboard and supplies its heartbeat; it does not relay direct-mode
robot commands. The main APIs are:

| Purpose | Robot API |
| --- | --- |
| Condition and posture | `robot.health`, `robot.policies`, streamed `robot.state` |
| Enable or initialize when required | `robot.enable`, `robot.init` |
| Sit or stand | `robot.do` with `sit_toggle`, checked against current posture |
| Release body pose before walking | `robot.pose` with `active:false` |
| Walk or turn | `robot.move` with configured linear/angular speeds |
| Head direction | `robot.look`, followed by joint-feedback checks |
| Finish or interrupt | `robot.stop`, followed by fresh zero-velocity telemetry |
| Distance readings | `tof.stream` with streamed `tof.frame` |

The provider refreshes velocity for the bounded action and sends Stop afterward;
Pollen supplies balance and joint control. A successful status read does not
mean the robot is healthy enough to move. The controller checks current health,
posture, temperature, battery, ownership, and telemetry before execution.

Press **Stop** to cancel pending work and request a verified stop. Loss of the
dashboard heartbeat during movement, stale telemetry, or a changed connection
also cancels the action. Duplicate requests and application restarts do not
resume unfinished movement. Recent conversation history is retained for
explanations; it cannot authorize replaying an old command.

Stock firmware can also accept gamepad or other dashboard input. Direct mode
has no exclusive lease against those clients. Reported zero requested/applied
velocity is not a measurement of physical stopping distance, and Stop does not
cut servo power.

## Gamepad bring-up and diagnostics

Keep the gamepad available for initial robot activation. On the earlier tested
firmware, `padd` sent neutral velocity even when the sticks were untouched,
overwriting the agent's requests. If that behavior occurs, put the duck at rest
and pause gamepad input on the **duck** for the Hermes session:

```sh
sudo systemctl stop padd.service
```

This pauses gamepad buttons and sticks while leaving Bluetooth and `robotd`
running. It does not disable the service at boot. After ending the agent's
movement, restore gamepad input on the duck:

```sh
sudo systemctl start padd.service
```

The physical preset's forward and reverse speeds are operator settings in
[physical-control.json](../config/physical-control.json). Checking out the
repository does not rewrite an existing operator settings file.

To compare a physical step with a simulation trace, capture normal gamepad
operation on the duck, including a few seconds at rest before and afterward:

```sh
timeout 15s robotctl monitor --json --hz 50 > reverse-start.jsonl
```

This read-only capture includes velocity requests, joint targets and feedback,
IMU, and odometry. Record the installed walking-policy version alongside it.
A side-view recording helps distinguish a lifted foot from sliding.

## Existing custom installations

The current provider uses `stock_direct`; it does not support an older custom
coordinator. Changing the dashboard transport does not uninstall services on
the robot. Use the original installation's recovery scripts and backups:

- Connected-pad installations: the installer and rollback scripts saved with
  `backup.json` under `/var/backups/microduck-connected/`.
- Older standalone installations: `rollback.py` saved beside `restore.json`
  under `/home/microduck/hermes-control-backup/`.

These recovery archives are not included in this repository. Retain the files
that came with that robot's installation and firmware revision.

## Verification scope

Validate the selected model, firmware, calibration, and actions on the actual
duck separately; passing HIL tests does not establish physical performance.

### Dashboard connection settings

Select **Connect** above the camera, choose **Physical Microduck**, and select
**Connect**. The physical setup above supplies the connection details; you do
not need an API URL or key in the dashboard. The other option, **Isaac Sim**,
uses an already configured simulator. An unconfigured option is shown as not
connected. Hermes always sees the selected robot's POV.

See [robot connections](robot-provider-api.md) for details.
