---
name: microduck-debug
description: Diagnose MicroDuck camera, WebRTC, telemetry and control failures in the MicroDuck x Jetson application. Use for colour bars, missing frames, connection loss or unavailable actions, including recurrence of an earlier failure. Collect evidence without moving the robot and separate application faults from firmware or sensor faults.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MicroDuck debugging

This is a developer maintenance skill, not a live Hermes robot skill. Keep the
live agent's `microduck:operate` sources in `skills/operate-supervised/` and
`skills/operate/`; do not
give the chat agent SSH access or register this maintenance workflow there.

## Establish what is failing

1. Inspect the current checkout, deployment arguments and relevant chat/log
   history. Record the duck's serial, firmware, boot and addresses. A historical
   recovery on another duck is a hypothesis, not a current diagnosis.
2. Check laptop-to-Jetson, laptop-to-duck and Jetson-to-duck independently.
   Matching SSIDs do not prove reachability; guest Wi-Fi may isolate clients.
   The stock application receives video and the control data channel through
   the viewing PC; a working dashboard does not prove a direct Jetson link.
3. Read `/api/status`. Separate transport (`video_live`), camera usability
   (`camera_live`, `camera_signal`), robot health and model execution mode.
   `STREAMING` means frames arrive, not verified sensor provenance. A detected
   test pattern cannot be used for Cosmos inspection. `unverified` does not
   mean the picture is fake, nor certify it as a physical camera.
4. For camera problems read [camera recovery](references/camera-recovery.md).
   If diagnostic SSH is available, run the bundled read-only collector on the
   **duck**, using an authenticated connection with its host key checked:

   ```sh
   python3 collect_camera.py
   ```

   `scripts/collect_camera.py` can be streamed over SSH stdin; installation on
   the duck is unnecessary. Elevation is only useful if kernel logs are denied.
   The collector reports unavailable checks instead of changing permissions.
5. Inspect browser errors, WebRTC frame counters, control replies and connection
   ownership. Close agent-created test peers in `finally`; do not blame extra
   user tabs without observing them. Keep at most one temporary test peer.

## Choose the smallest supported recovery

- Keep the standard WebRTC/JSON-RPC interface; fixes for replacement ducks belong
  in the app. Do not install a custom coordinator or change robot policies to
  repair a camera connection.
- A diagnostic read must not issue `robot.init`, `robot.enable`, `robot.do`,
  `robot.move`, `robot.head`, sound, shutdown or a control-service restart.
  A sound response proves only that route works, not that motors are enabled.
- Preserve native safety behaviour and the app's execution mode. A preview
  banner reflects model validation, not a camera/network fault. Never clear
  that gate as a camera fix.
- For an authorized configuration repair, save the exact previous value and
  define rollback and verification first. Restart only the affected service.
  A camera-source change can also interrupt the shared WebRTC control channel.
- Do not infer a loose ribbon from an I/O error or a photograph. Avoid repeated
  sensor rebinding, forced I2C register writes and disassembly guesses. Stop
  software retries when the same sensor initialization failure repeats.

## Verify and report

Check fresh frame counters **and the actual image**, source evidence and new
kernel errors. A colour-bar stream at 5 fps is still not a recovered camera.
Use bounded read-only browser checks; never send a motion command just to
validate video. Run the focused regression for the changed layer.

Report separately: root-cause evidence, changes made, verified recovery,
remaining blocker and whether physical motion was tested. Link reusable
incident notes instead of embedding credentials, fixed device addresses or
large raw logs in this skill.
