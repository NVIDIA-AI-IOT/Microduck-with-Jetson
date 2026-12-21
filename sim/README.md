<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Drive Microduck in Isaac Sim

Pollen’s stock console lets you drive the simulated Microduck from a browser.
The console, Pollen’s controller, and Isaac Sim 6.2 can all run on one RTX
workstation. You can use this setup on its own, without a Jetson or the chat app.

## Start the stock console

On your **RTX workstation**, open a terminal in the repository root. On a new
machine, check the [workstation requirements](../docs/workstation-setup.md#before-you-start)
and run setup once.

```sh
bash scripts/setup_workstation.sh
```

From the workstation’s graphical desktop, start the console and Isaac Sim together.

```sh
.venv/bin/python sim/launch.py --gui
```

Isaac Sim opens an RTX view of the office café. The first launch can take a few
minutes to build the Pollen container and compile shaders. When the launcher
prints the [console address](http://127.0.0.1:18081/), open it in Chrome
on the workstation and click **Connect**. Turn the duck using the console.
You can watch its feet in the Isaac window while the head-camera view turns
in the browser.

Omit `--gui` to drive entirely from the browser. The launcher prints the run
directory. Its `body.log` contains Isaac’s output, and `body/viewer.json`
contains a link to a separate browser view you can orbit and zoom.
Press Ctrl+C in the launch terminal to end the session.

With or without `--gui`, Isaac's RTX renderer draws the head camera and browser
view. The first camera frame can take longer while shaders compile; later
launches reuse the persistent [Kit cache](../docs/workstation-setup.md#clone-and-set-up).

## Optional person following

The default Pollen image contains no detector weights. Ordinary console driving
and camera streaming do not require a detector. On the **workstation**, follow
[Prepare the person detector](../docs/detectors.md#prepare-the-person-detector)
to create the verified SSD-MobileNetV1 model in its separate conversion
environment. Keep the complete license and provenance bundle with the model.

Supply the prepared model when launching:

```sh
DUCK_PERSON_DETECTOR="$PWD/data/detectors/person/person_detect.onnx" \
  .venv/bin/python sim/launch.py --gui --follow person
```

The launcher validates the file before starting Isaac and mounts it read-only
inside Pollen's container. It does not add weights to an image layer.
See the [detector guide](../docs/detectors.md) for agent-driven following,
duck detectors, and the terms retained by existing or custom models.

## How a turn reaches the duck

The browser sends the turn over WebRTC to Pollen. Its controller, `robotd`,
runs the stock walking policy and sends joint targets to the simulated body.
Isaac applies the targets and steps Newton on the workstation GPU. It sends
back joint and IMU readings for the next control tick. Isaac also renders the head-camera frames that Pollen
streams to the browser and samples the head-mounted distance sensor as an 8 × 8
grid.

| If you’re working on… | Start here |
| --- | --- |
| Starting the workstation session | [launch.py](launch.py) starts the Isaac and Pollen containers. [pollen/start.sh](pollen/start.sh) starts the services inside Pollen’s container. |
| The simulated duck | [native_body.py](native_body.py) starts Isaac Kit. [isaac/body.py](isaac/body.py) runs the control loop, and [isaac/robot_io.py](isaac/robot_io.py) handles Pollen’s body and camera connections. |
| What the duck sees | [isaac/camera_streams.py](isaac/camera_streams.py) publishes the camera views. [isaac/tof_sensor.py](isaac/tof_sensor.py) computes the distance readings. |
| The café or the robot model | [isaac/office_scene.py](isaac/office_scene.py) places the scene objects. The [asset guide](data/README.md) lists the robot, café, and policy files. |

## Run the controller on Jetson

The [two-host guide](../deploy/hil/README.md) uses the same Isaac body on the
workstation and runs Pollen and the chat app on Jetson. A command from the
dashboard then reaches the same simulated legs and sensors.
