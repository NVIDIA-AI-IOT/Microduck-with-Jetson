<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Project images

## Architecture diagram

- [microduck-with-jetson.svg](microduck-with-jetson.svg): editable vector source.
- [microduck-with-jetson.png](microduck-with-jetson.png): high-resolution rendering
  used in the main README.

The diagram shows an example HIL deployment with Hermes, Nemotron E2B and
Cosmos3-Edge INT4 on Jetson, connected to Isaac Sim on an RTX workstation.
The vision model and endpoint are configurable; see [VLM setup](../docs/vlm-setup.md).
The diagram consists of project-authored vector shapes and text; it contains no
embedded screenshots or third-party illustrations. Its adjacent `.license` files
record the Apache-2.0 license.

## Dashboard demonstration media

These files are actual captures of the running HIL dashboard, recorded on
December 19, 2026. Isaac Sim 6.2 renders the office café on an RTX workstation;
Jetson Orin Nano runs Hermes, Nemotron E2B and Cosmos3-Edge INT4.
The responses, tool results, camera images and telemetry come from that session.

- `hil-dashboard.gif`: a continuous 48-second demonstration showing a vision
  question in Perspective, a fresh vision question in Robot POV, and a
  20-degree right turn in Perspective. Tool activity is expanded for each
  request. The preview is 896 × 504 at 5 fps and preserves elapsed time.
- `hil-outside-pov.png`: the outside camera and expanded tool activity after
  the first vision question.
- `hil-robot-pov.png`: Robot POV with the vision model response and actual
  `inspect_scene` call visible.

The capture preserves the application's actual responses and rendered frames.
Lossless browser frames were captured at 1920 × 1080 before creating the smaller
GIF preview. No added audio, transitions or speed changes were applied. All three
requests completed; the turn result records 18.7 degrees and a verified stop.
The final seconds retain the completed action so its tool details can be read.
The display-camera switch does not change the camera used by Hermes.

The scene uses the project-owned `sim/data/office_cafe.usdz` and the public
Isaac Lab MicroDuck asset identified in the [asset manifest](../sim/data/README.md).
The recorded scene does not reference the historical ArchVis/Willow/Chair_Array
assets. These files contain rendered output, not source USD assets, textures,
model weights or runtime binaries. Refer to the
[Isaac Sim output guidance](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html)
and retain the underlying materials' terms for any separate redistribution.

The Jetson illustration visible in the dashboard comes from Jetson AI Lab under
MIT; its source and attribution are preserved in [NOTICE](../NOTICE) and the
[original image license record](../static/images/jetson-orin-nano.png.license).
Adjacent `.license` files record the capture and illustration licensing. They
do not relicense the underlying robot or scene assets.
