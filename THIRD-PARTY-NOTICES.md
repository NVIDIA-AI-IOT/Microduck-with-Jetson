# Third-party software, models, and assets

Original NVIDIA application code is licensed under [Apache-2.0](LICENSE).
Third-party material retains its own terms. This inventory distinguishes the
tracked source from downloads made by setup scripts and optional profiles.
The root [NOTICE](NOTICE) preserves attribution for copied material.

This is a direct-component inventory, not a complete installed-environment or
container SBOM. Versions below describe source pins and constraints, not an
assertion about every installation. Capture resolved versions, transitive
dependencies and artifact notices using [release evidence](docs/release-evidence.md).

## Material present in this source repository

| Material | Origin and scope | Terms and attribution |
| --- | --- | --- |
| Jetson header illustration | `static/images/jetson-orin-nano.png`, unchanged from [Jetson AI Lab at cdf7aff9](https://github.com/NVIDIA-AI-IOT/jetson-ai-lab/blob/cdf7aff9fd343db6ac26f4a0c337c276be92f677/public/images/hero/isometric_jon-devkit.png). | MIT; Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. The original notice is preserved in the adjacent `.license` file and [NOTICE](NOTICE), and the upstream license text in [LICENSES/MIT.txt](LICENSES/MIT.txt). |
| `sim/pollen/mediad-local-signalling.patch` | Pollen source context from [56424efe58b7de40efcf3b2d3a5cd169ee83a182](https://github.com/pollen-robotics/microduck/tree/56424efe58b7de40efcf3b2d3a5cd169ee83a182); NVIDIA changes configure the local signalling URI. The installed runtime uses a newer revision listed below. | Apache-2.0; Pollen Robotics contributors and NVIDIA CORPORATION & AFFILIATES. Attribution is retained in the adjacent `.license` file and [NOTICE](NOTICE); license text in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). |
| `sim/pollen/follow-optional-duck.patch` | Pollen source context from [65d691407d802aa4b2725310d7a79003706d5ccd](https://github.com/pollen-robotics/microduck/tree/65d691407d802aa4b2725310d7a79003706d5ccd); NVIDIA changes make `duck_veto = 0` disable the optional duck detector in a person-follow subscription. | Apache-2.0; upstream Pollen Robotics contributors and NVIDIA modifications are identified by the adjacent `.license` file and [NOTICE](NOTICE). |
| DCO text in `CONTRIBUTING.md` | [Developer Certificate of Origin 1.1](https://developercertificate.org/), reproduced unchanged. | Copyright (C) 2004, 2006 The Linux Foundation and its contributors. Verbatim-copy permission is preserved in [LICENSES/LicenseRef-DCO-1.1-Document.txt](LICENSES/LicenseRef-DCO-1.1-Document.txt). This document permission is not the software license. |
| Office scene, textures and generated labels | `sim/data/office_cafe.usdz`, `Start.png`, `CafeSign.png`; ownership confirmation is recorded in [source licensing](docs/licensing.md#confirmed-attribution). | NVIDIA/Apache-2.0 attribution in `REUSE.toml`. This attribution does not extend to separately downloaded robot or scene assets. |
| Robot articulation adapter | `sim/isaac/robot_articulation.py` retains its adaptation description. | Maintainer-confirmed NVIDIA/Apache-2.0 attribution; see [source licensing](docs/licensing.md#confirmed-attribution). |

The historical TUM RGB-D video is not part of the current tracked source tree.
Its attribution and a link to the CC-BY-4.0 license remain in [NOTICE](NOTICE).
No current file is assigned CC-BY-4.0, so its unused license text is not included
in `LICENSES/`. Publishing historical commits or archived media requires
reviewing their actual contents and original notices separately.

## Software retrieved for the HIL setup

The source pins below come from [Jetson setup](scripts/setup_jetson.sh),
[workstation setup](scripts/setup_workstation.sh), [requirements](requirements.txt),
and the [simulation runtime Dockerfile](sim/pollen/Dockerfile).

| Component | Selection | License evidence and scope |
| --- | --- | --- |
| Hermes Agent | `bf0203a794a07aac3ff764972ab9087baa4e4f4e`; `uv sync --frozen --no-dev --no-default-groups` | [MIT, Copyright (c) 2025 Nous Research](https://github.com/NousResearch/hermes-agent/blob/bf0203a794a07aac3ff764972ab9087baa4e4f4e/LICENSE). Its selected Python dependency closure and any additional assets keep separate terms. |
| llama.cpp | Vulkan ARM64 binary release `b12556` | [MIT, Copyright (c) 2023-2026 The ggml authors](https://github.com/ggml-org/llama.cpp/blob/b12556/LICENSE). Record the downloaded archive hash and preserve its bundled third-party notices for any binary redistribution. |
| TensorRT Edge-LLM | `0.12.1`, source `e8a6f4b8a5f220d283e436429878396778da2239`; isolated Jetson serving environment | [Apache-2.0 source license](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/e8a6f4b8a5f220d283e436429878396778da2239/LICENSE). Preserve the selected wheel's bundled notices and inventory its native/transitive dependencies separately. |
| TensorRT and CUDA | Jetson platform TensorRT `10.16.2.10-1+cuda13.2`; CUDA 13.2; CUDA Python `13.2.0` | Installed separately from the Jetson package repository/runtime environment. Retain package-specific NVIDIA licenses and notices; the Edge-LLM Apache source license does not relicense the TensorRT/CUDA binary stack. No binaries or engines are included in this source tree. |
| Cosmos quantization tools | Workstation-only ModelOpt `0.45.0`, Transformers `5.16.1`, PyTorch `2.13.0`; resolved versions recorded with the prepared checkpoint | [ModelOpt Apache-2.0](https://github.com/NVIDIA/Model-Optimizer/blob/0.45.0/LICENSE) and [Transformers Apache-2.0](https://github.com/huggingface/transformers/blob/v5.16.1/LICENSE). PyTorch, its CUDA dependencies and all other selected packages retain their own notices. These build environments are not distributed by this repository. |
| Pollen Microduck services | `65d691407d802aa4b2725310d7a79003706d5ccd`; `robotd`, `tofd`, `configd`, `mediad` | [Apache-2.0](https://github.com/pollen-robotics/microduck/blob/65d691407d802aa4b2725310d7a79003706d5ccd/LICENSE). Built from the pinned source and Cargo lockfile with the local signalling and optional-duck patches above. Preserve upstream component notices; the root license is not a transitive license inventory. |
| GStreamer Rust WebRTC plugin | `6302bea23b53e6461c104f9543df887a63b2d6ec`; `gst-plugin-webrtc` | The [component manifest](https://github.com/GStreamer/gst-plugins-rs/blob/6302bea23b53e6461c104f9543df887a63b2d6ec/net/webrtc/Cargo.toml) declares **MPL-2.0**, with authors Mathieu Duponchelle and Thibault Saunier. Do not infer this component's license from a different GStreamer plugin. Its use/distribution requires the applicable review. |
| GStreamer, PyGObject, libnice and codec packages | Ubuntu-selected packages in `setup_jetson.sh`; documented camera platform uses GStreamer 1.24.2 | GStreamer core's [1.24.2 license](https://github.com/GStreamer/gstreamer/blob/1.24.2/subprojects/gstreamer/COPYING) is LGPL-2.1; individual plugins/libraries have their own terms. Setup includes base/good/bad/ugly, libav and WebRTC-related packages, and explicitly checks `x264enc`. Capture exact package versions, component licenses and codec build options, including GPL dependencies such as libx264. No permissive-only or codec-clearance claim is made. |
| Optional observer recording | `sim/isaac/camera_streams.py` invokes the installed FFmpeg executable with `libx264` | This is a separate executable in the simulator environment. Capture that executable's version, `-buildconf`, `-L`, package notices and corresponding source when distributing it. [FFmpeg's licensing guidance](https://ffmpeg.org/legal.html) identifies libx264 as GPL and explains that enabling GPL components changes the FFmpeg build's terms; do not describe every FFmpeg build as LGPL. |
| ONNX Runtime | `1.32.0` | [MIT, Copyright (c) Microsoft Corporation](https://github.com/microsoft/onnxruntime/blob/v1.32.0/LICENSE), plus the selected wheel's third-party notices. |
| Playwright Python | `1.65.2` | [Apache-2.0](https://github.com/microsoft/playwright-python/blob/v1.65.2/LICENSE). Setup separately installs Chromium headless shell and its OS dependencies; record that browser build and retain its notices independently. |
| OpenCV Python headless | `4.13.0.92` | The [Python packaging project is MIT](https://github.com/opencv/opencv-python/blob/e67bb4408050cc0322a4f18691d1f1de782922d1/LICENSE.txt), Copyright (c) Olli-Pekka Heinisuo; OpenCV 4.x code has Apache-2.0 terms. Preserve the exact wheel's license and third-party files, including any bundled native libraries. The packaging-license reference is not a claim that this commit built the selected wheel. |
| Pillow | `>=10.2,<12` | The [10.2.0 license](https://github.com/python-pillow/Pillow/blob/10.2.0/LICENSE) preserves PIL/Pillow permissions and copyrights for Secret Labs AB, Fredrik Lundh, Jeffrey A. Clark (Alex), and contributors. Capture the actual installed version and its full license; the permitted range does not select one artifact. Do not describe these custom PIL terms as MIT. |
| NumPy | Jetson `>=1.20`; workstation unpinned | [BSD-3-Clause reference at 1.20.0](https://github.com/numpy/numpy/blob/v1.20.0/LICENSE.txt); selected wheels also have bundled-library notices. Record the actual version and wheel notices on both hosts. |
| OpenUSD / `usd-core` | Workstation package unpinned; Isaac Sim supplies its own USD libraries | Record the selected package version and [OpenUSD license](https://github.com/PixarAnimationStudios/OpenUSD/blob/dev/LICENSE.txt). The upstream license differs from Apache-2.0; do not relabel it as plain Apache. Review the actual selected version rather than assuming the current upstream license covers every build. |
| Isaac Sim and NVIDIA Warp | `nvcr.io/nvidia/isaac-sim:6.2.0`; simulation imports Warp and USD from that environment | [Isaac Sim additional software/materials terms](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/) and image-specific component notices apply. Capture the image digest and the bundled Warp/USD versions. A source repository license does not grant redistribution rights to the image. |
| Build and development tools | Ubuntu build tools, Rust stable/rustup, uv; `reuse==6.3.0`, pytest and Node for local development/tests | Record actual tool versions with build evidence. Tools that are only used to build/test are distinct from runtime components or code they inject. No build tools or installed environments are bundled in this source tree. |

The retained Rust source archives are scoped to the selected Pollen services and
WebRTC plugin and their locked dependencies. They preserve upstream notices,
original manifest/lockfile provenance and the source-packaging changes described
in the [source-bundle reference](sim/pollen/source-bundles.md). Earlier full
GStreamer workspace archives also included the unbuilt `gst-plugin-videofx`
member's `dssim-core` dependency, declared AGPL-3.0. New packaging excludes that
unrelated member and dependency; it does not remove license text from retained
code or change any component's terms. Rebuild and scan the actual image before
making a claim about its contents.

The MPL plugin, LGPL/GPL media components, custom licenses and unknown component terms
need review under the intended distribution. Installing a component separately
does not establish compatibility or waive review. Source-only distribution and
distribution of a built runtime have different notice/source obligations.

## Models retrieved for HIL

These files are downloaded outside version control. The active HIL profile is
[`jetson-hil`](config/models/jetson-hil.json); model names in other profiles or
historical notes do not establish terms for these files.

| Model | Exact source | Terms / provenance |
| --- | --- | --- |
| Nemotron 3.5 Bolt E2B Q4_K_M | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB` at `2d9e14bfc11f514814d65fd3c1f7126ded6cc524` | The [pinned model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/blob/2d9e14bfc11f514814d65fd3c1f7126ded6cc524/README.md) declares **OpenMDW-1.1** and identifies the Gemma 4 base under Apache-2.0. Preserve applicable upstream model notices and provenance for any model bundle. |
| Cosmos3-Edge, locally quantized to INT4 AWQ | `nvidia/Cosmos3-Edge` at `09e9b1216e26fbd0e7e3e8472b0b5e5953335c81` | The [pinned NVIDIA card](https://huggingface.co/nvidia/Cosmos3-Edge/blob/09e9b1216e26fbd0e7e3e8472b0b5e5953335c81/README.md) declares **OpenMDW-1.1**. The [preparation workflow](docs/cosmos3-edge.md) verifies the source weights, preserves upstream notices, records calibration/tool versions and checksums, and identifies the quantization and checkpoint-layout modifications. Downloaded weights and hardware-specific TensorRT engines remain outside this source-only release. |
| AWQ calibration data | `lmms-lab/MMMU` at `364f2e2eb107b36e07ff4c5a15f5947a759cef47`, validation samples; selected sample identities recorded by preparation | The [pinned mirror card](https://huggingface.co/datasets/lmms-lab/MMMU/blob/364f2e2eb107b36e07ff4c5a15f5947a759cef47/README.md) does not declare license terms. Preparation retains that card and records sample identities/hashes; it does not include calibration samples in the source repository or prepared checkpoint. Establish the applicable dataset rights when reviewing distribution of a derived model bundle; do not infer them from the quantization tool license. |

The installer verifies the Nemotron download below. Cosmos preparation records and
checks all source and output hashes in `microduck-cosmos3.json`; Jetson validates
that manifest before building or serving the model.

| File | SHA-256 |
| --- | --- |
| `Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf` | `ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014` |

Older HIL installations downloaded `apolo13x/Cosmos-Reason2-2B-GGUF` at
`6efd567dd99d4cf9d54cc80ea38e878ae25700dc`. Those retained caches remain subject
to their [NVIDIA Open Model License declaration](https://huggingface.co/apolo13x/Cosmos-Reason2-2B-GGUF/blob/6efd567dd99d4cf9d54cc80ea38e878ae25700dc/README.md).
The current setup no longer downloads or serves them; changing the model does
not alter the terms of files already installed on a device.

## Simulation policies, detector models and scene assets

| Material | Selection / identity | Terms / review scope |
| --- | --- | --- |
| Pollen walking/movement policies | `pollen-robotics/microduck-policies` at `236d1835b03ac7b45d962efbf2fe3a6940206112` (the reviewed `v10` revision); immutable download URLs and per-file hashes in [assets.json](sim/data/assets.json) | The [pinned model card](https://huggingface.co/pollen-robotics/microduck-policies/blob/236d1835b03ac7b45d962efbf2fe3a6940206112/README.md) declares **Apache-2.0**. All ten manifest entries match this revision. Policies are downloaded separately and are not included in this source release; preserve applicable upstream notices for any policy redistribution. |
| Person detector: SSD-MobileNetV1-12 | ONNX Model Zoo [source revision `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/object_detection_segmentation/ssd-mobilenetv1/README.md), official [model mirror revision `019281f3fcb151a90e491f3b2f0273f9f31bd6be`](https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12/tree/019281f3fcb151a90e491f3b2f0273f9f31bd6be); original SHA-256 `b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058` | The model-specific README declares **MIT**; the official mirror metadata and repository license declare **Apache-2.0**. The model cards identify the TensorFlow SSD checkpoint, COCO training data, conversion source and contributors. [Preparation](scripts/models/prepare_person_detector.py) preserves both exact cards, the upstream Apache license and a clearly identified MIT license template; it records this metadata discrepancy without assigning invented ownership. NVIDIA's adapter changes input/output nodes, not learned weights. Retain the generated provenance, modification notice and license evidence with the model; confirm the applicable upstream terms for redistribution. |
| Historical/custom duck detector | [9b24ae0589c97b43611dfd97247a2fcbec9c8bae](https://huggingface.co/pollen-robotics/microduck-duck-detector/blob/9b24ae0589c97b43611dfd97247a2fcbec9c8bae/README.md); `duck_detect.onnx`; SHA-256 `ffc95dd1c4faa19e3330bf0782c0784e883b9bc81eff97d5b5eefd021ef74933` | The pinned card declares Apache-2.0, identifies the Pollen training dataset and references Ultralytics. The default image no longer downloads this model. Its declared license does not resolve all upstream model/dataset rights; keep that provenance review for an installation or artifact that includes it. |
| Historical/custom Pollen person detector | [972ea1b4f539ac953719e290fb2b6876e4a49a0c](https://huggingface.co/pollen-robotics/microduck-person-detector/blob/972ea1b4f539ac953719e290fb2b6876e4a49a0c/README.md); `person_detect.onnx`; SHA-256 `d283904872a05b7b05c7dc9af8e4bd9f7f6668e29778487b487e19295f3a177b` | The pinned card declares **AGPL-3.0** and identifies an adapted Ultralytics COCO-pretrained `yolo11n`. This model is no longer fetched by the Dockerfile or documented setup commands. Existing installations/custom mounts keep these terms; do not relabel them as Apache or SSD-MobileNet. |
| Isaac Lab MicroDuck robot and SimReady tray | Public Isaac 6.2 asset URLs and individual hashes in [assets.json](sim/data/assets.json) | Preserve applicable NVIDIA/upstream asset terms and establish rights for the actual distribution. Public download access and checksums are not redistribution grants. |
| ArchVis Willow/Chair_Array cache assets | Restrictions retained in the [asset guide](sim/data/README.md#asset-terms) | Terms remain unverified; local/private preview only. Do not add these caches or dependent media to a public release without the applicable rights review. |

The default Pollen image contains no detector weights. It retains source archives
for its compiled Pollen and WebRTC components, while still installing the media
dependencies listed above. Review the complete image and any attached models
under their actual terms. Installing or mounting weights separately does not
remove their license terms. The [detector guide](docs/detectors.md) documents
the replacement; [release evidence](docs/release-evidence.md#detector-packaging)
describes the artifact review and remaining source-delivery requirements.

Additional model profiles include Qwen, Nemotron E4B, Cosmos3-Edge, vLLM and
TensorRT-related workflows. They are described in [model profiles](docs/model-profiles.md)
and use their own software/model terms. Inventory any optional profile included
in an actual runtime/model distribution separately.

## Release evidence still required

Before publishing an artifact, retain its exact source revision, selected
profile, dependency closure, license/notice copies, provenance and applicable
review decisions. Do not mark the release approved because this inventory or
an SPDX scan exists. The [release evidence guide](docs/release-evidence.md)
lists the source, runtime, model and asset evidence to retain.
