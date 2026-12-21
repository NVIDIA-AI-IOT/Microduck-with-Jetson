<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Optional following detectors

Driving, camera streaming and scene descriptions from the configured vision
model work without these detectors. Native person/duck following additionally needs a compatible
ONNX detector on the computer running Pollen. The default Pollen container and
normal Jetson setup install no detector weights. The current dashboard provider
does not expose agent-driven following or approach; this page is for native
Pollen detector preparation and experiments.

## Prepare the person detector

The supported preparation path uses **SSD-MobileNetV1-12** from the official
ONNX Model Zoo, replacing the previous Ultralytics-derived Pollen person model.
The [model-specific documentation](https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1)
declares MIT and identifies the TensorFlow checkpoint and conversion source.
The official model mirror's metadata and the ONNX repository license declare
Apache-2.0. The preparation helper preserves both declarations and records the
difference for release review; it does not invent a copyright notice or silently
choose one license. The repository's Apache license does not replace the upstream
notices. Exact revisions and hashes are in [third-party notices](../THIRD-PARTY-NOTICES.md#simulation-policies-detector-models-and-scene-assets).

From the repository root on either host, create a separate conversion
environment. This keeps its tool versions separate from the application's
pinned ONNX Runtime:

```sh
python3 -m venv data/detector-tools
detector_python=data/detector-tools/bin/python
"$detector_python" -m pip install -r scripts/models/requirements-person-detector.txt
"$detector_python" scripts/models/prepare_person_detector.py --output-dir data/detectors/person
```

Preparation downloads the pinned ONNX model, checks its SHA-256 and adds an ONNX
adapter. The adapter accepts Pollen's RGB input, selects COCO's person class,
and converts bounding boxes and scores to the controller's format. It does not
retrain the weights or install Ultralytics. Inference uses the existing ONNX
Runtime. Conversion dependencies are needed only when preparing the model.

Use the current Pollen image or rerun Jetson setup when upgrading an older
installation. The project applies an attributed Pollen patch and sets
`[follow] duck_veto = 0`, so person following subscribes only to the person
detector. A duck model is not required. An installation using both detectors
can explicitly enable a positive duck-veto value to retain upstream
cross-detector rejection; duck following continues to require its own model.

Keep the complete `data/detectors/person` directory with the generated
`person_detect.onnx`, including the license files and provenance record.
Do not commit the downloaded/generated weights. To check an existing bundle
without downloading or replacing anything:

```sh
"$detector_python" scripts/models/prepare_person_detector.py --output-dir data/detectors/person --check
```

## Use it on the workstation

```sh
DUCK_PERSON_DETECTOR="$PWD/data/detectors/person/person_detect.onnx" \
  .venv/bin/python sim/launch.py --follow person
```

Add `--gui` when launching from the workstation's graphical desktop. The model
is mounted read-only in the Pollen container. See the
[simulation guide](../sim/README.md#optional-person-following) for the native
Pollen launch. Installing this model does not enable a follow tool in Hermes.

## Install it for Jetson HIL

Prepare the bundle on Jetson as above, then install the complete directory.
These commands refuse to replace an existing detector. If a previous model is
installed, stop the relevant session and move that installation aside first,
retaining its original license/provenance files.

```sh
(
  set -eu
  destination=/opt/robot/detector/person/current
  if sudo test -e "$destination" || sudo test -L "$destination"; then
    printf 'An existing detector is installed at %s; preserve it before proceeding.\n' "$destination" >&2
    exit 1
  fi
  sudo install -d -m 0755 /opt/robot/detector/person
  sudo cp -R -- data/detectors/person "$destination"
  sudo chmod -R a+rX "$destination"
)
```

Then run from the **workstation**, using the same repository revision on both
hosts:

```sh
python3 scripts/jetson_hil.py jetson@JETSON_IP --follow person
```

The [HIL connection guide](../deploy/hil/README.md) explains dashboard access and
session controls. The replacement's accuracy and latency can differ from the
former model; validate following on the target Jetson and scene before reporting
equivalent HIL or physical-robot performance.

## Duck and custom detectors

Duck following still requires a separately obtained Pollen-compatible duck
model and its applicable rights/provenance review. The historical model and
its declared license are recorded in [third-party notices](../THIRD-PARTY-NOTICES.md#simulation-policies-detector-models-and-scene-assets).
For workstation launches, set `DUCK_DUCK_DETECTOR` to its absolute path and use
`--follow duck`. Both detector environment variables can be set in one session.
For native Jetson launches, the expected path is
`/opt/robot/detector/duck/current/duck_detect.onnx`; retain the accompanying
license/provenance files alongside it.

A custom file must match Pollen's preprocessing and output format; an arbitrary
ONNX detector is not interchangeable. The former Pollen person weights remain
AGPL-3.0 if reused in an older installation or custom mount. Moving them outside
a container does not change their terms. The default documentation no longer
downloads those weights. Consult [release evidence](release-evidence.md) before
redistributing a model bundle or image.
