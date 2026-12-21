# Preparing release evidence

This guide covers source publication and separately built/downloaded artifacts.
It does not record approval. Keep private review decisions, credentials, scan
reports and environment inventories outside the publishable repository.

## Define the artifact

The source candidate is the tracked repository: application code, HIL/simulation
integration, operating skills, tests, documentation, the Pollen patch and the
committed scene/labels. Installed environments, models, caches and container
layers are separate artifacts. A Dockerfile in the source is not an approval
to distribute the image it builds.

Record the final source commit and intended public repository. Choose between a
source snapshot and audited Git history. If publishing history, review removed
assets, prior notices, secrets and nonpublic material as well as current files.

## Capture versions on the actual supported hosts

Use an existing supported installation. Do not invent a lockfile from an
unrelated workstation or install newer packages solely to generate evidence.
Choose a private output directory outside the checkout. For each Python
environment, run its interpreter with these read-only package queries:

```sh
"$runtime_python" -m pip inspect --local > "$evidence_dir/python-inspect.json"
"$runtime_python" -m pip list --format=json > "$evidence_dir/python-packages.json"
```

Use a distinct output directory for each environment. Capture Jetson application
and Hermes environments, workstation scene tools and the actual simulator
environment. The HIL setup selects Hermes through its pinned `uv.lock`; retain
that lockfile and the exact selected environment rather than treating all optional
Hermes extras as installed. Inspect transitive metadata and preserve the license
files/notices from the actual selected wheels and libraries.

For each Ubuntu host/image, retain the package-version list and applicable
package copyright files:

```sh
dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' > "$evidence_dir/os-packages.tsv"
```

Also record pinned Pollen/GStreamer source commits, their Cargo lockfiles,
compiler/build options, and the actual llama.cpp archive hash. For an image,
record its digest, base-image digests, resolved OS/Python/Rust components and
the final artifact hash; review all inherited layers. A source pin or package
list alone is not a complete SBOM or rights assessment.

## Collect image notices and source evidence

New Pollen builds retain source for the selected Pollen services and Rust WebRTC
plugin, their local and vendored Cargo dependencies, original notices, application
patches, lockfiles and build metadata under `/usr/share/microduck/source`. The
[source-bundle reference](../sim/pollen/source-bundles.md) describes the selected
workspace members, original and effective lockfiles, packaging changes and
offline rebuild command. Dependency identities and checksums are checked against
the original lockfile; retained notices are not rewritten. Archive hashes are
recorded in `SHA256SUMS`.

The archives conservatively retain optional, development and platform-specific
dependencies of the selected components, so they are not a minimal inventory of
compiled crates. Unrelated workspace members are excluded. This removes the
unbuilt `gst-plugin-videofx` and its AGPL-declared `dssim-core` source from the
WebRTC bundle. Earlier full-workspace archives included it and require a rebuild;
changing source packaging does not change existing images.

For each release candidate, build from the extracted archives with the recorded
arguments and toolchain, an empty target directory, and no Cargo dependency cache
or network access. Record that result separately from the offline metadata check.
Scan the actual image layers and recursively inspect embedded source archives,
including package license declarations and license texts. A scan that only checks
installed binary packages or detector weights misses bundled source.

For a built candidate from this checkout, collect evidence into a new private
directory outside the repository:

```sh
evidence_dir=$(mktemp -d /tmp/microduck-release.XXXXXX)
image=$(python3 -c 'from sim.launch import POLLEN_IMAGE; print(POLLEN_IMAGE)')
python3 scripts/collect_image_evidence.py "$image" --output "$evidence_dir/pollen-image"
```

The image must already exist in the selected local Docker daemon. The collector
does not pull or build it. It records the immutable image ID and available
registry digests, installed binary/source package versions, packaged notices,
GStreamer plugin details, optional FFmpeg build/license information, and retained
Rust source bundles with checksum verification. Its temporary inspection
containers have no network, host mounts or service entrypoint; the root
filesystem is read-only. It does not inspect or stop running HIL sessions.

Read `report.json` and the recorded diagnostics. A nonzero exit means a collection
step or checksum check failed. Missing optional tools or source bundles are
recorded as gaps, including for older images. Even a successful collection is
explicitly **incomplete evidence**, not an approval. In particular:

- Match the actual distributed image/archive to this evidence and review all
  inherited layers and externally supplied runtimes/models.
- Provide the required exact Ubuntu/native-library/codec sources, modifications,
  notices and source-access instructions using the applicable license's delivery
  method. Package names and copyright files alone are not corresponding source.
- Preserve applicable LGPL replacement/relinking and reverse-engineering rights.
  Dynamic linking alone does not settle these obligations.
- Check codec dependencies individually. Setup requires `x264enc`; optional
  observer recording invokes FFmpeg with `libx264` in the simulator environment.
  Inspect that environment separately and retain its actual build configuration;
  do not describe the entire media stack as LGPL-only.

## Detector packaging

The default [Pollen Dockerfile](../sim/pollen/Dockerfile) fetches neither person
nor duck weights. The documented [person-detector preparation](detectors.md)
uses SSD-MobileNetV1 from the official ONNX Model Zoo with pinned input/output
hashes. It keeps the upstream model cards/license declarations, conversion
details, tool versions and modification notice with the prepared model.
The original model's documentation says MIT while the official mirror metadata
says Apache-2.0; both declarations are preserved for review. The replacement
does not rely on Ultralytics weights or relicense the former AGPL model.

Workstation launches explicitly mount `DUCK_PERSON_DETECTOR` and/or
`DUCK_DUCK_DETECTOR`; Jetson installs a complete selected bundle separately.
Neither route waives model terms. Review exact model/provenance evidence and
retain the applicable notices with any redistribution. The generic mount can
still accept a legacy/custom model: old AGPL weights keep their AGPL obligations,
and the historical duck model still needs its upstream provenance assessment.

Rebuild the Pollen image from the changed Dockerfile. The launcher selects a
new image tag when the recipe changes; older built images may still contain
legacy weights and lack source bundles. Review the actual image layers and any attached model
bundle rather than treating this source change as a cleanup of existing images.

## Disclose the actual application

- The project contains NVIDIA-authored application code and the attributed
  Pollen patch. It interacts with Hermes, local model servers, Pollen services,
  Isaac Sim, Python/native libraries and downloaded assets. Separately installed
  dependencies still interact with the application.
- Record the model profile and VLM endpoint actually selected for the release.
  The optional `jetson-hil` profile uses Nemotron E2B and Cosmos3-Edge INT4 AWQ,
  with revisions, model terms and hashes recorded in
  [third-party notices](../THIRD-PARTY-NOTICES.md). For this profile, capture the
  Cosmos calibration/conversion manifest, TensorRT Edge-LLM version,
  device-built engine hashes and installed TensorRT/CUDA notices as separate
  runtime/model evidence. Older Qwen/native-Cosmos workflows remain optional profiles.
- Cryptographic functionality includes integrity checks, secure random tokens,
  constant-time token comparisons and upstream transport security, as detailed
  [below](#cryptographic-functionality).
- Camera frames pass through GStreamer/WebRTC decoding. Setup includes codec
  plugin packages; record selected codecs, native libraries and build flags.
  Do not answer that codecs are absent because NVIDIA did not implement them.

## Cryptographic functionality

The NVIDIA-authored application uses Python's standard-library cryptographic
primitives for the following purposes:

| Function | Use and source |
| --- | --- |
| SHA-256 hashing | Download integrity and artifact identification in [asset preparation](../sim/fetch_assets.py), [model downloads](../scripts/models/model_assets.py) and [Jetson setup](../scripts/setup_jetson.sh); camera-frame hashes in the [dashboard](../duck_app/dashboard/app.py). |
| Secure random tokens | `secrets.token_urlsafe(32)` creates dashboard request tokens and scene-viewer access tokens in the [dashboard](../duck_app/dashboard/app.py), [scene viewer](../sim/isaac/scene_viewer.py) and [HIL launcher](../scripts/jetson_hil.py). |
| Constant-time token comparisons | `secrets.compare_digest` validates the dashboard's `X-Duck-Token` header and scene-viewer access tokens in the [dashboard HTTP handler](../duck_app/dashboard/http.py) and [scene viewer](../sim/isaac/scene_viewer.py). |

Dashboard POST requests also check the request host and browser origin. The
scene viewer requires its access token. Preserve these controls; do not disable
authentication or browser request protection to simplify a release review.

Upstream libraries and tools provide HTTPS/TLS for downloads, WebRTC transport
security for media, and SSH for remote launch, forwarding and file transfer.
The [HIL launcher](../scripts/jetson_hil.py) and
[remote preparation helper](../scripts/hil_remote.py) invoke SSH/rsync rather
than implementing those protocols themselves.

The complete project must not be described as "hashing only." This inventory
documents technical functionality, not an export-control classification. Retain
the applicable Export Compliance outcome with the private release evidence.

## Evidence checklist

| Item | Evidence or decision needed |
| --- | --- |
| Software license review | Review the retained MPL-2.0 plugin source bundle, LGPL/GPL native media components, PIL/custom terms and actual distribution. Complete package/source delivery and applicable relinking obligations; the collector deliberately reports these as gaps. |
| Following detectors | Review the replacement SSD-MobileNet bundle's exact upstream MIT/Apache declarations, model/data provenance and conversion evidence. Default images contain no detector weights. Any historical Pollen person/duck weights in older installations or custom artifacts keep their original terms and review requirements. |
| Models and policies | Retain actual model/license cards, conversion provenance and review decisions for Nemotron E2B, Cosmos3-Edge/AWQ calibration and conversion, Pollen policies/detectors and optional profiles. The walking-policy revision and declared Apache-2.0 license are pinned in [third-party notices](../THIRD-PARTY-NOTICES.md#simulation-policies-detector-models-and-scene-assets); retain that evidence for the exact policy set. |
| Simulation assets | Confirm applicable robot/SimReady asset terms. Retain the recorded ownership evidence for the bundled scene. Restricted ArchVis caches and dependent media remain outside a public release until rights are established. |
| Documentation and skill prose | Retain the contributors' provenance confirmation for project-authored guides, prompts and `SKILL.md` files. The verbatim DCO text has separate attribution and copying permission. Identify and preserve the terms of any new copied/adapted third-party prose; SPDX headers alone do not establish those rights. |
| Export Compliance | Retain the applicable review outcome and its reference with private release evidence. A source license check does not establish an export classification or complete this review. |
| Security and release scope | Retain scans for the exact final source/artifact, and history if published. Record the final commit and the exact source, binary, model or image artifacts intended for distribution. |

The normal contribution path uses [DCO sign-off](../CONTRIBUTING.md). Before
release, re-run source license/header and metadata checks on the final commit,
verify downloaded artifact hashes, and retain the remaining reviews separately.
Passing source metadata checks does not clear a model bundle, built image or
installed runtime.
