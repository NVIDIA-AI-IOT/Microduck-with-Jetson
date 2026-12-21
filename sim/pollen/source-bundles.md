<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source accompanying the Pollen runtime image

Newly built images retain this directory at `/usr/share/microduck/source`.
It contains the Dockerfile, source packaging helper, Pollen revision, attributed
local signalling and optional duck-veto patches, and archives for the selected
Pollen services and GStreamer Rust WebRTC plugin. `SHA256SUMS` identifies the
archives.

Each archive contains:

- `source/`: the selected packages, their local dependencies and shared workspace
  files, including the application patches and original notices. Its effective
  `Cargo.lock` and `vendor/` contain the retained dependency sources, licenses,
  notices and checksum metadata.
- `local.patch`: application changes to the pinned upstream revision.
- `original-Cargo.toml` and `original-Cargo.lock`: the workspace manifest and
  lockfile before source packaging, retained as provenance.
- `packaging.patch`: the workspace manifest and lockfile changes made to scope
  the archive. These changes do not alter the selected package manifests.
- `source-dependencies.json`: the retained Cargo package inventory and declared
  licenses. This describes source in the archive, not just compiled crates.
- `build-info.json`: the source revision, selected packages, retained and removed
  workspace members, original and effective lockfile hashes, build arguments,
  and exact compiler/Cargo versions.
- `upstream-cargo-config.toml` and `vendor-config.toml`: the original workspace
  configuration and the generated dependency source configuration. The source
  snapshot's `.cargo/config.toml` combines these to use the retained dependencies.

Packaging starts from the explicit packages in the recorded build command and
follows their locked dependencies. This is conservative: it retains optional,
development and other-platform dependencies in that graph, even when the
recorded build does not compile them. Unrelated workspace members and their
sources are excluded before vendoring. For WebRTC this excludes the unbuilt
`gst-plugin-videofx` member and its `dssim-core` dependency, whose manifest declares
AGPL-3.0. Earlier full-workspace source archives included that dependency.

Every package in the effective lockfile must keep its original version, source
and checksum. Packaging stops if the scoped workspace resolves an unexpected package
or a retained package declares AGPL; it does not remove needed source or license
notices to make a check pass. Upstream licenses remain intact. The original
manifest and lockfile may still name excluded packages as historical provenance;
those metadata entries do not include their source payloads.

Packaging also refuses nonignored untracked files rather than silently omitting
new source inputs. Add intentional new source files to the Git index before
packaging; only generated build artifacts and unrelated local files should be
ignored. Cargo dependency resolution is checked offline against the effective
lockfile and vendored sources.

To inspect or rebuild a component, verify `SHA256SUMS`, extract its archive, and
enter its `source/` directory. Provide the recorded Rust toolchain and the native
development packages in the Dockerfile, then run `offline_rebuild_argv` from that
component's `build-info.json`. Release validation must also run this build with a
fresh target directory and no access to Cargo's downloaded dependency caches.
An offline metadata check alone does not prove that all build inputs are present.
Native build scripts may have additional system/tool requirements; this is not
a claim of a bit-identical build or an entirely self-contained operating system.

The Apache notice on this document applies only to this document. Upstream
sources keep their own licenses, including MPL-2.0 for the WebRTC plugin. Retain
these archives and their notices with the distributed image, and provide
recipients access to the covered source under its original terms.

These archives do **not** include the source for Ubuntu packages, their native
libraries/codecs, the toolchain, models, ONNX Runtime mounted from the host, or
other externally supplied files. Capture their exact versions, applicable
licenses and required corresponding-source delivery separately. Source retention
does not establish full image compliance or replace the release review.
