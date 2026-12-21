<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Office café assets

The HIL setup uses the bundled office café scene, the public Isaac Lab
MicroDuck walking robot, a SimReady red tray, and Pollen walking policies.
The workstation setup script prepares these assets; the HIL launcher
transfers the walking policies to Jetson during connection.

The checked-in [asset manifest](assets.json) records source locations, pinned
revisions, destination paths, and SHA-256 checksums. The asset downloader
prepares a local cache that the Isaac body reuses.

## Prepare the assets

The [workstation setup script](../../scripts/setup_workstation.sh)
prepares the Python environment and runs asset preparation automatically. For
manual asset maintenance, use the environment created by that script. It
provides NumPy and `usd-core`.

Run from the repository root on the **workstation**:

```sh
.venv/bin/python sim/fetch_assets.py
```

The command downloads the files listed in the manifest, checks their hashes,
and composes the local scene. A successful run prints two resolved paths:

```text
ASSETS=<cache directory>
POLICIES=<cache directory>/runtime/policies/current
```

Complete this step before downloading the model stack or starting the
simulator. The HIL launcher then copies the verified walking policies to Jetson;
the robot and scene files remain on the workstation.

The manifest uses public HTTPS downloads. A permission or missing-file
error means asset preparation has not completed; check the reported URL and
your network access before continuing with HIL.

## Files and cache

| File or directory | Purpose |
| --- | --- |
| `assets.json` | Source manifest for robot USD layers, scene dependencies, and policies |
| `cafe_layout.usda` | Floor props and materials composed with the office scene; original compact café geometry is retained as source |
| `office_cafe.usdz` | Packaged office room, bowl, and textures |
| `Start.png`, `CafeSign.png` | Labels generated for the café example |
| Cached `microduck_allcollisions_backlash.usd` | Public Isaac Lab robot articulation |
| Cached `runtime/policies/current/` | Pinned Pollen walking policies |

The default cache is under `~/.cache/microduck/native-cafe/`, or beneath
`XDG_CACHE_HOME` when that variable is set. A versioned subdirectory separates
asset manifests and scene-generation changes. Rerunning the command reuses
files whose checksums match; downloading the files again is unnecessary for
an unchanged installation.

The setup guides use this default cache. The standalone downloader also
accepts `--cache-dir` to choose a different cache root and
`--print-path assets` or `--print-path policies` to print
one resolved path. Those options still prepare and verify the asset set.

## Troubleshooting

| Result | Next step |
| --- | --- |
| Permission or authentication error | Check access to the source identified in the manifest; a partial cache is not a complete installation |
| Source file is missing | Verify the repository revision and manifest match the asset set being used; report the failing source and revision |
| Checksum mismatch | Retry the download from the pinned source and investigate the mismatch; do not replace the expected checksum with an unverified file |
| `pxr` cannot be imported | Use the workstation `.venv` with `usd-core` installed as described in the setup guide |

The downloader reports progress on standard error and prints the resolved
paths only after preparation succeeds. The Isaac body uses this same
preparation path, so launching again does not bypass a failed download.

## Asset terms

Downloaded USD layers, meshes, textures, robot models, and policies retain
their upstream terms. Source locations and checksums identify the files;
they do not grant redistribution rights.

ArchVis Willow/Chair_Array terms remain unverified: local/private preview
only. Do not redistribute those cached assets or asset-dependent media.
Repository-authored files retain their recorded notices; see the
[licensing guide](../../docs/licensing.md) for attribution metadata.
