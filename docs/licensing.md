<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source licensing

NVIDIA-authored files identified by their SPDX notices use Apache-2.0. The
complete license is in `LICENSE` and `LICENSES/Apache-2.0.txt`. Third-party
material retains its own attribution and terms; see `NOTICE`, `REUSE.toml`, and
[third-party notices](../THIRD-PARTY-NOTICES.md). The
[release evidence guide](release-evidence.md) separates source publication from
installed runtimes, containers, models and asset bundles.
Separately downloaded models, datasets, robot CAD, and scene assets retain their
own terms.

## Adding or changing files

For a new NVIDIA-authored source file, add the NVIDIA copyright notice and
Apache-2.0 SPDX identifier using that language's comment syntax. Use the file's
creation year, extending the range through later copyrightable modifications.
Preserve existing third-party notices and years.

Keep shebangs, encoding declarations, HTML doctypes, YAML frontmatter, and the
USD format marker in their required positions. JSON and binary files cannot
carry ordinary source comments. Their exact paths are annotated in `REUSE.toml`.
`SKILL.md` files carry NVIDIA copyright and Apache-2.0 SPDX information in an
HTML comment immediately after the YAML frontmatter. Keep the frontmatter and
operating instructions intact. `SOUL.md` and other annotated prompt/reference
files retain their external metadata. The Pollen source patch has an adjacent
`.license` file, leaving the patch unchanged.

Add a new file's metadata explicitly. Do not extend a wildcard annotation to
third-party or unreviewed files just to make a check pass.

## Check the metadata

REUSE validates SPDX notice coverage and the included license texts. This is a
maintainer release check, not an application deployment step. It does not
establish ownership, validate dependency licenses, or establish redistribution rights.

## Confirmed attribution

The project maintainer confirmed NVIDIA ownership and Apache-2.0 licensing for
the following bundled material. Keep the ownership record with private release
evidence; these notices do not apply to separately downloaded assets:

| File | Licensing metadata |
| --- | --- |
| `sim/isaac/robot_articulation.py` | NVIDIA/Apache-2.0 source header; its existing description of adaptation from the robotd body example is retained. |
| `sim/data/office_cafe.usdz` | NVIDIA/Apache-2.0 annotation in `REUSE.toml`, covering the packaged scene and textures. |

## Third-party material

- The TUM RGB-D recording used by the archived video lab is credited in `NOTICE`.
- `mediad-local-signalling.patch` includes Pollen source context from revision
  `56424efe58b7de40efcf3b2d3a5cd169ee83a182`, whose upstream license is Apache-2.0.
  Its metadata credits the upstream contributors and NVIDIA modifications.
- `follow-optional-duck.patch` includes Apache-2.0 Pollen source context from
  `65d691407d802aa4b2725310d7a79003706d5ccd`. Its adjacent metadata preserves
  upstream attribution and identifies NVIDIA's optional-detector changes.
- The current HIL model cards, revisions and terms are recorded in
  [third-party notices](../THIRD-PARTY-NOTICES.md#models-retrieved-for-hil).
  [Cosmos3-Edge setup](cosmos3-edge.md) documents preparation from the public
  model source, with its pinned revision and conversion provenance.
  The documentation's source notice does not change model terms.
- Downloaded dependencies, weights, CAD, and scene assets require their own
  license and release review. Existing restrictions on ArchVis assets in the
  café data README remain in force.

## References

- [REUSE specification](https://reuse.software/spec/)
- [TUM dataset license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)
- [Pinned Pollen license](https://github.com/pollen-robotics/microduck/blob/56424efe58b7de40efcf3b2d3a5cd169ee83a182/LICENSE)
