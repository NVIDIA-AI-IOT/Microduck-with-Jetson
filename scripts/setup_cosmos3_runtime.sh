#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install the serving runtime only. Checkpoint preparation and engine builds are separate.
set -euo pipefail
cosmos_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cosmos_hil=$(realpath -m -- "${HIL_HOME:-$cosmos_repo/data/jetson-runtime}")
cosmos_venv="$cosmos_hil/trtedge-venv"
cosmos_trt_deb=10.16.2.10-1+cuda13.2
cosmos_edge_version=0.12.1
cosmos_trt_packages=(libnvinfer10 libnvinfer-plugin10 libnvinfer-vc-plugin10 libnvonnxparsers10 python3-libnvinfer)

cosmos_fail() { printf 'Cosmos3 runtime setup: %s\n' "$*" >&2; exit 1; }

cosmos_usage() {
    cat <<'USAGE'
Usage: bash scripts/setup_cosmos3_runtime.sh [--check | --help]

Install TensorRT Edge-LLM 0.12.1 for Jetson Orin Nano on JetPack 7.2
(L4T R39.2, Ubuntu 24.04, CUDA 13.2, TensorRT 10.16.2.10).

  --check  Verify the existing runtime without installing or downloading.
  --help   Show this help.

Uses the matching Jetson TensorRT 10 packages and a separate Python environment
at data/jetson-runtime/trtedge-venv (HIL_HOME overrides the runtime directory).
Does not upgrade JetPack, CUDA, or drivers, download models, start services,
or build TensorRT engines. Existing incompatible runtime versions are rejected.
USAGE
}

cosmos_check_platform() {
    [[ $(uname -m) == aarch64 ]] || cosmos_fail 'Run this installer on Jetson Orin Nano (aarch64).'
    local ID VERSION_ID
    . /etc/os-release
    [[ $ID == ubuntu && $VERSION_ID == 24.04 ]] || cosmos_fail 'Ubuntu 24.04 from JetPack 7.2 is required.'
    [[ -r /etc/nv_tegra_release ]] && grep -qE '^# R39 .*REVISION: 2\.' /etc/nv_tegra_release ||
        cosmos_fail 'JetPack 7.2 (L4T R39.2) is required; install the supported Jetson OS before continuing.'
    [[ -x /usr/local/cuda/bin/nvcc ]] && /usr/local/cuda/bin/nvcc --version | grep -q 'release 13.2,' ||
        cosmos_fail 'CUDA 13.2 supplied by JetPack 7.2 is required; this installer will not change CUDA.'
}

# Refuse implicit downgrades or a mixed TensorRT ABI. An absent package is installable.
cosmos_check_package_versions() {
    local package status version
    for package in "${cosmos_trt_packages[@]}"; do
        status=$(dpkg-query -W -f='${db:Status-Status} ${Version}' "$package" 2>/dev/null || true)
        if [[ $status == 'installed '* ]]; then
            version=${status#installed }
            [[ $version == "$cosmos_trt_deb" ]] ||
                cosmos_fail "$package is $version; this setup requires $cosmos_trt_deb. Resolve the platform mismatch before retrying."
        fi
    done
}

cosmos_check_environment_version() {
    [[ ! -e $cosmos_venv || -x $cosmos_venv/bin/python ]] || cosmos_fail "Incomplete Python environment: $cosmos_venv"
    if [[ -x $cosmos_venv/bin/python ]]; then
        "$cosmos_venv/bin/python" - "$cosmos_edge_version" <<'PY'
import importlib.metadata as metadata
import sys
try:
    installed = metadata.version('tensorrt-edgellm')
except metadata.PackageNotFoundError:
    pass
else:
    if installed != sys.argv[1]:
        raise SystemExit(f'Existing TensorRT Edge-LLM is {installed}; expected {sys.argv[1]}. '
                         'Preserve that environment and choose a separate HIL_HOME.')
PY
    fi
}

# Expose only the platform TensorRT module and its metadata, not all Ubuntu packages.
# NumPy 2 is required by Edge-LLM and conflicts with some Ubuntu scientific packages.
cosmos_link_platform_bindings() {
    python3.12 - "$1" "$2" <<'PYBINDINGS'
from pathlib import Path
import sys
source, target = map(Path, sys.argv[1:])
links = [(source / name, target / name)
         for name in ('tensorrt', 'tensorrt-10.16.2.10.dist-info')]
for origin, link in links:
    if not origin.is_dir():
        raise SystemExit(f'Missing platform TensorRT binding: {origin}')
    if (link.exists() or link.is_symlink()) and not (link.is_symlink() and link.resolve() == origin.resolve()):
        raise SystemExit(f'Refusing to replace existing Python package: {link}')
for origin, link in links:
    if not link.is_symlink():
        link.symlink_to(origin.resolve(), target_is_directory=True)
PYBINDINGS
}

cosmos_check_runtime() {
    [[ -x $cosmos_venv/bin/python && -x $cosmos_venv/bin/trtedge ]] ||
        cosmos_fail "Missing runtime in $cosmos_venv. Run this installer without --check."
    PYTHONDONTWRITEBYTECODE=1 "$cosmos_venv/bin/python" - "$cosmos_edge_version" <<'PY'
from importlib.metadata import version
import site
import sys
import tensorrt
assert not site.ENABLE_USER_SITE, 'Use the isolated runtime environment; recreate it without --system-site-packages'
assert version('tensorrt-edgellm') == sys.argv[1], 'Unexpected TensorRT Edge-LLM version'
assert tensorrt.__version__ == '10.16.2.10', f'Expected platform TensorRT 10.16.2.10, got {tensorrt.__version__}'
assert version('cuda-python') == '13.2.0', 'Expected CUDA Python 13.2.0'
from tensorrt_edgellm import runtime
runtime.load()
print(f'TensorRT Edge-LLM {version("tensorrt-edgellm")} / TensorRT {tensorrt.__version__}: runtime loads successfully')
PY
}

cosmos_main() {
    case ${1:-} in
        --help|-h) [[ $# == 1 ]] || cosmos_fail 'Use --help, --check, or no arguments.'; cosmos_usage; return ;;
        --check) [[ $# == 1 ]] || cosmos_fail '--check takes no additional arguments.'
            cosmos_check_platform; cosmos_check_package_versions; cosmos_check_runtime; return ;;
        '') [[ $# == 0 ]] || cosmos_fail 'Unexpected arguments. Use --help.' ;;
        *) cosmos_fail "Unknown argument: $1. Use --help." ;;
    esac
    [[ $EUID != 0 ]] || cosmos_fail 'Run as your normal Jetson user; sudo is used only for system packages.'
    cosmos_check_platform
    cosmos_check_package_versions
    cosmos_check_environment_version
    local package platform_site runtime_site
    local packages=(python3.12-venv)
    for package in "${cosmos_trt_packages[@]}"; do packages+=("$package=$cosmos_trt_deb"); done
    sudo apt-get update
    sudo apt-get install -y "${packages[@]}"
    python3.12 -m venv "$cosmos_venv"
    platform_site=$(/usr/bin/python3.12 -c 'from pathlib import Path; import tensorrt; print(Path(tensorrt.__file__).parent.parent)')
    runtime_site=$("$cosmos_venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    cosmos_link_platform_bindings "$platform_site" "$runtime_site"
    "$cosmos_venv/bin/python" -m pip install \
        "tensorrt-edgellm[runtime]==$cosmos_edge_version" 'cuda-python==13.2.0'
    "$cosmos_venv/bin/python" -m pip check
    cosmos_check_runtime
    printf 'Serving runtime is ready. Prepare the Cosmos3 INT4 checkpoint and engine cache before launch.\n'
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then cosmos_main "$@"; fi
