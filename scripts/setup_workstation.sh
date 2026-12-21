#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prepare the workstation side of HIL without starting a simulator session.
set -Eeuo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
check_only=0
usage() {
    cat <<'HELP'
Usage: bash scripts/setup_workstation.sh [--check]

Install workstation tools and the scene-preparation Python environment, pull
Isaac Sim 6.2, check container GPU access, and prepare verified simulation assets.
Run from any directory; the checkout containing this script is used.

Requires Ubuntu 24.04 x86_64, a working NVIDIA driver, Docker accessible to your
user, and NVIDIA Container Toolkit. System packages may request your sudo password.
No simulator or Jetson services are started.

  --check  Check the existing tools, image, Python environment, and cached assets.
           Does not install, download, start a container, or modify the asset cache.
  --help   Show this help.
HELP
}
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --check) check_only=1; export PYTHONDONTWRITEBYTECODE=1 ;;
    '') ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
if (( check_only )); then export PYTHONDONTWRITEBYTECODE=1; fi
fail() { printf '\nWorkstation setup: %s\n' "$*" >&2; exit 1; }
trap 'printf "\nSetup stopped at line %s. Resolve the error above, then rerun this script.\n" "$LINENO" >&2' ERR

[[ $(uname -m) == x86_64 ]] || fail 'This installer requires an x86_64 workstation.'
os_id=$(sed -n 's/^ID=//p' /etc/os-release | tr -d '"')
os_version=$(sed -n 's/^VERSION_ID=//p' /etc/os-release | tr -d '"')
[[ $os_id == ubuntu && $os_version == 24.04 ]] || fail 'The package steps require Ubuntu 24.04.'
command -v nvidia-smi >/dev/null || fail 'Install a compatible NVIDIA workstation driver first.'
nvidia-smi --query-gpu=index,name --format=csv,noheader
command -v docker >/dev/null || fail 'Install Docker first: https://docs.docker.com/engine/install/ubuntu/'
docker info >/dev/null || fail 'Docker must be running and accessible to this user; check Docker permissions.'

if (( ! check_only )); then
    packages=(git curl ca-certificates rsync openssh-client python3.12 python3.12-venv)
    missing=()
    for package in "${packages[@]}"; do
        status=$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)
        [[ $status == 'install ok installed' ]] || missing+=("$package")
    done
    if (( ${#missing[@]} )); then
        elevated=()
        if (( EUID != 0 )); then
            command -v sudo >/dev/null || fail 'Install the required system packages with an administrator account.'
            elevated=(sudo)
        fi
        "${elevated[@]}" apt-get update
        "${elevated[@]}" apt-get install -y "${missing[@]}"
    fi
fi
for command in git rsync ssh python3.12; do
    command -v "$command" >/dev/null || fail "Missing $command; run setup without --check."
done

# Read the image pin without importing the launcher's application dependencies.
image=$(python3.12 - "$root/sim/launch.py" <<'PY'
import ast
import sys
from pathlib import Path
for node in ast.parse(Path(sys.argv[1]).read_text()).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ISAAC_IMAGE" for t in node.targets):
        image = ast.literal_eval(node.value)
        assert isinstance(image, str) and image
        print(image)
        break
else:
    raise SystemExit("Cannot find ISAAC_IMAGE in sim/launch.py")
PY
)
python="$root/.venv/bin/python"
ort_version=$(<"$root/sim/pollen/onnxruntime-version")
if (( ! check_only )); then
    if [[ ! -x $python ]]; then
        python3.12 -m venv "$root/.venv"
    fi
    "$python" -m pip install numpy usd-core "onnxruntime==$ort_version"
fi
[[ -x $python ]] || fail 'The scene Python environment is missing; run setup without --check.'
"$python" -c 'import numpy; from pxr import Usd; print("Scene Python OK")'

# The Pollen container loads the native library from the workstation wheel.
"$python" -c '
import ctypes
import sys
from importlib.metadata import distribution
ort = distribution("onnxruntime")
if ort.version != sys.argv[1]:
    sys.exit(f"Installed onnxruntime {ort.version}, expected {sys.argv[1]}")
ctypes.CDLL(str(ort.locate_file(f"onnxruntime/capi/libonnxruntime.so.{ort.version}")))
' "$ort_version" || fail "Run bash scripts/setup_workstation.sh without --check to install ONNX Runtime $ort_version."

if ! docker image inspect "$image" >/dev/null 2>&1; then
    (( ! check_only )) || fail "Missing $image; run setup without --check."
    docker pull "$image"
fi
if (( ! check_only )); then
    docker run --rm --gpus device=0 --entrypoint nvidia-smi "$image" || \
        fail 'Container GPU access failed. Check NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html'
    "$python" "$root/sim/fetch_assets.py" || \
        fail 'Asset preparation failed. Resolve the source-access or checksum error above; see the simulation asset guide.'
fi

# Validate the existing cache without downloading, creating, or recomposing anything.
"$python" "$root/sim/fetch_assets.py" --verify
if (( check_only )); then
    printf '\nWorkstation checks passed. Container GPU execution is checked during setup and launch.\n'
else
    printf '\nWorkstation setup complete. Next, run scripts/setup_jetson.sh on Jetson.\n'
fi
printf 'Then follow deploy/hil/README.md to connect and launch HIL.\n'
