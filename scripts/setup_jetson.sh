#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prepare the Jetson backend; no model server or robot controller is started.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ort_version=$(<"$repo_root/sim/pollen/onnxruntime-version")
hil=$(realpath -m -- "${HIL_HOME:-$repo_root/data/jetson-runtime}")
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/ms-playwright}
hermes_revision=bf0203a794a07aac3ff764972ab9087baa4e4f4e
gst_revision=6302bea23b53e6461c104f9543df887a63b2d6ec
llama_release=b12556
bolt_sha=ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014

fail() { printf 'Jetson setup: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || fail "Missing $1. Run the installer without --check to install dependencies."; }

usage() {
    cat <<'USAGE'
Usage: bash scripts/setup_jetson.sh [--check | --help]

Install the HIL backend on Jetson Orin Nano with JetPack 7.2 (Ubuntu 24.04,
CUDA 13.2 and NVIDIA Vulkan). Configure a vision API separately; see docs/vlm-setup.md.
Uses sudo for Ubuntu packages, then downloads and builds user-owned runtimes and models. Re-running reuses verified downloads and pinned sources.

  --check  Check an existing installation without installing or downloading.
  --help   Show this help.

Runtime: data/jetson-runtime inside this checkout; HIL_HOME overrides it.
HIL_BUILD_JOBS selects Rust build parallelism (default: 2).
Does not install, quantize, compile, or require a vision model runtime.
Walking policies are transferred by the workstation connection step afterward.
USAGE
}

check_platform() {
    [[ $(uname -m) == aarch64 ]] || fail 'Run this script on the Jetson (aarch64).'
    local ID VERSION_ID
    . /etc/os-release
    [[ $ID == ubuntu && $VERSION_ID == 24.04 ]] || fail 'This installer requires Ubuntu 24.04 on Jetson. Keep the NVIDIA driver supplied for your Jetson OS.'
}

check_ssh() {
    # Ubuntu can listen through ssh.socket and start ssh.service on demand.
    systemctl is-active --quiet ssh.service || systemctl is-active --quiet ssh.socket ||
        fail 'Enable workstation access with: sudo systemctl enable --now ssh; then rerun setup.'
}

matches_hash() {
    [[ -f $2 && ! -L $2 ]] && printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}

# Publish only a complete verified file. Never replace an existing mismatched model.
download_verified() {
    local url=$1 expected=$2 destination=$3 part="$3.part"
    if [[ -e $destination || -L $destination ]]; then
        matches_hash "$expected" "$destination" || fail "Existing file has an unexpected checksum: $destination. Move it aside before retrying."
        return
    fi
    [[ ! -L $part ]] || fail "Refusing download through a symbolic link: $part"
    curl --fail --location --retry 3 --output "$part" "$url"
    if ! matches_hash "$expected" "$part"; then
        rm -f -- "$part"
        fail "Checksum mismatch for $destination; no model was installed."
    fi
    mv -- "$part" "$destination"
}

# Permit exactly a prefix of the repository's patches, never unrelated source changes.
expected_patch_only() {
    local directory=$1 temporary expected result=1
    shift
    temporary=$(mktemp -d)
    if GIT_INDEX_FILE="$temporary/index" git -C "$directory" read-tree HEAD &&
       GIT_INDEX_FILE="$temporary/index" git -C "$directory" apply --cached "$@"; then
        expected=$(GIT_INDEX_FILE="$temporary/index" git -C "$directory" write-tree)
        if git -C "$directory" diff --quiet "$expected" --; then result=0; fi
    fi
    rm -rf -- "$temporary"
    return "$result"
}

prepare_source() {
    local directory=$1 url=$2 revision=$3 applied=0 count matched=0 temporary patch
    shift 3
    local patches=("$@")
    if [[ ! -e $directory ]]; then
        git clone -- "$url" "$directory"
        git -C "$directory" cat-file -e "$revision^{commit}" 2>/dev/null || git -C "$directory" fetch origin "$revision"
        git -C "$directory" checkout --detach "$revision"
    else
        [[ $(git -C "$directory" rev-parse --show-toplevel 2>/dev/null) == "$directory" ]] || fail "Not a dedicated source checkout: $directory"
        [[ $(git -C "$directory" remote get-url origin) == "$url" ]] || fail "Unexpected source origin in $directory; leave that checkout intact and choose another runtime directory."
        git -C "$directory" diff --cached --quiet || fail "Staged changes in $directory; preserve them before running setup."
        [[ -z $(git -C "$directory" ls-files --others --exclude-standard) ]] || fail "Untracked files in $directory; preserve them before running setup."
        if ! git -C "$directory" diff --quiet; then
            if [[ $(git -C "$directory" rev-parse HEAD) == "$revision" ]]; then
                # An older installation may already contain only the earlier patches.
                for ((count=${#patches[@]}; count>0; count--)); do
                    if expected_patch_only "$directory" "${patches[@]:0:count}"; then
                        applied=$count
                        matched=1
                        break
                    fi
                done
            fi
            [[ $matched == 1 ]] || fail "Local changes in $directory; setup will not overwrite them."
        fi
        if [[ $(git -C "$directory" rev-parse HEAD) != "$revision" ]]; then
            git -C "$directory" cat-file -e "$revision^{commit}" 2>/dev/null || git -C "$directory" fetch origin "$revision"
            git -C "$directory" checkout --detach "$revision"
        fi
    fi
    if ((applied < ${#patches[@]})); then
        # Check the whole ordered series against a temporary index before changing files.
        # --check against the worktree cannot validate dependent same-file patches together.
        temporary=$(mktemp -d)
        if ! GIT_INDEX_FILE="$temporary/index" git -C "$directory" read-tree HEAD ||
           ! GIT_INDEX_FILE="$temporary/index" git -C "$directory" apply --cached "${patches[@]}"; then
            rm -rf -- "$temporary"
            fail "Expected patch series does not apply in $directory; source was not changed."
        fi
        rm -rf -- "$temporary"
        for patch in "${patches[@]:applied}"; do git -C "$directory" apply "$patch"; done
    fi
}

pollen_patch_identity() {
    (cd "$repo_root/sim/pollen" && sha256sum mediad-local-signalling.patch follow-optional-duck.patch)
}

record_pollen_patch_identity() {
    local bundle=$1 temporary
    temporary=$(mktemp "$bundle/.patches.XXXXXX")
    pollen_patch_identity > "$temporary"
    mv -- "$temporary" "$bundle/patches.sha256"
}

check_pollen_patch_identity() {
    local bundle=$1
    [[ -f $bundle/patches.sha256 && $(<"$bundle/patches.sha256") == "$(pollen_patch_identity)" ]] ||
        fail "Pollen build does not match the required patches. Rerun setup to rebuild the native controller."
}

check_runtime() {
    local revision bundle hermes
    export PYTHONDONTWRITEBYTECODE=1
    revision=$(cat "$repo_root/sim/pollen/pollen-revision")
    bundle="$hil/pollen/$revision"
    hermes=${DUCK_HERMES_ROOT:-$hil/hermes-agent}
    if [[ ! -d $hermes && -z ${DUCK_HERMES_ROOT:-} ]]; then hermes="$HOME/.hermes/hermes-agent"; fi
    for binary in "$hil/venv/bin/python" "$hil/planner-venv/bin/python" "$hil/vulkan/llama-server"; do
        [[ -x $binary ]] || fail "Missing executable: $binary. Run setup first."
    done
    [[ -f $hermes/run_agent.py ]] || fail "Missing Hermes checkout: $hermes"
    for binary in robotd tofd configd mediad; do
        [[ -x $bundle/bin/$binary ]] || fail "Missing Pollen executable: $bundle/bin/$binary"
    done
    check_pollen_patch_identity "$bundle"
    [[ -d $bundle/emotions ]] || fail "Missing Pollen emotion files: $bundle/emotions"
    matches_hash "$bolt_sha" "$hil/models/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf" || fail 'Nemotron model is missing or its checksum differs.'
    ORT_VERSION=$ort_version "$hil/venv/bin/python" - <<'PY'
import cv2, numpy, PIL, playwright, os
from importlib.util import find_spec
from pathlib import Path
library = Path(find_spec('onnxruntime').origin).parent / f"capi/libonnxruntime.so.{os.environ['ORT_VERSION']}"
assert library.is_file(), library
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    shell = Path(p.chromium.executable_path)
    # --only-shell installs headless_shell, whose location differs from full Chromium.
    shells = list(shell.parents[2].glob('chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell'))
    shells += list(shell.parents[2].glob('chromium_headless_shell-*/chrome-linux/headless_shell'))
    shells += list(shell.parents[2].glob('chromium_headless_shell-*/chrome-headless-shell-linux-arm64/chrome-headless-shell'))
    override = os.environ.get('HIL_CHROMIUM')
    assert (Path(override).is_file() and os.access(override, os.X_OK)) if override else (shell.is_file() or shells), 'Playwright Chromium is not installed'
print('Dashboard, controller, and browser dependencies OK')
PY
    "$hil/planner-venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 14), "Hermes requires the installed Python 3.14 environment"'
    /usr/bin/python3 - <<'PY'
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstVideo', '1.0')
from gi.repository import Gst, GstVideo
Gst.init(None)
print('System camera bindings OK:', Gst.version_string())
PY
    need gst-inspect-1.0
    GST_PLUGIN_PATH="$hil/gst-hil/target/release${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" gst-inspect-1.0 webrtcsrc >/dev/null
    GST_PLUGIN_PATH="$hil/gst-hil/target/release${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" gst-inspect-1.0 webrtcsink >/dev/null
    gst-inspect-1.0 x264enc >/dev/null
    "$hil/vulkan/llama-server" --list-devices 2>&1 | grep -iE 'NVIDIA|Orin' >/dev/null || fail 'llama.cpp does not list the NVIDIA Vulkan device.'
    check_ssh
    printf 'Jetson dependencies verified. Walking policies are checked during connection.\n'
}

main() {
    case ${1:-} in
        --help|-h) [[ $# == 1 ]] || fail 'Use --help, --check, or no arguments.'; usage; return ;;
        --check) [[ $# == 1 ]] || fail '--check takes no additional arguments.'; check_platform; check_runtime; return ;;
        '') ;;
        *) fail "Unknown argument: $1. Use --help." ;;
    esac
    [[ $# == 0 ]] || fail 'Unexpected arguments. Use --help.'
    check_platform
    [[ $EUID != 0 ]] || fail 'Run as your normal Jetson user; the installer uses sudo when needed.'
    local jobs=${HIL_BUILD_JOBS:-2} revision bundle stage archive
    [[ $jobs =~ ^[1-9][0-9]*$ ]] || fail 'HIL_BUILD_JOBS must be a positive integer.'
    need sudo
    sudo apt-get update
    sudo apt-get install -y git curl ca-certificates rsync openssh-server python3.12 python3.12-venv \
        zstd libvulkan1 vulkan-tools libgomp1 build-essential pkg-config libssl-dev libudev-dev libnice-dev \
        python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 libgstreamer1.0-dev \
        libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
        gstreamer1.0-plugins-ugly gstreamer1.0-libav gstreamer1.0-nice
    vulkaninfo --summary 2>&1 | grep -iE 'NVIDIA|Orin' >/dev/null || fail 'NVIDIA Vulkan support is missing; repair the Jetson driver before continuing.'
    check_ssh
    mkdir -p "$hil/models" "$hil/downloads"
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if ! command -v uv >/dev/null; then
        curl --fail --location https://astral.sh/uv/install.sh -o "$hil/downloads/install-uv.sh"
        sh "$hil/downloads/install-uv.sh"
    fi
    if ! command -v rustup >/dev/null; then
        curl --fail --location https://sh.rustup.rs -o "$hil/downloads/install-rust.sh"
        sh "$hil/downloads/install-rust.sh" -y --profile minimal
    fi
    rustup run stable rustc --version >/dev/null 2>&1 || rustup toolchain install stable --profile minimal
    python3.12 -m venv "$hil/venv"
    "$hil/venv/bin/python" -m pip install -r "$repo_root/requirements.txt" playwright==1.65.2 "onnxruntime==$ort_version"
    "$hil/venv/bin/python" -m playwright install --with-deps chromium --only-shell
    prepare_source "$hil/hermes-agent" https://github.com/NousResearch/hermes-agent.git "$hermes_revision"
    (cd "$hil/hermes-agent" && UV_PROJECT_ENVIRONMENT="$hil/planner-venv" uv sync --python 3.14 --frozen --no-dev --no-default-groups)
    if [[ -d $hil/vulkan ]]; then
        [[ -x $hil/vulkan/llama-server ]] || fail "Incomplete Vulkan runtime in $hil/vulkan; move it aside and rerun."
        "$hil/vulkan/llama-server" --version 2>&1 | grep '12556' >/dev/null || fail "Existing Vulkan runtime is not $llama_release; move it aside and rerun."
    else
        archive="$hil/downloads/llama-$llama_release-bin-ubuntu-vulkan-arm64.tar.gz"
        if [[ ! -f $archive ]]; then
            curl --fail --location --retry 3 -o "$archive.part" "https://github.com/ggml-org/llama.cpp/releases/download/$llama_release/llama-$llama_release-bin-ubuntu-vulkan-arm64.tar.gz"
            tar -tf "$archive.part" >/dev/null
            mv -- "$archive.part" "$archive"
        fi
        stage=$(mktemp -d "$hil/.vulkan.XXXXXX")
        tar -xf "$archive" --strip-components=1 -C "$stage"
        [[ -x $stage/llama-server ]] || fail "Incomplete llama.cpp archive; inspect $stage"
        mv -- "$stage" "$hil/vulkan"
    fi
    local bolt=https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/2d9e14bfc11f514814d65fd3c1f7126ded6cc524
    download_verified "$bolt/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf" "$bolt_sha" "$hil/models/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf"
    prepare_source "$hil/gst-hil" https://github.com/GStreamer/gst-plugins-rs.git "$gst_revision"
    (cd "$hil/gst-hil" && cargo +stable build --locked --release -j "$jobs" -p gst-plugin-webrtc --no-default-features)
    revision=$(cat "$repo_root/sim/pollen/pollen-revision")
    bundle="$hil/pollen/$revision"
    mkdir -p "$bundle/bin"
    prepare_source "$bundle/source" https://github.com/pollen-robotics/microduck.git "$revision" \
        "$repo_root/sim/pollen/mediad-local-signalling.patch" "$repo_root/sim/pollen/follow-optional-duck.patch"
    (cd "$bundle/source" && cargo +stable build --release --locked -j "$jobs" -p robotd -p tof -p configd -p mediad)
    for binary in robotd tofd configd mediad; do install -m 755 "$bundle/source/target/release/$binary" "$bundle/bin/"; done
    cp -a "$bundle/source/robotd/emotions/." "$bundle/emotions/"
    record_pollen_patch_identity "$bundle"
    check_runtime
    python3 - "$repo_root" "$hil" <<'PY'
import json, os, tempfile, sys
from pathlib import Path
folder = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config'))) / 'microduck'
folder.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(mode='w', dir=folder, prefix='.hil-', delete=False) as file:
    json.dump(dict(checkout=sys.argv[1], runtime=sys.argv[2]), file)
    file.write('\n')
Path(file.name).replace(folder / 'hil.json')
PY
    printf '\nJetson setup complete. Return to the workstation to connect and launch HIL.\n'
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
