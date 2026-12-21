#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run on the Jetson for a physical duck or via the workstation HIL launcher.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -n ${HIL_HOME:-} ]]; then
    hil=$HIL_HOME
elif [[ -d "$PWD/data/jetson-runtime" ]]; then
    hil="$PWD/data/jetson-runtime"
else
    hil="$HOME/microduck-hil"
fi
export PATH="$hil/vulkan:$PATH"
export DUCK_DIRECT_PYTHON=${DUCK_DIRECT_PYTHON:-$hil/venv/bin/python}
export DUCK_HERMES_PYTHON=${DUCK_HERMES_PYTHON:-$hil/planner-venv/bin/python}
if [[ -d "$hil/hermes-agent" ]]; then
    hermes_root="$hil/hermes-agent"
else
    hermes_root="$HOME/.hermes/hermes-agent"
fi
export DUCK_HERMES_ROOT=${DUCK_HERMES_ROOT:-$hermes_root}
export DUCK_MODEL_DIR=${DUCK_MODEL_DIR:-$hil/models}
# Read the selection on Jetson, including when launched over SSH from another
# checkout. With no selection, start the backend without a vision service.
model_profile=${DUCK_MODEL_PROFILE:-}
if [[ -z $model_profile && -s data/model-profile ]]; then
    model_profile=$(<data/model-profile)
fi
model_profile=${model_profile:-jetson-backend}
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/ms-playwright}
# Playwright chooses the headless shell for its installed version.
if [[ -n ${HIL_CHROMIUM:-} ]]; then
    [[ -x "$HIL_CHROMIUM" ]] || { echo "HIL_CHROMIUM is not executable." >&2; exit 1; }
    export DUCK_DIRECT_CHROME="$HIL_CHROMIUM"
fi
export GST_PLUGIN_PATH="$hil/gst-hil/target/release${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
if ! gst-inspect-1.0 webrtcsrc >/dev/null; then
    echo "GStreamer webrtcsrc is required for timestamped camera observations. See deploy/hil/README.md." >&2
    exit 1
fi
if [[ ${1:-} == --physical ]]; then
    if [[ $# != 3 || ! $3 =~ ^[A-Za-z0-9_-]{1,128}$ ]]; then
        echo "Usage: $0 --physical DUCK_IP DUCK_SERIAL" >&2
        exit 2
    fi
    duck_ip=$2
    unset DUCK_RUNTIME_DIR DUCK_SIM_RUNTIME \
        DUCK_SIM_RESET_LAUNCHER DUCK_SIM_VIEWER_URL_FILE DUCK_SIM_TOF_TELEMETRY_ONLY
    export DUCK_ENABLE_HARDWARE_NAVIGATION=1
    # Object approach switches the duck's Pollen follower over SSH (passwordless sudo required).
    export DUCK_ROBOT_SSH=${DUCK_ROBOT_SSH:-microduck@$duck_ip}
    export DUCK_ROBOT_TARGET=physical DUCK_CONTROL_TRANSPORT=stock_direct DUCK_PLANNER_PROFILE=native
    export DUCK_ROBOT_SERIAL="$3" DUCK_SIGNAL_PORT=8443 DUCK_ROBOT_WEB_PORT=8080 DUCK_STATE_HZ=10
    export DUCK_LIVE_RUNS="$PWD/data/physical-runs/$DUCK_ROBOT_SERIAL"
    if [[ -f data/operator-live-control.json ]]; then
        export DUCK_LIVE_SETTINGS="$PWD/data/operator-live-control.json"
    else
        export DUCK_LIVE_SETTINGS="$PWD/config/physical-control.json"
    fi
    exec "$DUCK_DIRECT_PYTHON" scripts/launch.py --live-robot "$duck_ip" --model-profile "$model_profile" --port 8765
fi

export DUCK_RUNTIME_DIR=${1:?Expected HIL session directory or --physical DUCK_IP DUCK_SERIAL}
export DUCK_ROBOT_SERIAL=sim-duck-a DUCK_SIGNAL_PORT=8443 DUCK_ROBOT_WEB_PORT=28081
export DUCK_STATE_HZ=50 DUCK_SIM_TOF_TELEMETRY_ONLY=${DUCK_SIM_TOF_TELEMETRY_ONLY:-1}
if ! gst-inspect-1.0 webrtcsink >/dev/null; then
    echo "GStreamer webrtcsink is required. See deploy/hil/README.md." >&2
    exit 1
fi
export DUCK_SIM_RUNTIME="$DUCK_RUNTIME_DIR" MICRODUCK_TELEMETRY=0
# The dashboard lives across HIL resets. Only the Pollen daemons and Isaac body restart.
role=${2:-all}
dashboard_command=("$DUCK_DIRECT_PYTHON" scripts/launch.py --simulator 127.0.0.1 --model-profile "$model_profile" --port 8778)
case "$role" in
    dashboard)
        export DUCK_SIM_RESET_LAUNCHER="$PWD/sim/launch.py"
        exec "${dashboard_command[@]}" ;;
    pollen|all) ;;
    *) echo "Unknown HIL role: $role" >&2; exit 2 ;;
esac
read -r revision < sim/pollen/pollen-revision
daemon="$hil/pollen/$revision"
read -r ort_version < sim/pollen/onnxruntime-version
export ORT_DYLIB_PATH=$("$DUCK_DIRECT_PYTHON" -c 'import importlib.util, pathlib, sys
print(pathlib.Path(importlib.util.find_spec("onnxruntime").origin).parent / "capi" / f"libonnxruntime.so.{sys.argv[1]}")' "$ort_version")
[[ -r "$ORT_DYLIB_PATH" ]]
# The workstation passes its selected options again when a scene is reset.
policy_options=("${@:3}")
"$DUCK_DIRECT_PYTHON" sim/pollen/robotd_config.py "$daemon" "$DUCK_RUNTIME_DIR" "${policy_options[@]}"
pids=()
app=
stats=
cleanup() {
    if [[ -n "$stats" ]]; then kill "$stats" 2>/dev/null || true; wait "$stats" || true; fi
    if [[ -n "$app" ]]; then kill -TERM "$app" 2>/dev/null || true; wait "$app" || true; fi
    if (( ${#pids[@]} )); then kill "${pids[@]}" 2>/dev/null || true; wait "${pids[@]}" || true; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

# The body endpoint supplies joint, IMU and ToF data. Camera frames use a separate TCP feed.
body=127.0.0.1:27801
launch() {
    local name=$1
    shift
    "$@" >"$DUCK_RUNTIME_DIR/$name.log" 2>&1 &
    pids+=("$!")
}
if command -v tegrastats >/dev/null; then
    tegrastats --interval 1000 >"$DUCK_RUNTIME_DIR/tegrastats.log" 2>&1 &
    stats=$!
fi
launch sim-telemetry "$DUCK_DIRECT_PYTHON" sim/pollen/sim_telemetry.py "$DUCK_RUNTIME_DIR/sim-telemetry.sock"
launch tofd "$daemon/bin/tofd" --sim "$body" --socket "$DUCK_RUNTIME_DIR/tof.sock"
launch configd "$daemon/bin/configd" --socket "$DUCK_RUNTIME_DIR/config.sock" \
    --state-dir "$DUCK_RUNTIME_DIR/config" --simulated "$DUCK_ROBOT_SERIAL" --fake-net --fake-pads
launch robotd "$daemon/bin/robotd" --sim "$body" --params "$DUCK_RUNTIME_DIR/robotd.toml" --socket "$DUCK_RUNTIME_DIR/robot.sock"
"$DUCK_DIRECT_PYTHON" sim/pollen/initialize.py --runtime "$DUCK_RUNTIME_DIR" --port "${body##*:}"
for ((attempt=0; attempt<50; attempt++)); do
    if [[ -S "$DUCK_RUNTIME_DIR/config.sock" && -S "$DUCK_RUNTIME_DIR/sim-telemetry.sock" && -S "$DUCK_RUNTIME_DIR/tof.sock" ]]; then break; fi
    sleep .1
done
[[ -S "$DUCK_RUNTIME_DIR/config.sock" && -S "$DUCK_RUNTIME_DIR/sim-telemetry.sock" && -S "$DUCK_RUNTIME_DIR/tof.sock" ]]
printf '[media]\nquality = "360p30"\n' >"$DUCK_RUNTIME_DIR/mediad.toml"
# Bound glibc's per-thread arenas in the media daemon. Reconnecting WebRTC peers
# otherwise retain substantial allocator memory on an 8 GiB Jetson. Keep these
# defaults local to mediad; explicit allocator settings still take precedence.
launch mediad env MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}" \
    MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}" \
    "$daemon/bin/mediad" --sim-camera 127.0.0.1:27901 --config "$DUCK_RUNTIME_DIR/mediad.toml" \
    --robot-socket "$DUCK_RUNTIME_DIR/robot.sock" --tof-socket "$DUCK_RUNTIME_DIR/tof.sock" \
    --config-socket "$DUCK_RUNTIME_DIR/config.sock" --updater-socket "$DUCK_RUNTIME_DIR/sim-telemetry.sock" \
    --frame-socket "$DUCK_RUNTIME_DIR/frame.sock" --port "$DUCK_SIGNAL_PORT" --web-port "$DUCK_ROBOT_WEB_PORT"
if [[ $role == all ]]; then
    "${dashboard_command[@]}" &
    app=$!
    wait -n "${pids[@]}" "$app"
else
    wait -n "${pids[@]}"
fi
