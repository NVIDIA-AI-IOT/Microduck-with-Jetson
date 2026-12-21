#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# All IPC and identity state stays inside the supplied /runtime bind mount.
set -euo pipefail
export DUCK_RUNTIME_DIR=/runtime
pids=()
cleanup() {
    kill "${pids[@]}" 2>/dev/null || true
    wait || true
}
trap cleanup EXIT
trap 'exit 0' TERM INT

launch() {
    local name=$1
    shift
    "$@" > "/runtime/$name.log" 2>&1 &
    pids+=("$!")
}

body_endpoint="127.0.0.1:${BODY_PORT:-7801}"
launch sim-telemetry python3 /usr/local/bin/sim_telemetry.py /runtime/sim-telemetry.sock
launch tofd tofd --sim "$body_endpoint" --socket /runtime/tof.sock
launch configd configd --socket /runtime/config.sock --state-dir /runtime/config \
    --simulated "${SIM_SERIAL:-sim-duck-a}" --fake-net --fake-pads
launch robotd robotd --sim "$body_endpoint" --params "${ROBOTD_CONFIG:-/etc/microduck-sim.toml}" \
    --socket /runtime/robot.sock

sockets_ready() {
    local name
    for name in config sim-telemetry robot tof; do
        [[ -S /runtime/$name.sock ]] || return 1
    done
}

for ((attempt=0; attempt<100; attempt++)); do
    sockets_ready && break
    sleep .1
done
if ! sockets_ready; then
    echo "Pollen sockets did not become ready. Check the daemon logs in /runtime." >&2
    exit 1
fi

# Follow starts walking as soon as mediad detects a target. The launcher
# confirms robotd is homed and the body is standing before admitting frames.
if [[ ${WAIT_FOR_STANDING:-0} == 1 ]]; then
    until [[ -f /runtime/standing.ready ]]; do
        for pid in "${pids[@]}"; do
            kill -0 "$pid" || exit 1
        done
        sleep .1
    done
fi
printf '[media]\nquality = "360p30"\n' > /runtime/mediad.toml
launch mediad mediad --sim-camera "127.0.0.1:${FRAME_PORT:-7901}" --config /runtime/mediad.toml \
    --robot-socket /runtime/robot.sock --tof-socket /runtime/tof.sock --config-socket /runtime/config.sock \
    --updater-socket /runtime/sim-telemetry.sock --frame-socket /runtime/frame.sock \
    --port "${SIGNAL_PORT:-8453}" --web-port "${WEB_PORT:-18081}"
wait -n "${pids[@]}"
