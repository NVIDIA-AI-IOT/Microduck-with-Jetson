# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Pollen daemons for an x86_64 Linux simulation host, not for the Jetson client.
FROM ubuntu:26.04
ENV DEBIAN_FRONTEND=noninteractive PATH=/root/.cargo/bin:$PATH
# Keep source builds usable while the workstation is also running Isaac Sim.
ARG CARGO_BUILD_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly gstreamer1.0-libav gstreamer1.0-nice gstreamer1.0-tools \
    libnice-dev libssl-dev libudev-dev pkg-config git ca-certificates curl build-essential python3 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
COPY --chmod=0644 archive-rust-source.py /usr/share/microduck/source/
# Older GStreamer DTLS certificates are incompatible with this Chromium client.
# Keep only scoped source bundles; remove full checkouts and Cargo caches before
# this layer is committed so unused dependency sources are not distributed.
RUN git clone https://github.com/GStreamer/gst-plugins-rs.git /opt/gst-plugins-rs \
    && cd /opt/gst-plugins-rs && git checkout 6302bea23b53e6461c104f9543df887a63b2d6ec \
    && cargo build --locked -p gst-plugin-webrtc --release --no-default-features \
    && find target/release -maxdepth 1 -name '*.so' -exec cp {} /usr/lib/x86_64-linux-gnu/gstreamer-1.0/ \; \
    && gst-inspect-1.0 webrtcsink > /dev/null \
    && python3 /usr/share/microduck/source/archive-rust-source.py gst-plugin-webrtc /opt/gst-plugins-rs /usr/share/microduck/source -- build --locked -p gst-plugin-webrtc --release --no-default-features \
    && rm -rf /opt/gst-plugins-rs /root/.cargo/registry /root/.cargo/git
COPY --chmod=0644 pollen-revision mediad-local-signalling.patch mediad-local-signalling.patch.license follow-optional-duck.patch follow-optional-duck.patch.license /usr/share/microduck/source/
RUN git clone https://github.com/pollen-robotics/microduck.git /src/microduck \
    && cd /src/microduck && git checkout --detach "$(cat /usr/share/microduck/source/pollen-revision)" \
    && git apply /usr/share/microduck/source/mediad-local-signalling.patch \
    && git apply /usr/share/microduck/source/follow-optional-duck.patch \
    && cargo build --locked --release -p robotd -p tof -p configd -p mediad \
    && cargo test --locked --release -p robotd-params follow_detector_subscription \
    && cargo test --locked --release -p robotd follow::tests:: \
    && cp target/release/robotd target/release/tofd target/release/configd target/release/mediad /usr/local/bin/ \
    && python3 /usr/share/microduck/source/archive-rust-source.py pollen-microduck /src/microduck /usr/share/microduck/source -- build --locked --release -p robotd -p tof -p configd -p mediad \
    && rm -rf /src/microduck/target /src/microduck/.git /root/.cargo/registry /root/.cargo/git
RUN apt-get update && apt-get install -y --no-install-recommends python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 && rm -rf /var/lib/apt/lists/*
# Optional detector weights are supplied explicitly at runtime, outside the image.
RUN mkdir -p /opt/robot/detector/person/current /opt/robot/detector/duck/current \
    && chmod 0755 /opt/robot \
    && find /opt/robot/detector -type d -exec chmod 0755 {} +
COPY --chmod=0644 Dockerfile source-bundles.md /usr/share/microduck/source/
# COPY's file mode also applies to newly created destination directories.
RUN chmod 0755 /usr/share/microduck /usr/share/microduck/source
COPY --chmod=0644 robotd.toml /etc/microduck-sim.toml
COPY --chmod=0644 sim_telemetry.py /usr/local/bin/sim_telemetry.py
COPY --chmod=0755 start.sh /usr/local/bin/start-microduck-sim
# sim/launch.py mounts ONNX Runtime at /ort and sets ORT_DYLIB_PATH for its release.
ENV MICRODUCK_TELEMETRY=0
ENTRYPOINT ["bash", "/usr/local/bin/start-microduck-sim"]
