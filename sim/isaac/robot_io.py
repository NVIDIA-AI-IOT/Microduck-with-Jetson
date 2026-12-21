# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve Pollen's simulated body bus and head-camera stream over TCP."""

from __future__ import annotations

import json
import queue
import socket
import socketserver
import struct
import threading

import numpy as np

# Pollen negotiates this version in its hello message.
PROTOCOL = 1

# Servo positions, velocities, and targets use this order on the wire.
SERVOS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
NOMINAL_VOLTS = 7.4
NOMINAL_TEMPERATURE_C = 32.0
FRAME_WIDTH, FRAME_HEIGHT, FRAME_RATE = 640, 360, 15
# BT.601, as Pollen's simulator converts its rendered frames.
_RGB_TO_UYV = np.array([
    [-0.168736, -0.331264, 0.5],
    [0.299, 0.587, 0.114],
    [0.5, -0.418688, -0.081312],
])


def backlash_components(names: tuple[str, ...], values: np.ndarray) -> np.ndarray:
    """Return serial gear-play components for output-side encoder feedback.

    Real encoders and the trained policy observe motor + backlash. Missing
    backlash hinges (including the mouth) contribute zero.
    """
    joints = dict(zip(names, values))
    return np.asarray([joints.get(f"passive_{name}_backlash", 0.) for name in names], dtype=values.dtype)


class RobotIoServer(socketserver.ThreadingTCPServer):
    """Serve the latest sensor samples and queue incoming commands for the physics thread."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], sensors: dict, tof: dict) -> None:
        super().__init__(address, _Handler)
        self._sensor_updated = threading.Condition()
        self.sensors = sensors
        self.tof = tof
        self._commands: queue.SimpleQueue[dict] = queue.SimpleQueue()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def publish_sensors(self, sensors: dict) -> None:
        """Publish the next 50 Hz sample from the simulated encoders and IMU."""
        with self._sensor_updated:
            self.sensors = sensors
            self._sensor_updated.notify_all()

    def requests(self) -> list[dict]:
        """Drain this tick’s commands in arrival order."""
        return [self._commands.get_nowait() for _ in range(self._commands.qsize())]

    def answer(self, request: dict, previous_read: dict | None = None) -> dict:
        """Handle a bus request. Each connection tracks its own last encoder sample."""
        op = request["op"]
        if op == "hello":
            if request["protocol"] != PROTOCOL:
                raise ValueError(
                    f"the daemon speaks protocol {request['protocol']} and this simulator speaks {PROTOCOL}"
                )
            return {"protocol": PROTOCOL}
        if op == "read":
            # robotd advances the stock policy once per bus tick. Repeating a sample
            # while physics lags would advance the motion on stale encoder feedback.
            with self._sensor_updated:
                if not self._sensor_updated.wait_for(lambda: self.sensors is not previous_read, timeout=.15):
                    raise TimeoutError("No fresh simulated encoder sample")
                return self.sensors
        if op == "tof":
            return self.tof
        if op == "slow":
            return {"volts": NOMINAL_VOLTS, "temps_c": [NOMINAL_TEMPERATURE_C] * len(SERVOS)}
        if op == "write":
            request = {"op": op, "targets": [float(target) for target in request["targets"]]}
            if len(request["targets"]) != len(SERVOS):
                raise ValueError(f"write needs {len(SERVOS)} targets")
        elif op == "gain":
            request = {"op": op, "kp": int(request["kp"])}
        elif op == "torque":
            request = {"op": op, "on": bool(request["on"])}
        else:
            raise ValueError(f"unknown op {op!r}")
        self._commands.put(request)
        return {}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        # Nagle would delay each small answer by up to 40 ms, twice the 20 ms control tick.
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        previous_read = None
        for line in self.rfile:
            try:
                request = json.loads(line)
                answer = self.server.answer(request, previous_read)
                if request["op"] == "read":
                    previous_read = answer
            except Exception as error:
                answer = {"error": str(error)}
            self.wfile.write(json.dumps(answer).encode() + b"\n")


def to_uyvy(rgb: np.ndarray) -> bytes:
    """Pack an even-width RGB frame as two bytes per pixel for mediad."""
    uyv = rgb.astype(np.float32) @ _RGB_TO_UYV.T + [128.0, 0.0, 128.0]
    u, y, v = np.moveaxis(uyv, -1, 0)
    # Each horizontal pair shares chroma but keeps both luma values: U0 Y0 V0 Y1.
    pair_u = (u[:, 0::2] + u[:, 1::2]) / 2
    pair_v = (v[:, 0::2] + v[:, 1::2]) / 2
    packed = np.stack([pair_u, y[:, 0::2], pair_v, y[:, 1::2]], axis=-1)
    return np.clip(packed, 0, 255).astype(np.uint8).tobytes()


class FrameServer(socketserver.ThreadingTCPServer):
    """Stream length-prefixed UYVY frames to mediad, once per camera exposure."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int]) -> None:
        self.updated = threading.Condition()
        self.rendered: tuple[int, np.ndarray] | None = None
        self.closed = False
        super().__init__(address, _FrameHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def server_close(self) -> None:
        with self.updated:
            self.closed = True
            self.updated.notify_all()
        super().server_close()

    def publish(self, simulation_ns: int, rgb: np.ndarray) -> None:
        with self.updated:
            self.rendered = simulation_ns, rgb
            self.updated.notify_all()

    def next_frame(self, previous_ns: int) -> tuple[int, np.ndarray]:
        with self.updated:
            self.updated.wait_for(
                lambda: self.closed or (self.rendered is not None and self.rendered[0] > previous_ns)
            )
            if self.closed:
                raise ConnectionAbortedError("Camera server closed")
            return self.rendered


class _FrameHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            previous_ns = -1
            while True:
                previous_ns, image = self.server.next_frame(previous_ns)
                frame = to_uyvy(image)
                self.request.sendall(struct.pack("<I", len(frame)) + frame)
        except OSError:
            pass  # mediad went away.
