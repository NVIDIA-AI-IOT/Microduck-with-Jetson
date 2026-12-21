# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
import struct
from select import select

import numpy as np

from sim.isaac.robot_io import FrameServer, to_uyvy


def test_stock_camera_byte_order():
    # Adjacent red and blue pixels share chroma. Each retains its own luma.
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    assert to_uyvy(rgb) == bytes([170, 76, 181, 29])


def test_stock_frame_stream_only_sends_new_pixels():
    rgb = np.full((2, 4, 3), 140, dtype=np.uint8)
    with FrameServer(("127.0.0.1", 0)) as server:
        try:
            with socket.create_connection(server.server_address, timeout=2) as sock, sock.makefile("rb") as data:
                for exposure in (104, 120):
                    server.publish(exposure, rgb)
                    size, = struct.unpack("<I", data.read(4))
                    assert data.read(size) == to_uyvy(rgb)
                    assert not select([sock], [], [], .03)[0]
        finally:
            server.shutdown()
