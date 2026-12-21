# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback, read-only simulator localization. No robot commands are accepted."""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class StateServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, model):
        self.model = model
        self.snapshot = None
        self.sequence = 0
        self.instance = f'{os.getpid()}:{time.monotonic_ns()}'
        super().__init__(('127.0.0.1', port), StateHandler)
        self.worker = threading.Thread(target=self.serve_forever, daemon=True)
        self.worker.start()

    def publish(self, state):
        self.sequence += 1
        self.snapshot = (time.monotonic(), {**state, 'sequence': self.sequence, 'instance': self.instance})

    def __exit__(self, *args):
        self.shutdown()
        self.worker.join()
        self.server_close()


class StateHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/model':
            payload = self.server.model
        elif self.path == '/state':
            snapshot = self.server.snapshot
            if snapshot is None:
                self.send_error(503, 'Simulation has not published a state')
                return
            at, state = snapshot
            payload = {**state, 'age_s': time.monotonic()-at}
        else:
            self.send_error(404)
            return
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.send_error(405, 'Read-only simulation telemetry')
