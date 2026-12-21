# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP endpoints and browser asset access for the live dashboard."""

import copy
from http.server import BaseHTTPRequestHandler
import json
import re
import secrets
import socket
from urllib.parse import urlsplit
from ..config import ROOT
from .. import config
from ..transport.browser_camera import MAX_JPEG_BYTES
from .app import BusyError

STATIC_FILES = {
    "/": "live.html",
    **{
        "/" + name: name
        for name in (
            "live.css",
            "live.js",
            "live_camera.js",
            "stock_control.js",
            "live/telemetry.js",
            "live/activity.js",
            "live/connection.js",
            "live/views.js",
            "images/jetson-orin-nano.png",
        )
    },
}


def make_handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def response_headers(self, status, kind, length=None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            camera = getattr(app.bridge, "camera", None)
            camera_host = getattr(camera, "host", None)
            camera_source = (" ws://" + camera_host + ":" + str(config.SIGNAL_PORT)) if isinstance(camera_host, str) and camera_host else ""
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; connect-src 'self'"
                + camera_source
                + "; media-src 'self' blob:; img-src 'self' blob:; script-src 'self'; style-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )
            self.end_headers()

        def data(self, status, data, kind="application/json"):
            self.response_headers(status, kind, len(data))
            self.wfile.write(data)

        def json(self, status, value):
            self.data(status, json.dumps(value).encode())

        def host_ok(self):
            return self.headers.get("Host") in hosts

        def do_GET(self):
            if not self.host_ok():
                return self.json(403, {"error": "Use localhost."})
            path = urlsplit(self.path).path
            try:
                if path == "/api/status":
                    return self.json(200, app.status())
                if path == "/api/robot-connections":
                    manager = getattr(app, "provider_configuration", None)
                    if manager is None:
                        return self.json(404, {"error": "Robot connection settings are unavailable"})
                    return self.json(200, manager.robot_connections())
                if path == "/api/provider-config":
                    manager = getattr(app, "provider_configuration", None)
                    if manager is None:
                        return self.json(404, {"error": "Robot provider settings are unavailable"})
                    return self.json(200, manager.public())
                camera_match = re.fullmatch(r"/api/provider/cameras/([A-Za-z0-9_-]{1,128})/frame", path)
                if camera_match:
                    display = getattr(app.bridge, "display_frame", None)
                    if display is None:
                        return self.json(404, {"error": "Provider camera is unavailable"})
                    try:
                        image, kind = display(camera_match[1])
                        return self.data(200, image, kind)
                    except (OSError, RuntimeError, ValueError, KeyError):
                        return self.json(503, {"error": "This provider camera is not ready"})
                if path == "/api/connection":
                    return self.json(200, app.connection_info())
                if path in {"/api/sim-view", "/api/sim-frame"}:
                    scene_view = getattr(app, "scene_view", None)
                    if scene_view is None:
                        return self.json(404, {"error": "Simulation viewer is not configured"})
                    try:
                        if path == "/api/sim-view":
                            return self.json(200, scene_view.info())
                        image, kind = scene_view.frame()
                        return self.data(200, image, kind)
                    except (OSError, RuntimeError, ValueError, KeyError, IndexError):
                        return self.json(
                            503, {"error": "Isaac scene view is not ready. Keep the simulation running."}
                        )
                match = re.fullmatch("/api/runs/([a-f0-9]{32})", path)
                if match:
                    with app.lock:
                        run = copy.deepcopy(app.runs.get(match[1]))
                    return self.json(200 if run else 404, run or {"error": "Unknown request."})
                if path not in STATIC_FILES:
                    return self.json(404, {"error": "Not found"})
                name = STATIC_FILES[path]
                kind = {
                    "html": "text/html; charset=utf-8",
                    "css": "text/css; charset=utf-8",
                    "js": "text/javascript; charset=utf-8",
                    "png": "image/png",
                }[name.rsplit(".", 1)[-1]]
                return self.data(200, (ROOT / "static" / name).read_bytes(), kind)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                return

        def do_POST(self):
            if not self.host_ok():
                return self.json(403, {"error": "Invalid host."})
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                return self.json(403, {"error": "Cross-origin request refused."})
            if not secrets.compare_digest(self.headers.get("X-Duck-Token", ""), app.token):
                return self.json(403, {"error": "Refresh the dashboard before sending a command."})
            path = urlsplit(self.path).path
            capture = re.fullmatch("/api/camera/frame/([a-f0-9]{32})", path)
            if capture:
                return self.receive_camera_frame(capture[1])
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.json(415, {"error": "JSON required."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                maximum = 65536 if path == "/api/control/poll" else (16384 if path.startswith("/api/provider/") else 2048)
                if not 0 < length <= maximum:
                    raise ValueError("Request too large or empty.")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete request.")
                payload = json.loads(raw)
                return self.handle_command(path, payload)
            except BusyError as exc:
                return self.json(409, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                return self.json(400, {"error": str(exc)})
            except (OSError, RuntimeError) as exc:
                return self.json(503, {"error": str(exc)[-700:]})

        def handle_command(self, path, payload):
            manager = getattr(app, "provider_configuration", None)
            if path in {"/api/provider/test", "/api/provider/connect", "/api/robot-connect"}:
                if manager is None:
                    return self.json(404, {"error": "Robot provider settings are unavailable"})
                if path.endswith("/test"):
                    return self.json(200, manager.test(payload))
                result = manager.connect_mode(payload) if path == "/api/robot-connect" else manager.connect(payload)
                try:
                    self.json(202, result)
                    self.wfile.flush()
                finally:
                    # Persisted switch must complete even if the browser disconnects.
                    manager.reconnect_after_response()
                return
            if manager is not None and manager.switching and path != "/api/stop":
                return self.json(409, {"error": "The robot connection is changing; wait for reconnection"})
            if path == "/api/provider/cameras/select":
                if not isinstance(payload, dict) or set(payload) != {"camera_id"}:
                    raise ValueError("Camera selection requires camera_id")
                camera_id = payload["camera_id"]
                if not isinstance(camera_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", camera_id):
                    raise ValueError("Invalid camera ID")
                select = getattr(app.bridge, "select_display", None)
                if select is None:
                    return self.json(404, {"error": "Provider camera selection is unavailable"})
                return self.json(200, select(camera_id))
            if path == "/api/camera/poll":
                return self.json(200, app.bridge.camera.poll(payload))
            if path == "/api/control/poll":
                return self.json(200, app.bridge.control_poll(payload))
            if path == "/api/sim-view":
                scene_view = getattr(app, "scene_view", None)
                if scene_view is None:
                    return self.json(404, {"error": "Simulation viewer is not configured"})
                return self.json(200, scene_view.select(payload))
            if path == "/api/chat":
                return self.json(202, app.start(payload))
            if path == "/api/sim/reset":
                if not app.scene_reset_launcher:
                    return self.json(404, {"error": "Scene reset is unavailable"})
                if (
                    not isinstance(payload, dict)
                    or set(payload) != {"chat_id"}
                    or (payload["chat_id"] is not None and not isinstance(payload["chat_id"], str))
                ):
                    raise ValueError("Scene reset requires the current chat ID")
                return self.json(200, app.reset_scene_and_chat(payload["chat_id"]))
            if path == "/api/chat/reset":
                if payload != {}:
                    raise ValueError("Refresh chat accepts no arguments.")
                return self.json(200, app.reset_chat())
            if path in {"/api/action/confirm", "/api/action/cancel"}:
                handler = getattr(
                    app, "confirm_action" if path.endswith("/confirm") else "cancel_action", None
                )
                if handler is None:
                    return self.json(404, {"error": "Action review is not enabled"})
                return self.json(202 if path.endswith("/confirm") else 200, handler(payload))
            if path == "/api/stop":
                if payload != {}:
                    raise ValueError("Stop accepts no arguments.")
                return self.json(200, app.stop())
            return self.json(404, {"error": "Not found."})

        def receive_camera_frame(self, capture_id):
            try:
                if self.headers.get("Content-Type") != "image/jpeg":
                    raise ValueError("JPEG required")
                length = int(self.headers.get("Content-Length", "0"))
                if not 4 <= length <= MAX_JPEG_BYTES:
                    raise ValueError("Image too large or empty")
                self.connection.settimeout(2)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete image")
                geometry = None
                if self.headers.get("X-Camera-Rotation") is not None:
                    geometry = {
                        "rotation": int(self.headers["X-Camera-Rotation"]),
                        "raw_width": int(self.headers.get("X-Camera-Raw-Width", "0")),
                        "raw_height": int(self.headers.get("X-Camera-Raw-Height", "0")),
                    }
                app.bridge.camera.receive(
                    capture_id,
                    self.headers.get("X-Camera-Client", ""),
                    raw,
                    float(self.headers.get("X-Frame-Age-Ms", "nan")),
                    geometry,
                )
                return self.json(200, {"accepted": True})
            except (ValueError, OSError) as exc:
                return self.json(400, {"error": str(exc)})

    return Handler
