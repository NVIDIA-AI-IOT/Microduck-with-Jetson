# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback browser access to the spectator camera. All USD writes stay on the sim thread."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlencode, urlsplit

from PIL import Image
from pxr import Gf

# Azimuth and elevation in degrees, orbit radius in meters.
VIEWS = {
    'perspective': (80., 12., 1.3),
    'top': (0., 89., 3.),
    'front': (0., 0., 2.5),
    'side': (90., 0., 2.5),
}

_PAGE = Path(__file__).with_suffix('.html').read_bytes()


class SceneViewer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port, *, token=None, target=None):
        self.token = token or secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.pose = VIEWS['perspective']
        self.target = Gf.Vec3d(*target) if target is not None else Gf.Vec3d(.2, .28, .08)
        self.frame = None
        super().__init__(('127.0.0.1', port), SceneHandler)
        self.url = f'http://127.0.0.1:{self.server_port}/?' + urlencode({'token': self.token})
        self.worker = threading.Thread(target=self.serve_forever, daemon=True)
        self.worker.start()

    def __exit__(self, *args):
        self.shutdown()
        self.worker.join()
        self.server_close()

    def set_camera(self, payload):
        with self.lock:
            if isinstance(payload, dict) and set(payload) == {'view'}:
                view = payload['view']
                if not isinstance(view, str) or view not in VIEWS:
                    raise ValueError('Unknown camera preset')
                self.pose = VIEWS[view]
                return {'view': view}
            if not isinstance(payload, dict) or set(payload) != {'orbit', 'zoom'}:
                raise ValueError('Expected a camera preset or orbit and zoom')
            orbit = payload['orbit']
            if not isinstance(orbit, list) or len(orbit) != 2:
                raise ValueError('Orbit requires a horizontal and vertical angle')
            delta_azimuth, delta_elevation, zoom = (*orbit, payload['zoom'])
            if not all(type(v) in (int, float) and -360. <= v <= 360. for v in (*orbit, zoom)):
                raise ValueError('Invalid camera offset')
            azimuth, elevation, distance = self.pose
            zoom_factor = math.exp(max(-2., min(2., zoom)))
            self.pose = (
                (azimuth + delta_azimuth) % 360,
                max(-10., min(89., elevation + delta_elevation)),
                max(.35, min(12., distance * zoom_factor)),
            )
            return {'ok': True}

    def position_camera(self, transform):
        with self.lock:
            azimuth, elevation, distance = self.pose
        azimuth, elevation = math.radians(azimuth), math.radians(elevation)
        target = self.target
        horizontal = distance * math.cos(elevation)
        eye = target + Gf.Vec3d(-horizontal * math.cos(azimuth), -horizontal * math.sin(azimuth),
                               distance * math.sin(elevation))
        transform.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())

    def publish(self, rgb):
        buffer = BytesIO()
        Image.fromarray(rgb).save(buffer, format='JPEG', quality=92)
        self.frame = buffer.getvalue()


class SceneHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # The launch URL contains an owner token.

    def authorized_path(self):
        target = urlsplit(self.path)
        token = parse_qs(target.query).get('token', [''])[0]
        if not secrets.compare_digest(token.encode(), self.server.token.encode()):
            self.send_error(403)
            return None
        return target.path

    def send_data(self, data, mime):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.authorized_path()
        if path == '/':
            self.send_data(_PAGE, 'text/html; charset=utf-8')
        elif path == '/frame.jpg':
            frame = self.server.frame
            if frame is None:
                self.send_error(503)
            else:
                self.send_data(frame, 'image/jpeg')
        elif path is not None:
            self.send_error(404)

    def do_POST(self):
        path = self.authorized_path()
        if path is None:
            return
        if path != '/camera':
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 1024 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Expected a short JSON camera request')
            result = self.server.set_camera(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError):
            self.send_error(400)
            return
        self.send_data(json.dumps(result).encode(), 'application/json')
