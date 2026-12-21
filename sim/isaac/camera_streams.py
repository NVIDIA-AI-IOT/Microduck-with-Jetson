# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Send rendered frames to Pollen, the browser viewer, and the optional observer recording."""

import json
import os
import subprocess
import time
import webbrowser

import numpy as np
from pxr import UsdGeom

from .camera_capture import CameraRenderer
from .robot_io import FRAME_HEIGHT, FRAME_RATE, FRAME_WIDTH, FrameServer
from .scene_viewer import SceneViewer


OBSERVER_CAMERA = '/World/NativeObserverCamera'


class CameraStreams:
    """Render all requested views from one snapshot, with at most one capture in flight."""

    def __init__(self, args, cleanup, stage, scene_path, head_camera, viewer_target, animation_period_s, *, body_paths):
        self.frames = FrameServer(('127.0.0.1', args.frame_port))
        cleanup.callback(self.frames.server_close)
        cleanup.callback(self.frames.shutdown)
        self.output = scene_path.parent
        self.viewer = None
        self.video = None
        self.observer_frames = 0
        self.next_render_frame = 0

        camera_specs = [(head_camera, (FRAME_WIDTH, FRAME_HEIGHT))]
        self.viewer_transform = None
        if args.viewer_port is not None:
            self.viewer = cleanup.enter_context(SceneViewer(
                args.viewer_port, token=os.environ.get('DUCK_SIM_VIEWER_TOKEN'), target=viewer_target))
            width, height = map(int, os.environ.get('DUCK_SIM_VIEWER_RESOLUTION', '1280x900').split('x'))
            if width <= 0 or height <= 0:
                raise ValueError('DUCK_SIM_VIEWER_RESOLUTION requires positive width and height')
            camera = UsdGeom.Camera.Get(stage, '/CafeViewer/Camera')
            self.viewer_transform = camera.AddTransformOp()
            self.viewer.position_camera(self.viewer_transform)
            camera_specs.append((str(camera.GetPath()), (width, height)))

            launch_file = self.output / 'viewer.json'
            with os.fdopen(os.open(launch_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as stream:
                json.dump({'url': self.viewer.url}, stream)
            cleanup.callback(launch_file.unlink, missing_ok=True)
            if args.open_browser:
                webbrowser.open(self.viewer.url)
            print(f'NATIVE_SCENE_VIEWER http://127.0.0.1:{args.viewer_port}/', flush=True)

        if args.observer_video:
            camera_specs.append((OBSERVER_CAMERA, (1280, 720)))
            log = cleanup.enter_context((self.output / 'observer-ffmpeg.log').open('w'))
            self.video = subprocess.Popen(
                ['ffmpeg', '-n', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '1280x720',
                 '-framerate', str(FRAME_RATE), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'ultrafast',
                 '-crf', '20', '-pix_fmt', 'yuv420p', str(args.observer_video)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
            )
            cleanup.callback(self.video.wait, timeout=20)
            cleanup.callback(self.video.stdin.close)
            self.timestamps = cleanup.enter_context(args.observer_video.with_suffix('.frames.jsonl').open('x'))

        self.renderer = CameraRenderer(
            scene_path, camera_specs, body_paths,
            viewer_transform=self.viewer_transform, animation_period_s=animation_period_s,
        )
        cleanup.callback(self.renderer.close)

    def update(self, sim_time, links, pawn):
        captured = self.renderer.receive()
        if captured is not None:
            stamp, images = captured
            self.frames.publish(stamp, images[0])
            if self.viewer is not None:
                self.viewer.publish(images[1])
            if self.video is not None:
                rgb = images[-1].tobytes()
                self.video.stdin.write(rgb)
                self.observer_frames += 1
                if self.observer_frames == 30:
                    (self.output / 'observer-preview.ppm').write_bytes(b'P6\n1280 720\n255\n' + rgb)
                self.timestamps.write(json.dumps({'wall': time.time(), 'monotonic': time.monotonic()}) + '\n')
                self.timestamps.flush()

        if self.renderer.idle and sim_time * FRAME_RATE >= self.next_render_frame:
            self.next_render_frame = int(sim_time * FRAME_RATE) + 1
            if self.viewer is not None:
                self.viewer.position_camera(self.viewer_transform)
            # The body paths list follows Newton’s link order, with the pawn last.
            self.renderer.submit(round(sim_time * 1e9), np.vstack((links, pawn)))
