# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render live simulator poses with Isaac's RTX renderer in a headless Kit subprocess.

The physics body runs Kit with its renderer off, so a render can never delay a control tick.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

# The first launch compiles RTX shaders (about 90 s); later launches reuse the cache.
_FIRST_FRAME_TIMEOUT_S = 600


def _kit_cache():
    """Where the worker keeps compiled shaders, beside but apart from the body's own Kit cache."""
    cache_home = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return Path(os.environ.get('DUCK_SIM_KIT_CACHE') or cache_home / 'microduck/kit-6.2') / 'camera'


class CameraRenderer:
    """Accept at most one pose snapshot at a time without blocking physics."""

    def __init__(self, scene_file, camera_specs, body_paths, *, viewer_transform=None, animation_period_s=None):
        isaac = os.environ.get('ISAAC_PATH')
        if not isaac:
            raise RuntimeError('ISAAC_PATH is not set; start the body with Isaac Sim’s python.sh')
        paths = list(body_paths)
        if viewer_transform is not None:
            paths.append(str(viewer_transform.GetAttr().GetPrim().GetPath()))
        self._process = subprocess.Popen(
            # Keep python.sh's already initialized environment, without a shell
            # wrapper that could print diagnostics into the raw frame stream.
            [sys.executable, __file__, str(scene_file), json.dumps(camera_specs), json.dumps(paths)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._capture = None
        self._viewer_transform = viewer_transform
        self._animation_period_s = animation_period_s
        self._resolutions = [resolution for _, resolution in camera_specs]

    @property
    def idle(self):
        return self._capture is None

    def submit(self, simulation_ns, body_poses):
        from pxr import Gf

        matrices = []
        for x, y, z, qx, qy, qz, qw in body_poses.tolist():
            orientation = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))
            matrix = Gf.Matrix4d(1).SetRotate(orientation)
            matrices.append(matrix.SetTranslateOnly(Gf.Vec3d(x, y, z)))
        if self._viewer_transform is not None:
            matrices.append(self._viewer_transform.Get())
        poses = [[list(row) for row in matrix] for matrix in matrices]
        self._capture = self._executor.submit(self._render, simulation_ns, poses)

    def receive(self):
        if self._capture is None or not self._capture.done():
            return None
        captured = self._capture.result()
        self._capture = None
        return captured

    def _render(self, simulation_ns, poses):
        import numpy as np

        time_s = (simulation_ns / 1e9) % self._animation_period_s if self._animation_period_s else None
        self._process.stdin.write(json.dumps({'poses': poses, 'time_s': time_s}).encode() + b'\n')
        self._process.stdin.flush()
        images = []
        for width, height in self._resolutions:
            size = width * height * 3
            data = self._process.stdout.read(size)
            if len(data) != size:
                raise RuntimeError('RTX camera worker stopped')
            images.append(np.frombuffer(data, np.uint8).reshape(height, width, 3))
        return simulation_ns, images

    def close(self):
        self._process.terminate()
        try:
            self._process.wait(timeout=10.)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._executor.shutdown(wait=True)
        self._process.stdin.close()
        self._process.stdout.close()


def _render_frames(scene, camera_specs, paths):
    # Kit logs to stdout; keep that stream for frames and send the logs to stderr.
    output = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    root = Path(tempfile.mkdtemp(prefix='microduck-rtx-'))
    cache = _kit_cache()
    cache.mkdir(parents=True, exist_ok=True)
    (root / 'cache').symlink_to(cache.resolve(), target_is_directory=True)
    # OptiX names its default cache after the user, whom the container's uid lacks; keep it with Kit's.
    os.environ.setdefault('OPTIX_CACHE_PATH', str(cache / 'optix'))
    extra_args = [
        '--portable-root', str(root),
        # Isaac's zero-delay settings: a frame shows the poses set just before it.
        '--/app/hydraEngine/waitIdle=true', '--/app/updateOrder/checkForHydraRenderComplete=1000',
        '--/log/outputStreamLevel=Warning',
    ]
    for folder in ('extsDeprecated', 'extscache'):
        if (Path(os.environ['ISAAC_PATH']) / folder).is_dir():
            extra_args.extend(('--ext-folder', str(Path(os.environ['ISAAC_PATH']) / folder)))

    from isaacsim import SimulationApp

    app = SimulationApp({'headless': True, 'renderer': 'RealTimePathTracing',
                         'multi_gpu': False, 'extra_args': extra_args})
    exit_code = 0
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Gf, UsdGeom

        context = omni.usd.get_context()
        if not context.open_stage(scene):
            raise RuntimeError(f'Could not open {scene}')
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        transforms = []
        for path in paths:
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            transforms.append(xform.MakeMatrixXform())
            # Physics reports absolute poses, including for nested articulation links.
            xform.SetResetXformStack(True)
        rep.orchestrator.set_capture_on_play(False)
        annotators = []
        for path, (width, height) in camera_specs:
            camera = UsdGeom.Camera.Get(stage, path)
            aperture = camera.GetHorizontalApertureAttr().Get()
            camera.GetVerticalApertureAttr().Set(aperture * height / width)
            annotator = rep.AnnotatorRegistry.get_annotator('rgb')
            annotator.attach([rep.create.render_product(path, (width, height))])
            annotators.append(annotator)
        timeline = omni.timeline.get_timeline_interface()

        first_frame = True
        for line in sys.stdin:
            frame = json.loads(line)
            for transform, pose in zip(transforms, frame['poses'], strict=True):
                transform.Set(Gf.Matrix4d(*[value for row in pose for value in row]))
            if frame['time_s'] is not None:
                timeline.set_current_time(frame['time_s'])
            # The first frame waits while RTX compiles its shaders.
            deadline = time.monotonic() + (_FIRST_FRAME_TIMEOUT_S if first_frame else 5)
            while True:
                rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
                images = [annotator.get_data() for annotator in annotators]
                if all(getattr(image, 'ndim', 0) == 3 for image in images):
                    for image, (_, (width, height)) in zip(images, camera_specs, strict=True):
                        if image.shape not in ((height, width, 3), (height, width, 4)) or image.dtype != np.uint8:
                            raise RuntimeError(f'Unexpected RTX frame: {image.shape}, {image.dtype}')
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('RTX produced no camera frame')
            if first_frame:
                print('NATIVE_CAMERA_RENDERER RTX RealTimePathTracing ready', file=sys.stderr, flush=True)
                first_frame = False
            for image in images:
                output.write(np.ascontiguousarray(image[..., :3]).tobytes())
            output.flush()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        app.close(exit_code=exit_code)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    _render_frames(sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]))
