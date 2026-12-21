# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step the Newton robot and exchange motor commands and sensor samples with Pollen."""

from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.version import get_version
from pxr import Gf, Usd, UsdGeom
import warp as wp

from .camera_streams import OBSERVER_CAMERA, CameraStreams
from .office_scene import build_office_scene
from .robot_articulation import SPAWN_HEIGHT_M, STANDING_JOINT_POSITIONS_RAD
from .robot_io import SERVOS, RobotIoServer, backlash_components
from .telemetry import StateServer
from .tof_sensor import CafeTof


PHYSICS_RATE = 200
CONTROL_RATE = 50
STEPS_PER_CONTROL = PHYSICS_RATE // CONTROL_RATE
PAWN_PATH = '/World/Object'


def _place_scene_cameras(stage, output, observer_video):
    spawn_xy = (.05, -.90)
    viewer_target = (.50, -.90, .18)
    animation_period_s = None
    UsdGeom.Camera.Get(stage, '/CafeViewer/Camera').CreateFocalLengthAttr(18.)

    # A follow-person session places its subject in the aisle beside the fruit stand.
    person_asset = output / 'office-person.usda'
    if person_asset.is_file():
        person_stage = Usd.Stage.Open(str(person_asset))
        if person_stage.HasAuthoredTimeCodeRange():
            animation_period_s = person_stage.GetEndTimeCode() / person_stage.GetTimeCodesPerSecond()
        person = stage.DefinePrim('/World/FollowPerson', 'Xform')
        person.GetReferences().AddReference(str(person_asset.resolve()))
        spawn_xy = (0., -2.22)
        viewer_target = (1.2, -2.22, .72)

    if observer_video:
        observer = UsdGeom.Camera.Define(stage, OBSERVER_CAMERA)
        observer.CreateFocalLengthAttr(18.)
        view = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(.95, -1.05, .95), Gf.Vec3d(.32, .30, .08), Gf.Vec3d(0, 0, 1))
        observer.AddTransformOp().Set(view.GetInverse())
    return spawn_xy, viewer_target, animation_period_s


def _warm_up_viewport(app, spawn_xy):
    from omni.kit.viewport.utility import get_active_viewport
    from omni.kit.viewport.utility.camera_state import ViewportCameraState

    app.update()
    viewport = get_active_viewport()
    camera = ViewportCameraState(viewport.camera_path, viewport)
    camera.set_position_world(Gf.Vec3d(spawn_xy[0] + .42, spawn_xy[1] - .90, .44), True)
    camera.set_target_world(Gf.Vec3d(spawn_xy[0] + .14, spawn_xy[1], .15), True)
    # Finish the initial RTX pipeline build before starting the controller clock.
    app.run_coroutine(viewport.wait_for_rendered_frames(3))


@dataclass
class BodySample:
    """The wire packet and Newton poses from the same control tick."""

    sensors: dict
    tof: dict
    encoders: np.ndarray
    joints: np.ndarray
    trunk: np.ndarray
    links: np.ndarray
    head: np.ndarray
    pawn: np.ndarray


class RobotBody:
    """Apply Pollen servo commands to the articulation and sample its output-side encoders."""

    def __init__(self, physics, root, head_name, spawn_xy, device):
        self.physics = physics
        self.device = device
        self.robot = physics.create_articulation_view(root)
        self.pawn = physics.create_rigid_body_view(PAWN_PATH)
        if self.robot.count != 1 or self.pawn.count != 1:
            raise RuntimeError(f'Newton expects one robot and pawn, found {self.robot.count} and {self.pawn.count}')
        self.names = tuple(self.robot.shared_metatype.dof_names)
        self.head_index = self.robot.shared_metatype.link_names.index(head_name)
        # The model has a fixed beak, but Pollen reserves a mouth slot in every servo packet.
        self.wire_order = np.array([
            len(self.names) if name == 'mouth' else self.names.index(name) for name in SERVOS])
        self.mouth_slot = SERVOS.index('mouth')
        self.index = wp.array([0], dtype=wp.int32, device=device)
        home = np.array([[STANDING_JOINT_POSITIONS_RAD.get(name, 0.) for name in self.names]], dtype=np.float32)
        self.home = wp.array(home, device=device)
        self.root_pose = wp.array([[*spawn_xy, SPAWN_HEIGHT_M, 0., 0., 0., 1.]], dtype=wp.float32, device=device)
        self.zero_joint_speeds = wp.zeros_like(self.home)
        self.zero_root_speeds = wp.zeros((1, 6), dtype=wp.float32, device=device)
        self.commanded = np.append(home[0], np.float32(0.))
        self.stiffness = self.robot.get_dof_stiffnesses().numpy().copy()
        self.kp = 200.
        self.stiffness_scale = 1.
        self.torque_on = True
        self.startup_held = True

    def hold_start_pose(self):
        self.robot.set_root_transforms(self.root_pose, self.index)
        self.robot.set_root_velocities(self.zero_root_speeds, self.index)
        self.robot.set_dof_positions(self.home, self.index)
        self.robot.set_dof_velocities(self.zero_joint_speeds, self.index)
        self.robot.set_dof_position_targets(self.home, self.index)
        self.physics.update_articulations_kinematic()

    def step(self, commands, previous):
        for command in commands:
            if command['op'] == 'write':
                self.commanded[self.wire_order] = command['targets']
            elif command['op'] == 'gain':
                self.kp = command['kp']
            else:
                self.torque_on = command['on']
                if self.torque_on:
                    self.startup_held = False
                    self.commanded[:] = previous.encoders

        scale = self.kp / 200 if self.torque_on else 0.
        if scale != self.stiffness_scale:
            self.robot.set_dof_stiffnesses(wp.array(self.stiffness * scale, device=self.device), self.index)
            self.stiffness_scale = scale
        if not self.startup_held:
            targets = self.commanded[:-1] - backlash_components(self.names, previous.joints)
            self.robot.set_dof_position_targets(wp.array(targets[None, :], device=self.device), self.index)
        SimulationManager.step(steps=STEPS_PER_CONTROL)
        if self.startup_held:
            self.hold_start_pose()

    def sample(self, sim_time, tof):
        joints = self.robot.get_dof_positions().numpy()[0]
        speeds = self.robot.get_dof_velocities().numpy()[0]
        trunk = self.robot.get_root_transforms().numpy()[0]
        links = self.robot.get_link_transforms().numpy()[0]
        head = links[self.head_index]
        pawn = self.pawn.get_transforms().numpy()[0]
        rotation = np.asarray(wp.quat_to_matrix(wp.quat(*trunk[3:]))).reshape(3, 3)
        encoders = np.append(joints + backlash_components(self.names, joints), 0.)
        velocities = np.append(speeds + backlash_components(self.names, speeds), 0.)
        angular_velocity = self.robot.get_root_velocities().numpy()[0, 3:]
        sensors = {
            'positions': encoders[self.wire_order].tolist(),
            'velocities': velocities[self.wire_order].tolist(),
            'imu': {
                'gyro': (rotation.T @ angular_velocity).tolist(),
                'gravity': (-rotation[2]).tolist(),
                'quat': np.roll(trunk[3:], 1).tolist(),
            },
            'trunk_z': float(trunk[2]),
            'sim_time': sim_time,
        }
        ranges = tof.read(head[:3], head[3:], pawn[:3], pawn[3:])
        return BodySample(sensors, ranges, encoders, joints, trunk, links, head, pawn)


def _record_diagnostics(body, sample, telemetry, trace):
    sensors = sample.sensors
    if telemetry is not None:
        telemetry.publish({
            'sim_time': sensors['sim_time'], 'startup_held': body.startup_held,
            'robot': {'position': sample.trunk[:3].tolist(), 'quat_wxyz': sensors['imu']['quat']},
            'pawn': {'position': sample.pawn[:3].tolist(), 'quat_xyzw': sample.pawn[3:].tolist()},
        })
    if trace is not None:
        mouth = body.wire_order[body.mouth_slot]
        trace.write(json.dumps({
            't': sensors['sim_time'], 'wall': time.monotonic(), 'trunk': sample.trunk[:3].tolist(),
            'head_position': sample.head[:3].tolist(), 'head_quat_wxyz': np.roll(sample.head[3:], 1).tolist(),
            'object': sample.pawn[:3].tolist(), 'object_quat': sample.pawn[3:].tolist(), 'held': body.startup_held,
            'mouth': float(sample.encoders[mouth]), 'mouth_target': float(body.commanded[mouth]),
            'positions': sensors['positions'], 'targets': body.commanded[body.wire_order].tolist(),
            'gravity': sensors['imu']['gravity'], 'quat': sensors['imu']['quat'],
        }) + '\n')


def _serve_body(app, args, cleanup, output, version, body, tof, cameras, telemetry):
    viewport_stage = None
    if args.gui:
        from isaacsim.physics.newton import acquire_stage

        viewport_stage = acquire_stage()
        if viewport_stage is None:
            raise RuntimeError('Cannot update the RTX viewport without an active Newton stage')
    body.hold_start_pose()
    sample = body.sample(0., tof)
    server = RobotIoServer(('127.0.0.1', args.port), sample.sensors, sample.tof)
    cleanup.callback(server.server_close)
    cleanup.callback(server.shutdown)
    print(f'NATIVE_BODY 127.0.0.1:{args.port} mouth=fixed isaac={version} physics=Newton', flush=True)

    frame = 0
    started = deadline_origin = time.monotonic()
    steady_started = None
    ready_after_frame = CONTROL_RATE
    stats = {'isaac_version': version, 'physics': 'Newton', 'drops': 0, 'steady_drops': 0, 'max_lag_s': 0.}
    trace = cleanup.enter_context((output / 'physics.jsonl').open('w', buffering=1)) if args.trace else None
    try:
        while app.is_running() and time.monotonic() - started < args.duration:
            body.step(server.requests(), sample)
            frame += 1
            sim_time = frame / CONTROL_RATE
            sample = body.sample(sim_time, tof)
            server.tof = sample.tof
            server.publish_sensors(sample.sensors)
            if telemetry is not None or trace is not None:
                _record_diagnostics(body, sample, telemetry, trace)
            if cameras is not None:
                cameras.update(sim_time, sample.links, sample.pawn)
            if viewport_stage is not None and frame % 2 == 0:
                # Pausing Kit's timeline also pauses its automatic Newton-to-Fabric sync.
                viewport_stage.update_fabric_attrs()
                app.update()

            lag = time.monotonic() - deadline_origin - sim_time
            stats['max_lag_s'] = max(stats['max_lag_s'], lag)
            if lag > .25:
                stats['drops'] += 1
                stats['steady_drops'] += int(frame > CONTROL_RATE)
                deadline_origin += lag
                if args.gui and steady_started is None:
                    ready_after_frame = frame + CONTROL_RATE
                print(f'NATIVE_LAG dropped={lag:.6f}s frame={frame}', flush=True)
            time.sleep(max(0., -lag))
            if steady_started is None and frame >= ready_after_frame:
                if cameras is None or cameras.frames.rendered is not None:
                    steady_started = time.monotonic()
                    print('NATIVE_CLOCK_READY warmup_sim_seconds=1', flush=True)
                    steady_frame = frame
    finally:
        stats.update(sim_seconds=frame / CONTROL_RATE, wall_seconds=time.monotonic() - started)
        if steady_started is not None:
            stats.update(steady_sim_seconds=(frame - steady_frame) / CONTROL_RATE,
                         steady_wall_seconds=time.monotonic() - steady_started)
        (output / 'timing.json').write_text(json.dumps(stats, indent=2))
        print('NATIVE_TIMING ' + json.dumps(stats), flush=True)


def run(args, app):
    version = get_version()[0]
    if version != '6.2.0':
        raise RuntimeError(f'The MicroDuck body requires Isaac Sim 6.2.0, found {version}')
    if args.assets is None:
        from fetch_assets import ensure_assets
        args.assets = ensure_assets()
    output = args.output or Path(tempfile.mkdtemp(prefix='microduck-native-cafe-'))
    output.mkdir(parents=True, exist_ok=True)

    stage, root, head_name, head_camera, model = build_office_scene(args.assets.resolve())
    spawn_xy, viewer_target, animation_period_s = _place_scene_cameras(stage, output, args.observer_video)
    tof = CafeTof(stage, '/World/Robot')
    if args.trace:
        (output / 'model.json').write_text(json.dumps(model, indent=2))
    scene_path = output / 'scene.usda'
    stage.GetRootLayer().Export(str(scene_path))
    usd = omni.usd.get_context()
    if not usd.open_stage(str(scene_path.resolve())):
        raise RuntimeError(f'Could not open {scene_path}')
    stage = usd.get_stage()
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())

    if not SimulationManager.switch_physics_engine('newton'):
        raise RuntimeError('Could not select Newton')
    device = 'cuda:0'
    SimulationManager.setup_simulation(dt=1 / PHYSICS_RATE, device=device)
    timeline = omni.timeline.get_timeline_interface()
    with ExitStack() as cleanup:
        telemetry = None
        if args.state_port is not None:
            telemetry = cleanup.enter_context(StateServer(args.state_port, model))
            print(f'NATIVE_SIM_STATE http://127.0.0.1:{telemetry.server_address[1]}/state read-only', flush=True)
        if args.gui:
            _warm_up_viewport(app, spawn_xy)

        timeline.play()
        app.update()
        app.update()
        SimulationManager.initialize_physics()
        physics = tensors.create_simulation_view('warp', stage_id=usd.get_stage_id(), backend='newton')
        timeline.pause()
        app.update()
        cleanup.callback(timeline.stop)
        physics.set_subspace_roots('/')
        body = RobotBody(physics, root, head_name, spawn_xy, device)
        cameras = None
        if args.camera:
            cameras = CameraStreams(
                args, cleanup, stage, scene_path, head_camera, viewer_target, animation_period_s,
                body_paths=(*body.robot.link_paths[0], PAWN_PATH),
            )
        _serve_body(app, args, cleanup, output, version, body, tof, cameras, telemetry)
