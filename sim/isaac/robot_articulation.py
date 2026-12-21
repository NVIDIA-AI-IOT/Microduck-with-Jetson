# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contact and standing model, adapted from the original robotd body example."""

import math

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from .robot_io import FRAME_HEIGHT, FRAME_WIDTH

_ROBOT_PATH = "/World/Robot"

SPAWN_HEIGHT_M = 0.12

STANDING_JOINT_POSITIONS_RAD = {
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.453,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.453,
}

_SERVO_STIFFNESS = 0.55
_SERVO_DAMPING = 0.07
_MAX_EFFORT = 0.96

_FRICTION = 1.0
_CONTACT_STIFFNESS = 2500.0
_CONTACT_DAMPING = 100.0
_CONTACT_OFFSET_M = 0.01

_CAMERA_VERTICAL_FOV_DEG = 45.0


def build_robot_stage(robot_usd):
    """Create the ground, load the robot, and place its head camera and ToF sensor."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    ground.CreateDisplayColorAttr([Gf.Vec3f(0.5, 0.5, 0.5)])
    ground.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(20.0, 20.0, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    robot = stage.DefinePrim(_ROBOT_PATH)
    robot.GetReferences().AddReference(str(robot_usd))
    for prim in Usd.PrimRange(robot):
        prim.SetInstanceable(False)
        if prim.GetTypeName() == "NewtonActuator":
            # Isaac Sim 6.2 cannot import this asset's BAM drives. The body
            # uses the joint drives configured below to emulate the servos.
            prim.SetActive(False)
    roots = [str(prim.GetPath()) for prim in Usd.PrimRange(robot)
             if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f'Expected one articulation root in {robot_usd}, found {roots}')
    # The robot USD marks the camera and ToF sensor mounts on the head, as in Pollen's model.
    mount = next(prim for prim in Usd.PrimRange(robot) if prim.GetName() == "head_camera")
    head = mount.GetParent()
    # Pollen alpha head-local sites from kinematics/assets/alpha/robot_walk.xml.
    mount.GetAttribute("xformOp:translate").Set(Gf.Vec3d(.01175, 0., -.0735))
    tof_site = head.GetChild("tof")
    tof_site.GetAttribute("xformOp:translate").Set(Gf.Vec3d(.0143, .0225, -.0735))
    tof_site.GetAttribute("xformOp:orient").Set(Gf.Quatf(math.sqrt(.5), 0., math.sqrt(.5), 0.))
    camera = UsdGeom.Camera.Define(stage, head.GetPath().AppendChild("HeadCamera"))
    camera.AddTranslateOp().Set(mount.GetAttribute("xformOp:translate").Get())
    # The camera looks along head-local -Z. Match the orientation of Pollen's raw frames.
    camera.AddRotateZOp().Set(180.0)
    camera.CreateFocalLengthAttr(10.0)
    camera.CreateVerticalApertureAttr(20.0 * math.tan(math.radians(_CAMERA_VERTICAL_FOV_DEG / 2)))
    camera.CreateHorizontalApertureAttr(camera.GetVerticalApertureAttr().Get() * FRAME_WIDTH / FRAME_HEIGHT)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)
    return stage, roots[0], head.GetName(), str(camera.GetPath())


def configure_physics(stage):
    """Set contact properties for the scene and configure the robot’s angular drives."""
    material = UsdShade.Material.Define(stage, "/World/Contact")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(_FRICTION)
    friction.CreateDynamicFrictionAttr(_FRICTION)
    # Newton imports these authored PhysX material, collision, and joint parameters.
    compliance = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    compliance.CreateCompliantContactStiffnessAttr(_CONTACT_STIFFNESS)
    compliance.CreateCompliantContactDampingAttr(_CONTACT_DAMPING)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(_CONTACT_OFFSET_M)
            collision.CreateRestOffsetAttr(0.)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
        if not prim.GetPath().HasPrefix(_ROBOT_PATH) or not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = PhysxSchema.PhysxJointAPI.Apply(prim)
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        # USD servo gains are per degree. Passive joints model gear play with
        # no spring and take their damping from the source robot.
        if prim.GetName().startswith("passive_"):
            joint.CreateArmatureAttr(0.001)
            drive.CreateStiffnessAttr(0.0)
            damping = prim.GetAttribute("mjc:damping").Get() or 0.0
            drive.CreateDampingAttr(math.radians(damping))
        else:
            joint.CreateArmatureAttr(0.0018)
            drive.CreateStiffnessAttr(math.radians(_SERVO_STIFFNESS))
            drive.CreateDampingAttr(math.radians(_SERVO_DAMPING))
            drive.CreateMaxForceAttr(_MAX_EFFORT)
