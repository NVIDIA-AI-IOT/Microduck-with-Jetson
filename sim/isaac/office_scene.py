# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose the office café around the stock walking robot."""

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from . import robot_articulation
from .chess_pawn import add_chess_pawn


def _add_approach_targets(stage):
    """Place three static, camera-visible targets on separate paths down the office aisle."""
    parent = UsdGeom.Xform.Define(stage, '/World/ApproachTargets').GetPath()
    cube = UsdGeom.Cube.Define(stage, parent.AppendChild('GreenCube'))
    cube.CreateSizeAttr(.14)
    ball = UsdGeom.Sphere.Define(stage, parent.AppendChild('BlueBall'))
    ball.CreateRadiusAttr(.075)
    # Newton's MuJoCo solver accepts a mesh collider but cannot import UsdGeom.Cone.
    cone = UsdGeom.Mesh.Define(stage, parent.AppendChild('RedCone'))
    segments, radius, half_height = 32, .085, .10
    angles = [math.tau * segment / segments for segment in range(segments)]
    cone.CreatePointsAttr([(radius * math.cos(angle), radius * math.sin(angle), -half_height)
                           for angle in angles] + [(0., 0., half_height)])
    sides = [(segment, (segment + 1) % segments, segments) for segment in range(segments)]
    cone.CreateFaceVertexCountsAttr([3] * segments + [segments])
    cone.CreateFaceVertexIndicesAttr([index for side in sides for index in side]
                                    + list(reversed(range(segments))))
    # Newton uses the authored mesh. RTX subdivides its surface for the display,
    # preserving the pointed tip and the hard edge around the flat base.
    cone.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.catmullClark)
    cone.CreateCornerIndicesAttr([segments])
    cone.CreateCornerSharpnessesAttr([UsdGeom.Mesh.SHARPNESS_INFINITE])
    cone.CreateCreaseIndicesAttr([*range(segments), 0])
    cone.CreateCreaseLengthsAttr([segments + 1])
    cone.CreateCreaseSharpnessesAttr([UsdGeom.Mesh.SHARPNESS_INFINITE])

    # Kit's High Quality setting refines the visible silhouettes of curved primitives.
    for shape in (ball, cone):
        prim = shape.GetPrim()
        prim.CreateAttribute('refinementEnableOverride', Sdf.ValueTypeNames.Bool).Set(True)
        prim.CreateAttribute('refinementLevel', Sdf.ValueTypeNames.Int).Set(2)
    layer = stage.GetEditTarget().GetLayer()
    layer.customLayerData = {**layer.customLayerData, 'refinementOverrideImplVersion': 0}

    for shape, center, color in (
        (cube, (.83, -.52, .07), 'Green'),
        (ball, (.94, -.90, .075), 'Blue'),
        (cone, (.80, -1.29, .10), 'Red'),
    ):
        shape.AddTranslateOp().Set(center)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        material = UsdShade.Material.Get(stage, '/World/Materials/' + color)
        binding = UsdShade.MaterialBindingAPI.Apply(shape.GetPrim())
        binding.Bind(material)
        binding.Bind(UsdShade.Material.Get(stage, '/World/Contact'), materialPurpose='physics')


def build_office_scene(assets: Path):
    """Build the office, then place the dynamic pawn and the external viewing camera."""
    robot_usd = assets / 'microduck_allcollisions_backlash.usd'
    stage, root, head, camera_path = robot_articulation.build_robot_stage(robot_usd)

    cafe = Usd.Stage.Open(str(assets / 'cafe_scene_flat.usdc'))
    # Copy the floor props and materials that fetch_assets prepared into the robot's stage.
    for path in ('/World/Pickup', '/World/RedBox', '/World/Materials'):
        Sdf.CopySpec(cafe.GetRootLayer(), path, stage.GetRootLayer(), path)

    asset = Path(__file__).resolve().parents[1] / 'data' / 'office_cafe.usdz'
    office = UsdGeom.Xform.Define(stage, '/World/OfficeCafe')
    office.GetPrim().GetReferences().AddReference(str(asset))
    office.AddTranslateOp().Set((1.5, 0, 0))
    office.AddRotateZOp().Set(-90.)
    # The robot's ground collider supports the photographed terrazzo surface.
    stage.OverridePrim('/World/OfficeCafe/Room/Terrazzo').SetActive(False)

    # Imported furniture and props stay fixed. Only the robot and the new pawn move.
    for prim in list(stage.Traverse()):
        if prim.GetPath().HasPrefix(Sdf.Path('/World/Robot')):
            continue
        if prim.IsA(UsdPhysics.Joint):
            stage.RemovePrim(prim.GetPath())
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)

    for name in ('Pawn', 'PawnHead'):
        stage.RemovePrim('/World/Pickup/' + name)
    pad = stage.GetPrimAtPath('/World/Pickup/PawnPad')
    UsdPhysics.CollisionAPI(pad).GetCollisionEnabledAttr().Set(False)
    pad.GetAttribute('xformOp:translate').Set((.32, .01, .0003))
    pad.GetAttribute('xformOp:scale').Set((.25, .24, .0003))
    dimensions, mass = add_chess_pawn(stage, cafe, x=.32, y=.01, scale=.30)

    bowl = stage.GetPrimAtPath('/World/OfficeCafe/SnackCounter/WhiteBowl')
    if bowl:
        # Back the static 50 mm-radius interior floor below its visible surface.
        # A fast-falling pawn can cross the thin shell in one physics step.
        floor = UsdGeom.Cylinder.Define(stage, bowl.GetPath().AppendChild('FloorSupport'))
        floor.CreateRadiusAttr(.050)
        floor.CreateHeightAttr(.040)
        floor.AddTranslateOp().Set((0., 0., .0046 - .020))
        floor.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

    robot_articulation.configure_physics(stage)
    camera = UsdGeom.Camera.Define(stage, '/CafeViewer/Camera')
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 100.))
    _add_approach_targets(stage)
    return stage, root, head, camera_path, {
        'robot_usd': str(robot_usd), 'mouth_actuated': False,
        'object_size_m': dimensions.tolist(), 'object_mass_kg': mass,
    }
