# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Place the café's chess pawn in the office as one rigid body."""

import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

_VERTICES_PER_RING = 32
_DENSITY_KG_M3 = 500.0


def _mesh_volume(points, mesh):
    """Sum the signed tetrahedra formed by the origin and the mesh faces."""
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    volume = 0.0
    offset = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = points[np.asarray(indices[offset:offset + count], dtype=int)]
        for i in range(1, count - 1):
            volume += np.dot(face[0], np.cross(face[i], face[i + 1])) / 6.0
        offset += count
    return abs(volume)


def _add_body_colliders(stage, parent, points):
    # Each pair of adjacent rings bounds one convex frustum. Splitting here
    # keeps the narrow waist in the collider where the beak can grip it.
    n = _VERTICES_PER_RING
    faces = []
    for i in range(n):
        next_i = (i + 1) % n
        faces.append([i, next_i, next_i + n, i + n])
    faces.extend([list(reversed(range(n))), list(range(n, 2 * n))])
    counts = [len(face) for face in faces]
    indices = [index for face in faces for index in face]

    for ring in range(len(points) // n - 1):
        collider = UsdGeom.Mesh.Define(stage, parent.AppendChild(f"Collision{ring}"))
        ring_points = points[ring * n:(ring + 2) * n]
        collider.CreatePointsAttr([Gf.Vec3f(*point) for point in ring_points])
        collider.CreateFaceVertexCountsAttr(counts)
        collider.CreateFaceVertexIndicesAttr(indices)
        collider.CreateSubdivisionSchemeAttr("none")
        collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("convexHull")


def add_chess_pawn(stage, source, x, y, scale):
    """Copy the original body and head. Return scaled dimensions in metres and mass in kg."""
    mesh = UsdGeom.Mesh.Get(source, "/World/Pickup/Pawn")
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    # The source stores its mesh vertices in café coordinates, with the base at this XY.
    base_center = np.array([0.28, -0.045, points[:, 2].min()])
    local_points = points - base_center

    head = UsdGeom.Sphere.Get(source, "/World/Pickup/PawnHead")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(head.GetPrim())
    head_center = np.array(transform.ExtractTranslation()) - base_center
    head_scale = transform.ExtractRotationMatrix().GetRow(0).GetLength()
    head_radius = head.GetRadiusAttr().Get() * head_scale

    root = UsdGeom.Xform.Define(stage, "/World/Object")
    root.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.001))
    model = UsdGeom.Xform.Define(stage, "/World/Object/Original")
    model.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    source_frame = UsdGeom.Xform.Define(stage, "/World/Object/Original/Source")
    source_frame.AddTranslateOp().Set(Gf.Vec3d(*-base_center))
    parent = source_frame.GetPath()
    for prim in (mesh.GetPrim(), head.GetPrim()):
        path = parent.AppendChild(prim.GetName())
        Sdf.CopySpec(source.GetRootLayer(), prim.GetPath(), stage.GetRootLayer(), path)
    body_prim = stage.GetPrimAtPath(parent.AppendChild("Pawn"))
    UsdPhysics.CollisionAPI.Apply(body_prim).CreateCollisionEnabledAttr(False)
    UsdPhysics.MeshCollisionAPI.Apply(body_prim).CreateApproximationAttr("convexDecomposition")
    head_prim = stage.GetPrimAtPath(parent.AppendChild("PawnHead"))
    UsdPhysics.CollisionAPI.Apply(head_prim).CreateCollisionEnabledAttr(True)
    _add_body_colliders(stage, parent, points)

    lower = np.minimum(local_points.min(axis=0), head_center - head_radius) * scale
    upper = np.maximum(local_points.max(axis=0), head_center + head_radius) * scale
    head_volume = 4 * math.pi * head_radius**3 / 3
    mass_kg = _DENSITY_KG_M3 * (_mesh_volume(local_points, mesh) + head_volume) * scale**3
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass_kg)
    return upper - lower, float(mass_kg)
