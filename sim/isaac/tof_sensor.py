# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic VL53L5CX-style geometry for the café's native ToF protocol."""

import math

import numpy as np
import warp as wp
from pxr import Sdf, Usd, UsdGeom

GRID = 8
MAX_DEPTH_M = 4.
_FOV_DEG = 45.


@wp.kernel
def _cast(
    room: wp.uint64, pawn: wp.uint64,
    sensor_pos: wp.vec3, sensor_rot: wp.quat,
    pawn_pos: wp.vec3, pawn_rot: wp.quat,
    rays: wp.array(dtype=wp.vec3), depths: wp.array(dtype=float),
):
    zone = wp.tid()
    local_ray = rays[zone]
    ray = wp.quat_rotate(sensor_rot, local_ray)
    distance = float(MAX_DEPTH_M)
    world_hit = wp.mesh_query_ray(room, sensor_pos, ray, distance)
    if world_hit.result:
        distance = world_hit.t
    pawn_local_origin = wp.quat_rotate_inv(pawn_rot, sensor_pos - pawn_pos)
    pawn_local_ray = wp.quat_rotate_inv(pawn_rot, ray)
    piece_hit = wp.mesh_query_ray(pawn, pawn_local_origin, pawn_local_ray, distance)
    if piece_hit.result:
        distance = piece_hit.t
    hit = world_hit.result or piece_hit.result
    # Return depth along the sensor's +X axis. read() converts metres to wire millimetres.
    depths[zone] = distance * local_ray[0] if hit else 0.


def _surface(prim):
    """Return points and polygon faces from the café's supported surface types."""
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        if points is None or indices is None or counts is None:
            return None
        faces = []
        index = 0
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        for face, count in enumerate(counts):
            if face not in holes:
                faces.append(indices[index:index + count])
            index += count
        return np.asarray(points), faces
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        points = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) * (size / 2)
        return points, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

    # Tessellate the visible sphere, cylinder and cone primitives into the same
    # static/dynamic raycast meshes. This does not change the scene colliders.
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        latitude = np.linspace(-math.pi / 2, math.pi / 2, 17)
        ring_radii, heights = radius * np.cos(latitude), radius * np.sin(latitude)
        axis = 'Z'
    elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Cone):
        cylinder = prim.IsA(UsdGeom.Cylinder)
        shape = UsdGeom.Cylinder(prim) if cylinder else UsdGeom.Cone(prim)
        radius, half = shape.GetRadiusAttr().Get(), shape.GetHeightAttr().Get() / 2
        ring_radii = [0., radius, radius if cylinder else 0., 0.]
        heights = [-half, -half, half, half]
        axis = shape.GetAxisAttr().Get()
    else:
        return None
    segments = 32
    angle = np.arange(segments) * (2 * math.pi / segments)
    points = np.array([(r * x, r * y, z) for r, z in zip(ring_radii, heights)
                       for x, y in zip(np.cos(angle), np.sin(angle))])
    points = np.roll(points, {'X': 1, 'Y': 2, 'Z': 0}[axis], axis=1)
    faces = []
    for ring in range(len(heights) - 1):
        lower = ring * segments
        upper = (ring + 1) * segments
        for i in range(segments):
            next_i = (i + 1) % segments
            faces.append((lower + i, lower + next_i, upper + next_i, upper + i))
    return points, faces


def _raycast_mesh(prims, transforms, world_to_local=None):
    """Triangulate USD surfaces into one Warp mesh in the chosen coordinate frame."""
    vertices = []
    triangles = []
    offset = 0
    for prim in prims:
        surface = _surface(prim)
        if surface is None:
            continue
        points, faces = surface
        transform = transforms.GetLocalToWorldTransform(prim)
        if world_to_local is not None:
            transform = transform * world_to_local
        # USD transforms row vectors and keeps translation in the last row.
        matrix = np.asarray(transform)
        vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
        for face in faces:
            for i in range(1, len(face) - 1):
                triangles.extend((offset + face[0], offset + face[i], offset + face[i + 1]))
        offset += len(points)

    return wp.Mesh(
        points=wp.array(np.concatenate(vertices), dtype=wp.vec3, device='cpu'),
        indices=wp.array(triangles, dtype=wp.int32, device='cpu'),
    )


class CafeTof:
    """Cast 64 beams against the static room and the pawn at its current pose."""

    def __init__(self, stage, robot_path, pawn_path='/World/Object'):
        robot_path, pawn_path = Sdf.Path(robot_path), Sdf.Path(pawn_path)
        room_prims, pawn_prims = [], []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            path = prim.GetPath()
            if path.HasPrefix(robot_path) or not prim.IsA(UsdGeom.Gprim):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            if path.HasPrefix(pawn_path):
                pawn_prims.append(prim)
            else:
                room_prims.append(prim)

        transforms = UsdGeom.XformCache()
        pawn_to_world = transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(pawn_path))
        self.room_mesh = _raycast_mesh(room_prims, transforms)
        self.pawn_mesh = _raycast_mesh(pawn_prims, transforms, pawn_to_world.GetInverse())
        site = next(prim for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)) if prim.GetName() == 'tof')
        self.mount = wp.vec3(*site.GetAttribute('xformOp:translate').Get())
        rotation = site.GetAttribute('xformOp:orient').Get()
        self.mount_rotation = wp.quat(*rotation.GetImaginary(), rotation.GetReal())
        # Pollen kinematics::tof::Reprojector: equal angular increments, row 0 up, col 0 left.
        angles = np.radians((GRID / 2 - np.arange(GRID) - .5) * _FOV_DEG / GRID)
        azimuth, elevation = np.meshgrid(angles, angles)
        rays = np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                         np.sin(elevation)], axis=-1).reshape(-1, 3)
        self.rays = wp.array(rays, dtype=wp.vec3, device='cpu')
        self.depths = wp.empty(GRID * GRID, dtype=wp.float32, device='cpu')

    def read(self, head_position, head_orientation, pawn_position, pawn_orientation):
        head = wp.quat(*head_orientation)
        sensor = wp.vec3(*head_position) + wp.quat_rotate(head, self.mount)
        orientation = head * self.mount_rotation
        wp.launch(_cast, dim=GRID * GRID,
                  inputs=[self.room_mesh.id, self.pawn_mesh.id, sensor, orientation,
                          wp.vec3(*pawn_position), wp.quat(*pawn_orientation), self.rays, self.depths],
                  device='cpu')
        depth = self.depths.numpy()
        valid = (depth > 0) & (depth <= MAX_DEPTH_M)
        # Pollen's tofd consumes status 5 for a hit and 255 for an empty zone.
        return {'rows': GRID, 'cols': GRID,
                'distance_mm': np.where(valid, np.rint(depth * 1000), 0).astype(int).tolist(),
                'status': np.where(valid, 5, 255).tolist()}
