# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Associate a visual target with measured depth; never infer range from box size."""
import json
import math
import re
from statistics import median
from ..tof_guard import finite


APPROACH_LANE_HALF_WIDTH_M = .145
APPROACH_LANE_RANGE_M = .66
OBSTACLE_CONFIRM_M = .08
BEAK_REACH_M = .18


def vector(value, n):
    """Read a finite sensor vector of the expected length."""
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(finite(v) for v in value):
        raise RuntimeError('Missing or invalid sensor geometry')
    return list(value)


def rotate(q, v):
    """Rotate a 3D vector by a quaternion in WXYZ order."""
    w, x, y, z = vector(q, 4)
    vx, vy, vz = vector(v, 3)
    if abs(w*w + x*x + y*y + z*z - 1) > .02:
        raise RuntimeError('Invalid sensor orientation')
    return [
        (1 - 2*(y*y + z*z))*vx + 2*(x*y - z*w)*vy + 2*(x*z + y*w)*vz,
        2*(x*y + z*w)*vx + (1 - 2*(x*x + z*z))*vy + 2*(y*z - x*w)*vz,
        2*(x*z - y*w)*vx + 2*(y*z + x*w)*vy + (1 - 2*(x*x + y*y))*vz,
    ]


def beam_point(beam, distance, tof):
    ray=vector(beam,3)
    if abs(sum(x*x for x in ray)-1)>.02:raise RuntimeError('Invalid ToF beam direction')
    point=rotate(tof.get('quat'),[x*distance for x in ray])
    return [a+b for a,b in zip(point,vector(tof.get('pos'),3))]


def project_point(point,cam,intrinsics,rotation, *, upright_camera=False):
    relative=[a-b for a,b in zip(point,vector(cam.get('pos'),3))]
    q=vector(cam.get('quat'),4);x,y,z=rotate([q[0],-q[1],-q[2],-q[3]],relative)
    if z<=.01:raise RuntimeError('Target depth is outside the camera view')
    x/=z;y/=z
    if upright_camera:
        # robot.state.frames.camera is upright CV2. media.video intrinsics describe the raw frame.
        x,y = {0:(x,y), 90:(y,-x), 180:(-x,-y), 270:(-y,x)}[rotation]
    r2=x*x+y*y
    k1,k2,p1,p2,k3=vector(intrinsics.get('distortion') or [0]*5,5)
    radial=1+k1*r2+k2*r2*r2+k3*r2*r2*r2
    xd=x*radial+2*p1*x*y+p2*(r2+2*x*x);yd=y*radial+p1*(r2+2*y*y)+2*p2*x*y
    for key in ('fx','fy','cx','cy','width','height'):
        if not finite(intrinsics.get(key)):raise RuntimeError('Camera intrinsics unavailable')
    if min(intrinsics['fx'],intrinsics['fy'],intrinsics['width'],intrinsics['height'])<=0:
        raise RuntimeError('Invalid camera intrinsics')
    u=(intrinsics['fx']*xd+intrinsics['cx'])/intrinsics['width']
    v=(intrinsics['fy']*yd+intrinsics['cy'])/intrinsics['height']
    if rotation==0:return u,v
    if rotation==90:return 1-v,u
    if rotation==180:return 1-u,1-v
    if rotation==270:return v,1-u
    raise RuntimeError('Camera rotation is unknown')


def level_rotation(state):
    """Rotate trunk coordinates into the odometry frame using IMU tilt and odometry yaw."""
    w, x, y, z = vector((state.get('imu') or {}).get('quat'), 4)
    yaw, = vector([(state.get('odom') or {}).get('yaw')], 1)
    imu_yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    half_angle = (yaw-imu_yaw)/2
    c, s = math.cos(half_angle), math.sin(half_angle)
    return [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]


def tof_points(robot, model):
    """Fresh axial ToF returns transformed into the robot trunk frame."""
    state, tof = robot['state'], robot['tof']
    ts, tt = state.get('t_ns'), tof.get('robot_t_ns')
    ages = [tof.get('receive_age_s'), robot['shared_control'].get('telemetry_age_s')]
    beams, zones = model.get('tof_beams') or [], tof.get('zones') or []
    if (not tof.get('available') or len(beams) != 64 or len(zones) != 64
            or type(ts) is not int or type(tt) is not int or abs(ts-tt) > 150_000_000
            or any(not finite(age) or not 0 <= age <= .15 for age in ages)):
        raise RuntimeError('A synchronized ToF frame is required to project range measurements')
    beam_state = robot.get('tof_state', state)
    if 'tof_state' in robot and beam_state.get('t_ns') != tt:
        raise RuntimeError('The ToF pose does not match the range measurement')
    # A beam hit is expressed at range acquisition. Carry it through odometry
    # into the trunk frame at camera exposure before projecting onto the image.
    if beam_state is not state:
        from_beam = level_rotation(beam_state)
        w, x, y, z = level_rotation(state)
        to_camera_trunk = [w, -x, -y, -z]
        translation = [a-b for a, b in zip(vector(beam_state['odom']['position'], 3),
                                            vector(state['odom']['position'], 3))]
    points = {}
    for i, (beam, zone) in enumerate(zip(beams, zones)):
        distance = zone.get('distance_m')
        if zone.get('kind') == 'range' and finite(distance) and distance > 0:
            ray = vector(beam, 3)
            if ray[0] <= 0:
                raise RuntimeError('Invalid forward ToF beam')
            point = beam_point(ray, distance/ray[0], beam_state['frames']['tof'])
            if beam_state is not state:
                offset = rotate(from_beam, point)
                point = rotate(to_camera_trunk, [v+d for v, d in zip(offset, translation)])
            points[i] = point
    return points


def lane_profile(points, state, heading, excluded=()):
    """Check a body-width strip along a candidate heading using this ToF frame only."""
    rotation = level_rotation(state)
    direction = state['odom']['yaw'] + heading
    c, s = math.cos(direction), math.sin(direction)
    trunk_height = state['odom']['position'][2]
    coverage = [0., 0.]
    hits = {}
    for index, point in points.items():
        x, y, z = rotate(rotation, point)
        ahead, left = c*x+s*y, -s*x+c*y
        height = z+trunk_height
        if ahead <= 0 or abs(left) > APPROACH_LANE_HALF_WIDTH_M or not -.04 <= height <= .32:
            continue
        if abs(left) > .012:
            side = int(left > 0)
            coverage[side] = max(coverage[side], ahead)
        if index not in excluded and height > .035 and ahead <= APPROACH_LANE_RANGE_M:
            hits[index] = (ahead, left, height)
    # Spatial hit confirmation adapted from Pollen Robotics MicroDuck's autod.
    # Unlike autod's cross-frame check, these points come from the current frame.
    # https://github.com/pollen-robotics/microduck/blob/56424efe58b7de40efcf3b2d3a5cd169ee83a182/autod/src/obstacle.rs
    patch = [
        point for index, point in hits.items()
        if any(other != index and math.dist(point, hit) <= OBSTACLE_CONFIRM_M
               for other, hit in hits.items())
    ]
    first = min(patch, default=None)
    return {'seen_m': min(coverage), 'nearest_hit_m': min((p[0] for p in hits.values()), default=None),
            'blocker': {'ahead_m': first[0], 'left_m': median(y for x, y, _ in patch if x <= first[0]+OBSTACLE_CONFIRM_M),
                        'beak_gap_m': max(0., first[0]-BEAK_REACH_M)} if first else None}


def broad_foreground_patch(inside, depths, points, pixels, box, state):
    """A loose camera box can contain both the object and its background depth edge."""
    rotation = level_rotation(state)
    position = vector(state['odom']['position'], 3)
    world = {i: [a + b for a, b in zip(position, rotate(rotation, points[i]))] for i in inside}
    left, top, right, bottom = box
    center = ((left + right) / 2, (top + bottom) / 2)
    # Use the middle of the named object as the seed. Ignore the floor and very
    # thin silhouettes, which are already handled by ordinary boundary matching.
    central = [i for i, p in world.items() if p[2] > .035
               and abs(pixels[i][0] - center[0]) <= (right - left) * .25
               and abs(pixels[i][1] - center[1]) <= (bottom - top) * .25]
    if not central:
        return []
    seed = min(central, key=lambda i: math.dist(pixels[i], center))
    tolerance = max(.05, .14 * depths[seed])
    patch, queue = {seed}, [seed]
    edge_rows = set()
    while queue:
        i = queue.pop()
        for j in (i - 8, i + 8, i - 1, i + 1):
            if j not in depths or abs(i % 8 - j % 8) > 1:
                continue
            if i // 8 == j // 8 and depths[j] - depths[i] > max(.08, .18 * depths[i]):
                edge_rows.add(i // 8)
            if j in world and j not in patch and world[j][2] > .035 and abs(depths[j] - depths[seed]) <= tolerance:
                patch.add(j)
                queue.append(j)
    if len(patch) < 4 or len({i // 8 for i in patch}) < 2 or len({i % 8 for i in patch}) < 2:
        return []
    return sorted(patch) if len(edge_rows) >= 2 else []


def associate_target(box, image, robot, model, capture_delay, *, broad_target=False):
    """Project measured returns. A box overlapping a smooth background cannot establish target depth."""
    state, tof = robot.get('state') or {}, robot.get('tof') or {}
    ts, tt = state.get('t_ns'), tof.get('robot_t_ns')
    ages = [tof.get('receive_age_s'), (robot.get('shared_control') or {}).get('telemetry_age_s')]
    video_age = image.get('frame_age_ms')
    if (type(ts) is not int or type(tt) is not int or abs(ts-tt)>150_000_000
            or not finite(video_age) or not 0 <= video_age <= 150
            or any(not finite(age) or not 0 <= age <= .15 for age in ages)):
        return {'status':'unsynchronized'}
    if 'capture_t_ns' in image:
        if image['capture_t_ns'] != ts or (robot.get('tof_state') or {}).get('t_ns') != tt:
            return {'status':'unsynchronized'}
    elif not 0 <= capture_delay <= .15 or any(abs(age+capture_delay-video_age/1000) > .15 for age in ages):
        return {'status':'unsynchronized'}
    k = image.get('intrinsics') or {}
    if (not model or not k or image.get('rotation') not in (0,90,180,270)
            or not k.get('calibrated') and k.get('source') != 'sim'
            or not k.get('width') or not k.get('height') or not image.get('raw_height')
            or abs(image['raw_width']/image['raw_height'] - k['width']/k['height'])>.01):
        return {'status':'uncalibrated_resolution'}
    beams = model.get('tof_beams') or []
    zones = tof.get('zones') or []
    if not tof.get('available') or len(beams)!=64 or len(zones)!=64:
        return {'status':'no_depth_frame'}
    frames = state.get('frames') or {}
    camera = frames['camera']
    pixels, points, depths = {}, {}, {}
    left,top,right,bottom = box
    all_points = tof_points(robot, model)
    for index, point in all_points.items():
        depth = zones[index]['distance_m']
        if sum((p-c)*v for p,c,v in zip(point,camera['pos'],rotate(camera['quat'],[0,0,1]))) <= .01:
            continue
        pixels[index] = project_point(point,camera,k,image['rotation'],upright_camera=True)
        points[index], depths[index] = point, depth
    inside = {i for i,(u,v) in pixels.items() if left < u < right and top < v < bottom}
    result = {'status':'no_beam_on_target' if not inside else 'depth_ambiguous',
              'seq':tof['seq'], 'zones_in_box':sorted(inside),
              'axial_m_in_box':{i:depths[i] for i in sorted(inside)},
              'projected_uv':{i:[round(u,4),round(v,4)] for i,(u,v) in pixels.items()}}
    # Require a connected foreground patch with a farther horizontal neighbour outside
    # the box. The floor can fill an entire box and vary strongly from top to bottom.
    remaining = set(inside)
    candidates = []
    while remaining:
        seed = min(remaining, key=depths.get)
        remaining.remove(seed)
        patch, queue = [seed], [seed]
        tolerance = max(.025, .06*depths[seed])
        while queue:
            i = queue.pop()
            for j in (i-8,i+8,i-1,i+1):
                if (j in remaining and abs(i%8-j%8)<=1 and abs(depths[j]-depths[seed])<=tolerance):
                    remaining.remove(j)
                    patch.append(j)
                    queue.append(j)
        if len(patch) >= 2 and any(
                j in depths and j not in inside and j//8 == i//8 and depths[j]-depths[i] > tolerance
                for i in patch for j in (i-1, i+1)):
            candidates.append(patch)
    # Keep the visual target (and its immediate box margin) out of obstacle selection.
    # If it covers the entire image the controller has no separate blocker evidence.
    excluded = {i for i,(u,v) in pixels.items()
                if left-.045 <= u <= right+.045 and top-.035 <= v <= bottom+.035}
    lane = lane_profile(all_points, state, 0., excluded)
    result['lane_seen_m'] = lane['seen_m']
    if lane['blocker']:
        result['path_blocker'] = lane['blocker']
    if broad_target and len(candidates) != 1 and len(inside) >= 12:
        patch = broad_foreground_patch(inside, depths, points, pixels, box, state)
        if patch:
            candidates = [patch]
            result['association'] = 'broad_foreground'
    if len(candidates)!=1:
        return result
    patch, = candidates
    trunk = [median(points[i][axis] for i in patch) for axis in range(3)]
    orientation = level_rotation(state)
    offset = rotate(orientation, trunk)
    position = vector(state['odom'].get('position'),3)
    point = [p + d for p, d in zip(position, offset)]
    return {**result,'status':'measured','target_m':median(depths[i]/beams[i][0] for i in patch),
            'horizontal_m':math.hypot(*offset[:2]),
            'trunk_point_m':trunk,'odom_point_m':point,'zones':sorted(patch)}


def upright_ray(pixel, image):
    """Undistorted ray in the upright image axes used by mediad."""
    u, v = vector(pixel, 2)
    if not 0 <= u <= 1 or not 0 <= v <= 1:
        raise ValueError('The point must be visible inside the camera image')
    k = image['intrinsics']
    if not (k.get('calibrated') or k.get('source') == 'sim'):
        raise ValueError('The camera requires calibrated intrinsics')
    width, height, fx, fy, cx, cy = vector([k.get(key) for key in
        ('width', 'height', 'fx', 'fy', 'cx', 'cy')], 6)
    if min(width, height, fx, fy) <= 0 or (width, height) != (image['raw_width'], image['raw_height']):
        raise ValueError('Calibration dimensions do not match the stream')
    rotation = image['rotation']
    u, v = {0:(u,v), 90:(v,1-u), 180:(1-u,1-v), 270:(1-v,u)}[rotation]
    xd, yd = (u*width-cx)/fx, (v*height-cy)/fy
    x, y = xd, yd
    k1,k2,p1,p2,k3 = vector(k.get('distortion') or [0]*5, 5)
    for _ in range(12):
        r2 = x*x+y*y
        radial = 1+r2*(k1+r2*(k2+r2*k3))
        if abs(radial) < .01:
            raise ValueError('Camera distortion inversion failed')
        nx = (xd-2*p1*x*y-p2*(r2+2*x*x))/radial
        ny = (yd-p1*(r2+2*y*y)-2*p2*x*y)/radial
        if math.hypot(nx-x, ny-y) < 1e-8:
            x, y = nx, ny
            break
        x, y = nx, ny
    else:
        raise ValueError('Camera distortion inversion did not converge')
    x,y = {0:(x,y), 90:(-y,x), 180:(-x,-y), 270:(y,-x)}[rotation]
    return [x, y]


def visual_target_box(answer):
    """Decode one Cosmos grounding box in 0–1000 image coordinates."""
    if not isinstance(answer, str):
        raise RuntimeError('The camera could not locate a unique target')
    text = answer.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S | re.I)
    if fence:
        text = fence[1]
    compact = re.fullmatch(r'\[\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*\]', text)
    if compact:
        coords = list(map(int, compact.groups()))
    else:
        try:
            objects = json.loads(text)
        except ValueError:
            objects = []
        if isinstance(objects, list) and len(objects) == 1 and isinstance(objects[0], dict):
            coords = vector(objects[0].get('bbox_2d'), 4)
        elif isinstance(objects, list) and len(objects) == 4 and all(finite(v) for v in objects):
            coords = objects
        else:
            raise RuntimeError('The camera could not locate a unique target')
    left, top, right, bottom = [value / 1000 for value in coords]
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1) or (right-left)*(bottom-top) < .002:
        raise RuntimeError('The target is too small or poorly located to approach')
    return [left, top, right, bottom]


def target_heading(sighting):
    """Target bearing relative to the body, from the measured head yaw and upright image."""
    image = sighting.get('image') or {}
    intrinsics = image.get('intrinsics') or {}
    quarter_turn = image.get('rotation') in (90, 270)
    width = intrinsics.get('height' if quarter_turn else 'width')
    focal = intrinsics.get('fy' if quarter_turn else 'fx')
    left, _, right, _ = sighting['bbox']
    offset = .5 - (left+right)/2
    camera_angle = math.atan(offset*width/focal) if width and focal else math.radians(offset*45)
    return sighting['pose_before']['head'][2] + camera_angle


def box_iou(first, second):
    """Intersection over union of two (left, top, right, bottom) boxes."""
    overlap = (max(0, min(first[2], second[2]) - max(first[0], second[0]))
               * max(0, min(first[3], second[3]) - max(first[1], second[1])))
    union = box_area(first) + box_area(second) - overlap
    return overlap / union


def box_area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)
