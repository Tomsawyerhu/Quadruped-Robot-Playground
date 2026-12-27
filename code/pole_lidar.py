"""Frozen body-frame 3D lidar scans of the Isaac Lab arena's PhysX colliders."""

from math import atan2, cos, degrees, isfinite, radians, sin, sqrt


MOUNT_POSITION_M = (0.10, 0.0, 0.22)
MIN_RANGE_M, MAX_RANGE_M = 0.08, 4.0
AZIMUTH_DEG = tuple(index * 7.5 for index in range(-24, 24))
ELEVATION_DEG = (-24, -12, 0, 12, 24)
ROBOT_PRIM = "/World/envs/env_0/Robot"


def _ray(azimuth_deg, elevation_deg):
    azimuth, elevation = radians(azimuth_deg), radians(elevation_deg)
    return (cos(elevation)*cos(azimuth), cos(elevation)*sin(azimuth), sin(elevation))


BEAMS = tuple(_ray(azimuth, elevation) for elevation in ELEVATION_DEG for azimuth in AZIMUTH_DEG)


def _body_rotation(quaternion):
    w, x, y, z = quaternion
    length = sqrt(sum(value * value for value in quaternion))
    if not isfinite(length) or length == 0.0:
        raise ValueError("Lidar needs a valid root link orientation.")
    w, x, y, z = w/length, x/length, y/length, z/length
    return (
        (1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
        (2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x)),
        (2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y)),
    )


def _rotate(matrix, vector):
    return tuple(sum(a*b for a, b in zip(row, vector)) for row in matrix)


def _is_robot(path, robot_prim=ROBOT_PRIM):
    path = str(path)
    return path == robot_prim or path.startswith(robot_prim + "/")


def _scan(query, float3, position, quaternion, robot_prim=ROBOT_PRIM):
    rotation = _body_rotation(quaternion)
    mount_w = _rotate(rotation, MOUNT_POSITION_M)
    origin = float3(*(x+y for x, y in zip(position, mount_w)))
    points = []
    for beam in BEAMS:
        closest = None

        def collect(hit):
            nonlocal closest
            distance = float(hit.distance)
            if (not _is_robot(hit.rigid_body, robot_prim) and not _is_robot(hit.collision, robot_prim)
                    and isfinite(distance) and 0 <= distance <= MAX_RANGE_M
                    and (closest is None or distance < closest)):
                closest = distance
            return True

        direction = float3(*_rotate(rotation, beam))
        query.raycast_all(origin, direction, MAX_RANGE_M, collect)
        if closest is not None and closest >= MIN_RANGE_M:
            points.append([round(offset + component*closest, 3)
                           for offset, component in zip(MOUNT_POSITION_M, beam)])
    return points


def sample_lidar(episode, *, robot_prim=ROBOT_PRIM):
    """Cast all beams without advancing simulation. Call on the Isaac owner thread."""
    from carb import Float3
    from omni.physx import get_physx_scene_query_interface

    if not episode.env.cfg.sim.enable_scene_query_support:
        raise RuntimeError("PhysX scene queries must be enabled before constructing the lidar episode.")
    pose = episode.robot.data.root_link_state_w[0, :7].tolist()
    samples = _scan(get_physx_scene_query_interface(), Float3, pose[:3], pose[3:7], robot_prim)
    return {
        "time_s": round(episode.ticks * episode.env.step_dt, 6),
        "frame": "Go2 root link; +x forward, +y left, +z up",
        "mount_position_m": MOUNT_POSITION_M,
        "azimuth_deg": AZIMUTH_DEG,
        "elevation_deg": ELEVATION_DEG,
        "range_m": {"min": MIN_RANGE_M, "max": MAX_RANGE_M},
        "scan_shape": (len(ELEVATION_DEG), len(AZIMUTH_DEG)),
        "returns": "Nearest visible collider per beam; robot self-returns filtered, empty beams omitted",
        "points_m": samples,
    }


def lidar_view(scan, args):
    """Select one bounded azimuth sector from a recorded scan."""
    center = args.get("center_deg", 0)
    width = args.get("width_deg", 360)
    limit = args.get("max_points", 24)
    if (type(center) not in (int, float) or not -180 <= center <= 180
            or type(width) not in (int, float) or not 0 < width <= 360
            or type(limit) is not int or not 1 <= limit <= 64):
        raise ValueError("Use a valid LiDAR azimuth sector and a point limit from 1 to 64.")
    mount_x, mount_y, _ = scan.get("mount_position_m", (0, 0, 0))
    points = [
        [round(point[0], 3), round(point[1], 3), round(point[2], 3)]
        for point in scan["points_m"]
        if width == 360 or abs((degrees(atan2(point[1] - mount_y, point[0] - mount_x))
                               - center + 180) % 360 - 180) <= width / 2
    ]
    count = len(points)
    if count > limit:
        points = [points[index * count // limit] for index in range(limit)]
    frame = {"frame_id": args["frame_id"]} if "frame_id" in args else {}
    return {**{name: value for name, value in scan.items()
               if name not in {"points_m", "azimuth_deg", "returns"}}, **frame,
            "center_deg": center, "width_deg": width,
            "sector_hit_count": count, "returned_point_count": len(points), "points_m": points}
