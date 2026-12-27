"""Go2 topic names backed by a single frozen pole_lidar.sample_lidar scan.

This is a simulator JSON view. The exported sparse grid, zlib codec, pagination
and frame conventions are local choices, not a DDS serializer or Unitree codec.
The SDK field references used for timestamps, grids and device state are:
https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/go2/HeightMap_.hpp
https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/go2/VoxelMapCompressed_.hpp
https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/go2/LidarState_.hpp
https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/ros2/PointCloud2_.hpp
"""
from base64 import b64encode
from math import atan2, degrees, floor, isfinite
from struct import Struct
from zlib import compress

from pole_lidar import MAX_RANGE_M, MIN_RANGE_M, MOUNT_POSITION_M, ELEVATION_DEG, AZIMUTH_DEG


TOPICS = [
    "rt/utlidar/cloud",
    "rt/utlidar/cloud_base",
    "rt/utlidar/cloud_deskewed",
    "rt/utlidar/height_map_array",
    "rt/utlidar/voxel_map_compressed",
    "rt/utlidar/lidar_state",
]
_CELL_M = .1
_VOXEL = Struct("<HHH")
_AXES = "+x forward, +y left, +z up (m)"
_BODY = "Go2 root link; " + _AXES
_SENSOR = "simulated LiDAR mount, axes parallel to Go2 root link; " + _AXES


def _xyz(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 3
            or any(type(v) not in (float, int) or not isfinite(v) for v in values)):
        raise ValueError("Expected three finite LiDAR coordinates in metres.")
    return list(values)


def _page(result, items, offset, limit):
    data = items[offset:offset+limit]
    end = offset + len(data)
    result.update(offset=offset, max_points=limit, total_count=len(items),
                  returned_count=len(data), next_offset=end if end < len(items) else None)
    return data


def _bin(metres):
    # The scanner rounds to millimetres. Avoid placing e.g. 0.3 in bin 2.
    return floor(round(metres / _CELL_M, 9))


def _grid(result, points, dimension, offset, limit):
    mount = result["mount_position_m"][:dimension]
    radius = result["range_m"]["max"]
    low = [_bin(x-radius) for x in mount]
    widths = [_bin(x+radius)-i+1 for x, i in zip(mount, low)]
    result.update(resolution_m=_CELL_M, origin_m=[round(i*_CELL_M, 6) for i in low],
                  indexing="zero-based xyz, x fastest; origin is lower corner of cell 0",
                  coverage="visible endpoints only; unobserved cells unknown, no free-space inference")
    occupied = {}
    for point in points:
        key = tuple(_bin(v)-i for v, i in zip(point, low))
        if any(i < 0 or i >= width for i, width in zip(key, widths)):
            raise ValueError("Return falls outside the declared LiDAR range.")
        # Each height cell records the highest observed surface, never hidden ground.
        occupied[key] = max(point[2], occupied.get(key, point[2]))
    keys = sorted(occupied, key=lambda k: k[::-1])
    subset = _page(result, keys, offset, limit)
    if dimension == 2:
        result.update(width=widths[0], height=widths[1], cell_fields=["ix", "iy", "max_z_m"],
                      cells=[[*key, occupied[key]] for key in subset])
    else:
        # Both representations describe exactly this page, not an accumulated map.
        raw = b"".join(_VOXEL.pack(*key) for key in subset)
        result.update(width=widths, voxel_fields=["ix", "iy", "iz"],
                      voxels=[list(key) for key in subset], src_size=len(raw),
                      encoding="base64(zlib(little-endian uint16 xyz triples)); simulator only",
                      data_base64=b64encode(compress(raw)).decode("ascii"))


def read_lidar(topic, scan, args=None):
    """Read a frozen scan without advancing the robot or accessing the world.

    center_deg and width_deg select mount-relative azimuth (positive left).
    max_points bounds each page of hits or unique cells. Pass next_offset back
    as offset on the same frozen scan and sector until it is None. State is a
    single summary of the full scan, with sector_hit_count given separately.
    """
    if topic not in TOPICS:
        raise ValueError("Unsupported Go2 LiDAR topic.")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("LiDAR arguments must be an object.")
    center = args.get("center_deg", 0)
    width = args.get("width_deg", 360)
    limit = args.get("max_points", 24)
    offset = args.get("offset", 0)
    if (type(center) not in (int, float) or not -180 <= center <= 180
            or type(width) not in (int, float) or not 0 < width <= 360
            or type(limit) is not int or not 1 <= limit <= 64
            or type(offset) is not int or offset < 0):
        raise ValueError("Use center_deg [-180,180], width_deg (0,360], max_points 1..64 and offset >= 0.")
    mount = _xyz(scan.get("mount_position_m", MOUNT_POSITION_M))
    ranges = scan.get("range_m", {"min": MIN_RANGE_M, "max": MAX_RANGE_M})
    stamp = scan["time_s"]
    if not isfinite(stamp) or not 0 <= ranges["min"] < ranges["max"] <= MAX_RANGE_M:
        raise ValueError("Invalid simulated LiDAR timestamp or range.")
    hits = []
    for p in scan["points_m"]:
        x, y, z = _xyz(p)
        az = degrees(atan2(y-mount[1], x-mount[0]))
        if abs((az-center+180) % 360-180) <= width/2:
            hits.append([x, y, z])
    result = dict(topic=topic, source="PhysX single-scan JSON; not DDS wire data", time_s=stamp,
                  frame=_BODY, mount_position_m=mount, mount_relative_to="Go2 root link",
                  range_m={"min": ranges["min"], "max": ranges["max"]},
                  center_deg=center, width_deg=width, sector_hit_count=len(hits),
                  azimuth="degrees at mount; 0 forward, positive left")
    if "frame_id" in args:
        if type(args["frame_id"]) is not int or args["frame_id"] < 0:
            raise ValueError("frame_id must be a non-negative simulation frame number.")
        result["frame_id"] = args["frame_id"]
    name = topic.rsplit("/", 1)[1]
    if name in {"cloud", "cloud_base", "cloud_deskewed"}:
        page = _page(result, hits, offset, limit)
        if name == "cloud":
            result["frame"] = _SENSOR
            page = [[round(v-o, 6) for v, o in zip(p, mount)] for p in page]
        if name == "cloud_deskewed":
            result["motion_compensation"] = "identity; all rays share one simulated instant, no rolling distortion"
        result.update(points_m=page, returned_point_count=len(page))
    elif name in {"height_map_array", "voxel_map_compressed"}:
        _grid(result, hits, 2 if name == "height_map_array" else 3, offset, limit)
    else:
        shape = scan.get("scan_shape", (len(ELEVATION_DEG), len(AZIMUTH_DEG)))
        result.update(cloud_size=len(scan["points_m"]), scan_shape=list(shape),
                      sampling="on demand, frozen pose; hardware telemetry unavailable",
                      elevation_deg=list(scan.get("elevation_deg", ELEVATION_DEG)),
                      azimuth_deg=list(scan.get("azimuth_deg", AZIMUTH_DEG)),
                      cloud_frequency=None, cloud_packet_loss_rate=None, error_state=None,
                      dirty_percentage=None, firmware_version=None, software_version=None,
                      sdk_version=None, sys_rotation_speed=None, com_rotation_speed=None,
                      cloud_scan_num=None, imu_frequency=None, imu_packet_loss_rate=None,
                      imu_rpy=None, serial_recv_stamp=None, serial_buffer_size=None,
                      serial_buffer_read=None, next_offset=None)
    return result
