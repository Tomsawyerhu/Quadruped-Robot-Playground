"""2D top-down odometry + LiDAR BEV minimap renderer for segment episodes."""

from __future__ import annotations

import io
import math
from typing import Iterable

import numpy as np

from go2_sdk2 import LIDAR

MAP_SIZE = 384
HEADER_H = 26
MIN_SPAN_M = 8.0
LOCAL_WINDOW_M = 3.5
OBS_CELL_M = 0.10
OBS_Z_MIN = -0.12
OBS_Z_MAX = 0.85
OBS_DIST_MIN = 0.15
OBS_DIST_MAX = 8.0


def _encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    try:
        import cv2

        ok, encoded = cv2.imencode(
            ".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            raise RuntimeError("Could not encode BEV minimap JPEG")
        return encoded.tobytes()
    except ModuleNotFoundError:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def _read_pose_and_scan(base, sdk2):
    """Read current local pose (x, y, yaw_rad) and body-frame LiDAR scan without charging sdk2_queries."""
    mock_hook = getattr(base, "_bev_telemetry", None)
    if callable(mock_hook):
        raw = mock_hook() or {}
        pose = raw.get("pose")
        pts = raw.get("points_m")
        return pose, pts

    pose = None
    native = getattr(sdk2, "native", sdk2)
    reader = getattr(native, "reader", None)
    records = getattr(reader, "records", None)
    if records:
        try:
            formatted = reader._format(records[-1], "GetSportModeState", {"imu"})
            pos = formatted.get("position")
            angles = (formatted.get("imu_state") or {}).get("rpy")
            if isinstance(pos, list) and len(pos) == 3:
                yaw = float(angles[2]) if isinstance(angles, list) and len(angles) == 3 else 0.0
                pose = (float(pos[0]), float(pos[1]), yaw)
        except Exception:
            pose = None

    points_m = None
    scan = None
    scans = getattr(native, "scans", None)
    ep = getattr(native, "ep", None)
    now = getattr(ep, "sim_time_s", None)
    if scans and now is not None and abs(scans[-1][0] - now) <= 1e-6:
        scan = scans[-1][1]
    elif callable(getattr(native, "scanner", None)) and LIDAR.keys() & getattr(native, "queries", set()):
        try:
            scan = native.scanner()
        except Exception:
            scan = None
    if isinstance(scan, dict) and isinstance(scan.get("points_m"), list):
        points_m = scan["points_m"]
    return pose, points_m


class BevMapTracker:
    """Maintains odometry trajectory and accumulated 2D LiDAR obstacles in local start frame."""

    def __init__(self, size: int = MAP_SIZE):
        self.size = int(size)
        self.trajectory: list[tuple[float, float]] = [(0.0, 0.0)]
        self.pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.occupied_cells: set[tuple[int, int]] = set()
        self.latest_obstacles: list[tuple[float, float]] = []
        self._last_frame = None
        self._turn_poses: list[tuple[float, float]] = []

    def update(self, frame: int, pose: tuple[float, float, float] | None, points_m: Iterable | None):
        if pose is not None:
            rx, ry, yaw = float(pose[0]), float(pose[1]), float(pose[2])
            if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(yaw):
                self.pose = (rx, ry, yaw)
                if self._last_frame != frame:
                    lx, ly = self.trajectory[-1]
                    if math.hypot(rx - lx, ry - ly) >= 0.02 or len(self.trajectory) == 1:
                        self.trajectory.append((rx, ry))
                    self._last_frame = frame

        rx, ry, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        current_obs: list[tuple[float, float]] = []
        if points_m:
            for pt in points_m:
                if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                    continue
                bx, by, bz = float(pt[0]), float(pt[1]), float(pt[2])
                if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(bz)):
                    continue
                if bz < OBS_Z_MIN or bz > OBS_Z_MAX:
                    continue
                dist = math.hypot(bx, by)
                if dist < OBS_DIST_MIN or dist > OBS_DIST_MAX:
                    continue
                wx = rx + c * bx - s * by
                wy = ry + s * bx + c * by
                cell = (int(math.floor(wx / OBS_CELL_M)), int(math.floor(wy / OBS_CELL_M)))
                self.occupied_cells.add(cell)
                current_obs.append((wx, wy))
        self.latest_obstacles = current_obs

    def _bounds(self) -> tuple[float, float, float, float]:
        rx, ry, _ = self.pose
        xs = [0.0, rx - LOCAL_WINDOW_M, rx + LOCAL_WINDOW_M] + [p[0] for p in self.trajectory]
        ys = [0.0, ry - LOCAL_WINDOW_M, ry + LOCAL_WINDOW_M] + [p[1] for p in self.trajectory]
        min_x, max_x = min(xs) - 0.5, max(xs) + 0.5
        min_y, max_y = min(ys) - 0.5, max(ys) + 0.5
        span = max(MIN_SPAN_M, max_x - min_x, max_y - min_y)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        half = 0.5 * span
        return cx - half, cx + half, cy - half, cy + half

    def render_rgb(self) -> np.ndarray:
        size = self.size
        pad = 14
        top = HEADER_H + pad
        bottom = size - pad
        left = pad
        right = size - pad
        inner = min(bottom - top, right - left)

        min_x, max_x, min_y, max_y = self._bounds()
        span = max_x - min_x

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            # +X (initial forward) is UP; +Y (initial left) is LEFT.
            col = int(round(left + (max_y - wy) / span * inner))
            row = int(round(top + (max_x - wx) / span * inner))
            return col, row

        img = np.full((size, size, 3), (248, 250, 252), dtype=np.uint8)
        # Header bar
        img[:HEADER_H, :, :] = (30, 41, 59)

        try:
            import cv2
        except ModuleNotFoundError:
            cv2 = None

        # Metric grid (1 m, or 2 m / 5 m when zoomed far out)
        grid_step = 1.0 if span <= 14.0 else (2.0 if span <= 28.0 else 5.0)
        gx_start = math.ceil(min_x / grid_step) * grid_step
        gy_start = math.ceil(min_y / grid_step) * grid_step
        gx = gx_start
        while gx <= max_x + 1e-6:
            _, r = to_px(gx, 0.0)
            if top <= r <= top + inner:
                color = (203, 213, 225) if abs(gx) < 1e-6 else (226, 232, 240)
                img[r, left : left + inner + 1] = color
            gx += grid_step
        gy = gy_start
        while gy <= max_y + 1e-6:
            c, _ = to_px(0.0, gy)
            if left <= c <= left + inner:
                color = (203, 213, 225) if abs(gy) < 1e-6 else (226, 232, 240)
                img[top : top + inner + 1, c] = color
            gy += grid_step

        # Border around map area
        img[top, left : left + inner + 1] = (148, 163, 184)
        img[top + inner, left : left + inner + 1] = (148, 163, 184)
        img[top : top + inner + 1, left] = (148, 163, 184)
        img[top : top + inner + 1, left + inner] = (148, 163, 184)

        # Historical accumulated LiDAR obstacles (medium-dark slate)
        cell_px = max(1, int(round(OBS_CELL_M / span * inner)))
        for ix, iy in self.occupied_cells:
            wx = (ix + 0.5) * OBS_CELL_M
            wy = (iy + 0.5) * OBS_CELL_M
            if min_x <= wx <= max_x and min_y <= wy <= max_y:
                c, r = to_px(wx, wy)
                r0, r1 = max(top, r - cell_px // 2), min(top + inner, r + cell_px // 2 + 1)
                c0, c1 = max(left, c - cell_px // 2), min(left + inner, c + cell_px // 2 + 1)
                img[r0:r1, c0:c1] = (100, 116, 139)

        # Current LiDAR scan obstacles (crimson)
        obs_r = 2 if span <= 14.0 else 1
        for wx, wy in self.latest_obstacles:
            if min_x <= wx <= max_x and min_y <= wy <= max_y:
                c, r = to_px(wx, wy)
                r0, r1 = max(top, r - obs_r), min(top + inner, r + obs_r + 1)
                c0, c1 = max(left, c - obs_r), min(left + inner, c + obs_r + 1)
                img[r0:r1, c0:c1] = (220, 38, 38)

        # Trajectory polyline (blue)
        traj_pts = [to_px(x, y) for x, y in self.trajectory]
        if cv2 is not None:
            if len(traj_pts) >= 2:
                arr = np.array(traj_pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [arr], False, (37, 99, 235), 2, cv2.LINE_AA)
            for pt in traj_pts[1:-1]:
                cv2.circle(img, pt, 2, (37, 99, 235), -1, cv2.LINE_AA)

            # Start marker 'S' (green)
            sc, sr = to_px(0.0, 0.0)
            cv2.circle(img, (sc, sr), 7, (22, 163, 74), -1, cv2.LINE_AA)
            cv2.circle(img, (sc, sr), 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                img, "S", (sc - 4, sr + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

            # Current robot pose & heading arrow (orange)
            rx, ry, yaw = self.pose
            rc, rr = to_px(rx, ry)
            # 0.5 m reference ring around robot
            ring_px = max(8, int(round(0.5 / span * inner)))
            cv2.circle(img, (rc, rr), ring_px, (234, 88, 12), 1, cv2.LINE_AA)
            # Directional triangle pointing along yaw
            arrow_len = 13.0
            wing_len = 8.0
            dx_px = -math.sin(yaw)
            dy_px = -math.cos(yaw)
            lx_px = -math.sin(yaw + 2.45)
            ly_px = -math.cos(yaw + 2.45)
            rx_px = -math.sin(yaw - 2.45)
            ry_px = -math.cos(yaw - 2.45)
            tri = np.array(
                [
                    [int(round(rc + arrow_len * dx_px)), int(round(rr + arrow_len * dy_px))],
                    [int(round(rc + wing_len * lx_px)), int(round(rr + wing_len * ly_px))],
                    [int(round(rc + wing_len * rx_px)), int(round(rr + wing_len * ry_px))],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(img, tri, (234, 88, 12), cv2.LINE_AA)
            cv2.polylines(img, [tri], True, (124, 45, 18), 1, cv2.LINE_AA)

            # Axis hints
            cv2.putText(
                img, "+X", (left + inner // 2 - 9, top + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (71, 85, 105), 1, cv2.LINE_AA,
            )
            cv2.putText(
                img, "+Y", (left + 3, top + inner // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (71, 85, 105), 1, cv2.LINE_AA,
            )

            # Header telemetry text
            dist_start = math.hypot(rx, ry)
            yaw_deg = math.degrees(yaw)
            header = f"BEV ({rx:.1f},{ry:.1f}) yaw={yaw_deg:.0f}d start={dist_start:.1f}m grid={grid_step:g}m"
            cv2.putText(
                img, header, (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (248, 250, 252), 1, cv2.LINE_AA,
            )
        else:
            # Pure-NumPy fallback when cv2 is unavailable in minimal unit-test envs
            sc, sr = to_px(0.0, 0.0)
            img[max(top, sr - 4) : min(top + inner, sr + 5), max(left, sc - 4) : min(left + inner, sc + 5)] = (22, 163, 74)
            rx, ry, _ = self.pose
            rc, rr = to_px(rx, ry)
            img[max(top, rr - 5) : min(top + inner, rr + 6), max(left, rc - 5) : min(left + inner, rc + 6)] = (234, 88, 12)

        return img

    def render_jpeg(self) -> bytes:
        return _encode_jpeg(self.render_rgb())

    def summary(self, *, record_turn: bool = True) -> dict:
        rx, ry, yaw = self.pose
        if record_turn:
            self._turn_poses.append((rx, ry))
        c, s = math.cos(yaw), math.sin(yaw)
        sectors = {"front": None, "left": None, "right": None}
        for wx, wy in self.latest_obstacles:
            dx, dy = wx - rx, wy - ry
            bx = c * dx + s * dy
            by = -s * dx + c * dy
            d = math.hypot(bx, by)
            ang = math.degrees(math.atan2(by, bx))
            if -35.0 <= ang <= 35.0:
                key = "front"
            elif 35.0 < ang <= 115.0:
                key = "left"
            elif -115.0 <= ang < -35.0:
                key = "right"
            else:
                continue
            if sectors[key] is None or d < sectors[key]:
                sectors[key] = round(d, 2)
        visited_m2 = len({(int(math.floor(x)), int(math.floor(y))) for x, y in self.trajectory})
        out = {
            "x_m": round(rx, 2),
            "y_m": round(ry, 2),
            "yaw_deg": round(math.degrees(yaw), 1),
            "dist_from_start_m": round(math.hypot(rx, ry), 2),
            "visited_m2": visited_m2,
            "clearance_m": sectors,
        }
        if record_turn and len(self._turn_poses) >= 6:
            px, py = self._turn_poses[-6]
            if math.hypot(rx - px, ry - py) < 0.50:
                out["progress_warning"] = (
                    "Net movement over the last 5 action turns is <0.5 m. Avoid oscillating or spinning "
                    "in place; turn toward an unexplored unobstructed direction on the BEV minimap."
                )
        return out


def prune_old_bev_images(items: list, bev_urls: set[str] | None) -> list:
    """Keep only the single latest BEV minimap image across all turns in request items."""
    if not bev_urls:
        return items
    hits = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        for field in ("content", "output"):
            parts = item.get(field)
            if not isinstance(parts, list):
                continue
            for j, part in enumerate(parts):
                if (
                    isinstance(part, dict)
                    and part.get("type") == "input_image"
                    and part.get("image_url") in bev_urls
                ):
                    hits.append((i, field, j))
    if len(hits) <= 1:
        return items
    drop = set(hits[:-1])
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            out.append(item)
            continue
        copied = None
        for field in ("content", "output"):
            parts = item.get(field)
            if not isinstance(parts, list):
                continue
            if any((i, field, j) in drop for j in range(len(parts))):
                if copied is None:
                    copied = dict(item)
                copied[field] = [
                    part for j, part in enumerate(parts) if (i, field, j) not in drop
                ]
        if (
            copied is not None
            and copied.get("type") == "message"
            and copied.get("role") == "user"
            and copied.get("content") == []
        ):
            continue
        out.append(item if copied is None else copied)
    return out
