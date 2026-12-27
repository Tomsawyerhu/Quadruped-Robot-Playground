"""Bounded simulated Go2 proprioception history on the physics timeline."""

from collections import deque
from dataclasses import dataclass
import json
from math import atan2, degrees, floor, isfinite, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile


HISTORY_WINDOW_S = 100.0
HISTORY_PERIOD_S = 0.02
MAX_HISTORY_SAMPLES = 32
SENSOR_FIELDS = ("odometry", "orientation", "imu", "joints", "foot_contacts")
_FOOT_NAMES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
_CONTACT_THRESHOLD_N = 1.0
_TIME_TOLERANCE_S = 1e-8


@dataclass(frozen=True)
class KinematicSample:
    position_w: tuple[float, ...]
    quaternion_w: tuple[float, ...]
    linear_velocity_w: tuple[float, ...]
    angular_velocity_w: tuple[float, ...]
    gravity_direction_b: tuple[float, ...]
    joint_position: tuple[float, ...]
    joint_velocity: tuple[float, ...]
    applied_joint_torque: tuple[float, ...]
    foot_support_force: tuple[float, ...]
    foot_position_w: tuple[tuple[float, ...], ...]
    foot_velocity_w: tuple[tuple[float, ...], ...]


def _quat_product(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    )


def _conjugate(q):
    w, x, y, z = q
    return w, -x, -y, -z


def _rotate(q, vector):
    return _quat_product(_quat_product(q, (0.0, *vector)), _conjugate(q))[1:]


def _unit_quaternion(quat):
    norm = sqrt(sum(x*x for x in quat))
    if norm == 0 or not isfinite(norm):
        raise ValueError("Sensor history requires a finite root link quaternion.")
    return tuple(x / norm for x in quat)


def _numbers(values, decimals=4):
    return [round(value, decimals) for value in values]


def _cross(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return (ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx)


def _foot_kinematics_body(raw, inverse):
    positions, velocities = [], []
    for foot_position, foot_velocity in zip(raw.foot_position_w, raw.foot_velocity_w):
        relative = tuple(foot - root for foot, root in zip(foot_position, raw.position_w))
        rotational_velocity = _cross(raw.angular_velocity_w, relative)
        relative_velocity = tuple(foot - root - rotation for foot, root, rotation in
                                  zip(foot_velocity, raw.linear_velocity_w, rotational_velocity))
        positions.append(_numbers(_rotate(inverse, relative)))
        velocities.append(_numbers(_rotate(inverse, relative_velocity)))
    return positions, velocities


class SensorHistory:
    def __init__(self, take_sample, joint_names, gravity_w):
        self.take_sample = take_sample
        self.joint_names = tuple(joint_names)
        self.gravity_w = tuple(gravity_w)
        self.records = deque()
        self.next_nominal_s = 0.0
        self.start_position = self.start_inverse_orientation = None
        self.previous_velocity_w = None

    def capture(self, now, *, force=False):
        """Take one real simulation sample, avoiding duplicate reads at one tick."""
        if self.records and now < self.records[-1]["time_s"]:
            raise ValueError("Sensor history time cannot go backward within an episode.")
        if self.records and now == self.records[-1]["time_s"]:
            return
        due = now + _TIME_TOLERANCE_S >= self.next_nominal_s
        if not due and not force:
            return

        raw = self.take_sample()
        quaternion = _unit_quaternion(raw.quaternion_w)
        inverse = _conjugate(quaternion)
        accel = None
        if self.records:
            elapsed = now - self.records[-1]["time_s"]
            specific_force_w = tuple((v-old)/elapsed - gravity for v, old, gravity in
                                     zip(raw.linear_velocity_w, self.previous_velocity_w, self.gravity_w))
            accel = _numbers(_rotate(inverse, specific_force_w))
        else:
            self.start_position = raw.position_w
            self.start_inverse_orientation = inverse

        displacement = tuple(current - initial for current, initial in zip(raw.position_w, self.start_position))
        relative = _quat_product(self.start_inverse_orientation, quaternion)
        w, x, y, z = relative
        yaw_ccw = degrees(atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
        foot_positions, foot_velocities = _foot_kinematics_body(raw, inverse)
        self.records.append({
            "time_s": now,
            "odometry": {
                "position_since_start_m": _numbers(_rotate(self.start_inverse_orientation, displacement)),
                "yaw_ccw_deg": round(yaw_ccw, 3),
                "linear_velocity_body_m_s": _numbers(_rotate(inverse, raw.linear_velocity_w)),
            },
            "orientation": {
                "relative_quaternion_wxyz": _numbers(relative, 6),
                "gravity_direction_body": _numbers(raw.gravity_direction_b),
            },
            "imu": {
                "gyro_body_rad_s": _numbers(_rotate(inverse, raw.angular_velocity_w)),
                "specific_force_body_m_s2": accel,
            },
            "joints": {
                "position_rad": _numbers(raw.joint_position),
                "velocity_rad_s": _numbers(raw.joint_velocity),
                "applied_torque_nm": _numbers(raw.applied_joint_torque),
            },
            "foot_contacts": {
                "contact": [force >= _CONTACT_THRESHOLD_N for force in raw.foot_support_force],
                "peak_vertical_force_n": _numbers(raw.foot_support_force, 2),
                "position_body_m": foot_positions,
                "velocity_body_m_s": foot_velocities,
            },
        })
        self.previous_velocity_w = raw.linear_velocity_w
        if due:
            self.next_nominal_s = (floor((now + _TIME_TOLERANCE_S) / HISTORY_PERIOD_S) + 1) * HISTORY_PERIOD_S
        cutoff = now - HISTORY_WINDOW_S - _TIME_TOLERANCE_S
        while self.records[0]["time_s"] < cutoff:
            self.records.popleft()

    def read(self, *, start_time_s=None, end_time_s=None, sensors=None, max_samples=8):
        if not self.records:
            raise RuntimeError("No samples have been recorded for this episode.")
        if type(max_samples) is not int or not 1 <= max_samples <= MAX_HISTORY_SAMPLES:
            raise ValueError(f"max_samples must be an integer from 1 to {MAX_HISTORY_SAMPLES}.")
        if sensors is None:
            sensors = SENSOR_FIELDS
        if not isinstance(sensors, (list, tuple)) or not sensors or any(sensor not in SENSOR_FIELDS for sensor in sensors):
            raise ValueError("sensors must be a nonempty list of available proprioceptive fields.")
        selected = list(dict.fromkeys(sensors))
        oldest, newest = self.records[0]["time_s"], self.records[-1]["time_s"]
        end = newest if end_time_s is None else _timestamp(end_time_s)
        start = max(0.0, end - 1.0) if start_time_s is None else _timestamp(start_time_s)
        if start > end:
            raise ValueError("start_time_s must be less than or equal to end_time_s.")

        nearest = start == end and oldest <= start <= newest
        if nearest:
            records = [min(self.records, key=lambda record: (abs(record["time_s"] - start), record["time_s"]))]
        else:
            records = [record for record in self.records if start <= record["time_s"] <= end]
        count = len(records)
        if count > max_samples:
            records = ([records[-1]] if max_samples == 1 else
                       [records[round(i*(count-1)/(max_samples-1))] for i in range(max_samples)])
        result = {
            "source": "simulated_physx_proprioception",
            "history_window_s": HISTORY_WINDOW_S, "sampling_period_s": HISTORY_PERIOD_S,
            "available_start_s": oldest, "available_end_s": newest,
            "start_time_s": start, "end_time_s": end,
            "truncated_before_oldest": start < oldest, "clamped_after_current": end > newest,
            "sensors": selected, "nearest_for_exact_time": nearest,
            "matched_samples": count, "returned_samples": len(records),
            "samples": [{"time_s": record["time_s"], **{key: record[key] for key in selected}} for record in records],
        }
        if "joints" in selected:
            result["joint_names"] = self.joint_names
            result["joint_torque_source"] = "Simulated actuator torque after actuator clipping."
        if "foot_contacts" in selected:
            result["foot_names"] = _FOOT_NAMES
            result["foot_contact_threshold_n"] = _CONTACT_THRESHOLD_N
            result["foot_kinematics"] = "Link origin and its velocity relative to the rotating Go2 root link frame."
        if "imu" in selected:
            result["imu_accelerometer"] = "Root-link specific force estimated from adjacent sampled velocities and gravity; null at reset."
        return result

    def write_jsonl(self, path):
        """Write one complete numeric snapshot per line and return its sample count."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged = None
        try:
            with NamedTemporaryFile("w", dir=destination.parent, prefix=destination.name+".",
                                    encoding="utf-8", delete=False) as handle:
                staged = Path(handle.name)
                for record in self.records:
                    handle.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            staged.replace(destination)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        return len(self.records)


def _timestamp(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("History bounds must be finite nonnegative simulation timestamps.")
    return float(value)


def create_episode_history(episode):
    import torch

    data = episode.robot.data
    contacts = episode.robot_contact
    foot_ids, foot_names = contacts.find_bodies(list(_FOOT_NAMES), preserve_order=True)
    link_ids, link_names = episode.robot.find_bodies(list(_FOOT_NAMES), preserve_order=True)
    if tuple(foot_names) != _FOOT_NAMES or tuple(link_names) != _FOOT_NAMES:
        raise RuntimeError(f"The Go2 foot body order is unavailable: {foot_names}, {link_names}.")
    contact_indices = torch.tensor(foot_ids, dtype=torch.long, device=episode.env.device)
    link_indices = torch.tensor(link_ids, dtype=torch.long, device=episode.env.device)
    joint_names = tuple(episode.robot.joint_names)
    joint_count = len(joint_names)
    feet_count = len(_FOOT_NAMES)

    def triplets(values):
        return tuple(values[i:i+3] for i in range(0, len(values), 3))

    def take_sample():
        force_history = contacts.data.net_forces_w_history[0, :, :, 2]
        vertical_forces = force_history.index_select(1, contact_indices).amax(dim=0).clamp_min(0)
        feet = data.body_link_state_w[0].index_select(0, link_indices)
        raw = tuple(torch.cat((data.root_link_state_w[0], data.projected_gravity_b[0],
                               data.joint_pos[0], data.joint_vel[0], data.applied_torque[0], vertical_forces,
                               feet[:, :3].reshape(-1), feet[:, 7:10].reshape(-1))).tolist())
        joint_end = 16 + 3*joint_count
        force_end = joint_end + feet_count
        foot_position_end = force_end + 3*feet_count
        return KinematicSample(raw[:3], raw[3:7], raw[7:10], raw[10:13], raw[13:16],
                               raw[16:16+joint_count], raw[16+joint_count:16+2*joint_count],
                               raw[16+2*joint_count:joint_end], raw[joint_end:force_end],
                               triplets(raw[force_end:foot_position_end]), triplets(raw[foot_position_end:]))

    return SensorHistory(take_sample, joint_names, episode.env.cfg.sim.gravity)
