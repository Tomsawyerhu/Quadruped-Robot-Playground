"""Build platform-independent Isaac Go2 replay plans from recorded actuator receipts.

The actor never needs network access or the original model. The recorded positions
are used only as references for verification, never written to the simulation.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
from math import degrees, dist, hypot, isfinite, remainder, sqrt, tau
from pathlib import Path
import re

DT = .02
SETTLE = 24
MAX_XYZ_M, MAX_YAW_DEG, MAX_GRAVITY_Z = .02, 2., .02
TRACK = ("x_m", "y_m", "z_m", "yaw_rad", "gravity_z")
KINDS = {"MoveForward", "MoveBackward", "StopMove"}
POSTURES = {"Pose": ("flag",), "Euler": ("roll", "pitch", "yaw"),
            "StandUp": (), "StandDown": (), "Sit": (), "RiseSit": ()}
FORMAT = "go2-physx-50hz-v1"


@dataclass(frozen=True)
class Action:
    step: int
    start_tick: int
    ticks: int
    vx: float
    vy: float
    yaw_rate: float
    duration_s: float
    posture_name: str | None = None
    posture_args: tuple = ()


@dataclass(frozen=True)
class ReplayPlan:
    task_id: str
    actions: tuple[Action, ...]
    substeps: dict
    ticks: int
    terminal_reason: str
    agent_steps: int
    step_ticks: tuple[int, ...]
    trajectory: tuple[tuple[float, ...], ...]
    trajectory_sha256: str
    source_sha256: str
    scene_sha256: str
    policy_sha256: str
    policy_data_sha256: str
    model: str
    harness: str


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _ticks(seconds):
    t = round(float(seconds) / DT)
    require(t >= 0 and abs(float(seconds) - t * DT) < 1e-7, f"Off-clock timestamp {seconds}")
    return t


def _track(row):
    values = tuple(float(row[key]) for key in TRACK)
    require(all(map(isfinite, values)), "Non-finite recorded pose")
    return values


def _schedule(data, folder, task, commands):
    if not data:
        return {}
    require(data["policy_dt"] == DT, "Different substep clock")
    output = dict(intervals=data["intervals"], policy_dt=DT)
    for name in ("cylinder_replay", "contact_rebuild", "split_tick"):
        if name not in data:
            continue
        pin = data[name]
        command = next((a for a in commands if a.step == pin["step"]), None)
        require(command is not None, f"{name} references a missing command")
        if name == "cylinder_replay":
            require(pin["start_tick"] == command.start_tick and pin["value"] is True
                    and pin["setting"] == "/physics/collisionApproximateCylinders", "Different cylinder plan")
        else:
            saved = json.loads((folder / "contact-restore.json").read_bytes())
            require(saved["pin"] == pin and pin["episode"] == task and saved["mode"] == "rebuild_cylinders"
                    and saved["tick"] == pin["tick"] == command.start_tick and saved["duration_s"] == 0
                    and saved["action_before"] == saved["action_after"]
                    and saved["counter_before"] == saved["counter_after"]
                    and saved["property_hashes"] == saved["restored_properties"]
                    and all(0 <= x <= 2e-6 for x in saved["max_delta"].values()),
                    "Contact checkpoint failed its original verification")
        output[name] = pin
    # One historical recovery subdivided only a suffix of an action. The
    # interval boundaries already encode this, including constant-speed runs.
    return output


def _validate(plan):
    require(re.fullmatch(r"(?:0[1-9]|1[0-2])-(search|order|path|qa)", plan.task_id), "Unknown task")
    require(len(plan.step_ticks) == plan.agent_steps + 1 and 0 < plan.agent_steps <= 100, "Invalid step count")
    require(plan.actions and plan.actions[0] == Action(0, 0, SETTLE, 0., 0., 0., .48), "Missing spawn settle")
    tick = 0
    previous = -1
    clock = []
    for command in plan.actions:
        require(previous < command.step <= plan.agent_steps and tick == command.start_tick
                and command.ticks == _ticks(command.duration_s) and 0 < command.ticks <= 100,
                "Reordered or discontinuous physical commands")
        require(abs(command.vx) <= .65 and abs(command.vy) <= .35 and abs(command.yaw_rate) <= 1,
                "Velocity outside Go2 SDK2 limits")
        if command.posture_name:
            require(command.posture_name in POSTURES and not any((command.vx, command.vy, command.yaw_rate))
                    and len(command.posture_args) == len(POSTURES[command.posture_name]), "Invalid posture")
        clock.extend([tick] * (command.step - previous - 1))
        tick += command.ticks
        clock.append(tick)
        previous = command.step
    clock.extend([tick] * (plan.agent_steps - previous))
    require(tuple(clock) == plan.step_ticks and tick == plan.ticks == len(plan.trajectory) - 1,
            "Physical duration and step ledger disagree")
    last = 0
    for start, end, factor in plan.substeps.get("intervals", []):
        require(last <= start < end <= tick and factor in (2, 4, 8, 16, 32, 64, 128)
                and any(not a.posture_name and a.start_tick <= start < end <= a.start_tick + a.ticks
                        for a in plan.actions), "Unmatched PhysX integration interval")
        last = end
    return plan


def _motion(step, tick, row, raw, can_stop):
    action, feedback = row["action"], row["feedback"]
    name, args = action["name"], action["args"]
    require(raw["name"] == row["tool"] == row["name"] == name == feedback["method"],
            f"Different tool at step {step}")
    # Terra's strict argument schema fills omitted optional fields with JSON null.
    parsed = {k: v for k, v in json.loads(raw["raw_arguments"]).items() if v is not None}
    require("frame_id" not in parsed and dict(parsed, frame_id=raw["bound_frame"]) == args ==
            row["args"] == row["response"], f"Different arguments at step {step}")
    require(_ticks(row["input"]["sensors"]["time_s"]) == tick, f"Command time mismatch at step {step}")
    duration = feedback["elapsed_sim_s"]
    elapsed = _ticks(duration)
    velocities = tuple(feedback["applied_velocity_command"])
    method, values = None, ()
    expected = (0., 0., 0.)
    if name in KINDS:
        if name != "StopMove":
            expected = ((-1 if name == "MoveBackward" else 1) * args["speed_m_s"],
                        (-1 if args.get("lateral") == "right" else 1) * args.get("lateral_m_s", 0),
                        (-1 if args.get("turn") == "right" else 1) * args.get("yaw_rad_s", 0))
        wanted = max(1, round(args.get("duration_s", .6 if name == "StopMove" else 1.) / DT))
        require(elapsed == wanted or (can_stop and 0 < elapsed < wanted),
                f"Unexplained early stop at step {step}")
    else:
        require(name in POSTURES, f"Unknown posture at step {step}")
        method, values = name, tuple(args[k] for k in POSTURES[name])
    require(expected == velocities, f"Velocity command and receipt disagree at step {step}")
    return Action(step, tick, elapsed, *velocities, duration, method, values)


def _from_folder(folder):
    if (folder / "raw").is_dir():
        folder = folder / "raw"
    digest = sha256()

    def read(name):
        content = (folder / name).read_bytes()
        digest.update(name.encode() + b"\0" + sha256(content).digest())
        return content

    result = json.loads(read("result.json"))
    agent = json.loads(read("agent_result.json"))
    qualification = json.loads(read("qualification.json"))
    task = result["task_id"]
    name = folder.parent.name if folder.name == "raw" else folder.name
    require(task == agent["task"] == name, "Mixed episode IDs")
    require(result["seed"] == 42 and result["physics_clock"]["policy_dt_s"] == DT
            and result["physics_clock"]["native_dt_s"] == .005, "Not the frozen Go2 clock")
    calls = {}
    for row in map(json.loads, read("raw_tool_calls.jsonl").splitlines()):
        step = row.get("step")
        if step is not None:
            require(step not in calls, f"Repeated raw call at {step}")
            calls[step] = row
    actions = [Action(0, 0, SETTLE, 0., 0., 0., .48)]
    tick, frame = SETTLE, 0
    boundaries = [tick]
    steps = result["agent_steps"]
    for step, row in enumerate(map(json.loads, read("agent_transcript.jsonl").splitlines()), 1):
        require(row["step"] == step and row.get("frame_id", row.get("input", {}).get("frame_id")) == frame,
                f"Frame or step mismatch at {step}")
        if "action" in row:
            final = step == steps and result["agent_status"] == "evaluator_terminated"
            command = _motion(step, tick, row, calls[step], final)
            actions.append(command)
            tick += command.ticks
            frame = step
        else:
            require("query" in row or "evaluation" in row or "error" in row or
                    row.get("feedback", {}).get("advanced_simulation") is False,
                    f"Unverified non-motion receipt at {step}")
        boundaries.append(tick)
    require(steps == agent["api_steps"] == len(boundaries) - 1
            and len(actions) - 1 == agent["actions_executed"]
            and tick == _ticks(result["sim_time_s"]) == _ticks(agent["executed_sim_s"]) + SETTLE,
            "Incomplete action ledger")
    substeps = {}
    if (folder / "substeps.json").is_file():
        substeps = _schedule(json.loads(read("substeps.json")), folder, task, actions)
    samples = read("trajectory.csv")
    poses = []
    for index, row in enumerate(csv.DictReader(StringIO(samples.decode("utf8")))):
        require(_ticks(row["time_s"]) == index, f"Missing trajectory sample at tick {index}")
        poses.append(_track(row))
    return _validate(ReplayPlan(task, tuple(actions), substeps, tick, result["terminal_reason"], steps,
                                tuple(boundaries), tuple(poses), sha256(samples).hexdigest(), digest.hexdigest(),
                                qualification["scene_sha256"], result["locomotion_sha256"],
                                result["locomotion_external_data_sha256"], agent["model"], agent["backend"]))


def _compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def save_plan(plan, destination):
    """Only the simulator inputs and recorded references cross the machine boundary."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(vars(plan), actions=[asdict(a) for a in plan.actions])
    payload["format"] = FORMAT
    payload["plan_sha256"] = sha256(_compact(payload)).hexdigest()
    temporary = target.with_suffix(".json.tmp")
    temporary.write_bytes(_compact(payload) + b"\n")
    temporary.replace(target)


def load_plan(source):
    """Accept a raw episode, a result folder containing raw/, or an exported plan."""
    source = Path(source)
    if source.is_dir():
        return _from_folder(source)
    data = json.loads(source.read_bytes())
    digest = data.pop("plan_sha256")
    require(digest == sha256(_compact(data)).hexdigest() and data.pop("format") == FORMAT,
            "Plan digest or version mismatch")
    data["trajectory"] = tuple(map(tuple, data["trajectory"]))
    data["step_ticks"] = tuple(data["step_ticks"])
    data["actions"] = tuple(Action(**dict(a, posture_args=tuple(a["posture_args"]))) for a in data["actions"])
    return _validate(ReplayPlan(**data))


def verify_tick(plan, tick, row):
    """Check each policy tick immediately so a diverging simulation is detected early."""
    require(0 <= tick <= plan.ticks and _ticks(row["time_s"]) == tick, f"Unexpected replay clock at {tick}")
    a, b = plan.trajectory[tick], _track(row)
    xy = hypot(a[0] - b[0], a[1] - b[1])
    xyz = dist(a[:3], b[:3])
    yaw = degrees(abs(remainder(a[3] - b[3], tau)))
    gravity = abs(a[4] - b[4])
    require(xyz <= MAX_XYZ_M and yaw <= MAX_YAW_DEG and gravity <= MAX_GRAVITY_Z,
            f"Replay diverged at tick {tick}: xyz {xyz:.6f} m, yaw {yaw:.5f} deg, gravity_z {gravity:.6f}")
    return xy, xyz, yaw, gravity, a == b


def verify(plan, rows):
    """Return the maximum and RMS differences for all samples, including tick zero."""
    require(len(rows) == plan.ticks + 1, f"Expected {plan.ticks + 1} samples, observed {len(rows)}")
    metrics = [verify_tick(plan, i, row) for i, row in enumerate(rows)]
    report = dict(samples=len(rows), ticks=plan.ticks, duration_s=round(plan.ticks * DT, 2),
                  exact_rows=sum(int(m[4]) for m in metrics), within_tolerance=True,
                  tolerance=dict(xyz_m=MAX_XYZ_M, yaw_deg=MAX_YAW_DEG, gravity_z=MAX_GRAVITY_Z),
                  trajectory_sha256=plan.trajectory_sha256)
    for i, (label, unit) in enumerate((("xy", "_m"), ("xyz", "_m"), ("yaw", "_deg"), ("gravity_z", ""))):
        report[label + "_max" + unit] = max(m[i] for m in metrics)
        report[label + "_rms" + unit] = sqrt(sum(m[i]**2 for m in metrics) / len(rows))
    return report


def export_one(folder, target):
    plan = load_plan(folder)
    save_plan(plan, target)
    saved = load_plan(target)
    require(saved == plan, "Exported plan differs from original")
    raw = folder / "raw" if (folder / "raw").is_dir() else folder
    with (raw / "trajectory.csv").open(newline="") as stream:
        report = verify(saved, list(csv.DictReader(stream)))
    require(report["exact_rows"] == saved.ticks + 1, "Non-lossless trajectory reconstruction")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="episode raw folder, or results/ with --all")
    parser.add_argument("destination", type=Path, help="one JSON file, or a directory with --all")
    parser.add_argument("--all", action="store_true", help="export every model/harness/task/raw")
    args = parser.parse_args()
    if not args.all:
        plan = export_one(args.source, args.destination)
        print(plan.task_id, plan.ticks, "ticks", len(plan.actions) - 1, "actions")
        return
    folders = sorted(args.source.glob("*/*/*/raw"))
    require(len(folders) == 480, f"Expected 480 episodes, found {len(folders)}")
    total = count = special = 0
    for i, folder in enumerate(folders, 1):
        model, harness, task = folder.relative_to(args.source).parts[:3]
        target = args.destination / model / harness / (task + ".json")
        try:
            plan = export_one(folder, target)
            require(plan.harness == harness and plan.task_id == task, "Unexpected exported ID")
        except Exception as exc:
            raise ValueError(f"{folder}: {exc}") from exc
        total += plan.ticks
        count += len(plan.actions) - 1
        special += int(bool(plan.substeps))
        if i % 24 == 0:
            print(i, "exported", flush=True)
    print(len(folders), "plans", total, "ticks", count, "physical actions", special, "integration schedules")


if __name__ == "__main__":
    main()
