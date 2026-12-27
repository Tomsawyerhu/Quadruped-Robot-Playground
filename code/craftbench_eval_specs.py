"""Load CraftBench task specs and export native navigation backed by recorded Go2 walks."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, hypot, isfinite
from pathlib import Path
import re

from craftbench_acceptance import GOAL_RADIUS, ORDER_RADIUS, make_rule, validate_rule, zone


Point = tuple[float, float, float]

TASK_FAMILIES = frozenset({"navigation", "path", "order", "qa", "search", "inspection"})


def default_catalog():
    return Path(__file__).resolve().parent / "data/task-specs.json"

@dataclass(frozen=True)
class CraftBenchEvalSpec:
    id: str
    task: str
    prompt: str
    scene_file: str
    start_xyz_m: Point
    spawn_yaw_rad: float
    support_colliders: tuple[str, ...]
    goals_xyz_m: tuple[Point, ...]
    reference_waypoints_xyz_m: tuple[Point, ...]
    evidence: dict
    seed: int = 42
    acceptance: dict | None = None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _point(values):
    if len(values) != 3 or not all(type(value) in (int, float) and isfinite(value) for value in values):
        raise ValueError(f"Invalid finite XYZ point: {values!r}")
    return tuple(float(value) for value in values)


def _relative_file(path):
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative catalog path: {path!r}")
    return relative


def load_eval_spec(catalog_path, task_id):
    """Load a private evaluator record, without exposing coordinates through the agent prompt."""
    data = read_json(Path(catalog_path))
    rows = data["tasks"] if isinstance(data, dict) else data
    matches = [row for row in rows if row["id"] == task_id]
    if not matches and isinstance(data, dict) and task_id in data.get("awaiting_layout", []):
        raise ValueError(f"{task_id} has scoring rules but no qualified layout for a live episode.")
    if len(matches) != 1:
        raise ValueError(f"Expected one catalog record for {task_id!r}, found {len(matches)}.")
    row = matches[0]
    scene_file = _relative_file(row["scene_file"])
    if len(scene_file.parts) != 2 or scene_file.parts[0] not in {"worlds", "tasks"} or scene_file.suffix != ".usda":
        raise ValueError(f"Invalid CraftBench scene wrapper: {scene_file}.")
    goals = tuple(map(_point, row["goals_xyz_m"]))
    waypoints = tuple(map(_point, row["reference_waypoints_xyz_m"]))
    start = _point(row["start_xyz_m"])
    yaw = row["spawn_yaw_rad"]
    seed = row.get("seed", 42)
    colliders = tuple(row["support_colliders"])
    if (not row["prompt"].strip() or row["task"] not in TASK_FAMILIES
            or type(yaw) not in (int, float) or not isfinite(yaw) or type(seed) is not int
            or not goals or len(waypoints) < 2 or waypoints[0] != start or waypoints[-1] != goals[-1]
            or not colliders or any(not isinstance(name, str) or not name.startswith("/") for name in colliders)
            or not isinstance(row["evidence"], dict)):
        raise ValueError(f"Invalid navigation prerequisite for {task_id}.")
    if scene_file.parts[0] == "tasks" and row["evidence"].get("kind") != "qualified_task_layout":
        raise ValueError(f"The authored scene for {task_id} requires qualified task-layout evidence.")
    acceptance = row.get("acceptance")
    if acceptance is None:
        # Upgrading an earlier manifest is safe only on the same recorded layout.
        current = default_catalog()
        if current.resolve() == Path(catalog_path).resolve():
            raise ValueError("This catalog lacks the v2 scoring rules.")
        upgraded = load_eval_spec(current, task_id)
        if (upgraded.scene_file != str(scene_file) or upgraded.goals_xyz_m != goals
                or upgraded.start_xyz_m != start or upgraded.spawn_yaw_rad != yaw
                or upgraded.seed != seed or upgraded.reference_waypoints_xyz_m != waypoints
                or upgraded.evidence != row["evidence"]):
            raise ValueError(f"Cannot reuse acceptance on a changed layout: {task_id}")
        return upgraded
    validate_rule(acceptance)
    if "front_match" in acceptance and (row["task"] != "search" or
            acceptance["front_match"]["scene_sha256"] != row["evidence"].get("scene_sha256")):
        raise ValueError("Reference photo belongs to a different scene")
    if not acceptance["qualified"] or acceptance["family"] != row["task"]:
        raise ValueError(f"Missing matched layout qualification for {task_id}")
    if row["task"] in ("order", "path", "navigation"):
        if [tuple(z["xy_m"]) for z in acceptance["zones"]] != [p[:2] for p in goals]:
            raise ValueError(f"Score zones differ from the recorded layout: {task_id}")
    if row["task"] == "path" and len(row["evidence"]["branches"]) != len(acceptance["references"]):
        raise ValueError("Each path requires its own branch evidence")
    if row["task"] == "inspection":
        route = acceptance.get("route_zones", ())
        if len(route) < 2 or route[-1]["xy_m"] != list(goals[-1][:2]):
            raise ValueError(f"Inspection reference route differs from the qualified layout: {task_id}")
    return CraftBenchEvalSpec(task_id, row["task"], row["prompt"], scene_file.as_posix(), start, yaw, colliders,
                              goals, waypoints, row["evidence"], seed, acceptance)


def qualify_reference(surface, spec):
    """Check the catalog route in the current PhysX stage before using it as a reference."""
    from urbanverse_go2 import qualify_waypoints

    return qualify_waypoints(surface, spec.reference_waypoints_xyz_m)
