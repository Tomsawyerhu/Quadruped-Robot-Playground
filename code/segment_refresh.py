"""Zero-time PhysX articulation writeback for one pinned unfinished command.

The caller owns the replay plan, once-only scheduling and durable journal.
Only the existing view's four state setters are used. Receipt verification
uses the standard library and never imports the simulator or a tensor library.
"""

from __future__ import annotations

import json
import re
import struct
from hashlib import sha256
from math import isclose, isfinite

STATE = ("root_transforms", "dof_positions", "root_velocities", "dof_velocities")
PROPS = (
    "masses",
    "inertias",
    "coms",
    "dof_limits",
    "dof_stiffnesses",
    "dof_dampings",
    "dof_armatures",
    "dof_friction_coefficients",
    "dof_max_forces",
    "dof_max_velocities",
    "material_properties",
    "contact_offsets",
    "rest_offsets",
    "dof_position_targets",
    "dof_velocity_targets",
)
# The frozen Go2 environment exposes an unbatched width of 48 before its
# adapter converts observations to the 47 inputs of Unitree's ONNX export.
WIDTH = {
    "root_transforms": 7,
    "dof_positions": 12,
    "root_velocities": 6,
    "dof_velocities": 12,
    "policy": 48,
    "actions": 12,
    "action": 12,
    "prev_action": 12,
    "base_velocity": 3,
    "dof_position_targets": 12,
    "dof_velocity_targets": 12,
}
CLOCK = {"time_s", "time_step_index", "policy_dt", "native_dt", "episode_time_s"}
COUNTERS = {
    "ticks",
    "common_step_counter",
    "sim_step_counter",
    "episode_length",
    "rows",
    "contact_callbacks",
    "contact_pairs",
    "visited_goals",
}
HASHES = set(WIDTH) | set(PROPS) | {"goals", "articulation"}
QUAT_EPS = 1e-6


def _require(ok, detail):
    if not ok:
        raise RuntimeError(f"Segment refresh refused: {detail}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _owner(owner):
    pin = json.loads(_json({k: v for k, v in owner.items() if k != "prior"}))
    _require(
        pin["mode"] == "unfinished_move"
        and all(
            type(pin[k]) is int and pin[k] > 0
            for k in ("turn", "decision", "tick", "start", "end", "factor")
        )
        and pin["factor"] == 2
        and 24 <= pin["start"] == pin["tick"] < pin["end"]
        and isinstance(pin["archive"], str)
        and re.fullmatch("[0-9]+", pin["archive"])
        and _digest(pin["sha256"])
        and isinstance(pin["refresh"], dict)
        and pin["refresh"]
        and pin.get("policy_dt", 0.02) == 0.02
        and pin.get("native_dt", 0.005) == 0.005,
        "wrong unfinished motion boundary",
    )
    if "duration_s" in pin:
        _require(
            _finite(pin["duration_s"])
            and round(pin["duration_s"] / 0.02) == pin["end"] - pin["start"],
            "duration",
        )
    if "velocity" in pin:
        _require(
            isinstance(pin["velocity"], list)
            and len(pin["velocity"]) == 3
            and all(_finite(v) for v in pin["velocity"]),
            "command",
        )
    return pin


def _vector(values, width):
    _require(
        type(values) is list
        and len(values) == width
        and all(_finite(v) for v in values),
        "nonfinite or malformed state",
    )
    return struct.pack(f"<{width}f", *values)


def _validate(snapshot, pin):
    _require(
        set(snapshot) == {"clock", "counters", "values", "sha256"}, "snapshot fields"
    )
    clock, counts = snapshot["clock"], snapshot["counters"]
    _require(
        set(clock) == CLOCK
        and all(_finite(x) and x >= 0 for x in clock.values())
        and type(clock["time_step_index"]) is int
        and isclose(clock["policy_dt"], 0.02, abs_tol=1e-8)
        and isclose(clock["native_dt"], 0.005, abs_tol=1e-8)
        and clock["episode_time_s"] == round(pin["tick"] * 0.02, 6),
        "unexpected clock",
    )
    _require(
        set(counts) == COUNTERS
        and all(type(v) is int and v >= 0 for v in counts.values())
        and counts["ticks"] == pin["tick"]
        and counts["rows"] == pin["tick"] + 1,
        "episode counters",
    )
    values, hashes = snapshot["values"], snapshot["sha256"]
    _require(
        set(values) == set(WIDTH)
        and set(hashes) == HASHES
        and all(_digest(v) for v in hashes.values()),
        "tensor evidence",
    )
    for k, width in WIDTH.items():
        raw = _vector(values[k], width)
        _require(
            list(struct.unpack(f"<{width}f", raw)) == values[k]
            and sha256(raw).hexdigest() == hashes[k],
            f"invalid {k} digest",
        )
    q = values["root_transforms"][3:]
    _require(abs(sum(x * x for x in q) - 1) <= 1e-5, "nonunit quaternion")
    if "velocity" in pin:
        _require(
            _vector(values["base_velocity"], 3) == _vector(pin["velocity"], 3),
            "command differs from unfinished motion",
        )


def _delta(before, after):
    a, b = before["values"], after["values"]
    delta = {k: max(abs(x - y) for x, y in zip(a[k], b[k])) for k in WIDTH}
    delta["root_position"] = max(
        abs(x - y) for x, y in zip(a["root_transforms"][:3], b["root_transforms"][:3])
    )
    return delta


def verify_refresh(proof, owner):
    """Independently check the plan binding, both snapshots and recomputed deltas."""
    try:
        pin = _owner(owner)
        _require(
            set(proof)
            == {
                "version",
                "mode",
                "owner",
                "tick",
                "duration_s",
                "before",
                "after",
                "max_delta",
                "sha256",
            }
            and type(proof["version"]) is int
            and proof["version"] == 1
            and proof["mode"] == "in_place"
            and _json(proof["owner"]) == _json(pin)
            and type(proof["tick"]) is int
            and proof["tick"] == pin["tick"]
            and _finite(proof["duration_s"])
            and proof["duration_s"] == 0,
            "receipt header",
        )
        before, after = proof["before"], proof["after"]
        for side in (before, after):
            _validate(side, pin)
        for k in ("clock", "counters"):
            _require(_json(before[k]) == _json(after[k]), f"changed {k}")
        for k in HASHES - {"root_transforms"}:
            _require(before["sha256"][k] == after["sha256"][k], f"changed {k}")
        delta = _delta(before, after)
        # PhysX may renormalize a quaternion by a few float32 ULPs. No other
        # component, including either translational or angular speed, may drift.
        _require(
            _json(proof["max_delta"]) == _json(delta)
            and _vector(before["values"]["root_transforms"][:3], 3)
            == _vector(after["values"]["root_transforms"][:3], 3)
            and delta["root_transforms"] <= QUAT_EPS,
            "changed pose or invalid deltas",
        )
        _require(
            proof["sha256"] == _hash({k: v for k, v in proof.items() if k != "sha256"}),
            "receipt digest",
        )
        return True
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Malformed segment refresh evidence") from exc


def _snapshot(ep, actions, pin):
    env, robot = ep.env, ep.robot
    sim, view, idx = env.sim, robot.root_physx_view, robot._ALL_INDICES
    _require(
        not ep.finished
        and ep.ticks == pin["tick"]
        and robot is env.scene["robot"]
        and ep.robot_contact is env.scene["contact_forces"]
        and idx.numel() == 1
        and idx.item() == 0,
        "wrong live articulation or tick",
    )
    clock = {
        "time_s": float(sim.current_time),
        "time_step_index": int(sim.current_time_step_index),
        "policy_dt": float(env.step_dt),
        "native_dt": float(sim.get_physics_context().get_physics_dt()),
        "episode_time_s": float(ep.sim_time_s),
    }
    counters = {
        "ticks": ep.ticks,
        "common_step_counter": int(env.common_step_counter),
        "sim_step_counter": int(env._sim_step_counter),
        "episode_length": int(env.episode_length_buf[0]),
        "rows": len(ep.rows),
        "contact_callbacks": ep.contact_callbacks,
        "contact_pairs": len(ep.contacts),
        "visited_goals": ep.visited_goals,
    }
    # A view getter may reuse storage. Clone the four state buffers before
    # calling any setters and never pass an alias of the snapshot to PhysX.
    state = {k: getattr(view, "get_" + k)().clone() for k in STATE}
    tensors = {
        **state,
        **{k: getattr(view, "get_" + k)().clone() for k in PROPS},
        "actions": actions,
        "action": env.action_manager.action,
        "prev_action": env.action_manager.prev_action,
        "base_velocity": env.command_manager.get_command("base_velocity"),
        "policy": env.observation_manager.compute_group("policy"),
    }
    hashes = {
        "goals": _hash(
            [
                ep.task,
                ep.goals,
                ep.goal,
                ep.judge.current_zone,
                ep.judge.visits,
                sorted(ep.support_colliders),
            ]
        ),
        "articulation": _hash(
            [
                list(robot.body_names),
                list(robot.joint_names),
                list(ep.robot_contact.body_names),
            ]
        ),
    }
    values = {}
    for k, tensor in tensors.items():
        array = tensor.detach().contiguous().cpu().numpy()
        if k in WIDTH:
            _require(
                tuple(array.shape) == (1, WIDTH[k]) and str(array.dtype) == "float32",
                f"wrong {k} tensor",
            )
            values[k] = array.reshape(-1).tolist()
            hashes[k] = sha256(array.tobytes()).hexdigest()
        else:
            _require(array.size > 0, f"empty {k}")
            hashes[k] = _hash(
                [
                    str(array.dtype),
                    list(array.shape),
                    sha256(array.tobytes()).hexdigest(),
                ]
            )
    snapshot = {
        "clock": clock,
        "counters": counters,
        "sha256": hashes,
        "values": values,
    }
    _validate(snapshot, pin)
    return state, snapshot


def refresh(episode, actions, owner):
    """Write the original articulation state in place, without advancing physics."""
    try:
        pin = _owner(owner)
        env, robot, policy = episode.env, episode.robot, episode.policy
        sim, scene, contact = env.sim, env.scene, episode.robot_contact
        view, idx = robot.root_physx_view, robot._ALL_INDICES
        state, before = _snapshot(episode, actions, pin)
        for name in STATE:
            getattr(view, "set_" + name)(state[name].clone(), indices=idx)
        _require(
            episode.env is env
            and episode.policy is policy
            and episode.robot is robot
            and episode.robot_contact is contact
            and env.sim is sim
            and env.scene is scene
            and robot.root_physx_view is view,
            "replaced simulation object",
        )
        _, after = _snapshot(episode, actions, pin)
        proof = {
            "version": 1,
            "mode": "in_place",
            "owner": pin,
            "tick": pin["tick"],
            "duration_s": 0.0,
            "before": before,
            "after": after,
            "max_delta": _delta(before, after),
        }
        proof["sha256"] = _hash(proof)
        verify_refresh(proof, owner)
        return proof
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Unable to capture segment refresh state") from exc
