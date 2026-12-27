"""Restore the live Go2 articulation across a single approved PhysX reload.

The scheduler checks the archived stall chain and owns the journal. This module
does not edit USD, issue a robot action or step physics. The Kit backend stays
fixed until this episode's private process exits. Verification is offline.
"""

from __future__ import annotations

import json
import os
import re
from hashlib import sha256

import segment_refresh as sr

CYLINDER_SETTING = "/physics/collisionApproximateCylinders"
REBUILD_EPS = 2e-6
_HEADER = {
    "version",
    "mode",
    "backend",
    "scope",
    "setting",
    "setting_before",
    "setting_after",
    "owner",
    "tick",
    "duration_s",
    "before",
    "after",
    "max_delta",
    "sha256",
    "clock_after_load",
    "loaded_properties",
    "reloaded",
    "history_before",
    "history_after",
}


def _require(ok, detail):
    if not ok:
        raise RuntimeError(f"Segment rebuild refused: {detail}")


def _pin(owner):
    # Prior plans are grouped differently on later replays. The individual
    # motion and the complete recovery ladder remain immutable.
    pin = json.loads(sr._json({k: v for k, v in owner.items() if k != "prior"}))
    meta = pin["rebuild"]
    _require(
        "refresh" not in pin
        and "precontact" not in pin
        and set(meta) == {"backend", "refresh", "attempts"}
        and meta["backend"] in ("original", "cylinder")
        and set(meta["refresh"]) == {"native", "whole", "trials"},
        "recovery plan",
    )
    sr._owner({**pin, "refresh": meta["refresh"]})
    expected = ["refresh"] if meta["backend"] == "original" else ["refresh", "original"]
    attempts = meta["attempts"]
    _require(
        isinstance(attempts, list) and [a["stage"] for a in attempts] == expected,
        "missing failed predecessor",
    )
    prior = -1
    for a in attempts:
        _require(
            set(a) == {"stage", "archive", "tick", "sha256", "proof_sha256"}
            and isinstance(a["archive"], str)
            and re.fullmatch("[0-9]+", a["archive"])
            and int(a["archive"]) > prior
            and type(a["tick"]) is int
            and pin["start"] <= a["tick"] < pin["end"]
            and sr._digest(a["sha256"])
            and sr._digest(a["proof_sha256"]),
            "invalid predecessor proof",
        )
        prior = int(a["archive"])
    last = attempts[-1]
    _require(
        last["archive"] == pin["archive"]
        and last["sha256"] == pin["sha256"]
        and type(pin["stalled_tick"]) is int
        and pin["stalled_tick"] == last["tick"],
        "wrong archived stall",
    )
    return pin


def _settings():
    import carb

    return carb.settings.get_settings()


def _indices(tensor):
    import torch

    return torch.arange(1, dtype=torch.int32, device=tensor.device)


def _reader_source(ep):
    from pole_sensor_history import create_episode_history

    return create_episode_history(ep)


def _backend(proof):
    backend = proof["backend"]
    prior = proof["setting_before"]
    _require(
        backend in ("original", "cylinder")
        and proof["setting"] == CYLINDER_SETTING
        and proof["scope"] == "episode_remaining"
        and (prior is None or prior is False)
        and proof["setting_after"] is (True if backend == "cylinder" else prior),
        "unapproved backend difference",
    )


def check_backend(proof):
    """Fail if a later command observes a changed Kit contact backend."""
    try:
        _backend(proof)
        _require(
            _settings().get(CYLINDER_SETTING) is proof["setting_after"], "backend drift"
        )
        return True
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Cannot verify live PhysX backend") from exc


def _history(ep):
    # No fresh camera or sensor samples are requested at the reload boundary.
    sdk = ep.sdk2
    reader = sdk.reader
    video = [[t, sha256(img).hexdigest()] for t, img in sdk.video]
    history = {
        "camera": sr._hash(
            [
                sdk.next_video,
                video,
                sha256(sdk.latest).hexdigest() if sdk.latest is not None else None,
            ]
        ),
        "lidar": sr._hash([sdk.next_scan, list(sdk.scans)]),
        "state": sr._hash(None),
        "runtime": sr._hash(
            [ep.env.cfg.sim.gravity, ep.env.cfg.decimation, sdk.posture.mode]
        ),
    }
    if reader is not None:
        raw = reader.raw

        def sample(item):
            return None if item is None else [item[0], vars(item[1])]

        h = sha256()
        h.update(
            sr._json(
                [
                    raw.joint_names,
                    raw.gravity_w,
                    reader.indices,
                    reader.window,
                    getattr(reader, "origin", None),
                    getattr(reader, "start_inv", None),
                    sample(reader.previous),
                ]
            ).encode()
        )
        for t, state, previous, mode in reader.records:
            h.update(sr._json([t, vars(state), sample(previous), mode]).encode())
        history["state"] = h.hexdigest()
    return history


def _verify_states(proof, pin):
    before, after = proof["before"], proof["after"]
    for side in (before, after):
        sr._validate(side, pin)
    for k in ("clock", "counters"):
        _require(sr._json(before[k]) == sr._json(after[k]), f"changed {k}")
    for k in sr.HASHES - {"root_transforms", "policy"}:
        _require(before["sha256"][k] == after["sha256"][k], f"changed {k}")
    # PhysX reload can renormalize the quaternion and affect body-frame
    # velocities/gravity computed from it. Policy commands, joints and the
    # previous action (entries 9..47) must remain bit-exact.
    a, b = before["values"], after["values"]
    delta = sr._delta(before, after)
    _require(
        sr._json(proof["max_delta"]) == sr._json(delta)
        and sr._vector(a["root_transforms"][:3], 3)
        == sr._vector(b["root_transforms"][:3], 3)
        and sr._vector(a["policy"][9:], 39) == sr._vector(b["policy"][9:], 39)
        and max(delta.values()) <= REBUILD_EPS,
        "state or policy drift",
    )
    history = proof["history_before"]
    _require(
        set(history) == {"camera", "lidar", "state", "runtime"}
        and all(sr._digest(h) for h in history.values())
        and history == proof["history_after"],
        "SDK history or runtime drift",
    )
    clock = proof["clock_after_load"]
    _require(
        isinstance(clock, list)
        and len(clock) == 2
        and sr._finite(clock[0])
        and clock[0] >= 0
        and type(clock[1]) is int
        and clock[1] >= 0,
        "invalid load clock",
    )
    loaded = proof["loaded_properties"]
    _require(
        set(loaded) == set(sr.PROPS)
        and all(sr._digest(v) for v in loaded.values())
        and proof["reloaded"]
        == [k for k in sr.PROPS if loaded[k] != before["sha256"][k]],
        "property reload mismatch",
    )


def verify_rebuild(proof, owner):
    """Check a saved receipt without Kit, Torch, credentials or a live environment."""
    try:
        pin = _pin(owner)
        _require(
            set(proof) == _HEADER
            and type(proof["version"]) is int
            and proof["version"] == 1
            and proof["mode"] == "rebuild"
            and proof["backend"] == pin["rebuild"]["backend"]
            and sr._json(proof["owner"]) == sr._json(pin)
            and type(proof["tick"]) is int
            and proof["tick"] == pin["tick"]
            and sr._finite(proof["duration_s"])
            and proof["duration_s"] == 0,
            "receipt header",
        )
        _backend(proof)
        _verify_states(proof, pin)
        _require(
            proof["sha256"]
            == sr._hash({k: v for k, v in proof.items() if k != "sha256"}),
            "receipt digest",
        )
        return True
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Malformed segment rebuild evidence") from exc


def _property_hash(name, tensor):
    a = tensor.detach().contiguous().cpu().numpy()
    digest = sha256(a.tobytes()).hexdigest()
    return (
        digest if name in sr.WIDTH else sr._hash([str(a.dtype), list(a.shape), digest])
    )


def _rebuild(ep, actions, pin):
    backend = pin["rebuild"]["backend"]
    _require(
        os.environ.get("GO2_SEGMENT_REBUILD") == "1"
        and (backend == "original" or os.environ.get("GO2_SEGMENT_CYLINDER") == "1"),
        "missing explicit authorization",
    )
    cfg = _settings()
    original = cfg.get(CYLINDER_SETTING)
    _require(
        (original is None or original is False)
        and not getattr(ep, "_segment_rebuilt", False),
        "a contact backend is already active",
    )
    env, robot, contact, policy, sdk = (
        ep.env,
        ep.robot,
        ep.robot_contact,
        ep.policy,
        ep.sdk2,
    )
    sim, scene, reader, camera = (
        env.sim,
        env.scene,
        sdk.reader,
        env.scene["front_camera"],
    )
    state, before = sr._snapshot(ep, actions, pin)
    props = {k: getattr(robot.root_physx_view, "get_" + k)().clone() for k in sr.PROPS}
    _require(
        all(_property_hash(k, v) == before["sha256"][k] for k, v in props.items()),
        "unstable property checkpoint",
    )
    history = _history(ep)
    proof = {
        "version": 1,
        "mode": "rebuild",
        "owner": pin,
        "tick": pin["tick"],
        "duration_s": 0.0,
        "backend": backend,
        "scope": "episode_remaining",
        "setting": CYLINDER_SETTING,
        "setting_before": original,
        "before": before,
        "history_before": history,
        "reloaded": [],
        "loaded_properties": {},
    }
    ep._segment_rebuilt = True
    # Isaac Lab resolves startup terms once. Re-resolving their cached
    # joint/body indices as regexes during PLAY breaks the live environment.
    handle = env.event_manager._resolve_terms_handle
    if handle is not None:
        handle.unsubscribe()
        env.event_manager._resolve_terms_handle = None
    if backend == "cylinder":
        cfg.set_bool(CYLINDER_SETTING, True)
    # Recreate only SimContext handles. No env.reset, policy call or env.step.
    sim.reset(soft=False)
    proof["clock_after_load"] = [
        float(sim.current_time),
        int(sim.current_time_step_index),
    ]
    proof["setting_after"] = cfg.get(CYLINDER_SETTING)
    _backend(proof)
    _require(
        ep.env is env
        and ep.robot is robot
        and ep.robot_contact is contact
        and ep.policy is policy
        and env.sim is sim
        and env.scene is scene
        and scene["robot"] is robot
        and scene["contact_forces"] is contact
        and scene["front_camera"] is camera
        and ep.sdk2 is sdk
        and sdk.reader is reader
        and sr._hash(
            [list(robot.body_names), list(robot.joint_names), list(contact.body_names)]
        )
        == before["sha256"]["articulation"],
        "changed articulation, camera or environment",
    )
    # Kit starts its own clock during reload. Restore both counters before
    # re-binding sensors. sim.forward updates kinematics without integration.
    sim._current_time = before["clock"]["time_s"]
    sim._number_of_steps = before["clock"]["time_step_index"]
    view = robot.root_physx_view
    for k, tensor in {**props, **state}.items():
        if k in props:
            actual = _property_hash(k, getattr(view, "get_" + k)())
            proof["loaded_properties"][k] = actual
            if actual == before["sha256"][k]:
                continue
            proof["reloaded"].append(k)
        getattr(view, "set_" + k)(tensor.clone(), _indices(tensor))
    sim.forward()
    # The sensor sampler closes over robot.data, which PLAY recreates.
    # Retain the reader, IMU origin, previous sample and the complete queues.
    if reader is not None:
        fresh = _reader_source(ep)
        _require(
            fresh.joint_names == reader.raw.joint_names
            and fresh.gravity_w == reader.raw.gravity_w,
            "changed SDK sampler",
        )
        reader.raw = fresh
    _, after = sr._snapshot(ep, actions, pin)
    proof.update(
        after=after, max_delta=sr._delta(before, after), history_after=_history(ep)
    )
    proof["sha256"] = sr._hash(proof)
    check_backend(proof)
    return proof


def rebuild(episode, actions, owner):
    """Restore an approved unfinished move, returning a JSON-safe proof."""
    try:
        proof = _rebuild(episode, actions, _pin(owner))
        verify_rebuild(proof, owner)
        return proof
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Unable to rebuild live PhysX handles") from exc
