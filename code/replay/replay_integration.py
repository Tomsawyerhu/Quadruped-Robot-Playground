"""Restore an in-memory Go2 checkpoint at an approved, unacknowledged motion.

Only the SimContext physics handles are rebuilt. The environment, policy, action,
episode, judge, sensor history, and provider conversation stay live. The change
of cylinder contact representation is a numerical fallback and is recorded.
"""
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from fpv_recorder import require as _require

CYLINDER_SETTING = "/physics/collisionApproximateCylinders"

APPROVED = {
    ("12-path", 2084, 29): "b2313be2fce5b638d63f37eea2f928103f346b8870e55ef2aec28b9bd2d116dd",
    ("09-search", 794, 18): "14c9eb1fdf44c82d3eb69cfa09a8c6d5f76f0aece2a9d5c157d67c8a3cc3404e",
}
PROPS = ("masses", "inertias", "coms", "dof_limits", "dof_stiffnesses", "dof_dampings",
         "dof_armatures", "dof_friction_coefficients", "dof_max_forces", "dof_max_velocities",
         "material_properties", "contact_offsets", "rest_offsets", "dof_position_targets",
         "dof_velocity_targets")
STATE = ("root_transforms", "dof_positions", "root_velocities", "dof_velocities")


def _validate(pin, path):
    _require(pin["episode"] == path.name and pin["prefix_sha256"] ==
             APPROVED[(path.name, pin["tick"], pin["step"])], "wrong contact checkpoint")


def verify_snapshot(path, plan):
    path = Path(path)
    pin = plan.get("contact_rebuild") or plan["split_tick"]
    _validate(pin, path)
    saved = json.loads((path / "contact-restore.json").read_bytes())
    _require(saved["pin"] == pin and saved["mode"] == "rebuild_cylinders"
             and saved["tick"] == pin["tick"] and saved["duration_s"] == 0
             and set(saved["property_hashes"]) == set(PROPS)
             and set(saved["max_delta"]) == set(STATE) | {"policy"}
             and all(0 <= v <= 2e-6 for v in saved["max_delta"].values())
             and saved["max_delta"]["dof_positions"] == saved["max_delta"]["dof_velocities"]
             == saved["max_delta"]["root_velocities"] == 0
             and saved["action_before"] == saved["action_after"]
             and saved["counter_before"] == saved["counter_after"]
             and saved["property_hashes"] == saved["restored_properties"],
             "invalid physics checkpoint receipt")
    return saved


def _digest(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class Restore(list):
    def __init__(self, plan, out):
        super().__init__(plan["intervals"])
        self.out = Path(out)
        self.pin = plan.get("contact_rebuild") or plan["split_tick"]
        _validate(self.pin, self.out)
        self.restore_tick = self.pin["tick"]
        self.plan = plan

    def __bool__(self):
        return True

    def rebuild(self, ep, actions):
        import carb
        import torch

        path = self.out / "contact-restore.json"
        env = ep.env
        sim, robot = env.sim, ep.robot
        cfg = carb.settings.get_settings()
        _require(ep.ticks == self.restore_tick and ep.output == self.out and not path.exists()
                 and not ep.score.finished and cfg.get(CYLINDER_SETTING) is not True
                 and isclose(env.step_dt, .02, abs_tol=1e-8)
                 and isclose(sim.get_physics_context().get_physics_dt(), .005, abs_tol=1e-8)
                 and robot is env.scene["robot"] and ep.robot_contact is env.scene["contact_forces"],
                 "wrong physics boundary")

        def counters():
            return [ep.ticks, env.common_step_counter, env._sim_step_counter,
                    int(env.episode_length_buf[0]), len(ep.rows),
                    _digest(env.action_manager.action), _digest(env.action_manager.prev_action),
                    _digest(env.command_manager.get_command("base_velocity"))]

        def read(k):
            return getattr(robot.root_physx_view, "get_" + k)().clone()

        before = {k: read(k) for k in (*STATE, *PROPS)}
        before["policy"] = env.observation_manager.compute_group("policy").clone()
        clock = sim.current_time, sim.current_time_step_index
        record = dict(pin=self.pin, mode="rebuild_cylinders", tick=ep.ticks, duration_s=0,
                      clock_before=clock, counter_before=counters(), action_before=_digest(actions),
                      property_hashes={k: _digest(before[k]) for k in PROPS}, reloaded=[])
        order = list(robot.joint_names), list(robot.body_names), list(ep.robot_contact.body_names)
        # These startup terms were already resolved. Resolving them twice mixes
        # body-name regexes with their cached index lists.
        handle = env.event_manager._resolve_terms_handle
        if handle is not None:
            handle.unsubscribe()
            env.event_manager._resolve_terms_handle = None
        cfg.set_bool(CYLINDER_SETTING, True)
        sim.reset(soft=False)
        record["clock_after_load"] = [sim.current_time, sim.current_time_step_index]
        _require(cfg.get(CYLINDER_SETTING) is True and robot is env.scene["robot"]
                 and ep.robot_contact is env.scene["contact_forces"] and
                 order == (list(robot.joint_names), list(robot.body_names), list(ep.robot_contact.body_names)),
                 "changed articulation order")
        # Restore Isaac's physics-timer counters after the two initial render passes.
        sim._current_time, sim._number_of_steps = clock
        view = robot.root_physx_view
        for name in (*PROPS, *STATE):
            x = before[name]
            if name in PROPS:
                if torch.equal(x, read(name)):
                    continue
                record["reloaded"].append(name)
            ids = torch.arange(1, dtype=torch.int32, device=x.device)
            getattr(view, "set_" + name)(x, ids)
        sim.forward()
        after = {k: read(k) for k in STATE}
        after["policy"] = env.observation_manager.compute_group("policy").clone()
        _require(torch.equal(before["root_transforms"][:, :3], after["root_transforms"][:, :3]),
                 "root position changed")
        record.update(counter_after=counters(), action_after=_digest(actions),
                      max_delta={k: float((before[k]-v).abs().max()) for k,v in after.items()},
                      restored_properties={k: _digest(read(k)) for k in PROPS})
        with path.open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)
        verify_snapshot(self.out, self.plan)


def cylinder_option(plan):
    journal = plan.substeps
    approved = journal.get("cylinder_replay") or journal.get("react_cylinder_replay")
    if approved:
        _require(approved["setting"] == CYLINDER_SETTING and approved["value"] is True, "Bad cylinder preset")
        return " --" + CYLINDER_SETTING + "=true"
    return ""


def schedule(plan, work):
    journal = plan.substeps
    if not journal:
        return []
    _require(journal.get("policy_dt", .02) == .02, "Invalid control rate")
    for start, stop, divisor in journal["intervals"]:
        _require(0 <= start < stop <= plan.ticks and divisor in (2, 4, 8, 16, 32, 64, 128),
                 "Invalid recorded integration interval")
    if journal.get("contact_rebuild") or journal.get("split_tick"):
        if journal.get("split_tick"):
            _require(journal["split_tick"].get("mode") == "rebuild_cylinders", "Unknown contact reset mode")
        return Restore(journal, work)
    return journal["intervals"]


def step(ep, actions, intervals):
    """Keep the original four motor steps, dividing only the documented integration calls."""
    env = ep.env
    if getattr(intervals, "restore_tick", None) == ep.ticks:
        intervals.rebuild(ep, actions)
    divisor = next((n for start, stop, n in intervals if start <= ep.ticks < stop), None)
    if divisor is None:
        return env.step(actions)
    ctx = env.sim.get_physics_context()
    native = ctx.get_physics_dt()
    _require(isclose(env.step_dt, .02, abs_tol=1e-8) and isclose(native, .005, abs_tol=1e-8),
             "Physics clock changed")
    original = ctx._step

    def subdivide(current_time):
        dt = native / divisor
        for j in range(divisor):
            ctx._physx_sim_interface.simulate(dt, current_time + j * dt)
            ctx._physx_sim_interface.fetch_results()

    ctx._step = subdivide
    try:
        return env.step(actions)
    finally:
        ctx._step = original


def execute(ep, action, intervals, posture):
    """Replay the acknowledged command at 50 Hz, including partial last motions."""
    import torch
    _require(ep.ticks == action.start_tick, f"Wrong start for step {action.step}")
    if action.posture_name:
        posture.execute(action.posture_name, action.posture_args)
    else:
        with torch.inference_mode():
            command = ep.env.command_manager.get_command("base_velocity")
            values = command.new_tensor([action.vx, action.vy, action.yaw_rate])
            for _ in range(action.ticks):
                _require(not ep.finished, f"Physical termination before expected tick {ep.ticks + 1}")
                command[:] = values
                observations = ep.env.observation_manager.compute_group("policy")
                actions = ep.policy(observations)
                step(ep, actions, intervals)
                ep.ticks += 1
                ep._score_tick()
    _require(ep.ticks == action.start_tick + action.ticks, f"Wrong duration for step {action.step}")
