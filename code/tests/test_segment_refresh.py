"""Zero-time refresh fixtures. No Isaac runtime, Torch or simulation needed."""

import json
import sys
import unittest
from array import array
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import segment_refresh as sr


def owner():
    return {
        "turn": 2,
        "decision": 1,
        "start": 24,
        "tick": 24,
        "end": 34,
        "archive": "004",
        "sha256": "d" * 64,
        "mode": "unfinished_move",
        "velocity": [0.3, 0.0, -0.25],
        "duration_s": 0.2,
        "factor": 2,
        "policy_dt": 0.02,
        "native_dt": 0.005,
        "refresh": {"native": {"tick": 26}, "whole": [], "trials": []},
    }


class Tensor:
    dtype = "float32"

    def __init__(self, values):
        self.data = array("f", values)
        self.size = len(self.data)
        self.shape = (1, self.size)

    def clone(self):
        return Tensor(self.data)

    def detach(self):
        return self

    contiguous = cpu = numpy = detach

    def reshape(self, n):
        assert n == -1
        return self.data

    def tobytes(self):
        return self.data.tobytes()


class View:
    def __init__(self):
        self.items = {k: Tensor(range(sr.WIDTH.get(k, 3))) for k in sr.STATE + sr.PROPS}
        self.items["root_transforms"] = Tensor([-731.24, 501, 0.44, 0.0, 0.0, 0.0, 1.0])
        self.writes = []
        self.mutate = lambda: None

    def __getattr__(self, name):
        key = name[4:]
        if name.startswith("get_") and key in self.items:
            return lambda: self.items[key]
        if not name.startswith("set_") or key not in sr.STATE:
            raise AttributeError(name)

        def setter(value, *, indices):
            assert indices.item() == 0
            assert value is not self.items[key]
            self.writes.append(key)
            self.items[key] = value
            if key == sr.STATE[-1]:
                self.mutate()

        return setter


def make_episode(pin):
    tick = pin["tick"]
    view = View()
    robot = NS(
        root_physx_view=view,
        _ALL_INDICES=NS(numel=lambda: 1, item=lambda: 0),
        joint_names=[f"joint{i}" for i in range(12)],
        body_names=["base", "foot"],
    )
    contact = NS(body_names=robot.body_names)
    command = Tensor(pin.get("velocity", [0.0] * 3))
    policy = Tensor(range(48))
    clock = NS(
        current_time=tick * 0.02 + 0.1,
        current_time_step_index=tick * 4 + 20,
        get_physics_context=lambda: NS(get_physics_dt=lambda: 0.005),
    )
    env = NS(
        sim=clock,
        scene={"robot": robot, "contact_forces": contact},
        step_dt=0.02,
        common_step_counter=tick,
        _sim_step_counter=tick * 4,
        episode_length_buf=[tick],
        action_manager=NS(action=Tensor(range(12)), prev_action=Tensor(range(1, 13))),
        command_manager=NS(get_command=lambda name: command),
        observation_manager=NS(compute_group=lambda name: policy),
    )
    goal = (0.1, 0.2, 0.3)
    ep = NS(
        env=env,
        robot=robot,
        robot_contact=contact,
        policy=object(),
        ticks=tick,
        task="path",
        finished=False,
        sim_time_s=round(tick * 0.02, 6),
        rows=[None] * (tick + 1),
        contact_callbacks=0,
        contacts=[],
        visited_goals=0,
        goal=goal,
        goals=[goal],
        judge=NS(current_zone={"radius_m": 0.45}, visits=[]),
        support_colliders={"ground"},
    )
    return ep, Tensor(range(12))


def make_proof(owner):
    """Generate a fully validated receipt for a caller-supplied replay plan."""
    ep, actions = make_episode(owner)
    return sr.refresh(ep, actions, owner)


class CheckRefresh(unittest.TestCase):
    def test_four_setters_only_and_json_roundtrip(self):
        pin = {**owner(), "prior": [{"tick": 5}]}
        ep, actions = make_episode(pin)
        view = ep.robot.root_physx_view
        before = {key: value.tobytes() for key, value in view.items.items()}
        proof = sr.refresh(ep, actions, pin)
        self.assertEqual(view.writes, list(sr.STATE))
        self.assertEqual(
            before, {key: value.tobytes() for key, value in view.items.items()}
        )
        self.assertEqual(proof["duration_s"], 0.0)
        self.assertEqual(proof["before"], proof["after"])
        self.assertNotIn("prior", proof["owner"])
        self.assertIn("prior", pin)
        self.assertTrue(set(sr.PROPS).issubset(proof["before"]["sha256"]))
        self.assertEqual(max(proof["max_delta"].values()), 0.0)
        self.assertTrue(
            sr.verify_refresh(json.loads(json.dumps(proof, allow_nan=False)), owner())
        )
        self.assertTrue(sr.verify_refresh(proof, {**pin, "prior": [{}, {}]}))
        self.assertEqual(proof, make_proof(pin))

    def test_small_quaternion_rounding_only(self):
        for i, change, accepted in (
            (6, -5e-7, True),
            (6, -2e-6, False),
            (2, 1e-7, False),
        ):
            with self.subTest(index=i, change=change):
                pin = owner()
                ep, actions = make_episode(pin)
                view = ep.robot.root_physx_view

                def adjust(i=i, change=change, view=view):
                    view.items["root_transforms"].data[i] += change

                view.mutate = adjust
                if accepted:
                    proof = sr.refresh(ep, actions, pin)
                    self.assertGreater(proof["max_delta"]["root_transforms"], 0.0)
                    self.assertEqual(proof["max_delta"]["root_position"], 0.0)
                    self.assertTrue(sr.verify_refresh(proof, pin))
                else:
                    with self.assertRaises(RuntimeError):
                        sr.refresh(ep, actions, pin)

    def test_every_property_and_state_must_be_preserved(self):
        for name in (
            *sr.STATE,
            *sr.PROPS,
            "policy",
            "actions",
            "action",
            "prev_action",
            "base_velocity",
        ):
            with self.subTest(name=name):
                ep, actions = make_episode(owner())
                view = ep.robot.root_physx_view
                tensors = {
                    "policy": ep.env.observation_manager.compute_group("policy"),
                    "actions": actions,
                    "action": ep.env.action_manager.action,
                    "prev_action": ep.env.action_manager.prev_action,
                    "base_velocity": ep.env.command_manager.get_command(
                        "base_velocity"
                    ),
                }

                def mutate(name=name, view=view, tensors=tensors):
                    t = tensors[name] if name in tensors else view.items[name]
                    t.data[0] += 1.0 if name == "root_transforms" else 1e-7

                view.mutate = mutate
                with self.assertRaises(RuntimeError):
                    sr.refresh(ep, actions, owner())

    def test_clock_counter_goal_and_articulation_identity(self):
        for change in (
            lambda e: setattr(e.env.sim, "current_time", 123.5),
            lambda e: setattr(e.env.sim, "current_time_step_index", 1),
            lambda e: setattr(e.env, "common_step_counter", 1),
            lambda e: setattr(e.env, "_sim_step_counter", 1),
            lambda e: e.rows.append({}),
            lambda e: setattr(e, "goal", (0.0, 0.0, 0.0)),
            lambda e: e.judge.current_zone.update(radius_m=1.0),
            lambda e: e.support_colliders.clear(),
            lambda e: e.robot.joint_names.reverse(),
            lambda e: setattr(e, "policy", object()),
            lambda e: setattr(e.robot, "root_physx_view", View()),
            lambda e: setattr(e, "finished", True),
        ):
            with self.subTest(change=change):
                ep, actions = make_episode(owner())
                ep.robot.root_physx_view.mutate = lambda ep=ep, change=change: change(
                    ep
                )
                with self.assertRaises(RuntimeError):
                    sr.refresh(ep, actions, owner())

    def test_nonfinite_and_bad_boundary_rejected_before_any_write(self):
        for patch in (
            {"tick": 26},
            {"start": 0},
            {"mode": "precontact"},
            {"factor": 4},
            {"native_dt": 0.0025},
            {"turn": True},
            {"archive": "../../1"},
            {"sha256": "bad"},
            {"velocity": [0, 0, 0]},
            {"refresh": {}},
            {"end": 38},
        ):
            ep, actions = make_episode(owner())
            with self.subTest(patch=patch), self.assertRaises(RuntimeError):
                sr.refresh(ep, actions, {**owner(), **patch})
            self.assertEqual(ep.robot.root_physx_view.writes, [])
        for change in (
            lambda e, a: a.data.__setitem__(0, float("nan")),
            lambda e, a: e.robot.root_physx_view.items[
                "dof_positions"
            ].data.__setitem__(0, float("inf")),
            lambda e, a: setattr(e.env, "step_dt", 0.1),
            lambda e, a: setattr(e, "finished", True),
            lambda e, a: setattr(e.robot._ALL_INDICES, "item", lambda: 1),
        ):
            ep, actions = make_episode(owner())
            change(ep, actions)
            with self.assertRaises(RuntimeError):
                sr.refresh(ep, actions, owner())
            self.assertEqual(ep.robot.root_physx_view.writes, [])

    def test_offline_verify_recomputes_deltas_bindings_and_hashes(self):
        pin = owner()
        proof = make_proof(pin)
        for patch in (
            {"decision": 2},
            {"turn": 3},
            {"archive": "005"},
            {"sha256": "e" * 64},
            {"velocity": [0.4, 0.0, -0.25]},
            {"refresh": {"bad": 1}},
        ):
            with self.subTest(patch=patch), self.assertRaises(RuntimeError):
                sr.verify_refresh(proof, {**pin, **patch})
        for mutate in (
            lambda p: p.update(duration_s=0.001),
            lambda p: p.update(duration_s=False),
            lambda p: p.update(tick=25),
            lambda p: p["before"]["values"]["root_transforms"].__setitem__(0, 0),
            lambda p: p["max_delta"].update(root_position=1e-7),
            lambda p: p["after"]["sha256"].update(coms="1" * 64),
            lambda p: p["after"]["sha256"].pop("dof_limits"),
            lambda p: p["after"]["sha256"].update(actions="a" * 64),
            lambda p: p["after"]["clock"].update(time_s=0.12345),
            lambda p: p["after"]["counters"].update(episode_length=19),
            lambda p: p["after"]["values"].update(policy=[0.0] * 48),
            lambda p: p["owner"].update(decision=2),
            lambda p: p.pop("before"),
        ):
            bad = deepcopy(proof)
            mutate(bad)
            # Even someone who recalculates the outer checksum cannot make
            # internally inconsistent data valid.
            del bad["sha256"]
            bad["sha256"] = sr._hash(bad)
            with self.subTest(case=mutate), self.assertRaises(RuntimeError):
                sr.verify_refresh(bad, pin)
        for bad in (None, {}, [], {**proof, "sha256": "0" * 64}):
            with self.assertRaises(RuntimeError):
                sr.verify_refresh(bad, pin)


if __name__ == "__main__":
    unittest.main()
