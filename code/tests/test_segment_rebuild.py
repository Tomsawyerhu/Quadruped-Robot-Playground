"""Standard-library fixture for the guarded PhysX rebuild. No Kit or Torch."""

import json
import os
import sys
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import segment_rebuild as rb
import segment_refresh as sr
import test_segment_refresh as fixture


def plan(backend="original"):
    pin = fixture.owner()
    history = pin.pop("refresh")
    attempts = [
        {
            "stage": "refresh",
            "archive": "005",
            "tick": 31,
            "sha256": "e" * 64,
            "proof_sha256": "2" * 64,
        }
    ]
    if backend == "cylinder":
        attempts.append(
            {
                "stage": "original",
                "archive": "006",
                "tick": 31,
                "sha256": "f" * 64,
                "proof_sha256": "3" * 64,
            }
        )
    last = attempts[-1]
    pin.update(
        archive=last["archive"],
        sha256=last["sha256"],
        stalled_tick=last["tick"],
        failed_factor=2,
        rebuild={"backend": backend, "refresh": history, "attempts": attempts},
    )
    return pin


class Settings:
    def __init__(self):
        self.value = False
        self.writes = []

    def get(self, key):
        assert key == rb.CYLINDER_SETTING
        return self.value

    def set_bool(self, key, value):
        assert key == rb.CYLINDER_SETTING
        self.writes.append((key, value))
        self.value = value


class View(fixture.View):
    def __getattr__(self, name):
        if not name.startswith("set_"):
            return super().__getattr__(name)

        def setter(tensor, idx):
            assert idx == [0]
            self.writes.append(name[4:])
            self.items[name[4:]] = tensor

        return setter


class Simulation:
    def __init__(self, ep):
        self.ep = ep
        self._current_time = ep.env.sim.current_time
        self._number_of_steps = ep.env.sim.current_time_step_index
        self.events = []
        self.on_load = lambda: None
        self.on_forward = lambda: None

    @property
    def current_time(self):
        return self._current_time

    @property
    def current_time_step_index(self):
        return self._number_of_steps

    def get_physics_context(self):
        return NS(get_physics_dt=lambda: 0.005)

    def reset(self, *, soft):
        assert soft is False
        self.events.append("load")
        self._current_time = 0.0
        self._number_of_steps = 0
        view = View()
        for key in (*sr.STATE, "masses", "dof_position_targets", "material_properties"):
            view.items[key].data[0] += 1
        self.ep.robot.root_physx_view = view
        self.on_load()

    def forward(self):
        self.events.append("forward")
        self.on_forward()


def sampler():
    return NS(joint_names=("hip", "calf"), gravity_w=(0.0, 0.0, -9.81))


@contextmanager
def rig(owner):
    ep, actions = fixture.make_episode(owner)
    ep.env.cfg = NS(sim=NS(gravity=[0.0, 0.0, -9.81]), decimation=4)
    ep.env.scene["front_camera"] = object()
    ep.env.sim = sim = Simulation(ep)
    ep.env.event_manager = NS(
        _resolve_terms_handle=NS(unsubscribe=lambda: sim.events.append("unsubscribe"))
    )
    raw = NS(position=(1.0, 2.0, 3.0))
    reader = NS(
        raw=sampler(),
        indices=(0, 1),
        window=100.0,
        previous=(0.48, raw),
        records=[(0.48, raw, None, "stand")],
        origin=(1.0, 2.0, 3.0),
        start_inv=(1.0, 0.0, 0.0, 0.0),
    )
    ep.sdk2 = NS(
        reader=reader,
        video=[(0.48, b"jpeg")],
        latest=b"jpeg",
        scans=[(0.48, {"points_m": []})],
        next_scan=0.6,
        next_video=0.56,
        posture=NS(mode="stand"),
    )
    cfg = Settings()
    with (
        patch.object(rb, "_settings", return_value=cfg),
        patch.object(rb, "_indices", return_value=[0]),
        patch.object(rb, "_reader_source", side_effect=lambda ep: sampler()),
        patch.dict(
            os.environ, {"GO2_SEGMENT_REBUILD": "1", "GO2_SEGMENT_CYLINDER": "1"}
        ),
    ):
        yield ep, actions, cfg


def make_proof(owner):
    """Construct a fully verified example for a supplied rebuild owner."""
    with rig(owner) as (ep, actions, _):
        return rb.rebuild(ep, actions, owner)


class CheckRebuild(unittest.TestCase):
    def test_original_checkpoint_and_reader_rebinding(self):
        pin = plan()
        with rig(pin) as (ep, actions, cfg):
            sdk, reader, source, clock = (
                ep.sdk2,
                ep.sdk2.reader,
                ep.sdk2.reader.raw,
                ep.env.sim,
            )
            original = ep.robot.root_physx_view
            before = {k: v.tobytes() for k, v in original.items.items()}
            os.environ.pop("GO2_SEGMENT_CYLINDER")
            proof = rb.rebuild(ep, actions, pin)
            self.assertEqual(clock.events, ["unsubscribe", "load", "forward"])
            self.assertEqual(cfg.writes, [])
            self.assertIs(ep.sdk2, sdk)
            self.assertIs(ep.sdk2.reader, reader)
            self.assertIsNot(reader.raw, source)
            self.assertIsNot(ep.robot.root_physx_view, original)
            self.assertEqual(proof["history_before"], proof["history_after"])
            self.assertEqual(proof["before"], proof["after"])
            self.assertEqual(proof["clock_after_load"], [0.0, 0])
            self.assertEqual(
                proof["reloaded"],
                ["masses", "material_properties", "dof_position_targets"],
            )
            view = ep.robot.root_physx_view
            self.assertEqual(view.writes, [*proof["reloaded"], *sr.STATE])
            self.assertEqual(before, {k: v.tobytes() for k, v in view.items.items()})
            self.assertTrue(rb.check_backend(proof))
            self.assertTrue(
                rb.verify_rebuild(json.loads(json.dumps(proof)), {**pin, "prior": [{}]})
            )
            with self.assertRaises(RuntimeError):
                rb.rebuild(ep, actions, pin)
            self.assertEqual(clock.events.count("load"), 1)
            cfg.value = True
            with self.assertRaises(RuntimeError):
                rb.check_backend(proof)

    def test_cylinder_persists_through_remaining_episode(self):
        pin = plan("cylinder")
        with rig(pin) as (ep, actions, cfg):
            cfg.value = None
            proof = rb.rebuild(ep, actions, pin)
            self.assertEqual(proof["scope"], "episode_remaining")
            self.assertIsNone(proof["setting_before"])
            self.assertIs(proof["setting_after"], True)
            self.assertEqual(cfg.writes, [(rb.CYLINDER_SETTING, True)])
            for _ in range(3):
                self.assertTrue(rb.check_backend(proof))
            cfg.value = False
            with self.assertRaises(RuntimeError):
                rb.check_backend(proof)
        self.assertTrue(rb.verify_rebuild(proof, pin))

    def test_authorization_required_before_any_mutation(self):
        for backend, flag in (
            ("original", "GO2_SEGMENT_REBUILD"),
            ("cylinder", "GO2_SEGMENT_REBUILD"),
            ("cylinder", "GO2_SEGMENT_CYLINDER"),
        ):
            pin = plan(backend)
            with (
                self.subTest(backend=backend, flag=flag),
                rig(pin) as (ep, actions, cfg),
            ):
                os.environ.pop(flag)
                with self.assertRaisesRegex(RuntimeError, "authorization"):
                    rb.rebuild(ep, actions, pin)
                self.assertEqual(cfg.writes, [])
                self.assertEqual(ep.env.sim.events, [])
        pin = plan("cylinder")
        for mutate in (
            lambda p: p["rebuild"]["attempts"].pop(),
            lambda p: p["rebuild"]["attempts"].reverse(),
            lambda p: p["rebuild"]["attempts"][1].update(proof_sha256="bad"),
            lambda p: p["rebuild"]["attempts"][1].update(archive="004"),
            lambda p: p.update(tick=25),
            lambda p: p.update(refresh={}),
            lambda p: p.update(stalled_tick=30),
            lambda p: p.update(sha256="b" * 64),
        ):
            bad = deepcopy(pin)
            mutate(bad)
            with self.subTest(mutate=mutate), rig(bad) as (ep, actions, cfg):
                with self.assertRaises(RuntimeError):
                    rb.rebuild(ep, actions, bad)
                self.assertEqual(ep.env.sim.events, [])
                self.assertEqual(cfg.writes, [])

    def test_no_prior_cylinder_or_swapped_camera(self):
        pin = plan()
        with rig(pin) as (ep, actions, cfg):
            cfg.value = True
            with self.assertRaises(RuntimeError):
                rb.rebuild(ep, actions, pin)
            self.assertEqual(ep.env.sim.events, [])
        for mutate in (
            lambda e: e.env.scene.update(front_camera=object()),
            lambda e: e.robot.joint_names.reverse(),
            lambda e: e.sdk2.video.clear(),
            lambda e: e.sdk2.scans.clear(),
            lambda e: e.sdk2.reader.records.clear(),
            lambda e: setattr(e.sdk2, "latest", b"other"),
            lambda e: setattr(e.sdk2.reader, "origin", (0.0, 0.0, 0.0)),
            lambda e: setattr(e.env.cfg, "decimation", 8),
            lambda e: e.contacts.append("new"),
        ):
            with self.subTest(change=mutate), rig(pin) as (ep, actions, _):
                ep.env.sim.on_load = lambda ep=ep, mutate=mutate: mutate(ep)
                with self.assertRaises(RuntimeError):
                    rb.rebuild(ep, actions, pin)

    def test_bit_exact_restore_and_body_frame_tolerance(self):
        pin = plan()
        for name, index, eps, valid in (
            ("policy", 2, 1e-6, True),
            ("policy", 2, 4e-6, False),
            ("policy", 9, 1e-6, False),
            ("root_transforms", 6, -1e-6, True),
            ("root_transforms", 2, 1e-7, False),
            ("root_velocities", 0, 1e-7, False),
            ("root_velocities", 4, 1e-6, False),
            ("dof_positions", 0, 1e-8, False),
            ("dof_velocities", 0, 1e-8, False),
            ("dof_position_targets", 0, 1e-8, False),
            ("material_properties", 0, 1e-8, False),
            ("actions", 0, 1e-8, False),
        ):
            with (
                self.subTest(name=name, index=index, eps=eps),
                rig(pin) as (ep, actions, _),
            ):

                def mutate(ep=ep, actions=actions, name=name, index=index, eps=eps):
                    tensors = {
                        **ep.robot.root_physx_view.items,
                        "actions": actions,
                        "policy": ep.env.observation_manager.compute_group("policy"),
                    }
                    tensors[name].data[index] += eps

                ep.env.sim.on_forward = mutate
                if valid:
                    proof = rb.rebuild(ep, actions, pin)
                    self.assertGreater(proof["max_delta"][name], 0.0)
                else:
                    with self.assertRaises(RuntimeError):
                        rb.rebuild(ep, actions, pin)

    def test_unavailable_state_reader_and_absent_default_setting(self):
        pin = plan()
        with rig(pin) as (ep, actions, cfg):
            cfg.value = None
            ep.sdk2.reader = None
            ep.env.event_manager._resolve_terms_handle = None
            proof = rb.rebuild(ep, actions, pin)
            self.assertEqual(ep.env.sim.events, ["load", "forward"])
            self.assertEqual(cfg.writes, [])
            self.assertIsNone(proof["setting_after"])

    def test_verifier_rejects_resealed_inconsistent_evidence(self):
        pin = plan("cylinder")
        proof = make_proof(pin)
        for mutate in (
            lambda p: p.update(setting_before=True),
            lambda p: p.update(setting_after=False),
            lambda p: p.update(setting="other"),
            lambda p: p.update(scope="single_command"),
            lambda p: p.update(backend="original"),
            lambda p: p.update(duration_s=0.02),
            lambda p: p.update(reloaded=[]),
            lambda p: p.update(clock_after_load=[0, -1]),
            lambda p: p["history_after"].update(camera="0" * 64),
            lambda p: p["loaded_properties"].pop("masses"),
            lambda p: p["after"]["clock"].update(time_s=1.0),
            lambda p: p["after"]["counters"].update(rows=1),
            lambda p: p["after"]["sha256"].update(rest_offsets="b" * 64),
            lambda p: p["after"]["values"]["root_velocities"].__setitem__(1, 0.1),
            lambda p: p["max_delta"].update(policy=1e-7),
        ):
            invalid = deepcopy(proof)
            mutate(invalid)
            del invalid["sha256"]
            invalid["sha256"] = sr._hash(invalid)
            with self.subTest(change=mutate), self.assertRaises(RuntimeError):
                rb.verify_rebuild(invalid, pin)
        with self.assertRaises(RuntimeError):
            rb.verify_rebuild(proof, plan("original"))
        with self.assertRaises(RuntimeError):
            rb.verify_rebuild({**proof, "sha256": "0" * 64}, pin)


if __name__ == "__main__":
    unittest.main()
