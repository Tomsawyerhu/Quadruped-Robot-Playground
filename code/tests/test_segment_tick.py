"""Synthetic interrupted segment and 50 Hz simulation. No Isaac or model service required."""

import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import segment_tick as tick
from go2_sdk2 import Go2SDK2
from wire_inputs import record_input


class Physics:
    def __init__(self):
        self._physx_sim_interface = self
        self.fragments = []
        self.fetches = 0
        self.native = 0

    def get_physics_dt(self):
        return 0.005

    def _step(self, current_time):
        self.native += 1

    def simulate(self, dt, t):
        self.fragments.append((dt, t))

    def fetch_results(self):
        self.fetches += 1


class Episode:
    def __init__(self, output, log):
        self.output, self.log = output, log
        self.ticks = 24
        self.finished = False
        self.ctx = Physics()
        self.env = SimpleNamespace(
            step=self.env_step, step_dt=0.02, sim=SimpleNamespace(get_physics_context=lambda: self.ctx)
        )
        self.actions = []

    def env_step(self, actions):
        self.actions.append(actions)
        for j in range(4):
            self.ctx._step(self.ticks * 0.02 + j * 0.005)
        return self.ticks

    def execute(self, action):
        with self.log.open("a", buffering=1) as fd:
            fd.write(str(self.ticks) + "\n")
            for _ in range(round(action.duration_s / 0.02)):
                assert self.env.step(action) == self.ticks
                self.ticks += 1
                fd.write(str(self.ticks) + "\n")
                if self.ticks == getattr(self, "terminal_tick", None):
                    self.finished = True
                    break
        return {"finished": self.finished}


def write(path, value):
    if isinstance(value, list):
        path.write_text("".join(json.dumps(row) + "\n" for row in value))
    else:
        path.write_text(json.dumps(value))


def ticks(counts):
    return "".join(f"{k}\n" for k in counts)


class SplitTickTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.anchor = root / "archive" / "QA-01" / "1" / "QA-01"
        self.anchor.mkdir(parents=True)
        self.out = root / "episodes" / "QA-01"
        self.out.parent.mkdir()
        self.log = root / "live.log"
        self.log.write_text(ticks(range(25)))
        self.ep = Episode(self.out, self.log)
        env = patch.dict(
            os.environ,
            GO2_SEGMENT_REPLAY_FROM=str(self.anchor),
            GO2_SEGMENT_SPLIT_TICK="1",
            GO2_SEGMENT_CONTACT_SUFFIX="0",
            GO2_SEGMENT_UNFINISHED_MOVE="0",
            GO2_SEGMENT_PRECONTACT="0",
            GO2_SEGMENT_PRECONTACT_FINAL="0",
            GO2_SEGMENT_REFRESH="0",
            GO2_SEGMENT_REBUILD="0",
            GO2_SEGMENT_CYLINDER="0",
            GO2_REACT_TICK_LOG=str(self.log),
        )
        env.start()
        self.addCleanup(env.stop)
        self.forward = SimpleNamespace(vx=0.3, vy=0, yaw_rate=0, duration_s=0.2)
        self.reverse = SimpleNamespace(vx=-0.5, vy=0, yaw_rate=0, duration_s=0.2)
        write(
            root / "deployment.json",
            {
                "ids": ["QA-01"],
                "backend": "react",
                "agent_mode": "segment",
                "model": "offline",
                "steps": 100,
            },
        )
        models, raw, calls = [], [], []
        self.catalog = {"StopMove": {"properties": {"duration_s": {}}}}
        for i, name in enumerate(["MoveForward", "MoveBackward"], 1):
            speed = (0.3, 0.5)[i - 1]
            source = f"robot.{name}(speed_m_s={speed}, duration_s=.2)"
            (self.anchor / f"segment_{i:03d}.py").write_text(source)
            arg = json.dumps({"code": source})
            item = {"type": "function_call", "name": "run_python", "arguments": arg, "call_id": str(i)}
            reply = {"status": "completed", "id": str(i), "model": "offline", "output": [item]}
            raw.append({"turn": i, "stream": False, "http_status": 200, "response": reply})
            models.append(
                {"turn": i, "status": "completed", "response_id": str(i), "output": [item], "usage": {}}
            )
            calls.append(
                {
                    "step": i,
                    "name": "run_python",
                    "turn": i,
                    "call_id": str(i),
                    "raw_arguments": arg,
                    "json_status": "valid",
                }
            )
            self.catalog[name] = {"properties": {"speed_m_s": {}, "duration_s": {}}}
            record_input(self.anchor, i, b'{"input":[]}', "")
        write(self.anchor / "model_responses.jsonl", models)
        write(self.anchor / "raw_provider_responses.jsonl", raw)
        write(self.anchor / "raw_tool_calls.jsonl", calls)
        write(
            self.anchor / "segment_catalog.json",
            {"robot": [{"name": k, "inputSchema": v} for k, v in self.catalog.items()]},
        )
        write(self.anchor / "segments.jsonl", [{"kind": "python", "end_step": 1, "status": None}])
        write(
            self.anchor / "agent_transcript.jsonl",
            [
                {
                    "step": 1,
                    "input": {"sensors": {"time_s": 0.48}, "frame_id": 0},
                    "action": {"name": "MoveForward", "args": {"duration_s": 0.2}},
                    "feedback": {"elapsed_sim_s": 0.2},
                }
            ],
        )
        shutil.copytree(self.anchor, self.out)
        write(self.out / "segment_replay.json", {"source": "1", "prefix": 2})
        write(self.out / "segment_replay.jsonl", [{"source": "1", "turn": 2, "replayed": True}])
        (self.anchor / "ticks.log").write_text(ticks([*range(25), *range(24, 35), 34, 35]))
        write(
            self.anchor / "infra-watchdog.json",
            {
                "failure": "simulator_lane_stalled",
                "last_tick": 35,
                "watchdog_seconds": 180,
                "task": "QA-01",
                "decision": 2,
                "turn": 2,
            },
        )

    def replay(self):
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)

    def test_only_one_tick(self):
        self.replay()
        self.assertEqual(self.ep.ticks, 44)
        self.assertEqual(self.ep.actions, [self.forward] * 10 + [self.reverse] * 10)
        self.assertEqual(self.ep.ctx.native, 19 * 4)
        self.assertEqual(self.ep.ctx.fetches, 8)
        self.assertAlmostEqual(sum(d for d, t in self.ep.ctx.fragments), 0.02)
        for j, (dt, t) in enumerate(self.ep.ctx.fragments):
            self.assertAlmostEqual(t, 35 * 0.02 + j * 0.0025)
            self.assertAlmostEqual(dt, 0.0025)
        self.assertEqual(
            [r["event"] for r in tick._rows(self.out / "segment_tick.jsonl")],
            ["started", "integrated", "completed"],
        )
        self.ep.execute(self.reverse)
        self.assertEqual(self.ep.ctx.native, 29 * 4)

    def test_native_opt_out(self):
        os.environ.pop("GO2_SEGMENT_SPLIT_TICK")
        self.replay()
        self.assertEqual(self.ep.ctx.native, 80)
        self.assertFalse((self.out / "segment_tick.json").exists())

    def test_no_stall(self):
        (self.anchor / "infra-watchdog.json").unlink()
        self.replay()
        self.assertEqual(self.ep.ctx.native, 80)

    def test_wrong_live_log(self):
        self.log.write_text(ticks(range(24)))
        with self.assertRaisesRegex(RuntimeError, "live tick"):
            self.replay()
        self.assertFalse(self.ep.ctx.fragments)

    def test_wrong_action(self):
        self.reverse.vx = -0.4
        with self.assertRaisesRegex(RuntimeError, "different replayed command"):
            self.replay()
        self.assertFalse(self.ep.ctx.fragments)

    def test_wrong_archive_log(self):
        (self.anchor / "ticks.log").write_text(ticks(range(36)))
        with self.assertRaisesRegex(RuntimeError, "missing tick"):
            self.replay()

    def test_wrong_source(self):
        (self.anchor / "segment_002.py").write_text("robot.MoveBackward(.3)")
        with self.assertRaisesRegex(RuntimeError, "changed Python"):
            self.replay()

    def test_scored(self):
        write(self.anchor / "result.json", {"passed": False})
        with self.assertRaisesRegex(RuntimeError, "unresolved simulator stall"):
            self.replay()

    def test_different_prior_execution(self):
        write(self.out / "segments.jsonl", [])
        with self.assertRaisesRegex(RuntimeError, "recovery failed"):
            self.replay()
        self.assertFalse(self.ep.ctx.fragments)

    def test_restore_on_error(self):
        original = self.ep.ctx._step
        with (
            patch.object(self.ep.ctx, "simulate", side_effect=RuntimeError("PhysX stopped")),
            self.assertRaisesRegex(RuntimeError, "PhysX stopped"),
        ):
            self.replay()
        self.assertEqual(self.ep.ctx._step, original)
        self.assertEqual(self.ep.env.step, self.ep.env_step)
        self.assertNotIn("execute", vars(self.ep))

    def test_retry_at_same_tick_only(self):
        second = self.anchor.parents[1] / "2" / self.anchor.name
        shutil.copytree(self.anchor, second)
        plan = tick.recovery_plan(second)
        self.assertEqual(plan["factor"], 2)
        third = self.anchor.parents[1] / "3" / self.anchor.name
        shutil.copytree(second, third)
        write(third / "segment_tick.json", plan)
        with self.assertRaisesRegex(RuntimeError, "failed PhysX step"):
            tick.recovery_plan(third)
        write(third / "segment_tick.jsonl", [{"event": "started", "tick": 35}])
        self.assertEqual(tick.recovery_plan(third)["factor"], 4)
        write(
            third / "infra-watchdog.json", {**tick._read(third / "infra-watchdog.json"), "last_tick": 36}
        )
        with (third / "ticks.log").open("a") as f:
            f.write("36\n")
        with self.assertRaisesRegex(RuntimeError, "different stalled command"):
            tick.recovery_plan(third)

    def test_successful_native_retry_keeps_native_timing(self):
        second = self.anchor.parents[1] / "2" / self.anchor.name
        shutil.copytree(self.anchor, second)
        (second / "infra-watchdog.json").unlink()
        with (second / "agent_transcript.jsonl").open("a") as f:
            f.write('{"step":2}\n')
        self.assertIsNone(tick.recovery_plan(second))

    def test_different_clock(self):
        self.ep.env.step_dt = 0.04
        with self.assertRaisesRegex(RuntimeError, "PhysX clock"):
            self.replay()
        self.assertFalse(self.ep.ctx.fragments)

    def test_ambiguous_source(self):
        with self.assertRaisesRegex(RuntimeError, "nonliteral"):
            tick._movement("robot.MoveForward(state['speed'])", 0, 1, self.catalog)
        self.assertEqual(
            tick._movement("robot.MoveForward(.5)\nrobot.MoveBackward(.3)", 1, 1, self.catalog),
            ("MoveBackward", [-0.3, 0, 0], 1.0),
        )

    def test_stop_matches_sdk_and_receipt(self):
        commands = []

        def execute(command):
            commands.append(command)
            return {"finished": False, "feedback": {}}

        sdk = Go2SDK2(SimpleNamespace(execute=execute), None, {"queries": "none"})
        for source, options, seconds in (
            ("robot.StopMove()", {}, 0.6),
            ("robot.StopMove(.15)", {"duration_s": 0.15}, 0.15),
            ("robot.StopMove(duration_s=.4)", {"duration_s": 0.4}, 0.4),
            ("robot.StopMove(2)", {"duration_s": 2}, 2),
        ):
            with self.subTest(source=source):
                args = dict(options, frame_id=1)
                sdk.invoke("StopMove", args)
                command = commands[-1]
                velocity = [command.vx, command.vy, command.yaw_rate]
                self.assertEqual((velocity, command.duration_s), ([0, 0, 0], seconds))
                self.assertEqual(tick._movement(source, 0, 1, self.catalog), ("StopMove", velocity, seconds))
                row = {
                    "action": {"name": "StopMove", "args": args},
                    "input": {"sensors": {"time_s": 0.68}, "frame_id": 1},
                    "feedback": {
                        "elapsed_sim_s": round(seconds / tick.POLICY_DT) * tick.POLICY_DT,
                        "applied_velocity_command": velocity,
                    },
                }
                tick._check_receipt(row, 34, velocity, seconds)
                for v, d in (([0.1, 0, 0], seconds), (velocity, seconds - 0.01)):
                    with self.assertRaisesRegex(RuntimeError, "different completed motion"):
                        tick._check_receipt(row, 34, v, d)

    def test_stop_invalid_arguments(self):
        sdk = Go2SDK2(SimpleNamespace(), None, {"queries": "none"})
        for value in (None, False, "0.4", 0.14, 2.1):
            with self.subTest(value=value):
                args = {"duration_s": value, "frame_id": 1}
                with self.assertRaises(ValueError):
                    sdk.invoke("StopMove", args)
                with self.assertRaisesRegex(RuntimeError, "invalid StopMove arguments"):
                    tick._movement(f"robot.StopMove(duration_s={value!r})", 0, 1, self.catalog)
                with self.assertRaisesRegex(RuntimeError, "invalid StopMove arguments"):
                    tick._check_receipt({"action": {"name": "StopMove", "args": args}}, 34, [0, 0, 0], 0.6)
        for args in ("frame_id=1", "speed_m_s=0", ".4, .5", ".4, duration_s=.4"):
            with self.subTest(args=args), self.assertRaisesRegex(RuntimeError, "ambiguous|invalid StopMove"):
                tick._movement(f"robot.StopMove({args})", 0, 1, self.catalog)

    def bind_motions(
        self, folder, second=None, *, source='speed = state.get("speed", 0.5)\nrobot.MoveBackward(speed, duration_s=.2)'
    ):
        ledger = tick._rows(folder / "agent_transcript.jsonl")
        ledger[0]["action"]["args"].update(frame_id=0, speed_m_s=0.3)
        ledger[0]["feedback"]["applied_velocity_command"] = [0.3, 0, 0]
        responses = tick._rows(folder / "model_responses.jsonl")
        code = (folder / "segment_002.py").read_text()
        if source is not None:
            code = source
            args = json.dumps({"code": code})
            responses[-1]["output"][0]["arguments"] = args
            raw = tick._rows(folder / "raw_provider_responses.jsonl")
            raw[-1]["response"]["output"] = responses[-1]["output"]
            write(folder / "raw_provider_responses.jsonl", raw)
            calls = tick._rows(folder / "raw_tool_calls.jsonl")
            calls[-1]["raw_arguments"] = args
            write(folder / "raw_tool_calls.jsonl", calls)
        (folder / "segment_002.py").unlink()
        write(folder / "agent_transcript.jsonl", [])
        write(folder / "model_responses.jsonl", responses[:1])
        tick.record_motion(folder, 0, self.forward)
        self.assertFalse((folder / tick.MOTIONS).exists())
        tick.record_motion(folder, 24, self.forward)
        (folder / "segment_002.py").write_text(code)
        write(folder / "agent_transcript.jsonl", ledger)
        write(folder / "model_responses.jsonl", responses)
        tick.record_motion(folder, 34, second or self.reverse)

    def test_dynamic_host_motion(self):
        self.bind_motions(self.anchor)
        self.bind_motions(self.out)
        self.replay()
        self.assertEqual(self.ep.ctx.fetches, 8)
        self.assertEqual(tick._read(self.out / "segment_tick.json")["velocity"], [-0.5, 0, 0])

    def test_dynamic_without_host_motion(self):
        self.bind_motions(self.anchor)
        (self.anchor / tick.MOTIONS).unlink()
        with self.assertRaises(tick._DynamicMotion):
            tick.recovery_plan(self.anchor)

    def test_replay_rejects_different_command_before_stepping(self):
        self.bind_motions(self.anchor)
        with self.assertRaisesRegex(RuntimeError, "changed replay motion"):
            self.bind_motions(self.out, self.forward)
        self.assertEqual(len(tick._rows(self.out / tick.MOTIONS)), 1)

    def test_motion_ledger(self):
        self.bind_motions(self.anchor)
        rows = tick._rows(self.anchor / tick.MOTIONS)
        rows[-1]["ledger_sha256"] = "bad"
        write(self.anchor / tick.MOTIONS, rows)
        with self.assertRaisesRegex(RuntimeError, "motion ledger"):
            self.replay()

    def test_motion_prior_command(self):
        self.bind_motions(self.anchor)
        rows = tick._rows(self.anchor / tick.MOTIONS)
        rows[0]["velocity"][0] = 0.2
        write(self.anchor / tick.MOTIONS, rows)
        with self.assertRaisesRegex(RuntimeError, "different completed motion"):
            self.replay()

    def test_motion_source(self):
        self.bind_motions(self.anchor)
        rows = tick._rows(self.anchor / tick.MOTIONS)
        rows[-1]["python_sha256"] = "bad"
        write(self.anchor / tick.MOTIONS, rows)
        with self.assertRaisesRegex(RuntimeError, "host source changed"):
            self.replay()

    def test_host_cannot_override_literal(self):
        self.bind_motions(self.anchor, self.forward, source=None)
        with self.assertRaisesRegex(RuntimeError, "literal and host"):
            self.replay()

    def test_literal_stop_stall(self):
        stop = SimpleNamespace(vx=0, vy=0, yaw_rate=0, duration_s=0.4)
        for folder in (self.anchor, self.out):
            self.bind_motions(folder, stop, source="robot.StopMove(duration_s=.4)")
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(stop)
        self.assertEqual(self.ep.ticks, 54)
        self.assertEqual(self.ep.ctx.fetches, 8)
        plan = tick._read(self.out / "segment_tick.json")
        self.assertEqual((plan["name"], plan["velocity"], plan["duration_s"]), ("StopMove", [0, 0, 0], 0.4))

    def test_stop_host_mismatch(self):
        stop = SimpleNamespace(vx=0, vy=0, yaw_rate=0, duration_s=0.4)
        self.bind_motions(self.anchor, stop, source="robot.StopMove()")
        with self.assertRaisesRegex(RuntimeError, "literal and host"):
            tick.recovery_plan(self.anchor)

    def later_stall(self, same):
        first = tick.recovery_plan(self.anchor)
        second = self.anchor.parents[1] / "2" / self.anchor.name
        shutil.copytree(self.anchor, second)
        write(second / "segment_tick.json", first)
        events = ["started", "integrated"]
        if same:
            turn = 2
            latest = 38
            intervals = [*range(34, 39)]
        else:
            events.append("completed")
            turn = 3
            latest = 45
            intervals = [*range(34, 45), 44, 45]
            (second / "segment_003.py").write_bytes((second / "segment_001.py").read_bytes())
            rows = tick._rows(second / "agent_transcript.jsonl")
            rows.append(
                {
                    "step": 2,
                    "input": {"sensors": {"time_s": 0.68}, "frame_id": 1},
                    "action": {
                        "name": "MoveBackward",
                        "args": {"frame_id": 1, "duration_s": 0.2, "speed_m_s": 0.5},
                    },
                    "feedback": {"elapsed_sim_s": 0.2, "applied_velocity_command": [-0.5, 0, 0]},
                }
            )
            write(second / "agent_transcript.jsonl", rows)
            segments = tick._rows(second / "segments.jsonl")
            write(second / "segments.jsonl", [*segments, {**segments[-1], "end_step": 2}])
            for name in ("model_responses", "raw_provider_responses", "raw_tool_calls"):
                rows = tick._rows(second / (name + ".jsonl"))
                copy = json.loads(json.dumps(rows[0]))
                copy["turn"] = 3
                if name == "raw_tool_calls":
                    copy.update(step=3, call_id="3")
                else:
                    if name == "model_responses":
                        copy["response_id"] = "3"
                    else:
                        copy["response"]["id"] = "3"
                    copy.get("response", copy)["output"][0]["call_id"] = "3"
                write(second / (name + ".jsonl"), [*rows, copy])
            record_input(second, 3, b'{"input":[]}', "")
        write(second / "segment_tick.jsonl", [{"event": e, "tick": 35} for e in events])
        write(
            second / "infra-watchdog.json",
            {
                **tick._read(second / "infra-watchdog.json"),
                "last_tick": latest,
                "decision": turn,
                "turn": turn,
            },
        )
        (second / "ticks.log").write_text(ticks([*range(25), *range(24, 35), *intervals]))
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(second)
        write(self.out / "segment_replay.json", {"source": "2", "prefix": turn})
        write(
            self.out / "segment_replay.jsonl",
            [{"source": str(i), "turn": 2, "replayed": True} for i in (1, 2)],
        )
        return second

    def test_second_stall_within_command(self):
        second = self.later_stall(True)
        plan = tick.recovery_plan(second)
        self.assertEqual(plan["prior"][0]["tick"], 35)
        self.assertEqual(plan["tick"], 38)
        self.assertEqual(plan["factor"], 2)
        self.replay()
        self.assertEqual(self.ep.ctx.fetches, 16)
        self.assertEqual(self.ep.ctx.native, 18 * 4)

    def test_second_stall_on_later_command(self):
        second = self.later_stall(False)
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            for name in (
                "segments.jsonl",
                "agent_transcript.jsonl",
                "raw_tool_calls.jsonl",
                "segment_003.py",
            ):
                shutil.copyfile(second / name, self.out / name)
            write(
                self.out / "segment_replay.jsonl",
                [
                    *tick._rows(self.out / "segment_replay.jsonl"),
                    {"source": "2", "turn": 3, "replayed": True},
                ],
            )
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ctx.fetches, 16)
        self.assertEqual(self.ep.ctx.native, 28 * 4)
        self.assertEqual(self.ep.ticks, 54)

    def test_second_stall_missing_receipt(self):
        second = self.later_stall(False)
        rows = tick._rows(second / "agent_transcript.jsonl")
        rows[-1]["feedback"]["applied_velocity_command"] = [0.5, 0, 0]
        write(second / "agent_transcript.jsonl", rows)
        with self.assertRaisesRegex(RuntimeError, "different completed motion"):
            tick.recovery_plan(second)

    def test_second_stall_missing_crossing(self):
        second = self.later_stall(False)
        write(
            second / "segment_tick.jsonl",
            [{"event": "started", "tick": 35}, {"event": "integrated", "tick": 35}],
        )
        with self.assertRaisesRegex(RuntimeError, "matching failed PhysX step"):
            tick.recovery_plan(second)

    def adjacent(self, passed=2):
        source = self.anchor
        i = 1
        while True:
            plan = tick.recovery_plan(source)
            i += 1
            new = source.parents[1] / str(i) / source.name
            shutil.copytree(source, new)
            write(new / "segment_tick.json", plan)
            events = [{"event": "started", "tick": 35}]
            if plan["factor"] == passed:
                events.append({"event": "integrated", "tick": 35})
                write(
                    new / "infra-watchdog.json",
                    {**tick._read(new / "infra-watchdog.json"), "last_tick": 36},
                )
                with (new / "ticks.log").open("a") as f:
                    f.write("36\n")
            write(new / "segment_tick.jsonl", events)
            source = new
            if plan["factor"] == passed:
                break
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(source)
        write(self.out / "segment_replay.json", {"source": str(i), "prefix": 2})
        write(
            self.out / "segment_replay.jsonl",
            [{"source": str(j), "turn": 2, "replayed": True} for j in range(1, i + 1)],
        )
        return source

    def test_suffix_gate_and_passed_factor(self):
        archive = self.adjacent(8)
        self.assertEqual(tick.recovery_plan(archive)["factor"], 2)
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        self.assertEqual(tick.recovery_plan(archive)["factor"], 8)
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ticks, 54)
        self.assertEqual(self.ep.ctx.fetches, 9 * 4 * 8)
        self.assertEqual(self.ep.ctx.native, 21 * 4)
        ranges = tick._read(self.out / tick.SUFFIX)
        self.assertEqual([(r["from_tick"], r["to_tick"], r["factor"]) for r in ranges], [(36, 44, 8)])
        events = tick._rows(self.out / tick.SUFFIX_EVENTS)
        self.assertEqual([r["tick"] for r in events if r["event"] == "integrated"], list(range(36, 44)))
        self.assertEqual(events[-1]["event"], "completed")
        self.assertEqual(events[-1]["tick"], 44)
        self.assertEqual(len(tick._rows(self.out / "segment_tick.jsonl")), 6)

    def test_no_suffix_on_nonadjacent(self):
        self.later_stall(True)
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        self.replay()
        self.assertEqual(self.ep.ctx.fetches, 16)
        self.assertFalse((self.out / tick.SUFFIX).exists())

    def test_legacy_second_attempt_doubles_failed_factor(self):
        second = self.adjacent(2)
        plan = tick.recovery_plan(second)
        third = second.parents[1] / "3" / second.name
        shutil.copytree(second, third)
        write(third / "segment_tick.json", plan)
        write(
            third / "segment_tick.jsonl",
            [*tick._rows(second / "segment_tick.jsonl"), {"event": "started", "tick": 36}],
        )
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        result, intervals = tick._recovery(third)
        self.assertEqual(result["factor"], 4)
        self.assertEqual(intervals[0]["factor"], 4)

    def test_suffix_replays_recorded_choice(self):
        second = self.adjacent()
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        self.replay()
        third = second.parents[1] / "3" / second.name
        shutil.copytree(self.out, third)
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "0"
        self.assertEqual(
            tick._recovery(third),
            (tick._read(self.out / "segment_tick.json"), tick._read(self.out / tick.SUFFIX)),
        )
        ranges = tick._read(third / tick.SUFFIX)
        ranges[0]["to_tick"] += 1
        (third / tick.SUFFIX).write_text(json.dumps(ranges))
        with self.assertRaisesRegex(RuntimeError, "changed subdivision"):
            tick.recovery_plan(third)

    def test_suffix_partial_failure_freezes_passed_prefix(self):
        second = self.adjacent()
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        self.replay()
        third = second.parents[1] / "3" / second.name
        shutil.copytree(self.out, third)
        write(
            third / "infra-watchdog.json",
            {**tick._read(second / "infra-watchdog.json"), "last_tick": 38},
        )
        (third / "ticks.log").write_text((second / "ticks.log").read_text() + "37\n38\n")
        write(third / "segment_tick.jsonl", tick._rows(third / "segment_tick.jsonl")[:4])
        events = tick._rows(third / tick.SUFFIX_EVENTS)
        write(third / tick.SUFFIX_EVENTS, events[:5])
        plan, ranges = tick._recovery(third)
        self.assertEqual(plan["factor"], 4)
        self.assertEqual(
            [(r["from_tick"], r["to_tick"], r["factor"]) for r in ranges], [(36, 38, 2), (38, 44, 4)]
        )
        write(third / tick.SUFFIX_EVENTS, events[:4])
        with self.assertRaisesRegex(RuntimeError, "suffix evidence"):
            tick.recovery_plan(third)

    def test_suffix_early_terminal(self):
        self.adjacent()
        os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        self.ep.terminal_tick = 40
        self.replay()
        events = tick._rows(self.out / tick.SUFFIX_EVENTS)
        self.assertEqual(events[-1]["event"], "completed")
        self.assertEqual(events[-1]["tick"], 40)
        self.assertEqual(self.ep.ticks, 40)
        self.assertEqual(self.ep.ctx.fetches, 5 * 4 * 2)

    def retry_archive(self, anchor, *, stop_at=None):
        """Persist one interrupted attempt with only its actual prefix."""
        plan, ranges = tick._recovery(anchor)
        i = int(anchor.parent.name) + 1
        target = anchor.parents[1] / str(i) / anchor.name
        shutil.copytree(anchor, target)
        for key in (
            tick.SUFFIX,
            tick.SUFFIX_EVENTS,
            tick.MOVE,
            tick.MOVE_EVENTS,
            tick.REFRESH,
            tick.REBUILD,
        ):
            (target / key).unlink(missing_ok=True)
        write(target / "segment_tick.json", plan)
        watch = tick._read(target / "infra-watchdog.json")
        if stop_at is not None:
            watch["last_tick"] = stop_at
            write(target / "infra-watchdog.json", watch)
            (target / "ticks.log").write_text(
                ticks([*range(25), *range(24, 35), *range(34, stop_at + 1)])
            )
        stuck = watch["last_tick"]
        events = []
        for p in [*plan.get("prior", []), plan]:
            events.append({"event": "started", "tick": p["tick"]})
            if p["tick"] < stuck:
                events.append({"event": "integrated", "tick": p["tick"]})
            if p["decision"] < watch["decision"]:
                events.append({"event": "completed", "tick": p["tick"]})
        write(target / "segment_tick.jsonl", events)
        if ranges:
            self.assertEqual(len(ranges), 1)
            interval = ranges[0]
            header = tick.MOVE if interval.get("mode") else tick.SUFFIX
            (target / header).write_text(json.dumps(ranges))
            events = []
            for t in range(interval["from_tick"], stuck + 1):
                events.append(tick._suffix_event(interval, "started", t))
                if t < stuck:
                    events.append(tick._suffix_event(interval, "integrated", t))
            write(target / (header + "l"), events)
        return target

    def exhaust(self, *, suffix=False, later=False):
        source = self.adjacent() if suffix else self.later_stall(False) if later else self.anchor
        if suffix:
            os.environ["GO2_SEGMENT_CONTACT_SUFFIX"] = "1"
        for factor in tick.FACTORS:
            self.assertEqual(tick.recovery_plan(source)["factor"], factor)
            source = self.retry_archive(source)
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(source)
        turn = 3 if later else 2
        write(self.out / "segment_replay.json", {"source": source.parent.name, "prefix": turn})
        write(
            self.out / "segment_replay.jsonl",
            [
                {"source": str(j), "turn": turn, "replayed": True}
                for j in range(1, int(source.parent.name) + 1)
            ],
        )
        return source

    def test_uniform_move_only_after_128(self):
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        self.assertEqual(tick._recovery(self.anchor)[1], [])
        self.assertNotIn("mode", tick.recovery_plan(self.anchor))
        archive = self.exhaust()
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "0"
        with self.assertRaisesRegex(RuntimeError, "subdivision retries exhausted"):
            tick.recovery_plan(archive)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ticks, 54)
        self.assertEqual(self.ep.ctx.fetches, 10 * 4 * 2)
        self.assertEqual(self.ep.ctx.native, 20 * 4)
        plan = tick._read(self.out / "segment_tick.json")
        self.assertEqual(
            (plan["mode"], plan["start"], plan["tick"], plan["end"]), ("unfinished_move", 34, 34, 44)
        )
        self.assertEqual((plan["failed_factor"], plan["factor"], plan["stalled_tick"]), (128, 2, 35))
        self.assertEqual(tick._read(self.out / tick.MOVE), [tick._move(plan)])
        events = tick._rows(self.out / tick.MOVE_EVENTS)
        self.assertEqual([e["tick"] for e in events if e["event"] == "integrated"], list(range(34, 44)))
        self.assertEqual(events[-1], {"event": "completed", "factor": 2, "decision": 2, "tick": 44})
        self.assertFalse((self.out / tick.SUFFIX).exists())

    def test_uniform_move_replaces_only_pending_suffix(self):
        archive = self.exhaust(suffix=True)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        before = (archive / tick.SUFFIX).read_bytes()
        plan, ranges = tick._recovery(archive)
        self.assertEqual((plan["tick"], plan["stalled_tick"], plan["factor"]), (34, 36, 2))
        self.assertNotIn("prior", plan)
        self.assertEqual(ranges, [tick._move(plan)])
        self.replay()
        self.assertEqual(self.ep.ctx.fetches, 80)
        self.assertEqual(before, (archive / tick.SUFFIX).read_bytes())
        self.assertFalse((self.out / tick.SUFFIX).exists())

    def test_whole_retry_preserves_earlier_confirmed_steps(self):
        archive = self.exhaust(later=True)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        plan, ranges = tick._recovery(archive)
        self.assertEqual(plan["prior"], [tick._read(archive / "segment_tick.json")["prior"][0]])
        self.assertEqual([(r["decision"], r["from_tick"], r["to_tick"]) for r in ranges], [(3, 44, 54)])
        self.assertEqual((plan["decision"], plan["tick"], plan["stalled_tick"]), (3, 44, 45))

    def test_uniform_retry_doubles_even_on_earlier_tick(self):
        archive = self.exhaust(suffix=True)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        later = self.retry_archive(archive, stop_at=34)
        plan = tick.recovery_plan(later)
        self.assertEqual(
            (plan["start"], plan["end"], plan["factor"], plan["failed_factor"]), (34, 44, 4, 2)
        )
        self.assertEqual(plan["stalled_tick"], 34)
        write(later / tick.MOVE_EVENTS, [])
        with self.assertRaisesRegex(RuntimeError, "inconsistent whole movement"):
            tick.recovery_plan(later)

    def test_whole_retry_exhaustion_is_finite(self):
        archive = self.exhaust()
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        for factor in tick.FACTORS:
            self.assertEqual(tick.recovery_plan(archive)["factor"], factor)
            archive = self.retry_archive(archive, stop_at=38)
        with self.assertRaisesRegex(RuntimeError, "whole movement subdivision retries exhausted"):
            tick.recovery_plan(archive)

    def test_whole_retry_missing_exhaustion_proof(self):
        archive = self.exhaust(suffix=True)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        write(archive / tick.SUFFIX_EVENTS, [])
        with self.assertRaisesRegex(RuntimeError, "suffix evidence"):
            tick.recovery_plan(archive)

    def test_whole_retry_later_preemption(self):
        archive = self.exhaust()
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        self.replay()
        next_dir = archive.parents[1] / str(int(archive.parent.name) + 1) / archive.name
        shutil.copytree(self.out, next_dir)
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "0"
        self.assertEqual(
            tick._recovery(next_dir),
            (tick._read(self.out / "segment_tick.json"), tick._read(self.out / tick.MOVE)),
        )
        info = tick._read(next_dir / tick.MOVE)
        info[0]["factor"] = 128
        (next_dir / tick.MOVE).write_text(json.dumps(info))
        with self.assertRaisesRegex(RuntimeError, "changed subdivision"):
            tick.recovery_plan(next_dir)

    def precontact_fixture(self, native=81):
        # 50 policy ticks leave room for all five distinct approach windows.
        self.reverse.duration_s = 1
        code = "robot.MoveBackward(speed_m_s=.5, duration_s=1)"
        arg = json.dumps({"code": code})
        for folder in (self.anchor, self.out):
            (folder / "segment_002.py").write_text(code)
            for name in ("raw_tool_calls", "model_responses", "raw_provider_responses"):
                path = folder / (name + ".jsonl")
                rows = tick._rows(path)
                if name == "raw_tool_calls":
                    rows[-1]["raw_arguments"] = arg
                else:
                    rows[-1].get("response", rows[-1])["output"][0]["arguments"] = arg
                write(path, rows)
        path = self.anchor / "infra-watchdog.json"
        write(path, {**tick._read(path), "last_tick": native})
        (self.anchor / "ticks.log").write_text(
            ticks([*range(25), *range(24, 35), *range(34, native + 1)])
        )
        archive = self.exhaust()
        os.environ["GO2_SEGMENT_UNFINISHED_MOVE"] = "1"
        for expected in tick.FACTORS:
            self.assertEqual(tick.recovery_plan(archive)["factor"], expected)
            archive = self.retry_archive(archive, stop_at=36)
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(archive)
        write(self.out / "segment_replay.json", {"source": archive.parent.name, "prefix": 2})
        write(
            self.out / "segment_replay.jsonl",
            [
                {"source": str(j), "turn": 2, "replayed": True}
                for j in range(1, int(archive.parent.name) + 1)
            ],
        )
        return archive

    def test_precontact_explicit_shape_and_timing(self):
        archive = self.precontact_fixture()
        with self.assertRaisesRegex(RuntimeError, "precontact retry is not enabled"):
            tick.recovery_plan(archive)
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        plan, ranges = tick._recovery(archive)
        self.assertTrue(tick.verify_precontact(plan))
        self.assertEqual((plan["tick"], plan["stalled_tick"], plan["factor"]), (80, 36, 16))
        self.assertEqual(plan["precontact"]["native"]["tick"], 81)
        self.assertEqual([r["factor"] for r in plan["precontact"]["whole"]], list(tick.FACTORS))
        self.assertEqual((ranges[0]["from_tick"], ranges[0]["to_tick"]), (80, 84))
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ticks, 94)
        self.assertEqual(self.ep.ctx.native, 66 * 4)
        self.assertEqual(self.ep.ctx.fetches, 4 * 4 * 16)
        self.assertEqual(tick._read(self.out / "segment_tick.json"), plan)
        self.assertEqual(tick._read(self.out / tick.MOVE), ranges)
        events = tick._rows(self.out / tick.MOVE_EVENTS)
        self.assertEqual([r["tick"] for r in events if r["event"] == "integrated"], [80, 81, 82, 83])
        self.assertEqual(events[-1]["tick"], 84)
        # A later interruption must preserve the original interval, even
        # with the option now disabled.
        later = archive.parents[1] / str(int(archive.parent.name) + 1) / archive.name
        shutil.copytree(self.out, later)
        os.environ["GO2_SEGMENT_PRECONTACT"] = "0"
        self.assertEqual(tick._recovery(later), (plan, ranges))

    def test_precontact_monotone_finite_retries(self):
        archive = self.precontact_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        for number, start in enumerate((80, 78, 74, 66, 50), 1):
            plan = tick.recovery_plan(archive)
            self.assertEqual(plan["precontact"]["attempt"], number)
            self.assertEqual(plan["precontact"]["lead_ticks"], 2**number)
            self.assertEqual(plan["tick"], start)
            self.assertEqual(plan["failed_factor"], 128 if number == 1 else 16)
            self.assertEqual(plan["factor"], 16)
            archive = self.retry_archive(archive, stop_at=81)
        with self.assertRaisesRegex(RuntimeError, "precontact retry limit reached"):
            tick.recovery_plan(archive)

    def test_precontact_rejects_tampered_proof(self):
        archive = self.precontact_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        later = self.retry_archive(archive, stop_at=82)
        plan = tick.recovery_plan(later)
        for where, key, value in [
            ("native", "tick", 82),
            ("whole", "factor", 64),
            ("trials", "from_tick", 79),
            ("trials", "archive", "1"),
            ("trials", "sha256", "0" * 64),
        ]:
            changed = json.loads(json.dumps(plan))
            record = changed["precontact"][where]
            (record if where == "native" else record[-1])[key] = value
            with self.assertRaises(RuntimeError):
                tick.verify_precontact(changed)
        with self.assertRaisesRegex(RuntimeError, "clock"):
            tick.verify_precontact({**plan, "policy_dt": 0.04})
        with self.assertRaisesRegex(RuntimeError, "anchor"):
            tick.verify_precontact({**plan, "tick": plan["tick"] - 1})

    def test_precontact_requires_all_archived_rates(self):
        archive = self.precontact_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        plan = tick.recovery_plan(archive)
        count = plan["precontact"]["whole"][-2]["archive"]
        shutil.rmtree(archive.parents[1] / count)
        with self.assertRaisesRegex(RuntimeError, "changed subdivision history"):
            tick.recovery_plan(archive)

    def test_precontact_requires_original_native_replay(self):
        self.precontact_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        log = self.out / "segment_replay.jsonl"
        write(log, tick._rows(log)[1:])
        with self.assertRaisesRegex(RuntimeError, "missing precontact replay"):
            self.replay()
        self.assertEqual(self.ep.ctx.fetches, 0)

    def final_window_fixture(self):
        # Offset ten mirrors Path-07. The 16 and 32 windows would cross
        # the command boundary and must not enter the trial sequence.
        archive = self.precontact_fixture(native=44)
        os.environ["GO2_SEGMENT_PRECONTACT"] = "1"
        for lead in (2, 4, 8):
            plan = tick.recovery_plan(archive)
            self.assertEqual((plan["precontact"]["lead_ticks"], plan["factor"]), (lead, 16))
            archive = self.retry_archive(archive, stop_at=44)
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(archive)
        write(self.out / "segment_replay.json", {"source": archive.parent.name, "prefix": 2})
        write(
            self.out / "segment_replay.jsonl",
            [
                {"source": str(j), "turn": 2, "replayed": True}
                for j in range(1, int(archive.parent.name) + 1)
            ],
        )
        return archive

    def test_final_window_replay_is_explicit_and_bounded(self):
        archive = self.final_window_fixture()
        with self.assertRaisesRegex(RuntimeError, "final windows are not enabled"):
            tick.recovery_plan(archive)
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "1"
        plan, ranges = tick._recovery(archive)
        self.assertEqual((plan["precontact"]["attempt"], plan["precontact"]["lead_ticks"]), (4, 3))
        self.assertEqual(
            (plan["tick"], plan["end"], plan["factor"], plan["failed_factor"]), (42, 84, 2, 16)
        )
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ticks, 94)
        self.assertEqual(self.ep.ctx.native, (10 + 8 + 10) * 4)
        self.assertEqual(self.ep.ctx.fetches, 42 * 4 * 2)
        events = tick._rows(self.out / tick.MOVE_EVENTS)
        self.assertEqual([r["tick"] for r in events if r["event"] == "integrated"], list(range(42, 84)))
        later = archive.parents[1] / str(int(archive.parent.name) + 1) / archive.name
        shutil.copytree(self.out, later)
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "0"
        os.environ["GO2_SEGMENT_PRECONTACT"] = "0"
        self.assertEqual(tick._recovery(later), (plan, ranges))

    def test_final_window_sequence_and_six_attempt_cap(self):
        archive = self.final_window_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "1"
        for attempt, lead in enumerate((3, 5, 6, 7, 9, 10), 4):
            plan = tick.recovery_plan(archive)
            self.assertEqual(
                (plan["precontact"]["attempt"], plan["precontact"]["lead_ticks"]), (attempt, lead)
            )
            self.assertEqual(
                (plan["tick"], plan["factor"], plan["failed_factor"]),
                (45 - lead, 2, 16 if attempt == 4 else 2),
            )
            self.assertTrue(tick.verify_precontact(plan))
            archive = self.retry_archive(archive, stop_at=44)
        with self.assertRaisesRegex(RuntimeError, "precontact retry limit reached"):
            tick.recovery_plan(archive)

    def test_final_windows_do_not_skip_or_reorder_earlier_trials(self):
        archive = self.final_window_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "1"
        later = self.retry_archive(archive, stop_at=44)
        plan = tick.recovery_plan(later)
        for index, key, value in ((0, "factor", 2), (2, "from_tick", 42), (3, "factor", 16)):
            changed = json.loads(json.dumps(plan))
            changed["precontact"]["trials"][index][key] = value
            with self.assertRaisesRegex(RuntimeError, "invalid precontact trial"):
                tick.verify_precontact(changed)
        changed = {**plan, "factor": 16}
        with self.assertRaisesRegex(RuntimeError, "invalid precontact sequence"):
            tick.verify_precontact(changed)
        missing = plan["precontact"]["trials"][1]["archive"]
        shutil.rmtree(later.parents[1] / missing)
        with self.assertRaisesRegex(RuntimeError, "changed subdivision"):
            tick.recovery_plan(later)

    def test_final_window_never_repeats_a_full_or_out_of_range_attempt(self):
        self.assertEqual(tick._windows(1659, 1669), (2, 4, 8, 3, 5, 6, 7, 9, 10))
        self.assertEqual(tick._windows(1659, 1662), (2, 3))
        self.assertEqual(tick._windows(1659, 1660), ())
        self.assertEqual(tick._windows(1659, 1707), (2, 4, 8, 16, 32, 3, 5, 6, 7, 9, 10))

    def refresh_fixture(self):
        archive = self.final_window_fixture()
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "1"
        for expected in tick.FINAL_LEADS:
            self.assertEqual(tick.recovery_plan(archive)["precontact"]["lead_ticks"], expected)
            archive = self.retry_archive(archive, stop_at=44)
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(archive)
        write(self.out / "segment_replay.json", {"source": archive.parent.name, "prefix": 2})
        write(
            self.out / "segment_replay.jsonl",
            [
                {"source": str(j), "turn": 2, "replayed": True}
                for j in range(1, int(archive.parent.name) + 1)
            ],
        )
        return archive

    @staticmethod
    def refresh_receipt(owner):
        return {"owner": {k: v for k, v in owner.items() if k != "prior"}, "elapsed_s": 0.0}

    def mock_refresh(self, *, move_clock=False, accept=True):
        observed = []

        def refresh(ep, actions, owner):
            observed.append((ep.ticks, len(ep.actions), actions))
            if move_clock:
                ep.ticks += 1
            return self.refresh_receipt(owner)

        def verify_refresh(proof, owner):
            return accept and proof == self.refresh_receipt(owner)

        module = SimpleNamespace(refresh=refresh, verify_refresh=verify_refresh)
        stub = patch.dict(sys.modules, segment_refresh=module)
        stub.start()
        self.addCleanup(stub.stop)
        return observed

    def test_refresh_only_after_all_attempts_and_once_at_motion_start(self):
        archive = self.refresh_fixture()
        with self.assertRaisesRegex(RuntimeError, "contact refresh is not enabled"):
            tick.recovery_plan(archive)
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        observed = self.mock_refresh()
        plan, ranges = tick._recovery(archive)
        self.assertTrue(tick.verify_refresh_plan(plan))
        self.assertNotIn("precontact", plan)
        self.assertEqual((plan["start"], plan["tick"], plan["end"], plan["factor"]), (34, 34, 84, 2))
        self.assertEqual([r["factor"] for r in plan["refresh"]["trials"]], [16] * 3 + [2] * 6)
        self.assertEqual(ranges, [tick._move(plan)])
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(observed, [(34, 10, self.reverse)])
        self.assertIs(observed[0][2], self.reverse)
        self.assertEqual(self.ep.ticks, 94)
        self.assertEqual((self.ep.ctx.native, self.ep.ctx.fetches), (20 * 4, 50 * 8))
        self.assertEqual(tick._rows(self.out / tick.REFRESH), [self.refresh_receipt(plan)])
        later = archive.parents[1] / str(int(archive.parent.name) + 1) / archive.name
        shutil.copytree(self.out, later)
        os.environ["GO2_SEGMENT_REFRESH"] = "0"
        self.assertEqual(tick._recovery(later), (plan, ranges))
        write(later / tick.REFRESH, [self.refresh_receipt(plan)] * 2)
        with self.assertRaisesRegex(RuntimeError, "duplicate contact refresh"):
            tick.recovery_plan(later)
        write(later / tick.REFRESH, [{**self.refresh_receipt(plan), "elapsed_s": 0.02}])
        with self.assertRaisesRegex(RuntimeError, "invalid contact refresh proof"):
            tick.recovery_plan(later)

    def test_refresh_is_not_a_second_retry_ladder(self):
        archive = self.refresh_fixture()
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        self.mock_refresh()
        plan = tick.recovery_plan(archive)
        after = self.retry_archive(archive, stop_at=36)
        with self.assertRaisesRegex(RuntimeError, "missing or duplicate contact refresh"):
            tick.recovery_plan(after)
        write(after / tick.REFRESH, [self.refresh_receipt(plan)])
        with self.assertRaisesRegex(RuntimeError, "already exhausted"):
            tick.recovery_plan(after)

    def test_refresh_rejects_clock_change_before_first_integration(self):
        self.refresh_fixture()
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        self.mock_refresh(move_clock=True)
        with self.assertRaisesRegex(RuntimeError, "live contact refresh"):
            self.replay()
        self.assertEqual(self.ep.ctx.fetches, 0)
        self.assertFalse((self.out / tick.REFRESH).exists())
        self.assertFalse((self.out / tick.MOVE_EVENTS).exists())

    def test_refresh_cannot_skip_any_eligible_window(self):
        archive = self.final_window_fixture()
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        os.environ["GO2_SEGMENT_PRECONTACT_FINAL"] = "1"
        self.assertNotIn("refresh", tick.recovery_plan(archive))
        for _ in tick.FINAL_LEADS:
            archive = self.retry_archive(archive, stop_at=44)
        plan = tick.recovery_plan(archive)
        for k in ("whole", "trials"):
            bad = json.loads(json.dumps(plan))
            bad["refresh"][k].pop(0)
            with self.assertRaises(RuntimeError):
                tick.verify_refresh_plan(bad)
        with self.assertRaisesRegex(RuntimeError, "incomplete contact refresh"):
            tick.verify_refresh_plan({**plan, "factor": 4})
        with self.assertRaisesRegex(RuntimeError, "incomplete contact refresh"):
            tick.verify_refresh_plan({**plan, "tick": plan["start"] + 1})
        with self.assertRaises(RuntimeError):
            tick.verify_refresh_plan({**plan, "precontact": {}})

    def test_refresh_fails_closed_on_invalid_state_proof(self):
        self.refresh_fixture()
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        self.mock_refresh(accept=False)
        with self.assertRaisesRegex(RuntimeError, "live contact refresh"):
            self.replay()
        self.assertEqual(self.ep.ctx.fetches, 0)
        self.assertFalse((self.out / tick.REFRESH).exists())

    @staticmethod
    def rebuild_receipt(owner):
        return {
            "owner": {k: v for k, v in owner.items() if k != "prior"},
            "scope": "episode_remaining",
            "mode": owner["rebuild"]["backend"],
        }

    def rebuild_fixture(self, *, cylinder=False):
        archive = self.refresh_fixture()
        os.environ["GO2_SEGMENT_REFRESH"] = "1"
        self.refresh_calls = self.mock_refresh()
        self.rebuild_calls = []
        self.backend = None

        def rebuild(ep, actions, owner):
            self.rebuild_calls.append((ep.ticks, len(ep.actions), actions))
            self.backend = owner["rebuild"]["backend"]
            return self.rebuild_receipt(owner)

        module = SimpleNamespace(
            rebuild=rebuild,
            verify_rebuild=lambda proof, owner: proof == self.rebuild_receipt(owner),
            check_backend=lambda proof: proof["mode"] == self.backend,
        )
        stub = patch.dict(sys.modules, segment_rebuild=module)
        stub.start()
        self.addCleanup(stub.stop)

        refresh = tick.recovery_plan(archive)
        archive = self.retry_archive(archive, stop_at=36)
        write(archive / tick.REFRESH, [self.refresh_receipt(refresh)])
        os.environ["GO2_SEGMENT_REBUILD"] = "1"
        if cylinder:
            original = tick.recovery_plan(archive)
            archive = self.retry_archive(archive, stop_at=40)
            write(archive / tick.REBUILD, [self.rebuild_receipt(original)])
            os.environ["GO2_SEGMENT_CYLINDER"] = "1"
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(archive)
        write(self.out / "segment_replay.json", {"source": archive.parent.name, "prefix": 2})
        write(
            self.out / "segment_replay.jsonl",
            [
                {"source": str(j), "turn": 2, "replayed": True}
                for j in range(1, int(archive.parent.name) + 1)
            ],
        )
        return archive

    def test_rebuild_after_refresh_stall_cannot_skip_original(self):
        archive = self.rebuild_fixture()
        os.environ["GO2_SEGMENT_CYLINDER"] = "1"
        os.environ["GO2_SEGMENT_REBUILD"] = "0"
        with self.assertRaisesRegex(RuntimeError, "physics rebuild is not enabled"):
            tick.recovery_plan(archive)
        os.environ["GO2_SEGMENT_REBUILD"] = "1"
        plan, ranges = tick._recovery(archive)
        self.assertEqual(plan["rebuild"]["backend"], "original")
        self.assertEqual([a["stage"] for a in plan["rebuild"]["attempts"]], ["refresh"])
        self.assertEqual(
            (plan["tick"], plan["end"], plan["factor"], plan["stalled_tick"]), (34, 84, 2, 36)
        )
        self.assertEqual(ranges, [tick._move(plan)])
        self.assertTrue(tick.verify_rebuild_plan(plan))
        self.replay()
        self.assertEqual(self.refresh_calls, [])
        self.assertEqual(self.rebuild_calls, [(34, 10, self.reverse)])
        self.assertEqual((self.ep.ctx.native, self.ep.ctx.fetches), (10 * 4, 50 * 8))
        self.assertEqual(tick._rows(self.out / tick.REBUILD), [self.rebuild_receipt(plan)])
        self.assertFalse((self.out / tick.REFRESH).exists())
        self.assertEqual(tick._rows(self.out / tick.MOVE_EVENTS)[-1]["tick"], 84)

    def test_cylinder_requires_both_flags_and_verified_failed_rebuild(self):
        archive = self.rebuild_fixture(cylinder=True)
        for key in ("GO2_SEGMENT_CYLINDER", "GO2_SEGMENT_REBUILD"):
            with (
                patch.dict(os.environ, {key: "0"}),
                self.assertRaisesRegex(RuntimeError, "is not enabled"),
            ):
                tick.recovery_plan(archive)
        plan = tick.recovery_plan(archive)
        self.assertEqual(plan["rebuild"]["backend"], "cylinder")
        self.assertEqual([a["stage"] for a in plan["rebuild"]["attempts"]], ["refresh", "original"])
        self.assertTrue(tick.verify_rebuild_plan(plan))
        self.assertEqual((plan["tick"], plan["stalled_tick"], plan["factor"]), (34, 40, 2))
        with tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.ep.execute(self.forward)
        self.assertEqual(self.rebuild_calls, [(34, 10, self.reverse)])
        self.assertEqual(self.backend, "cylinder")
        self.assertEqual((self.ep.ctx.native, self.ep.ctx.fetches), (20 * 4, 50 * 8))
        self.assertEqual(tick._rows(self.out / tick.REBUILD), [self.rebuild_receipt(plan)])
        self.assertEqual(self.ep.ticks, 94)
        (archive / tick.REBUILD).unlink()
        with self.assertRaisesRegex(RuntimeError, "missing or duplicate contact rebuild"):
            tick.recovery_plan(archive)

    def test_rebuild_history_is_bound_and_cannot_repeat(self):
        archive = self.rebuild_fixture(cylinder=True)
        plan = tick.recovery_plan(archive)
        for update in ({"tick": 35}, {"stalled_tick": 39}, {"factor": 4}, {"refresh": {}}):
            with self.assertRaises(RuntimeError):
                tick.verify_rebuild_plan({**plan, **update})
        for update in ({"stage": "other"}, {"archive": "1"}, {"tick": 84}, {"proof_sha256": "bad"}):
            altered = json.loads(json.dumps(plan))
            altered["rebuild"]["attempts"][1].update(update)
            with self.assertRaises(RuntimeError):
                tick.verify_rebuild_plan(altered)
        altered = json.loads(json.dumps(plan))
        altered["rebuild"]["attempts"].pop(0)
        with self.assertRaisesRegex(RuntimeError, "incomplete physics rebuild"):
            tick.verify_rebuild_plan(altered)
        after = self.retry_archive(archive, stop_at=34)
        write(after / tick.REBUILD, [self.rebuild_receipt(plan)])
        with self.assertRaisesRegex(RuntimeError, "cylinder recovery already exhausted"):
            tick.recovery_plan(after)
        bad = {**self.rebuild_receipt(plan), "mode": "original"}
        write(after / tick.REBUILD, [bad])
        with self.assertRaisesRegex(RuntimeError, "invalid contact rebuild proof"):
            tick.recovery_plan(after)

    def test_rebuild_preemption_cannot_advance_ladder(self):
        archive = self.rebuild_fixture()
        plan = tick.recovery_plan(archive)
        after = self.retry_archive(archive, stop_at=36)
        write(after / tick.REBUILD, [self.rebuild_receipt(plan)])
        (after / "infra-watchdog.json").unlink()
        os.environ["GO2_SEGMENT_CYLINDER"] = "1"
        self.assertEqual(tick.recovery_plan(after), plan)
        write(after / tick.REBUILD, [self.rebuild_receipt(plan)] * 2)
        with self.assertRaisesRegex(RuntimeError, "duplicate contact rebuild"):
            tick.recovery_plan(after)

    def test_cylinder_backend_must_persist_through_done(self):
        self.rebuild_fixture(cylinder=True)
        with self.assertRaisesRegex(RuntimeError, "changed physics backend"), tick.split_tick(self.ep):
            self.ep.execute(self.forward)
            self.ep.execute(self.reverse)
            self.backend = "original"
            self.ep.execute(self.forward)
        self.assertEqual(self.ep.ticks, 84)

    def test_rebuild_requires_original_refresh_response_in_replay(self):
        archive = self.rebuild_fixture(cylinder=True)
        path = self.out / "segment_replay.jsonl"
        absent = tick.recovery_plan(archive)["rebuild"]["attempts"][0]["archive"]
        write(path, [r for r in tick._rows(path) if r["source"] != absent])
        with self.assertRaisesRegex(RuntimeError, "missing precontact replay evidence"):
            self.replay()
        self.assertFalse(self.rebuild_calls)
        self.assertEqual(self.ep.ticks, 34)
