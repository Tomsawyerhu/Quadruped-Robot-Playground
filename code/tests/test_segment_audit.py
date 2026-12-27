"""Use the real journal writers with an in-memory provider and fixed SDK calls."""

import io
import json
import os
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_react as react
from craftbench_acceptance import Judge
from craftbench_eval_specs import default_catalog, load_eval_spec
from craftbench_prompts import task_instructions
from go2_sdk2 import Go2SDK2
from segment_audit import audit, model_responses, read, rows
from wire_inputs import read_input, record_input


class Robot:
    sim_time_s = 0.48

    def observe(self):
        stream = io.BytesIO()
        Image.new("RGB", (16, 16), (int(40 * self.sim_time_s), 8, 10)).save(stream, "JPEG")
        return {"camera_jpeg": stream.getvalue()}

    def execute(self, a):
        self.sim_time_s += a.duration_s
        return {
            "finished": False,
            "feedback": {
                "elapsed_sim_s": a.duration_s,
                "applied_velocity_command": [a.vx, a.vy, a.yaw_rate],
            },
        }


def save(path, obj):
    path.write_text(json.dumps(obj))


def lines(path, values):
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.record_fixture("v1")

    def record_fixture(self, prompt_version):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        d = self.folder = root / "episodes" / "QA-01"
        d.mkdir(parents=True)
        spec = load_eval_spec(default_catalog(), d.name)
        judge = Judge(spec.acceptance)
        sdk = Go2SDK2(Robot(), None, {"queries": "video"})
        tools = [
            {
                "type": "function_call",
                "name": "run_python",
                "call_id": f"c{i}",
                "arguments": json.dumps({"code": code}),
            }
            for i, code in enumerate(
                [
                    "robot.MoveBackward(0.25)\nrobot.GetFrontVideoFrame(time_s=0.48)",
                    "robot.submit_answer('unknown')",
                ]
            )
        ]
        text = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "print(123)"}],
        }
        responses = [
            {"id": f"r{i}", "status": "completed", "output": [item]}
            for i, item in enumerate([tools[0], text, tools[1]])
        ]

        def execute(source, state, jpeg, invoke):
            if source.startswith("robot.Move"):
                invoke("MoveBackward", [0.25], {})
                invoke("GetFrontVideoFrame", [], {"time_s": 0.48})
            elif source.startswith("robot.submit"):
                invoke("submit_answer", ["unknown"], {})
            return {"ok": True, "state": {"count": 1}, "stdout": "", "error": None}

        with (
            patch.dict(os.environ, {"GO2_AGENT_MODE": "segment", "GO2_VERIFIED_REPLAY": "0"}),
            patch.dict(os.environ, GO2_SEGMENT_PROMPT=prompt_version),
            patch("segment_tools.execute_segment", execute),
            patch.object(
                react,
                "_post",
                side_effect=[(200, "application/json", json.dumps(r)) for r in responses],
            ),
        ):
            agent = react.run_react_episode(
                config=react.ReActConfig(
                    "http://127.0.0.1:1/v1",
                    "test",
                    "offline-secret",
                    provider="local_react",
                ),
                output=d,
                task=d.name,
                sdk2=sdk,
                max_steps=8,
                task_description=task_instructions(spec, 8, sdk2=True, tool_steps=True),
                submit_answer=judge.answer,
                single_submission=True,
            )
        self.assertEqual(agent["status"], "wrong_answer")
        save(d / "acceptance.json", spec.acceptance)
        save(d / "qualification.json", spec.evidence)
        save(d / "sdk2_manifest.json", sdk.manifest())
        save(
            root / "deployment.json",
            {
                "ids": [d.name, "Order-02"],
                "backend": "react",
                "provider": "local_react",
                "model": "test",
                "seed": 42,
                "steps": 8,
                "stream": False,
                "agent_mode": "segment",
                "segment_prompt": prompt_version,
                "segment_limit": 8,
                "turn_budget": "robot_calls",
                "outer_tool": "run_python",
                "sdk2_queries": "video",
                "sdk2_exclude": "",
                "sdk2_posture": sdk.cfg["posture"],
            },
        )
        (d / "trajectory.csv").write_text(
            "time_s,x_m,y_m,gravity_z\n" + "".join(f"{i / 50},0,0,-1\n" for i in range(75))
        )
        save(
            d / "result.json",
            {
                "task": "qa",
                "task_id": d.name,
                "scene": spec.scene_file,
                "seed": 42,
                "agent_interface": "sdk2-sim-v1",
                "physics_clock": {"policy_dt_s": 0.02},
                "agent_mode": "segment",
                "agent_status": "wrong_answer",
                "passed": False,
                "physical_outcome_passed": False,
                "failure": "wrong_answer",
                "terminal_reason": "wrong_answer",
                "acceptance": judge.report([]),
                "goals_visited": 0,
                "goal_count": 0,
                "qa": judge.answers[0],
                "agent_steps": 4,
                "agent_step_cap": 8,
                "sdk2_query_count": 1,
                "sdk2_settings": sdk.cfg,
                "sim_time_s": 1.48,
                "distance_travelled_m": 0,
                "segments": 3,
                "robot_tool_calls": 3,
                "robot_tool_errors": 0,
                "non_robot_steps": 1,
                "segment_errors": 0,
            },
        )

    def test_prompt_version_is_verified_independently_of_environment(self):
        deployment = self.root / "deployment.json"
        agent = self.folder / "agent_result.json"
        for file in (deployment, agent):
            original = read(file)
            del original["segment_prompt"]
            save(file, original)
        with patch.dict(os.environ, GO2_SEGMENT_PROMPT="explicit-v2"):
            report = audit(self.root, partial=True)
        self.assertEqual(report["episodes"][0]["segment_prompt"], "v1")
        self.record_fixture("explicit-v2")
        report = audit(self.root, partial=True)
        self.assertEqual(report["errors"], {})
        self.assertEqual(report["episodes"][0]["segment_prompt"], "explicit-v2")
        deployment = self.root / "deployment.json"
        save(deployment, dict(read(deployment), segment_prompt="v1"))
        self.assertIn("deployment.segment_prompt", audit(self.root, partial=True)["errors"]["QA-01"])
        agent = self.folder / "agent_result.json"
        save(agent, dict(read(agent), segment_prompt="v1"))
        self.assertIn("task_prompt.txt", audit(self.root, partial=True)["errors"]["QA-01"])

    def test_query_frame_binding_stays_private(self):
        file = self.folder / "sdk2_queries.jsonl"
        queries = rows(file)
        queries[0]["result"]["frame_id"] = queries[0]["frame_id"]
        lines(file, queries)
        self.assertEqual(audit(self.folder)["errors"], {})
        queries[0]["frame_id"] += 1
        lines(file, queries)
        self.assertIn("query 1.frame_id", audit(self.folder)["errors"][self.folder.name])

    def test_read_only_and_partial(self):
        def snapshot():
            return {p: sha256(p.read_bytes()).digest() for p in self.root.rglob("*") if p.is_file()}

        before = snapshot()
        with patch(
            "segment_tools.execute_segment",
            side_effect=AssertionError("must not execute"),
        ):
            report = audit(self.root, partial=True)
            self.assertEqual(report["errors"], {})
            self.assertEqual(report["pending"], ["Order-02"])
            self.assertEqual(report["episodes"][0]["text_segments"], 1)
            self.assertEqual(report["checked"], 1)
            self.assertEqual(report["passed"], 0)
            self.assertEqual(audit(self.root)["errors"], {"Order-02": "incomplete"})
            self.assertEqual(audit(self.folder)["checked"], 1)
        self.assertEqual(before, snapshot())

    def test_record_tampering(self):
        cases = [
            ("segment_002.py", lambda p: p.write_text("raise Exception()")),
            ("task_prompt.txt", lambda p: p.write_text("Different task")),
            ("qualification.json", lambda p: save(p, {})),
            ("react_turns.jsonl", lambda p: lines(p, rows(p)[:-1])),
            ("react_requests.jsonl", lambda p: lines(p, rows(p)[:-1])),
            ("agent_result.json", lambda p: save(p, dict(read(p), api_steps=5))),
            ("result.json", lambda p: save(p, dict(read(p), passed=True))),
            (
                "agent_step_02.jpg",
                lambda p: p.write_bytes((p.parent / "agent_step_01.jpg").read_bytes()),
            ),
            ("raw_tool_calls.jsonl", lambda p: lines(p, rows(p)[1:])),
            ("sdk2_queries.jsonl", lambda p: lines(p, [dict(rows(p)[0], frame_id=0)])),
            ("raw_provider_responses.jsonl", lambda p: lines(p, rows(p)[:-1])),
            (
                "segments.jsonl",
                lambda p: lines(p, [rows(p)[0], dict(rows(p)[1], transport="tool"), rows(p)[2]]),
            ),
            ("segments.jsonl", lambda p: lines(p, [*rows(p), rows(p)[-1]])),
            (
                "agent_transcript.jsonl",
                lambda p: lines(p, [*rows(p)[:-1], dict(rows(p)[-1], frame_id=2)]),
            ),
            (
                "trajectory.csv",
                lambda p: p.write_text(p.read_text().replace("0.02,", "0.04,")),
            ),
        ]
        for filename, mutate in cases:
            with self.subTest(filename=filename):
                path = self.folder / filename
                original = path.read_bytes()
                mutate(path)
                self.assertIn(self.folder.name, audit(self.root, partial=True)["errors"])
                path.write_bytes(original)

    def test_double_submission_rejected(self):
        path = self.folder / "segments.jsonl"
        saved = rows(path)
        saved[-1]["calls"].append(dict(saved[-1]["calls"][0], step=5))
        lines(path, saved)
        self.assertIn("call after boundary", audit(self.folder)["errors"][self.folder.name])

    def test_infrastructure_errors_are_incomplete(self):
        path = self.folder / "result.json"
        for status in ("spawn_settle_failed", "provider_error", "runner_error"):
            with self.subTest(status=status):
                save(path, dict(read(path), agent_status=status))
                self.assertEqual(audit(self.folder, partial=True)["pending"], [self.folder.name])
                self.assertEqual(audit(self.folder)["errors"], {self.folder.name: "incomplete"})

    def test_changed_history_with_valid_hash(self):
        d = self.folder
        bodies = [read_input(d, i) for i in range(1, 4)]
        bodies[2]["input"][1]["arguments"] = '{"code":"print(0)"}'
        (d / "requests.jsonl.gz").unlink()
        for i, body in enumerate(bodies, 1):
            record_input(d, i, react.encode(body), "")
        self.assertIn("wire tool history", audit(d)["errors"][d.name])

    def test_codex_raw_stream(self):
        d = self.folder
        item = {
            "type": "function_call",
            "name": "run_python",
            "arguments": '{"code":"pass"}',
            "call_id": "c",
        }
        events = [
            {"type": "response.created", "response": {"id": "r"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": {"id": "r", "status": "completed"}},
        ]
        saved = {
            "turn": 1,
            "response_id": "r",
            "event_start": 1,
            "event_end": 3,
            "status": "completed",
            "started": "timestamp",
            "usage": None,
            "error": None,
            "output": [item],
        }
        agent = {"backend": "codex", "model_responses": 1, "mcp_receipts": 1, "response_events": 3}
        lines(d / "model_responses.jsonl", [saved])
        lines(d / "raw_response_events.jsonl", events)
        self.assertEqual(model_responses(d, agent), [saved])
        item["arguments"] = "{}"
        lines(d / "raw_response_events.jsonl", events)
        with self.assertRaisesRegex(ValueError, "raw_response_events"):
            model_responses(d, agent)
