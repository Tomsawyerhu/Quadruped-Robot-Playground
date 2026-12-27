"""Test one-shot inspection reports and historical audit without starting Isaac."""

import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftbench_acceptance import Judge, LEGACY_INSPECTION_REPORT, make_rule, zone
from craftbench_prompts import task_instructions
from go2_directional import DirectionalSDK2
from go2_react_tools import Go2Tools
from go2_sdk2 import Go2SDK2
from segment_audit import score


class InspectionTest(unittest.TestCase):
    answer = '{"anomalies":[["bicycle","fallen"],["drain","uncovered"],["bollard","fallen"]]}'
    legacy_answer = '{"reports":[["A","fallen bike"],["B","uncovered drain"],["C","fallen bollard"]]}'

    def setUp(self):
        self.rule = make_rule(
            "inspection",
            route_zones=[zone(label, (x, 0), 0.4) for x, label in enumerate("ABC", 1)],
            references={"patrol": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            anomalies=[
                {
                    "id": label,
                    "prim": f"/CraftBenchTask/Prop{label}",
                    "xy_m": [x, 1],
                    "radius_m": 1.5,
                    "category": category,
                    "aliases": aliases,
                    "object": obj,
                    "state": state,
                    "object_aliases": objects,
                    "state_aliases": states,
                }
                for x, (label, category, aliases, obj, state, objects, states) in enumerate(
                    [
                        ("A", "fallen bicycle", ["fallen bike"], "bicycle", "fallen", ["bike"], ["tipped"]),
                        ("B", "uncovered drain", [], "drain", "uncovered", [], []),
                        ("C", "fallen bollard", [], "bollard", "fallen", [], []),
                    ],
                    1,
                )
            ],
        )
        self.legacy_rule = dict(self.rule, report_schema=LEGACY_INSPECTION_REPORT)

    def walk(self, judge, *, skip_end=False, pixels=64):
        for tick, x in enumerate([0, 1, 2, 2 if skip_end else 3, 2 if skip_end else 3]):
            judge.tick(0.02 * tick, x, 0, -1.0, 0.02 if tick else 0.0)
            if 1 <= tick <= 3:
                station = "ABC"[tick - 1]
                judge.view(0.02 * tick, x, 0, 0, {name: pixels if name == station else 0 for name in "ABC"})

    def test_archived_route_progress_saturates_but_allows_later_report(self):
        judge = Judge(self.legacy_rule)
        self.walk(judge)
        self.assertEqual([item["label"] for item in judge.visits], list("ABC"))
        self.assertFalse(judge.finished)
        record = judge.answer(12, self.legacy_answer)
        self.assertTrue(record["passed"])
        self.assertTrue(record["route_complete"])
        self.assertEqual(record["observations"][0], {"id": "A", "category": "fallen bicycle"})
        with self.assertRaises(ValueError):
            judge.answer(12, self.legacy_answer)

    def test_archived_report_requires_route_and_visual_evidence(self):
        for kwargs, report in [
            ({"skip_end": True}, self.legacy_answer),
            ({"pixels": 63}, self.legacy_answer),
            ({}, self.legacy_answer.replace('"C"', '"A"')),
            ({}, self.legacy_answer.replace('"C"', "[]")),
            ({}, '{"reports":[],"other":1}'),
        ]:
            with self.subTest(kwargs=kwargs, report=report):
                judge = Judge(self.legacy_rule)
                self.walk(judge, **kwargs)
                judge.view(0.10, 100, 0, 0, {name: 10_000 for name in "ABC"})
                self.assertFalse(any(judge.anomaly_visibility[-1]["visible"].values()))
                self.assertFalse(judge.answer(12, report)["passed"])
                self.assertEqual(judge.failure, "wrong_answer")

    def test_correct_report_passes_without_visits_or_views(self):
        judge = Judge(self.rule)
        record = judge.answer(0, self.answer)
        self.assertTrue(record["passed"])
        self.assertEqual(record["observations"][0], {"id": "A", "object": "bicycle", "state": "fallen"})
        self.assertFalse(judge.visits)
        self.assertNotIn("route_complete", record)
        self.assertNotIn("anomaly_visibility", judge.report([]))
        with self.assertRaises(ValueError):
            judge.answer(0, self.answer)

    def test_reports_are_unordered_and_must_pair_every_object_and_state(self):
        pairs = json.loads(self.answer)["anomalies"]
        formatted = [{"object": obj, "state": state} for obj, state in reversed(pairs)]
        self.assertTrue(Judge(self.rule).answer(0, json.dumps({"anomalies": formatted}))["passed"])
        for items in (
            pairs[:2],
            [pairs[0], pairs[0], pairs[2]],
            [*pairs, ["bin", "upright"]],
            [pairs[0], ["drain", "fallen"], ["bollard", "uncovered"]],
            [pairs[0], {"object": "drain"}, pairs[2]],
        ):
            with self.subTest(reports=items):
                judge = Judge(self.rule)
                self.assertFalse(judge.answer(0, json.dumps({"anomalies": items}))["passed"])
                self.assertEqual(judge.failure, "wrong_answer")

    def test_model_uses_existing_answer_tool_and_private_scoring(self):
        judge = Judge(self.rule)
        prompt = task_instructions(
            SimpleNamespace(task="inspection", acceptance=self.rule, prompt="Reference route A, B, C."),
            sdk2=True,
            tool_steps=True,
        )
        self.assertIn('"anomalies"', prompt)
        self.assertIn("for reference only", prompt)
        self.assertNotIn("fallen bicycle", prompt)
        self.assertLessEqual(len(self.answer), 160)
        stream = io.BytesIO()
        Image.new("RGB", (8, 8)).save(stream, "JPEG")
        robot = SimpleNamespace(sim_time_s=0.08, observe=lambda: {"camera_jpeg": stream.getvalue()})
        motion = DirectionalSDK2(Go2SDK2(robot, None, {"queries": "video"}))
        with TemporaryDirectory() as temp:
            with Go2Tools(
                motion,
                Path(temp),
                {"step_cap": 100, "turn_budget": "robot_calls"},
                prompt,
                judge.answer,
                single_submission=True,
            ) as tools:
                self.assertIn("submit_answer", {entry["name"] for entry in tools.catalog})
                reply = tools.call("submit_answer", {"answer": self.answer})
                self.assertFalse(reply["isError"])
                self.assertNotIn("fallen bicycle", json.dumps(reply))
                self.assertEqual(tools.status, "answer_submitted")
                self.assertTrue(judge.passed)

    def test_audit_rebuilds_archived_inspection_visibility_from_saved_trajectory(self):
        live_judge = Judge(self.legacy_rule)
        self.walk(live_judge)
        result = {
            "sim_time_s": 0.08,
            "distance_travelled_m": 3.0,
            "physics_clock": {"policy_dt_s": 0.02},
            "acceptance": live_judge.report([]),
        }
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with (folder / "trajectory.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["time_s", "x_m", "y_m", "gravity_z"])
                writer.writerows((tick * 0.02, x, 0, -1) for tick, x in enumerate([0, 1, 2, 3, 3]))
            auditor = Judge(self.legacy_rule)
            score(folder, result, auditor)
            self.assertEqual(live_judge.report([]), auditor.report([]))
            self.assertTrue(auditor.answer(12, self.legacy_answer)["passed"])

    def test_audit_accepts_inspection_trace_without_camera_scoring_rows(self):
        judge = Judge(self.rule)
        result = {
            "sim_time_s": 0.02,
            "distance_travelled_m": 0.1,
            "physics_clock": {"policy_dt_s": 0.02},
            "acceptance": judge.report([]),
        }
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "trajectory.csv").write_text("time_s,x_m,y_m,gravity_z\n0,0,0,-1\n0.02,0,0.1,-1\n")
            score(folder, result, judge)
        self.assertTrue(judge.answer(1, self.answer)["passed"])


if __name__ == "__main__":
    unittest.main()
