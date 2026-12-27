"""Check all 108 published QuadrupedCodeBench tasks against the directional SDK2 schemas."""

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftbench_eval_specs import default_catalog, load_eval_spec
from craftbench_prompts import task_instructions
from go2_directional import DirectionalSDK2, validate_direction
from go2_sdk2 import Go2SDK2
from pole_codex_agent import _available_tools, _sdk2_catalog
from segment_prompts import instructions


def render(task_id, config=None, *, limit=100, chunk=8, prompt_version="v1"):
    spec = load_eval_spec(default_catalog(), task_id)
    public = task_instructions(spec, limit, sdk2=True, tool_steps=True)
    native = Go2SDK2(None, None, config, reader=object())
    sdk = DirectionalSDK2(native)
    catalog = _available_tools(
        False,
        False,
        spec.task in ("qa", "inspection"),
        True,
        spec.task == "search",
        _sdk2_catalog(sdk),
        spec.acceptance.get("single_submission", False),
    )
    prompt = instructions(
        public,
        catalog,
        limit,
        chunk,
        history_s=native.window,
        fields=native.fields,
        prompt_version=prompt_version,
    )
    return public, catalog, prompt


class SegmentPromptTests(unittest.TestCase):
    def test_explicit_method_signatures(self):
        _, _, legacy = render("QA-01")
        for name in ("GetDepth", "GetCameraIntrinsics", "GetCameraExtrinsics"):
            self.assertNotIn(name, legacy)
        _, catalog, prompt = render("QA-01", prompt_version="explicit-v2")
        self.assert_catalog(catalog, prompt)
        self.assertEqual(prompt.splitlines()[:4], legacy.splitlines()[:4])
        self.assertNotRegex(prompt, r"(?m)^(Act|Read|Submit)\b")
        self.assertIn("print(crop.shape) sends only the dimensions", prompt)
        self.assertIn("Without a robot action the view stays the same", prompt)
        for tool in catalog:
            schema = tool["inputSchema"]
            prefix = f"robot.{tool['name']}("
            line = next(s for s in prompt.splitlines() if s.startswith(prefix))
            optional = [k for k in schema["properties"] if k not in schema["required"]]
            self.assertEqual("optional arguments in order" in line, bool(optional))
            offsets = [line.index(f"{k} ") for k in optional]
            self.assertEqual(offsets, sorted(offsets))
        _, limited, text = render("QA-01", {"queries": "none", "posture": False}, prompt_version="explicit-v2")
        self.assert_catalog(limited, text)
        self.assertNotIn("robot.GetRobotOdom", text)
        with self.assertRaisesRegex(ValueError, "prompt version"):
            render("QA-01", prompt_version="invalid")

    def assert_catalog(self, catalog, prompt):
        names = {t["name"] for t in catalog}
        self.assertEqual(set(re.findall(r"robot\.(\w+)\(", prompt)), names | {"rgb"})
        for t in catalog:
            schema = t["inputSchema"]
            args = ", ".join(schema["required"])
            self.assertIn(f"robot.{t['name']}({args})", prompt)
            for k in schema["properties"]:
                self.assertIn(k, prompt)

    def test_all_108_tasks(self):
        ids = [r["id"] for r in json.loads(default_catalog().read_text())["tasks"]]
        self.assertEqual(len(set(ids)), 108)
        for key in ids:
            with self.subTest(task=key):
                public, catalog, prompt = render(key)
                self.assert_catalog(catalog, prompt)
                question, criteria, _ = public.splitlines()
                self.assertIn(question, prompt)
                self.assertIn(
                    criteria.replace("Call submit_", "In Python code, call robot.submit_").replace(
                        "submission tool", "submission method"
                    ),
                    prompt,
                )
                self.assertIn("Collisions do not terminate", prompt)
                self.assertIn("body fall", prompt)
                self.assertIn("exactly one run_python", prompt)
                self.assertIn("100 steps total", prompt)
                self.assertIn("8 robot API calls", prompt)
                self.assertIn("zero calls also costs one step", prompt)
                self.assertEqual("robot.submit_target_image()" in prompt, key.startswith("Search-"))
                self.assertEqual(
                    "robot.submit_answer(answer)" in prompt,
                    key.startswith(("QA-", "Inspection-")),
                )
                self.assertEqual(
                    "first submission" in prompt,
                    key.startswith(("Search-", "QA-", "Inspection-")),
                )
                if key.startswith("Search-"):
                    self.assertIn("face it directly", prompt)
                if key.startswith(("QA-", "Inspection-")):
                    self.assertIn("1..1024 characters", prompt)
                for obsolete in (
                    "frame_id",
                    "apply_velocity",
                    "robot.Move(",
                    "All tools share a ",
                    "empty JSON object",
                    "Call submit_",
                    "GetMap(",
                    "reference_waypoints_xyz_m",
                ):
                    self.assertNotIn(obsolete, prompt)

    def test_signatures_and_values(self):
        _, _, text = render("Path-02", {"history_s": 15}, limit=34, chunk=3)
        self.assertIn("34 steps total and at most 3 robot API calls", text)
        self.assertIn("15 s", text)
        self.assertIn("robot.MoveForward(speed_m_s) — speed_m_s [0, 0.65]", text)
        self.assertIn("lateral_m_s [0, 0.35]", text)
        self.assertIn("turn 'left' or 'right'", text)
        self.assertIn("duration_s [0.15, 2]", text)
        self.assertIn("pitch [-0.25, 0.25]", text)
        self.assertIn("max_points int [1, 64]", text)
        self.assertIn("max_samples int [1, 8]", text)
        self.assertIn("offset int [0, 100000]", text)
        self.assertIn("motor_state", text)
        self.assertIn("imu_state", text)
        self.assertIn("foot_force", text)
        self.assertIn("points_m", text)
        self.assertIn("images[0]", text)
        self.assertIn('robot.MoveForward(0, turn="right", yaw_rad_s=0.5)', text)
        validate_direction(
            "MoveForward",
            {"frame_id": 0, "speed_m_s": 0, "turn": "right", "yaw_rad_s": 0.5},
        )

    def test_sensor_and_posture_ablations(self):
        _, catalog, prompt = render("QA-11", {"queries": "none", "posture": False})
        self.assert_catalog(catalog, prompt)
        for key in (
            "GetRobotPose",
            "GetLowState",
            "GetFrontVideoFrame",
            "GetCloud",
            "time_s",
            "robot.Pose",
            "robot.Sit",
        ):
            self.assertNotIn(key, prompt)
        self.assertIn("robot.rgb()", prompt)
        _, catalog, prompt = render("QA-11", {"exclude": "history,motors,imu,feet,cloud,odom"})
        self.assert_catalog(catalog, prompt)
        for key in (
            "time_s",
            "max_samples",
            "motor_state",
            "GetLidarImu",
            "imu_state",
            "foot_force",
            "points_m",
            "robot.GetRobotOdom",
        ):
            self.assertNotIn(key, prompt)
        self.assertIn("robot.GetHeightMapArray()", prompt)
        self.assertIn("robot.GetSportModeState()", prompt)
        self.assertIn("robot.GetRobotPose()", prompt)
        self.assertIn("robot.Pose(flag)", prompt)

    def test_private_catalog_rejected(self):
        with self.assertRaisesRegex(ValueError, "public SDK2 catalog"):
            instructions(
                "Test",
                DirectionalSDK2(Go2SDK2(None, None, reader=object())).tools,
                100,
                8,
            )


if __name__ == "__main__":
    unittest.main()
