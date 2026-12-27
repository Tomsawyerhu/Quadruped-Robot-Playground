"""Unit tests for the opt-in --segment-submit-guard feature flag."""

from __future__ import annotations

import io
import json
import shutil
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from PIL import Image
from segment_prompts import instructions
from segment_protocol import CURRENT_PROMPT, Options
from segment_sandbox import _prepare, execute_segment


def _dummy_jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (80, 120, 160)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class TestSubmitGuardProtocolAndPrompt(unittest.TestCase):
    def test_options_default_false_and_backward_compat(self):
        opt = Options()
        self.assertFalse(opt.submit_guard)
        self.assertEqual(
            opt.record(),
            {
                "display": False,
                "reuse_functions": False,
                "closed_loop_prompt": False,
                "submit_guard": False,
                "bev_map": False,
                "hires_zoom": False,
                "api_turn_budget": False,
                "max_fpv_views": 1,
            },
        )
        # Legacy 3-key dicts from v5-v3disp must still load cleanly.
        legacy = Options.read({"display": True, "reuse_functions": False, "closed_loop_prompt": False})
        self.assertTrue(legacy.display)
        self.assertFalse(legacy.submit_guard)

        opt2 = Options.read({"display": True, "submit_guard": True})
        self.assertTrue(opt2.display)
        self.assertTrue(opt2.submit_guard)

        with self.assertRaises(ValueError):
            Options.read({"unknown_flag": True})

    def test_prompt_only_mentions_guard_when_enabled(self):
        catalog = [
            {
                "name": "MoveForward",
                "inputSchema": {
                    "type": "object",
                    "properties": {"speed_m_s": {"type": "number", "minimum": 0, "maximum": 1}},
                    "required": ["speed_m_s"],
                },
            },
            {
                "name": "submit_target_image",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
        ]
        base = instructions("Task description", catalog, 100, 8, prompt_version=CURRENT_PROMPT, options=Options())
        guarded = instructions(
            "Task description",
            catalog,
            100,
            8,
            prompt_version=CURRENT_PROMPT,
            options=Options(submit_guard=True),
        )
        self.assertNotIn("Submission guard is active", base)
        self.assertIn("Submission guard is active", guarded)

    def test_prepare_propagates_submit_guard(self):
        raw_off, err_off = _prepare("print(1)", {}, None, submit_guard=False)
        self.assertIsNone(err_off)
        self.assertNotIn("submit_guard", json.loads(raw_off))

        raw_on, err_on = _prepare("print(1)", {}, None, submit_guard=True)
        self.assertIsNone(err_on)
        self.assertTrue(json.loads(raw_on)["submit_guard"])


@unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "Linux bwrap sandbox only")
class TestSubmitGuardSandbox(unittest.TestCase):
    def test_blocks_submit_after_motion_in_same_snippet(self):
        jpeg = _dummy_jpeg()
        seen = []

        def invoke(name, args, kwargs):
            seen.append((name, args, kwargs))
            if name == "MoveForward":
                return {"ok": True}, jpeg, False
            return {"submitted": True}, None, True

        res = execute_segment(
            "robot.MoveForward(0.3)\nrobot.submit_target_image()\n",
            {},
            jpeg,
            invoke,
            submit_guard=True,
        )
        self.assertFalse(res["ok"])
        self.assertIn("submit_guard", res["error"])
        self.assertEqual([c[0] for c in seen], ["MoveForward"])

    def test_blocks_submit_after_posture_or_failed_motion(self):
        jpeg = _dummy_jpeg()
        seen = []

        def invoke(name, args, kwargs):
            seen.append((name, args, kwargs))
            if name == "MoveForward":
                return {"error": "invalid duration"}, None, False
            return {"submitted": True}, None, True

        res = execute_segment(
            "robot.MoveForward(0.3, duration_s=9.0)\nrobot.submit_answer('right 24488')\n",
            {},
            jpeg,
            invoke,
            submit_guard=True,
        )
        self.assertFalse(res["ok"])
        self.assertIn("submit_guard", res["error"])
        self.assertEqual([c[0] for c in seen], ["MoveForward"])

    def test_blocks_malformed_submit_without_dispatch(self):
        jpeg = _dummy_jpeg()
        seen = []

        def invoke(name, args, kwargs):
            seen.append((name, args, kwargs))
            return {"ok": True}, None, True

        res1 = execute_segment("robot.submit_answer('   ')\n", {}, jpeg, invoke, submit_guard=True)
        self.assertFalse(res1["ok"])
        self.assertIn("submit_guard", res1["error"])

        res2 = execute_segment("robot.submit_target_image(1)\n", {}, jpeg, invoke, submit_guard=True)
        self.assertFalse(res2["ok"])
        self.assertIn("submit_guard", res2["error"])
        self.assertEqual(seen, [])

    def test_allows_clean_submit_after_readonly_query(self):
        jpeg = _dummy_jpeg()
        seen = []

        def invoke(name, args, kwargs):
            seen.append((name, args, kwargs))
            if name == "GetRobotOdom":
                return {"position": [0.0, 0.0, 0.3]}, None, False
            return {"submitted": True}, None, True

        res = execute_segment(
            "r = robot.GetRobotOdom()\nrobot.submit_answer('right 24488')\n",
            {},
            jpeg,
            invoke,
            submit_guard=True,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual([c[0] for c in seen], ["GetRobotOdom", "submit_answer"])

    def test_disabled_by_default_allows_same_snippet_submit(self):
        jpeg = _dummy_jpeg()
        seen = []

        def invoke(name, args, kwargs):
            seen.append((name, args, kwargs))
            if name == "MoveForward":
                return {"ok": True}, jpeg, False
            return {"submitted": True}, None, True

        res = execute_segment(
            "robot.MoveForward(0.3)\nrobot.submit_target_image()\n",
            {},
            jpeg,
            invoke,
            submit_guard=False,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual([c[0] for c in seen], ["MoveForward", "submit_target_image"])


if __name__ == "__main__":
    unittest.main()
