"""Tests for segment api_turn_budget (turn_budget='api_calls')."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import run_go2
from go2_react_tools import Go2Tools
from segment_prompts import instructions
from segment_protocol import CURRENT_PROMPT, Options
from segment_tools import SegmentTools


class _FakeSDK2:
    actions = {"MoveForward"}
    instructions = "Use MoveForward."
    native = type("Native", (), {"window": 1.0, "fields": ["position"], "ep": None})()

    def __init__(self):
        self.t = 0.0
        self._jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"

    def observe(self):
        return ({"sensors": {"time_s": round(self.t, 2)}}, self._jpeg)

    def invoke(self, name, args):
        self.t += 1.0
        return {"feedback": {"elapsed_sim_s": 1.0}, "finished": False}


class TestApiTurnBudget(unittest.TestCase):
    def test_option_defaults_and_plan(self):
        self.assertFalse(Options().api_turn_budget)
        self.assertTrue(Options(api_turn_budget=True).api_turn_budget)
        self.assertFalse(Options.legacy().api_turn_budget)
        self.assertTrue(Options.read({"api_turn_budget": True}).api_turn_budget)

        args = Namespace(
            model="deepseek",
            harness="codex",
            agent_mode="segment",
            visual_mode="automatic",
            segment_prompt="explicit-v3",
            segment_display=False,
            segment_reuse_functions=False,
            segment_closed_loop_prompt=False,
            segment_submit_guard=True,
            segment_bev_map=True,
            segment_hires_zoom=True,
            segment_api_turn_budget=True,
            segment_max_fpv_views=1,
            task="Path-01",
            output=Path("/tmp/fake-deepseek-api100"),
            root=Path("/tmp/fake-root"),
            jobs=1,
            watchdog_s=600,
            sdk2_queries="all",
            sdk2_exclude="",
            sdk2_no_posture=False,
            codex_bin="codex",
        )
        cfg = run_go2.plan(args)
        self.assertEqual(cfg["turn_budget"], "api_calls")
        self.assertTrue(cfg["segment_options"]["api_turn_budget"])
        self.assertEqual(cfg["segment_options"]["max_fpv_views"], 1)

    def test_prompt_mentions_api_turns_and_single_final_frame(self):
        catalog = [
            {
                "name": "MoveForward",
                "inputSchema": {
                    "type": "object",
                    "properties": {"speed_m_s": {"type": "number", "minimum": 0, "maximum": 1}},
                    "required": ["speed_m_s"],
                },
            }
        ]
        prompt = instructions(
            "Task",
            catalog,
            100,
            8,
            prompt_version=CURRENT_PROMPT,
            options=Options(api_turn_budget=True, max_fpv_views=1),
        )
        self.assertIn("You have 100 turns (API calls) total", prompt)
        self.assertIn("Each turn costs 1 from your turn budget regardless", prompt)
        self.assertIn("only the single final first-person view from the last motion action in the snippet", prompt)

    def test_turns_allow_robot_calls_beyond_step_cap_and_stop_on_turn_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep"
            report = {
                "step_cap": 3,
                "turn_budget": "robot_calls",
                "visual_mode": "automatic",
                "provider": "bailian_codex",
                "model": "deepseek-v4.1-flash-1214",
            }
            sdk2 = _FakeSDK2()
            fake_catalog = [
                {
                    "name": "MoveForward",
                    "description": "Move forward.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"speed_m_s": {"type": "number", "minimum": 0, "maximum": 0.65}},
                        "required": ["speed_m_s"],
                        "additionalProperties": False,
                    },
                }
            ]

            def fake_exec(source, state, frame, invoke, **kwargs):
                for line in source.splitlines():
                    if line.strip().startswith("robot.MoveForward"):
                        invoke("MoveForward", [0.3], {})
                return {"ok": True, "error": None, "stdout": "", "state": dict(state)}

            with patch("go2_react_tools._sdk2_catalog", return_value=fake_catalog), patch(
                "go2_react_tools._snapshot",
                side_effect=lambda obs, output, frame: (
                    obs()[0],
                    obs()[1],
                    f"agent_step_{frame + 1:02d}.jpg",
                ),
            ), patch("segment_tools.execute_segment", side_effect=fake_exec):
                base = Go2Tools(sdk2, out, report, "desc", submit_answer=lambda a: (True, {}))
                sim = SegmentTools(
                    base,
                    prompt_version=CURRENT_PROMPT,
                    options=Options(api_turn_budget=True, max_fpv_views=1),
                )
                with sim:
                    self.assertEqual(report["turn_budget"], "api_calls")
                    # Turn 1: 3 moves (already == limit=3 in robot calls, must NOT end!)
                    r1 = sim.call("run_python", {"code": "robot.MoveForward(0.3)\nrobot.MoveForward(0.3)\nrobot.MoveForward(0.3)"})
                    d1 = json.loads(r1["content"][0]["text"])
                    self.assertEqual(d1["motion_decisions_left"], 2)
                    self.assertFalse(d1["episode_ended"])
                    self.assertIsNone(sim.status)
                    self.assertEqual(report["api_steps"], 3)
                    # Only 1 FPV image returned
                    self.assertEqual(sum(1 for c in r1["content"] if c["type"] == "image"), 1)

                    # Turn 2: 2 more moves (total 5 robot calls > limit=3, still 1 turn left!)
                    r2 = sim.call("run_python", {"code": "robot.MoveForward(0.3)\nrobot.MoveForward(0.3)"})
                    d2 = json.loads(r2["content"][0]["text"])
                    self.assertEqual(d2["motion_decisions_left"], 1)
                    self.assertFalse(d2["episode_ended"])
                    self.assertEqual(report["api_steps"], 5)

                    # Turn 3: 2 more moves -> hits turn limit (3/3) -> step_limit!
                    r3 = sim.call("run_python", {"code": "robot.MoveForward(0.3)\nrobot.MoveForward(0.3)"})
                    d3 = json.loads(r3["content"][0]["text"])
                    self.assertEqual(d3["motion_decisions_left"], 0)
                    self.assertTrue(d3["episode_ended"])
                    self.assertEqual(sim.status, "step_limit")
                    self.assertEqual(report["api_steps"], 7)

    def test_run_go2_finish_accepts_api_calls_above_100_robot_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp)
            (ep / "result.json").write_text(
                json.dumps(
                    {
                        "agent_mode": "segment",
                        "agent_status": "step_limit",
                        "terminal_reason": "step_limit",
                        "passed": False,
                        "agent_steps": 240,
                        "agent_step_cap": 100,
                    }
                )
            )
            (ep / "agent_result.json").write_text(
                json.dumps(
                    {
                        "status": "step_limit",
                        "turn_budget": "api_calls",
                        "segment_limit": 8,
                        "api_steps": 240,
                        "segments": 100,
                        "robot_tool_calls": 238,
                        "non_robot_steps": 2,
                        "segment_errors": 0,
                        "robot_tool_errors": 0,
                    }
                )
            )
            row = run_go2.finish(ep, 2)
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["reason"], "step_limit")
            self.assertEqual(row["steps"], 240)
            self.assertEqual(row["segments"], 100)


if __name__ == "__main__":
    unittest.main()
