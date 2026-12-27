"""End-to-end Codex/ReAct parity tests across all 5 segment mechanisms."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import go2_react
import go2_react_tools
import segment_tools
from go2_directional import DirectionalSDK2
from go2_react import ReActConfig, _options, reconstruct_request, run_react_episode
from go2_react_tools import Go2Tools, public_tools
from segment_protocol import CURRENT_PROMPT, Options
from segment_tools import SegmentTools


def _make_jpeg(rgb: tuple[int, int, int], size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _FakeNative:
    window = 10.0
    fields = ["position", "orientation_wxyz"]
    ep = None

    def __init__(self):
        self.t = 0.0
        self.x = 0.0
        self.frame_idx = 0

    def observe(self):
        colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]
        jpeg = _make_jpeg(colors[self.frame_idx % len(colors)])
        return {
            "camera_jpeg": jpeg,
            "sensors": {
                "time_s": round(self.t, 2),
                "position": [self.x, 0.0, 0.3],
                "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
        }

    def query(self, name, args):
        if name == "GetRobotOdom":
            return {"position": [self.x, 0.0, 0.3], "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        if name == "GetCloudDeskewed":
            return {"points": [[1.5, 0.0, 0.2], [1.5, 0.5, 0.2]], "next_offset": None}
        return {"ok": True}

    def move(self, vx, vy, wz, duration_s):
        self.t += float(duration_s)
        self.x += float(vx) * float(duration_s)
        self.frame_idx += 1
        return {"elapsed_sim_s": float(duration_s), "applied_velocity_command": [vx, vy, wz]}


class _FakeSDK2:
    actions = {"MoveForward", "MoveBackward", "StopMove"}
    instructions = "Use MoveForward."

    def __init__(self):
        self.native = _FakeNative()

    def observe(self):
        return self.native.observe()

    def invoke(self, name, args):
        if name == "MoveForward":
            fb = self.native.move(args.get("speed_m_s", 0.0), 0.0, 0.0, args.get("duration_s", 1.0))
            return {"feedback": fb, "finished": False}
        if name in ("GetRobotOdom", "GetCloudDeskewed"):
            return self.native.query(name, args)
        return {"feedback": {"elapsed_sim_s": 0.5}, "finished": False}


_FAKE_CATALOG = [
    {
        "name": "MoveForward",
        "description": "Move forward.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "speed_m_s": {"type": "number", "minimum": 0, "maximum": 0.65},
                "duration_s": {"type": "number", "minimum": 0.15, "maximum": 2.0},
            },
            "required": ["speed_m_s"],
            "additionalProperties": False,
        },
    },
    {
        "name": "GetRobotOdom",
        "description": "Read local odometry.",
        "inputSchema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "GetFrontVideoFrame",
        "description": "Read front RGB camera.",
        "inputSchema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
]


def _build_sim(tmp: Path, *, backend: str, options: Options, visual_mode="automatic"):
    sdk2 = _FakeSDK2()
    report = {
        "backend": backend,
        "provider": f"local_{backend}",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "step_cap": 100,
        "history_policy": "full",
        "visual_mode": visual_mode,
        "turn_budget": "robot_calls",
        "single_submission": True,
    }
    with patch.object(go2_react_tools, "_sdk2_catalog", return_value=list(_FAKE_CATALOG)):
        base = Go2Tools(sdk2, tmp, report, "Find the target and submit the answer", lambda ans: {"passed": True, "answer": ans}, None, True)
        return SegmentTools(base, prompt_version=CURRENT_PROMPT, options=options)


class TestReActSegmentParity(unittest.TestCase):
    def test_prompt_and_tools_byte_for_byte_identical_between_codex_and_react(self):
        configs = [
            ("base", Options(max_fpv_views=1)),
            (
                "full_5_mechs",
                Options(
                    submit_guard=True,
                    bev_map=True,
                    hires_zoom=True,
                    max_fpv_views=1,
                ),
            ),
            (
                "full_api100",
                Options(
                    submit_guard=True,
                    bev_map=True,
                    hires_zoom=True,
                    api_turn_budget=True,
                    max_fpv_views=2,
                ),
            ),
        ]
        for label, opts in configs:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                codex_sim = _build_sim(Path(td) / "codex", backend="codex", options=opts)
                react_sim = _build_sim(Path(td) / "react", backend="react", options=opts)
                cfg = ReActConfig(
                    base_url="http://127.0.0.1:8051/v1",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    api_key="local-test",
                    provider="local_react",
                )
                react_opts = _options(cfg, react_sim)
                self.assertEqual(react_opts["instructions"], codex_sim.instructions)
                self.assertEqual(react_opts["tools"], public_tools(codex_sim))
                # Automatic visual mode hides GetFrontVideoFrame from both.
                self.assertNotIn("GetFrontVideoFrame", react_sim.schemas)
                self.assertNotIn("GetFrontVideoFrame", codex_sim.schemas)
                # Explicit final-frame contract present when max_fpv_views == 1.
                if opts.max_fpv_views == 1:
                    self.assertIn("only the single final first-person view", react_opts["instructions"])
                # Zoom advertised iff hires_zoom=True.
                self.assertEqual("robot.zoom(" in react_opts["tools"][0]["description"], opts.hires_zoom)
                # BEV / guard notices present iff enabled.
                self.assertEqual("BEV" in react_opts["instructions"], opts.bev_map)
                self.assertEqual("Submission guard" in react_opts["instructions"], opts.submit_guard)

    def test_react_end_to_end_all_5_mechanisms_and_request_reconstruction(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td) / "ep"
            sdk2 = _FakeSDK2()
            posted_bodies: list[dict] = []
            turn_scripts = [
                # Turn 1: 2 motion calls + zoom -> max_fpv_views=1 keeps only 1 FPV + 1 zoom + 1 bev
                "robot.MoveForward(0.5, duration_s=1.0)\nrobot.MoveForward(0.5, duration_s=1.0)\nrobot.zoom(0.2,0.2,0.5,0.5)",
                # Turn 2: 0 motion calls -> 0 FPV + 1 bev (turn 1 bev must be pruned on turn 3!)
                "print('check')",
                # Turn 3: submit_answer -> ends episode
                "robot.submit_answer('bottle 93448')",
            ]
            turn_idx = {"i": 0}

            def fake_post(config, payload, timeout, *, session=None, turn=None):
                body = json.loads(payload.decode("utf-8"))
                posted_bodies.append(body)
                i = turn_idx["i"]
                turn_idx["i"] += 1
                code = turn_scripts[i]
                resp = {
                    "id": f"resp_{i+1}",
                    "status": "completed",
                    "usage": {"input_tokens": 1000 + 200 * i, "output_tokens": 30, "total_tokens": 1030 + 200 * i},
                    "output": [
                        {
                            "type": "function_call",
                            "id": f"fc_{i+1}",
                            "call_id": f"call_{i+1}",
                            "name": "run_python",
                            "status": "completed",
                            "arguments": json.dumps({"code": code}),
                        }
                    ],
                }
                return 200, "application/json", json.dumps(resp)

            def fake_execute_segment(code, state, jpeg, dispatch, **kwargs):
                self.assertTrue(kwargs.get("submit_guard"))
                self.assertTrue(kwargs.get("hires_zoom"))
                zoom_jpeg = None
                zoom_box = None
                if "MoveForward" in code:
                    dispatch("MoveForward", [], {"speed_m_s": 0.5, "duration_s": 1.0})
                    dispatch("MoveForward", [], {"speed_m_s": 0.5, "duration_s": 1.0})
                if "robot.zoom(" in code:
                    zoom_box = [0.2, 0.2, 0.5, 0.5]
                    zoom_jpeg = kwargs["on_zoom"](zoom_box)
                if "submit_answer" in code:
                    dispatch("submit_answer", [], {"answer": "bottle 93448"})
                return {
                    "ok": True,
                    "stdout": "ok\n",
                    "state": dict(state),
                    "display_jpeg": None,
                    "zoom_jpeg": zoom_jpeg,
                    "zoom_box": zoom_box,
                    "functions": None,
                }

            env_patch = {
                "GO2_AGENT_MODE": "segment",
                "GO2_VISUAL_MODE": "automatic",
                "GO2_HISTORY_POLICY": "full",
                "GO2_SEGMENT_PROMPT": CURRENT_PROMPT,
                "GO2_SEGMENT_OPTIONS": json.dumps(
                    Options(submit_guard=True, bev_map=True, hires_zoom=True, max_fpv_views=1).record()
                ),
            }
            cfg = ReActConfig(
                base_url="http://127.0.0.1:8051/v1",
                model="Qwen/Qwen4-35B-A3B-FP8",
                api_key="local-test",
                provider="local_react",
                directional=False,
            )
            with (
                patch.dict(os.environ, env_patch, clear=False),
                patch.object(go2_react_tools, "_sdk2_catalog", return_value=list(_FAKE_CATALOG)),
                patch.object(go2_react, "_post", side_effect=fake_post),
                patch.object(segment_tools, "execute_segment", side_effect=fake_execute_segment),
                patch.object(
                    segment_tools,
                    "_read_pose_and_scan",
                    side_effect=lambda base, s: ((s.native.x, 0.0, 0.0), [(1.5, 0.0)]),
                ),
            ):
                stats = run_react_episode(
                    task="QA-01",
                    task_description="Test task",
                    sdk2=sdk2,
                    output=ep_dir,
                    config=cfg,
                    max_steps=20,
                    submit_answer=lambda *, frame_id, answer: {"passed": True, "answer": answer},
                    single_submission=True,
                )

            self.assertEqual(stats["backend"], "react")
            self.assertEqual(stats["status"], "answer_submitted")
            self.assertIn("api_seconds", stats)
            self.assertIn("wall_seconds", stats)
            self.assertEqual(len(posted_bodies), 3)

            def count_imgs(body):
                return sum(
                    1
                    for item in body["input"]
                    if item.get("type") == "message"
                    for p in item.get("content", [])
                    if p.get("type") == "input_image"
                )

            # Turn 1: initial FPV only (1 image)
            self.assertEqual(count_imgs(posted_bodies[0]), 1)
            # Turn 2: initial FPV (1) + Turn 1 final FPV only (1, 2nd motion dropped) + zoom (1) + bev_1 (1) = 4
            self.assertEqual(count_imgs(posted_bodies[1]), 4)
            # Turn 3: initial FPV (1) + Turn 1 FPV (1) + zoom (1) + bev_1 PRUNED (0) + Turn 2 no-motion FPV (0) + bev_2 (1) = 4
            self.assertEqual(count_imgs(posted_bodies[2]), 4)

            # Verify files on disk
            self.assertTrue((ep_dir / "segment_001_zoom.jpg").is_file())
            self.assertTrue((ep_dir / "segment_001_bev.jpg").is_file())
            self.assertTrue((ep_dir / "segment_002_bev.jpg").is_file())

            # Verify reconstruct_request matches exact body_sha256 for all 3 turns (including BEV pruning + zoom!)
            for turn in (1, 2, 3):
                rebuilt = reconstruct_request(ep_dir, turn)
                self.assertEqual(rebuilt, posted_bodies[turn - 1])

    def test_react_base_mode_disables_bev_zoom_guard_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td) / "ep"
            sdk2 = _FakeSDK2()
            posted_bodies: list[dict] = []
            scripts = [
                "robot.MoveForward(0.5, duration_s=1.0)\nrobot.MoveForward(0.5, duration_s=1.0)",
                "robot.submit_answer('bottle 93448')",
            ]
            idx = {"i": 0}

            def fake_post(config, payload, timeout, *, session=None, turn=None):
                posted_bodies.append(json.loads(payload.decode("utf-8")))
                i = idx["i"]
                idx["i"] += 1
                return 200, "application/json", json.dumps(
                    {
                        "id": f"r_{i+1}",
                        "status": "completed",
                        "usage": {"input_tokens": 500, "output_tokens": 20, "total_tokens": 520},
                        "output": [
                            {
                                "type": "function_call",
                                "id": f"fc_{i+1}",
                                "call_id": f"c_{i+1}",
                                "name": "run_python",
                                "status": "completed",
                                "arguments": json.dumps({"code": scripts[i]}),
                            }
                        ],
                    }
                )

            def fake_exec(code, state, jpeg, dispatch, **kwargs):
                self.assertFalse(kwargs.get("submit_guard", False))
                self.assertFalse(kwargs.get("hires_zoom", False))
                if "MoveForward" in code:
                    dispatch("MoveForward", [], {"speed_m_s": 0.5, "duration_s": 1.0})
                    dispatch("MoveForward", [], {"speed_m_s": 0.5, "duration_s": 1.0})
                if "submit_answer" in code:
                    dispatch("submit_answer", [], {"answer": "bottle 93448"})
                return {
                    "ok": True,
                    "stdout": "",
                    "state": dict(state),
                    "display_jpeg": None,
                    "zoom_jpeg": None,
                    "zoom_box": None,
                    "functions": None,
                }

            env_patch = {
                "GO2_AGENT_MODE": "segment",
                "GO2_VISUAL_MODE": "automatic",
                "GO2_HISTORY_POLICY": "full",
                "GO2_SEGMENT_PROMPT": CURRENT_PROMPT,
                "GO2_SEGMENT_OPTIONS": json.dumps(Options(max_fpv_views=1).record()),
            }
            cfg = ReActConfig(
                base_url="http://127.0.0.1:8051/v1",
                model="Qwen/Qwen4-35B-A3B-FP8",
                api_key="local-test",
                provider="local_react",
                directional=False,
            )
            with (
                patch.dict(os.environ, env_patch, clear=False),
                patch.object(go2_react_tools, "_sdk2_catalog", return_value=list(_FAKE_CATALOG)),
                patch.object(go2_react, "_post", side_effect=fake_post),
                patch.object(segment_tools, "execute_segment", side_effect=fake_exec),
            ):
                stats = run_react_episode(
                    task="QA-01",
                    task_description="Test task",
                    sdk2=sdk2,
                    output=ep_dir,
                    config=cfg,
                    max_steps=20,
                    submit_answer=lambda *, frame_id, answer: {"passed": True, "answer": answer},
                    single_submission=True,
                )

            self.assertEqual(stats["segment_options"]["bev_map"], False)
            self.assertEqual(stats["segment_options"]["hires_zoom"], False)
            self.assertEqual(stats["segment_options"]["submit_guard"], False)
            self.assertEqual(stats["segment_options"]["max_fpv_views"], 1)
            self.assertEqual(list(ep_dir.glob("*_bev.jpg")), [])
            self.assertEqual(list(ep_dir.glob("*_zoom.jpg")), [])
            # Turn 2 has initial FPV (1) + only final 1 FPV from the 2-move snippet = 2 images total
            imgs_t2 = sum(
                1
                for item in posted_bodies[1]["input"]
                if item.get("type") == "message"
                for p in item.get("content", [])
                if p.get("type") == "input_image"
            )
            self.assertEqual(imgs_t2, 2)
            for turn in (1, 2):
                self.assertEqual(reconstruct_request(ep_dir, turn), posted_bodies[turn - 1])


if __name__ == "__main__":
    unittest.main()
