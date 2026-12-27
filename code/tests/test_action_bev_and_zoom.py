"""End-to-end unit and loopback HTTP tests for Action-mode opt-in Zoom and BEV Map."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import go2_react as react
from go2_directional import DirectionalSDK2
from go2_react_tools import Go2Tools, public_tools, terra_wire_tools
from go2_sdk2 import Go2SDK2
import run_go2 as bench


def _solid_jpeg(w=64, h=48, rgb=(40, 80, 120)):
    arr = np.full((h, w, 3), rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _FakeEpisode:
    def __init__(self):
        self.sim_time_s = 0.48
        self.finished = False
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

    def pose(self):
        return (self.x, self.y, 0.34, self.yaw)

    def sensors(self):
        return {
            "time_s": self.sim_time_s,
            "position_m": [self.x, self.y, 0.34],
            "velocity_world_m_s": [0.0, 0.0, 0.0],
            "velocity_body_m_s": [0.0, 0.0, 0.0],
            "yaw_rad": self.yaw,
            "rpy_rad": [0.0, 0.0, self.yaw],
            "angular_velocity_body_rad_s": [0.0, 0.0, 0.0],
            "gravity_direction_body": [0.0, 0.0, -1.0],
            "foot_contacts": {"FL_foot": True, "FR_foot": True, "RL_foot": True, "RR_foot": True},
        }

    def _camera_sample(self, _name="front_camera"):
        return {
            "camera_jpeg": _solid_jpeg(96, 64, (int(20 + 30 * self.sim_time_s) % 255, 60, 90)),
        }

    def observe(self):
        return {
            "sensors": self.sensors(),
            "camera_jpeg": _solid_jpeg(96, 64, (int(20 + 30 * self.sim_time_s) % 255, 60, 90)),
        }

    def capture_hires_rgb(self):
        arr = np.full((1024, 1536, 3), (15, 25, 45), dtype=np.uint8)
        arr[200:600, 400:900] = (240, 190, 20)
        return arr

    def execute(self, action):
        self.sim_time_s = round(self.sim_time_s + action.duration_s, 6)
        self.x = round(self.x + action.vx * action.duration_s, 4)
        self.y = round(self.y + action.vy * action.duration_s, 4)
        self.yaw = round(self.yaw + action.yaw_rate * action.duration_s, 4)
        if getattr(self, "sdk2", None) is not None:
            getattr(self.sdk2, "native", self.sdk2).capture()
        return {
            "finished": False,
            "feedback": {
                "elapsed_sim_s": action.duration_s,
                "applied_velocity_command": [action.vx, action.vy, action.yaw_rate],
            },
        }


class _FakeReader:
    fields = {"imu"}

    def __init__(self, ep):
        self.ep = ep
        self.records = []

    def capture(self, now, mode):
        self.records.append((now, self.ep.x, self.ep.y, self.ep.yaw, mode))

    def _format(self, entry, name, fields):
        now, x, y, yaw, _ = entry
        return {
            "time_s": now,
            "position": [x, y, 0.0],
            "imu_state": {"rpy": [0.0, 0.0, yaw]},
        }

    def query(self, name, args, fields=None):
        return self._format(self.records[-1], name, fields or set())


def _fake_scanner(ep):
    return {
        "points_m": [
            [1.5, 0.2, 0.15],
            [2.0, -0.8, 0.25],
            [1.2, 1.1, 0.30],
        ]
    }


def _make_sdk(ep):
    native = Go2SDK2(ep, lambda: _fake_scanner(ep), {"queries": "all"}, reader=_FakeReader(ep))
    native.capture()
    return DirectionalSDK2(native)


class TestActionBevAndZoom(unittest.TestCase):
    def setUp(self):
        self._old_env = os.environ.get("GO2_ACTION_OPTIONS")
        self._old_vis = os.environ.get("GO2_VISUAL_MODE")
        os.environ.pop("GO2_ACTION_OPTIONS", None)

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("GO2_ACTION_OPTIONS", None)
        else:
            os.environ["GO2_ACTION_OPTIONS"] = self._old_env
        if self._old_vis is None:
            os.environ.pop("GO2_VISUAL_MODE", None)
        else:
            os.environ["GO2_VISUAL_MODE"] = self._old_vis

    def test_default_action_mode_unchanged(self):
        ep = _FakeEpisode()
        sdk = _make_sdk(ep)
        ep.sdk2 = sdk
        with tempfile.TemporaryDirectory() as tmp:
            report = {"step_cap": 20, "turn_budget": "tool_calls", "visual_mode": "automatic"}
            with Go2Tools(sdk, Path(tmp) / "ep", report, "Reach goal.") as tools:
                names = [t["name"] for t in tools.catalog]
                self.assertNotIn("Zoom", names)
                self.assertFalse(tools.per_call)
                self.assertNotIn("action_options", report)
                self.assertNotIn("zoom_calls", report)

    def test_zoom_zero_step_budget_per_frame_cap_and_terra_schema(self):
        ep = _FakeEpisode()
        sdk = _make_sdk(ep)
        ep.sdk2 = sdk
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep"
            report = {
                "step_cap": 10,
                "turn_budget": "tool_calls",
                "visual_mode": "automatic",
                "provider": "terra_react",
            }
            opts = {"bev_map": True, "hires_zoom": True}
            with Go2Tools(sdk, out, report, "Inspect sign.", action_options=opts) as tools:
                wire = terra_wire_tools(public_tools(tools))
                zoom_wire = next(t for t in wire if t["name"] == "Zoom")
                self.assertEqual(set(zoom_wire["parameters"]["required"]), {"x0", "y0", "x1", "y1"})
                self.assertFalse(zoom_wire["parameters"]["additionalProperties"])

                # 1st Zoom on frame 0: costs 0 api_steps, emits zoom + initial BEV
                r1 = tools.call("Zoom", {"x0": 0.25, "y0": 0.20, "x1": 0.60, "y1": 0.60})
                self.assertFalse(r1["isError"])
                self.assertEqual(report["api_steps"], 0)
                self.assertEqual(report["zoom_calls"], 1)
                self.assertEqual(tools.receipt_files, ["action_zoom_0001.jpg", "action_bev_0001.jpg"])
                self.assertTrue((out / "action_zoom_0001.jpg").is_file())
                self.assertTrue((out / "action_bev_0001.jpg").is_file())

                # 2nd Zoom on stationary frame 0: costs 0 api_steps, does NOT duplicate clean BEV
                r2 = tools.call("Zoom", {"x0": 0.10, "y0": 0.10, "x1": 0.50, "y1": 0.50})
                self.assertFalse(r2["isError"])
                self.assertEqual(report["api_steps"], 0)
                self.assertEqual(report["zoom_calls"], 2)
                self.assertEqual(tools.receipt_files, ["action_zoom_0002.jpg"])

                # 3rd Zoom on same stationary frame 0: rejected & charges 1 invalid step to prevent loops
                r3 = tools.call("Zoom", {"x0": 0.10, "y0": 0.10, "x1": 0.50, "y1": 0.50})
                self.assertTrue(r3["isError"])
                self.assertEqual(report["api_steps"], 1)
                self.assertEqual(report["invalid_actions"], 1)

                # Motion action advances frame, emits new FPV + updated BEV, and resets per-frame zoom allowance
                r4 = tools.call("MoveForward", {"speed_m_s": 0.5, "duration_s": 1.0})
                self.assertFalse(r4["isError"])
                self.assertEqual(report["api_steps"], 2)
                self.assertEqual(tools.receipt_files, ["agent_step_03.jpg", "action_bev_0002.jpg"])

                # Fresh Zoom on new frame works cleanly again at 0 step cost
                r5 = tools.call("Zoom", {"x0": 0.2, "y0": 0.2, "x1": 0.6, "y1": 0.6})
                self.assertFalse(r5["isError"])
                self.assertEqual(report["api_steps"], 2)
                self.assertEqual(report["zoom_calls"], 3)

    def test_end_to_end_react_loopback_bev_pruning_and_request_reconstruction(self):
        ep = _FakeEpisode()
        sdk = _make_sdk(ep)
        ep.sdk2 = sdk

        scripted_calls = [
            ("Zoom", {"x0": 0.25, "y0": 0.20, "x1": 0.60, "y1": 0.60}),
            ("MoveForward", {"speed_m_s": 0.5, "duration_s": 1.0}),
            ("MoveForward", {"speed_m_s": 0.5, "duration_s": 1.0}),
            ("Zoom", {"x0": 0.30, "y0": 0.25, "x1": 0.65, "y1": 0.65}),
            ("GetSportModeState", {}),
            ("submit_answer", {"answer": "42"}),
        ]
        captured_bodies = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                captured_bodies.append(body)
                idx = len(captured_bodies) - 1
                name, args = scripted_calls[idx]
                resp = {
                    "id": f"resp_{idx + 1}",
                    "status": "completed",
                    "usage": {"input_tokens": 100 + 20 * idx, "output_tokens": 15, "total_tokens": 115 + 20 * idx},
                    "output": [
                        {
                            "type": "function_call",
                            "id": f"fc_{idx + 1}",
                            "call_id": f"call_{idx + 1}",
                            "name": name,
                            "arguments": json.dumps(args),
                            "status": "completed",
                        }
                    ],
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            os.environ["GO2_ACTION_OPTIONS"] = json.dumps({"bev_map": True, "hires_zoom": True})
            os.environ["GO2_VISUAL_MODE"] = "automatic"
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "ep_qa"
                cfg = react.ReActConfig(
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    model="mock-vlm",
                    api_key="local-craftbench",
                    provider="local_react",
                )
                stats = react.run_react_episode(
                    task="QA-01",
                    task_description="Read the distant number sign.",
                    sdk2=sdk,
                    output=folder,
                    config=cfg,
                    max_steps=20,
                    submit_answer=lambda frame_id, answer: {"passed": answer == "42"},
                    single_submission=True,
                )
                self.assertEqual(stats["status"], "answer_submitted")
                # 2 moves + 1 query + 1 submit = 4 api_steps; 2 Zoom calls cost 0 api_steps!
                self.assertEqual(stats["api_steps"], 4)
                self.assertEqual(stats["zoom_calls"], 2)
                self.assertEqual(stats["provider_requests"], 6)
                self.assertEqual(stats["action_options"], {"bev_map": True, "hires_zoom": True})

                # Verify 3 BEV files exist on disk (turn 1 initial, turn 2 move1, turn 3 move2)
                bev_disk_urls = {
                    "data:image/jpeg;base64," + base64.b64encode((folder / f"action_bev_{i:04d}.jpg").read_bytes()).decode()
                    for i in (1, 2, 3)
                }
                self.assertEqual(len(bev_disk_urls), 3)

                # Every request sent to the LLM must keep AT MOST 1 BEV image in context!
                for turn_idx, body in enumerate(captured_bodies, start=1):
                    bev_in_req = [
                        part["image_url"]
                        for item in body["input"]
                        for part in (item.get("content") or [])
                        if isinstance(part, dict)
                        and part.get("type") == "input_image"
                        and part.get("image_url") in bev_disk_urls
                    ]
                    self.assertLessEqual(len(bev_in_req), 1, f"Turn {turn_idx} leaked old BEV images")
                    if turn_idx >= 4:
                        latest_url = "data:image/jpeg;base64," + base64.b64encode(
                            (folder / "action_bev_0003.jpg").read_bytes()
                        ).decode()
                        self.assertEqual(bev_in_req, [latest_url])

                    # Offline SHA-256 request reconstruction must match byte-for-byte on every turn!
                    rebuilt = react.reconstruct_request(folder, turn_idx)
                    self.assertEqual(rebuilt, body)
        finally:
            server.shutdown()
            server.server_close()

    def test_run_go2_cli_dry_run_and_mode_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_act_zm"
            res = subprocess.run(
                [
                    sys.executable,
                    str(CODE / "run_go2.py"),
                    "--harness", "react",
                    "--model", "flash",
                    "--agent-mode", "action",
                    "--action-bev-map",
                    "--action-hires-zoom",
                    "--task", "QA-01",
                    "--output", str(out),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(res.stdout)
            self.assertEqual(plan["agent_mode"], "action")
            self.assertEqual(plan["turn_budget"], "tool_calls")
            self.assertEqual(plan["action_options"], {"bev_map": True, "hires_zoom": True})

            # Mixing --action-bev-map with --agent-mode segment must fail cleanly
            bad = subprocess.run(
                [
                    sys.executable,
                    str(CODE / "run_go2.py"),
                    "--harness", "react",
                    "--model", "flash",
                    "--agent-mode", "segment",
                    "--action-bev-map",
                    "--task", "QA-01",
                    "--output", str(out),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Action options require --agent-mode action", bad.stderr)


if __name__ == "__main__":
    unittest.main()
