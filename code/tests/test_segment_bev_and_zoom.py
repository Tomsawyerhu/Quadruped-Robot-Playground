"""Unit tests for opt-in BEV minimap (latest-only context) and 4x high-resolution zoom()."""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from go2_codex_tools import _Tools
from go2_directional import DirectionalSDK2
from go2_react import ReActConfig, run_react_episode
from go2_react_tools import Go2Tools
from segment_bev import BevMapTracker, prune_old_bev_images
from segment_prompts import instructions
from segment_protocol import CURRENT_PROMPT, MIN_ZOOM_SPAN, Options
from segment_sandbox import _prepare, execute_segment
from segment_tools import SegmentTools, _crop_hires_zoom, run_catalog


def _rgb_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _solid_jpeg(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    return _rgb_jpeg(np.full((h, w, 3), color, dtype=np.uint8))


def _decode_rgb(jpeg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


class _DummySDK2:
    def __init__(self, frames, *, hires_rgb=None):
        self.frames = list(frames)
        self.idx = 0
        self.hires_rgb = hires_rgb
        self.window = 30.0
        self.fields = {"imu"}
        self.ep = self
        self.actions = {"Move"}
        self.queries = {"GetRobotOdom"}
        self.tools = [
            {
                "name": "Move",
                "description": "Move robot.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "frame_id": {"type": "integer", "minimum": 0, "maximum": 100},
                        "vx": {"type": "number", "minimum": -0.65, "maximum": 0.65},
                        "vy": {"type": "number", "minimum": -0.35, "maximum": 0.35},
                        "vyaw": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                        "duration_s": {"type": "number", "minimum": 0.15, "maximum": 2.0},
                    },
                    "required": ["frame_id", "vx", "vy", "vyaw"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "GetRobotOdom",
                "description": "Read odometry.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "frame_id": {"type": "integer", "minimum": 0, "maximum": 100},
                    },
                    "required": ["frame_id"],
                    "additionalProperties": False,
                },
            },
        ]
        self.schemas = {t["name"]: t["inputSchema"] for t in self.tools}
        self.observation_instructions = "Dummy observation instructions."
        self.instructions = "Dummy SDK2 instructions."

    def capture_hires_rgb(self):
        return self.hires_rgb.copy()

    def observe(self):
        return {
            "sensors": {"time_s": float(self.idx)},
            "camera_jpeg": self.frames[min(self.idx, len(self.frames) - 1)],
        }

    def invoke(self, name, args):
        if name == "Move":
            self.idx += 1
            return {
                "kind": "action",
                "duration_s": float(args.get("duration_s", 1.0)),
                "feedback": {
                    "method": "Move",
                    "applied_velocity_command": [args.get("vx", 0.0), args.get("vy", 0.0), args.get("vyaw", 0.0)],
                },
                "finished": False,
                "passed": False,
                "failure": None,
                "observation": self.observe(),
            }
        return {
            "kind": "query",
            "result": {"position": [float(self.idx), 0.0, 0.3], "time_s": float(self.idx)},
        }


class TestBevLatestOnlyPruning(unittest.TestCase):
    def test_prune_distinct_and_identical_bev_images(self):
        fpv0 = "data:image/jpeg;base64,FPV0"
        fpv1 = "data:image/jpeg;base64,FPV1"
        fpv2 = "data:image/jpeg;base64,FPV2"
        bev1 = "data:image/jpeg;base64,BEV1"
        bev2 = "data:image/jpeg;base64,BEV2"
        bev3 = "data:image/jpeg;base64,BEV3"
        bev_urls = {bev1, bev2, bev3}

        # ReAct shape: user message with [fpv, bev] and user message with ONLY [bev]
        items = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "init"}, {"type": "input_image", "image_url": fpv0}]},
            {"type": "function_call", "call_id": "c1", "name": "run_python", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "{}"},
            {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": fpv1}, {"type": "input_image", "image_url": bev1}]},
            {"type": "function_call", "call_id": "c2", "name": "run_python", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": "{}"},
            # Stationary no-motion turn: user message holds ONLY BEV (identical bytes to bev1!)
            {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": bev1}]},
            {"type": "function_call", "call_id": "c3", "name": "run_python", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": "{}"},
            {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": fpv2}, {"type": "input_image", "image_url": bev1}]},
        ]
        pruned = prune_old_bev_images(items, bev_urls)

        # Turn 2's BEV-only user message became empty and must be dropped entirely (avoid HTTP 400).
        self.assertEqual(len(pruned), len(items) - 1)
        for item in pruned:
            if item.get("type") == "message" and item.get("role") == "user":
                self.assertTrue(item["content"], "No empty user message allowed")

        urls = [
            p["image_url"]
            for m in pruned
            for field in ("content", "output")
            if isinstance(m.get(field), list)
            for p in m[field]
            if isinstance(p, dict) and p.get("type") == "input_image"
        ]
        # All 3 FPVs preserved, plus ONLY the single latest BEV!
        self.assertEqual(urls, [fpv0, fpv1, fpv2, bev1])

        # Original list must not be mutated.
        orig_urls = [
            p["image_url"]
            for m in items
            for field in ("content", "output")
            if isinstance(m.get(field), list)
            for p in m[field]
            if isinstance(p, dict) and p.get("type") == "input_image"
        ]
        self.assertEqual(orig_urls.count(bev1), 3)

    def test_prune_codex_function_call_output_shape(self):
        fpv0 = "data:image/jpeg;base64,FPV0"
        bev1 = "data:image/jpeg;base64,BEV1"
        bev2 = "data:image/jpeg;base64,BEV2"
        items = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "init"}, {"type": "input_image", "image_url": fpv0}]},
            {"type": "function_call", "call_id": "c1", "name": "run_python", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "{}"}, {"type": "input_image", "image_url": bev1}]},
            {"type": "function_call", "call_id": "c2", "name": "run_python", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "{}"}, {"type": "input_image", "image_url": bev2}]},
        ]
        pruned = prune_old_bev_images(items, {bev1, bev2})
        self.assertEqual(len(pruned), len(items))
        self.assertEqual(pruned[2]["output"], [{"type": "input_text", "text": "{}"}])
        self.assertEqual(
            pruned[4]["output"],
            [{"type": "input_text", "text": "{}"}, {"type": "input_image", "image_url": bev2}],
        )

    def test_codex_history_integrity_with_bev_pruning(self):
        bev1 = "data:image/jpeg;base64,BEV1"
        bev2 = "data:image/jpeg;base64,BEV2"
        sim = SimpleNamespace(bev_urls=set())
        tools = _Tools.__new__(_Tools)
        tools.sim = sim
        tools.visible = {}
        tools.rejected = {}
        tools._sent_length = 0
        tools._sent_digest = None

        # Turn 1: initial prompt + fpv0
        h1 = [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sys"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "obs0"}, {"type": "input_image", "image_url": "data:image/jpeg;base64,FPV0"}]},
        ]
        out1 = tools._history(h1)
        self.assertEqual(len(out1), 2)

        # Turn 2: Codex sends full prefix + call1 + output1(bev1)
        sim.bev_urls.add(bev1)
        h2 = h1 + [
            {"type": "function_call", "call_id": "c1", "name": "mcp__go2__run_python", "arguments": '{"code":"x=1"}'},
            {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "{}"}, {"type": "input_image", "image_url": bev1}]},
        ]
        out2 = tools._history(h2)
        out2_imgs = [p["image_url"] for m in out2 for f in ("content", "output") if isinstance(m.get(f), list) for p in m[f] if p.get("type") == "input_image"]
        self.assertEqual(out2_imgs, ["data:image/jpeg;base64,FPV0", bev1])

        # Turn 3: Codex sends full unpruned history (still containing bev1) + call2 + output2(bev2).
        # Prefix SHA check must still pass, and outgoing request must prune bev1!
        sim.bev_urls.add(bev2)
        h3 = h2 + [
            {"type": "function_call", "call_id": "c2", "name": "mcp__go2__run_python", "arguments": '{"code":"x=2"}'},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "{}"}, {"type": "input_image", "image_url": bev2}]},
        ]
        out3 = tools._history(h3)
        out3_imgs = [p["image_url"] for m in out3 for f in ("content", "output") if isinstance(m.get(f), list) for p in m[f] if p.get("type") == "input_image"]
        self.assertEqual(out3_imgs, ["data:image/jpeg;base64,FPV0", bev2])

    def test_react_episode_sends_only_latest_bev_across_turns(self):
        frames = [_solid_jpeg(64, 48, (20 * i, 40, 80)) for i in range(6)]
        sdk2 = _DummySDK2(frames)
        captured_requests = []
        snippets = [
            "robot.MoveForward(0.3)",
            "print(1)",
            "robot.MoveForward(0.3)",
        ]

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                turn = len(captured_requests) + 1
                captured_requests.append(body)
                code = snippets[min(turn - 1, len(snippets) - 1)]
                resp = {
                    "id": f"resp_{turn}",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": code}],
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "ep"
                cfg = ReActConfig(
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    model="test-model",
                    api_key="test-key",
                    provider="local_react",
                )
                env_patch = {
                    "GO2_AGENT_MODE": "segment",
                    "GO2_HISTORY_POLICY": "full",
                    "GO2_SEGMENT_PROMPT": CURRENT_PROMPT,
                    "GO2_SEGMENT_OPTIONS": json.dumps(Options(bev_map=True).record()),
                }

                def fake_exec(source, state, jpeg, invoke, **kwargs):
                    if "MoveForward" in source:
                        invoke("MoveForward", [0.3], {})
                    return {"ok": True, "state": state, "stdout": "", "error": None}

                with patch.dict(os.environ, env_patch), patch("segment_tools.execute_segment", side_effect=fake_exec):
                    report = run_react_episode(
                        task="Path-01",
                        task_description="Test BEV task",
                        sdk2=sdk2,
                        output=out,
                        config=cfg,
                        max_steps=3,
                    )

                self.assertEqual(report["segments"], 3)
                self.assertEqual(len(captured_requests), 3)
                bev_blobs = [
                    "data:image/jpeg;base64," + base64.b64encode((out / f"segment_{i:03d}_bev.jpg").read_bytes()).decode("ascii")
                    for i in (1, 2, 3)
                ]

                def extract_urls(req_body):
                    return [
                        p["image_url"]
                        for m in req_body["input"]
                        for p in (m.get("content") or [])
                        if isinstance(p, dict) and p.get("type") == "input_image"
                    ]

                # Turn 1: initial FPV only (0 BEVs)
                t1_urls = extract_urls(captured_requests[0])
                self.assertEqual(len(t1_urls), 1)
                self.assertFalse(any(u in bev_blobs for u in t1_urls))

                # Turn 2: init FPV + turn1 FPV + turn1 BEV (BEV appended last; 1 BEV total)
                t2_urls = extract_urls(captured_requests[1])
                self.assertEqual(sum(u in bev_blobs for u in t2_urls), 1)
                self.assertEqual(t2_urls[-1], bev_blobs[0])

                # Turn 3: init FPV + turn1 FPV + ONLY turn2 BEV (turn1 BEV pruned, turn2 had no motion!)
                t3_urls = extract_urls(captured_requests[2])
                self.assertEqual(sum(u in bev_blobs for u in t3_urls), 1)
                self.assertEqual(t3_urls[-1], bev_blobs[1])
                self.assertEqual(len(t3_urls), 3)  # fpv0 + fpv1 + bev2
        finally:
            server.shutdown()
            server.server_close()


class TestHiResZoom(unittest.TestCase):
    def test_crop_hires_zoom_uses_native_hires_pixels_and_caps_at_max_side(self):
        # 1536 x 1024 synthetic hi-res frame with distinct quadrant colors and a crisp checkerboard inside [0.25..0.5, 0.25..0.5]
        hires = np.zeros((1024, 1536, 3), dtype=np.uint8)
        hires[:, :] = (20, 20, 20)
        # Put bright red vertical stripes spaced every 2 pixels in the zoomed region
        r0, r1 = 256, 512
        c0, c1 = 384, 768
        hires[r0:r1, c0:c1] = (20, 220, 40)
        hires[r0:r1, c0:c1:4] = (240, 30, 30)

        # 25% x 25% crop -> exact 384 x 256 native pixels (<= 512, no downscale!)
        jpg = _crop_hires_zoom(hires, [0.25, 0.25, 0.50, 0.50])
        cropped = _decode_rgb(jpg)
        self.assertEqual(cropped.shape, (256, 384, 3))
        # Red stripe at col 0 vs green at col 2 must remain distinctly crisp (high color separation)
        self.assertGreater(int(cropped[100, 0, 0]), 180)
        self.assertGreater(int(cropped[100, 2, 1]), 180)

        # The coordinate protocol limits each side to half of the source view.
        with self.assertRaises(ValueError):
            _crop_hires_zoom(hires, [0.0, 0.0, 1.0, 1.0])

        # Small crop [0.3, 0.3, 0.45, 0.45] -> native 230 x 154 (NOT upscaled!)
        small_jpg = _crop_hires_zoom(hires, [0.3, 0.3, 0.45, 0.45])
        small_img = _decode_rgb(small_jpg)
        self.assertEqual(small_img.shape, (154, 230, 3))

    def test_segment_tools_zoom_and_bev_order_and_no_motion_zoom(self):
        # Low-res front_camera is solid blue; hi-res front_camera_hires is bright yellow in the target box!
        lowres_jpg = _solid_jpeg(384, 256, (10, 20, 220))
        hires_rgb = np.full((1024, 1536, 3), (10, 20, 220), dtype=np.uint8)
        hires_rgb[256:512, 384:768] = (240, 230, 20)
        sdk2 = _DummySDK2([lowres_jpg, _solid_jpeg(384, 256, (30, 180, 30))], hires_rgb=hires_rgb)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = {
                "step_cap": 20,
                "history_policy": "full",
                "turn_budget": "tool_calls",
                "api_steps": 0,
                "invalid_actions": 0,
                "sdk2_queries": 0,
                "executed_sim_s": 0.0,
            }
            base = Go2Tools(DirectionalSDK2(sdk2), out, report, "Test zoom")
            seg = SegmentTools(
                base,
                prompt_version=CURRENT_PROMPT,
                options=Options(hires_zoom=True, bev_map=True, max_fpv_views=1),
            )
            with seg:
                seg.initial()
                # Turn 1: NO motion, ONLY zoom -> 0 FPV + 1 zoom + 1 BEV
                def fake_exec_nomotion(source, state, jpeg, invoke, **kwargs):
                    self.assertTrue(kwargs.get("hires_zoom"))
                    zjpg = kwargs["on_zoom"]([0.25, 0.25, 0.50, 0.50])
                    return {
                        "ok": True,
                        "state": state,
                        "stdout": "",
                        "error": None,
                        "zoom_jpeg": zjpg,
                        "zoom_box": [0.25, 0.25, 0.50, 0.50],
                    }

                with patch("segment_tools.execute_segment", side_effect=fake_exec_nomotion):
                    reply1 = seg.call("run_python", {"code": "z = zoom(0.25, 0.25, 0.5, 0.5)"})
                self.assertEqual(seg.receipt_files, ["segment_001_zoom.jpg", "segment_001_bev.jpg"])
                body1 = json.loads(reply1["content"][0]["text"])
                self.assertEqual(body1["zoom_image"], "segment_001_zoom.jpg")
                self.assertEqual(body1["zoom_box"], [0.25, 0.25, 0.5, 0.5])
                self.assertEqual(body1["bev_map_image"], "segment_001_bev.jpg")
                # Confirm the saved zoom image actually came from the YELLOW hi-res camera, NOT blue low-res!
                zimg = _decode_rgb((out / "segment_001_zoom.jpg").read_bytes())
                self.assertEqual(zimg.shape, (256, 384, 3))
                self.assertGreater(int(zimg[128, 192, 0]), 210)
                self.assertGreater(int(zimg[128, 192, 1]), 200)
                self.assertLess(int(zimg[128, 192, 2]), 50)

                # Turn 2: Motion + zoom + BEV -> [FPV, zoom, BEV]
                def fake_exec_motion(source, state, jpeg, invoke, **kwargs):
                    invoke("MoveForward", [0.4], {})
                    zjpg = kwargs["on_zoom"]([0.1, 0.1, 0.4, 0.4])
                    return {
                        "ok": True,
                        "state": state,
                        "stdout": "",
                        "error": None,
                        "zoom_jpeg": zjpg,
                        "zoom_box": [0.1, 0.1, 0.4, 0.4],
                    }

                with patch("segment_tools.execute_segment", side_effect=fake_exec_motion):
                    seg.call("run_python", {"code": "robot.MoveForward(0.4); zoom(0.1, 0.1, 0.4, 0.4)"})
                self.assertEqual(
                    seg.receipt_files,
                    ["agent_step_03.jpg", "segment_002_zoom.jpg", "segment_002_bev.jpg"],
                )

    def test_prompts_and_prepare(self):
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
        base = instructions("Task", catalog, 100, 8, prompt_version=CURRENT_PROMPT, options=Options())
        self.assertNotIn("zoom(x0, y0, x1, y1)", base)
        self.assertNotIn("minimap (BEV)", base)

        with_both = instructions(
            "Task",
            catalog,
            100,
            8,
            prompt_version=CURRENT_PROMPT,
            options=Options(hires_zoom=True, bev_map=True),
        )
        self.assertIn("robot.zoom(x0, y0, x1, y1)", with_both)
        self.assertIn("do not call it routinely", with_both)
        self.assertIn("does NOT mean the robot is physically close", with_both)
        self.assertIn("minimap (BEV)", with_both)
        self.assertIn("only the latest minimap is kept in context", with_both)

        raw_off, err = _prepare("print(1)", {}, None, hires_zoom=False)
        self.assertIsNone(err)
        self.assertNotIn("hires_zoom", json.loads(raw_off))

        raw_on, err = _prepare("print(1)", {}, None, hires_zoom=True)
        self.assertIsNone(err)
        parsed = json.loads(raw_on)
        self.assertTrue(parsed["hires_zoom"])
        self.assertAlmostEqual(parsed["min_zoom_span"], MIN_ZOOM_SPAN)

        self.assertNotIn("zoom(", run_catalog(hires_zoom=False)["description"])
        self.assertIn("robot.zoom(", run_catalog(hires_zoom=True)["description"])


@unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "Linux bwrap sandbox only")
class TestHiResZoomSandbox(unittest.TestCase):
    def _hires(self):
        arr = np.full((1024, 1536, 3), (30, 50, 70), dtype=np.uint8)
        arr[256:512, 384:768] = (230, 40, 210)
        return arr

    def test_zoom_returns_rgb_and_output_fields(self):
        low_jpg = _solid_jpeg(384, 256, (10, 10, 10))
        hires = self._hires()
        seen_boxes = []

        def on_zoom(box):
            seen_boxes.append(box)
            return _crop_hires_zoom(hires, box)

        res = execute_segment(
            "crop = zoom(np.float64(0.25), 0.25, 0.5, 0.5)\n"
            "print(crop.shape, int(crop[100, 100, 0]), int(crop[100, 100, 2]))\n",
            {},
            low_jpg,
            lambda *a: ({}, None, False),
            hires_zoom=True,
            on_zoom=on_zoom,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(seen_boxes, [[0.25, 0.25, 0.5, 0.5]])
        self.assertEqual(res["zoom_box"], [0.25, 0.25, 0.5, 0.5])
        self.assertIn("zoom_jpeg", res)
        self.assertIn("(256, 384, 3)", res["stdout"])
        decoded = _decode_rgb(res["zoom_jpeg"])
        self.assertEqual(decoded.shape, (256, 384, 3))
        self.assertGreater(int(decoded[100, 100, 0]), 200)

        # robot.zoom(...) first-class method must work identically without hitting SDK invoke
        seen_boxes.clear()
        sdk_calls = []
        res_method = execute_segment(
            "crop = robot.zoom(0.25, 0.25, 0.5, 0.5)\n"
            "print(crop.shape)\n",
            {},
            low_jpg,
            lambda *a: (sdk_calls.append(a), ({}, None, False))[1],
            hires_zoom=True,
            on_zoom=on_zoom,
        )
        self.assertTrue(res_method["ok"], res_method)
        self.assertEqual(sdk_calls, [])
        self.assertEqual(seen_boxes, [[0.25, 0.25, 0.5, 0.5]])
        self.assertIn("(256, 384, 3)", res_method["stdout"])
        self.assertIn("zoom_jpeg", res_method)

    def test_zoom_validation_and_single_call_limit(self):
        low_jpg = _solid_jpeg(384, 256, (10, 10, 10))
        hires = self._hires()
        on_zoom = lambda box: _crop_hires_zoom(hires, box)

        # Reject out of range
        r1 = execute_segment("zoom(-0.1, 0.2, 0.5, 0.5)", {}, low_jpg, lambda *a: ({}, None, False), hires_zoom=True, on_zoom=on_zoom)
        self.assertFalse(r1["ok"])
        self.assertNotIn("zoom_jpeg", r1)

        # Reject too small (< 0.06) and too large (> 0.65), accept 0.08 and 0.60
        r2 = execute_segment("robot.zoom(0.2, 0.2, 0.23, 0.5)", {}, low_jpg, lambda *a: ({}, None, False), hires_zoom=True, on_zoom=on_zoom)
        self.assertFalse(r2["ok"])
        self.assertNotIn("zoom_jpeg", r2)

        r2b = execute_segment("robot.zoom(0.1, 0.1, 0.85, 0.5)", {}, low_jpg, lambda *a: ({}, None, False), hires_zoom=True, on_zoom=on_zoom)
        self.assertFalse(r2b["ok"])
        self.assertNotIn("zoom_jpeg", r2b)

        r_ok_bounds = execute_segment("c = robot.zoom(0.1, 0.1, 0.7, 0.18)\nprint(c.shape)", {}, low_jpg, lambda *a: ({}, None, False), hires_zoom=True, on_zoom=on_zoom)
        self.assertTrue(r_ok_bounds["ok"], r_ok_bounds)

        # Reject boolean
        r3 = execute_segment("zoom(False, 0.0, True, 0.5)", {}, low_jpg, lambda *a: ({}, None, False), hires_zoom=True, on_zoom=on_zoom)
        self.assertFalse(r3["ok"])

        # Reject second zoom call across robot.zoom() + zoom() AND do NOT attach orphan zoom_jpeg on exception!
        r4 = execute_segment(
            "a = robot.zoom(0.2, 0.2, 0.5, 0.5)\nb = zoom(0.5, 0.5, 0.8, 0.8)\n",
            {},
            low_jpg,
            lambda *a: ({}, None, False),
            hires_zoom=True,
            on_zoom=on_zoom,
        )
        self.assertFalse(r4["ok"])
        self.assertIn("Only one zoom", r4["error"])
        self.assertNotIn("zoom_jpeg", r4)

        # Reject redefining zoom as a reusable helper
        r5 = execute_segment(
            "def zoom(x): return x\n",
            {},
            low_jpg,
            lambda *a: ({}, None, False),
            functions={},
            hires_zoom=True,
            on_zoom=on_zoom,
        )
        self.assertFalse(r5["ok"])
        self.assertIn("runtime API", r5["error"])


class TestAuditWithBevAndZoom(unittest.TestCase):
    def test_audit_episode_with_bev_latest_only_and_hires_zoom(self):
        import go2_react as react
        from craftbench_acceptance import Judge
        from craftbench_eval_specs import default_catalog, load_eval_spec
        from craftbench_prompts import task_instructions
        from go2_sdk2 import Go2SDK2
        from segment_audit import audit_episode

        class _Robot:
            sim_time_s = 0.48

            def observe(self):
                return {"camera_jpeg": _solid_jpeg(32, 24, (int(30 * self.sim_time_s) % 255, 20, 40))}

            def capture_hires_rgb(self):
                arr = np.full((1024, 1536, 3), (10, 20, 40), dtype=np.uint8)
                arr[256:512, 384:768] = (250, 200, 30)
                return arr

            def execute(self, a):
                self.sim_time_s = round(self.sim_time_s + a.duration_s, 6)
                return {
                    "finished": False,
                    "feedback": {
                        "elapsed_sim_s": a.duration_s,
                        "applied_velocity_command": [a.vx, a.vy, a.yaw_rate],
                    },
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "episodes" / "QA-01"
            d.mkdir(parents=True)
            spec = load_eval_spec(default_catalog(), d.name)
            judge = Judge(spec.acceptance)
            sdk = Go2SDK2(_Robot(), None, {"queries": "video"})
            opts = Options(bev_map=True, hires_zoom=True, submit_guard=True, max_fpv_views=1)
            snippets = [
                "robot.MoveBackward(0.25)",
                "z = zoom(0.25, 0.25, 0.5, 0.5)",
                "robot.submit_answer('unknown')",
            ]
            responses = [
                {
                    "id": f"r{i}",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": code}],
                        }
                    ],
                }
                for i, code in enumerate(snippets)
            ]

            def fake_exec(source, state, jpeg, invoke, **kwargs):
                if "MoveBackward" in source:
                    invoke("MoveBackward", [0.25], {})
                    return {"ok": True, "state": {"step": 1}, "stdout": "", "error": None}
                if "zoom(" in source:
                    zjpg = kwargs["on_zoom"]([0.25, 0.25, 0.5, 0.5])
                    return {
                        "ok": True,
                        "state": {"step": 2},
                        "stdout": "",
                        "error": None,
                        "zoom_jpeg": zjpg,
                        "zoom_box": [0.25, 0.25, 0.5, 0.5],
                    }
                invoke("submit_answer", ["unknown"], {})
                return {"ok": True, "state": {"step": 3}, "stdout": "", "error": None}

            env_patch = {
                "GO2_AGENT_MODE": "segment",
                "GO2_HISTORY_POLICY": "full",
                "GO2_VERIFIED_REPLAY": "0",
                "GO2_SEGMENT_PROMPT": CURRENT_PROMPT,
                "GO2_SEGMENT_OPTIONS": json.dumps(opts.record()),
            }
            with (
                patch.dict(os.environ, env_patch),
                patch("segment_tools.execute_segment", side_effect=fake_exec),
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
            (d / "acceptance.json").write_text(json.dumps(spec.acceptance))
            (d / "qualification.json").write_text(json.dumps(spec.evidence))
            (d / "sdk2_manifest.json").write_text(json.dumps(sdk.manifest()))
            deployment = {
                "ids": [d.name],
                "backend": "react",
                "provider": "local_react",
                "model": "test",
                "seed": 42,
                "steps": 8,
                "version": 5,
                "history_policy": "full",
                "stream": False,
                "agent_mode": "segment",
                "segment_prompt": CURRENT_PROMPT,
                "segment_options": opts.record(),
                "segment_limit": 8,
                "turn_budget": "robot_calls",
                "outer_tool": "run_python",
                "sdk2_queries": "video",
                "sdk2_exclude": "",
                "sdk2_posture": sdk.cfg["posture"],
            }
            (d / "trajectory.csv").write_text(
                "time_s,x_m,y_m,gravity_z\n" + "".join(f"{i / 50},0,0,-1\n" for i in range(75))
            )
            (d / "result.json").write_text(
                json.dumps(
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
                        "agent_steps": 3,
                        "agent_step_cap": 8,
                        "sdk2_query_count": 0,
                        "sdk2_settings": sdk.cfg,
                        "sim_time_s": 1.48,
                        "distance_travelled_m": 0,
                        "segments": 3,
                        "segment_errors": 0,
                        "robot_tool_calls": 2,
                        "robot_tool_errors": 0,
                        "non_robot_steps": 1,
                    }
                )
            )
            summary = audit_episode(d, deployment=deployment)
            self.assertEqual(summary["task"], "QA-01")

    def test_spatial_recycling_bin_compound_synonym(self):
        from craftbench_spatial_answers import check_spatial_answer

        groups = [
            ["recycling bin", "trash bin", "paper recycling bin", "recycling box", "wheeled recycling bin"],
            ["gray", "dark gray"],
        ]
        self.assertTrue(check_spatial_answer(groups, '["wheeled recycling trash bin (PAPEL)","gray"]', object_and_color=True))
        self.assertTrue(check_spatial_answer(groups, '["recycling trash bin","dark gray"]', object_and_color=True))
        self.assertFalse(check_spatial_answer(groups, '["recycling fire hydrant","gray"]', object_and_color=True))


if __name__ == "__main__":
    unittest.main()
