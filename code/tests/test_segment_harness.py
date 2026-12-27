"""Offline Responses fixtures for the incremental code bridge.

Set GO2_TEST_CODEX to the pinned 0.177.4 CLI for the real MCP/stream test.
No generated code is executed in the test process. The stub maps known
scripts to a fixed trace of SDK calls.
"""

import base64
import io
import json
import os
import sys
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_react as react
from go2_codex_tools import run_sdk2_codex
from go2_react_tools import dispatch_tools
from go2_sdk2 import Go2SDK2
from pole_codex_agent import CodexAgentConfig
from wire_inputs import read_input

CODEX = os.environ.get("GO2_TEST_CODEX")
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
SOURCE = 'robot.MoveForward(0.25)\nrobot.GetFrontVideoFrame(time_s=0)\nstate["n"] = 1'
SECOND = "robot.MoveBackward(0.25)"
RETURN = "print(state)"
ARG = json.dumps({"code": SOURCE})


class Episode:
    sim_time_s = 0.0

    def observe(self):
        stream = io.BytesIO()
        Image.new("RGB", (32, 32), (int(self.sim_time_s * 40), 10, 18)).save(
            stream, "JPEG"
        )
        return {"camera_jpeg": stream.getvalue()}

    def execute(self, a):
        self.sim_time_s += a.duration_s
        return {
            "finished": False,
            "feedback": {
                "elapsed_sim_s": a.duration_s,
                "private_truth": "never expose",
            },
        }


class Provider(BaseHTTPRequestHandler):
    """Emit the same decisions as a non-streaming JSON result or split SSE deltas."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.inputs.append(body)
        turn = len(self.server.inputs)
        if turn > len(self.server.script):
            self.send_error(400)
            return
        items = [
            {
                "type": "function_call",
                "name": name,
                "arguments": raw,
                "id": f"fc_{turn}_{i}",
                "call_id": f"call_{turn}_{i}",
                "status": "completed",
            }
            for i, (name, raw) in enumerate(self.server.script[turn - 1])
        ]
        if len(items) == 1 and items[0]["name"] == "@source":
            items = [
                dict(
                    type="message",
                    role="assistant",
                    id=f"msg_{turn}",
                    status="completed",
                    content=[
                        dict(
                            type="output_text",
                            text=items[0]["arguments"],
                            annotations=[],
                        )
                    ],
                )
            ]
        result = {
            "id": f"resp_{turn}",
            "object": "response",
            "model": MODEL,
            "status": "completed",
            "output": items,
            "usage": {"input_tokens": 1200, "output_tokens": 110, "total_tokens": 1310},
        }
        if body["stream"]:
            events = [
                {
                    "type": "response.created",
                    "response": dict(
                        result, status="in_progress", output=[], usage=None
                    ),
                }
            ]
            for i, item in enumerate(items):
                if item["type"] == "message":
                    events.append(
                        dict(
                            type="response.output_item.done", output_index=i, item=item
                        )
                    )
                    continue
                events.append(
                    {
                        "type": "response.output_item.added",
                        "output_index": i,
                        "item": dict(item, status="in_progress", arguments=""),
                    }
                )
                raw = item["arguments"]
                for arg in (raw[:8], raw[8:]):
                    if arg:
                        events.append(
                            {
                                "type": "response.function_call_arguments.delta",
                                "item_id": item["id"],
                                "output_index": i,
                                "delta": arg,
                            }
                        )
                events.append(
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": item["id"],
                        "output_index": i,
                        "name": item["name"],
                        "arguments": raw,
                    }
                )
                events.append(
                    {
                        "type": "response.output_item.done",
                        "output_index": i,
                        "item": item,
                    }
                )
            events.append({"type": "response.completed", "response": result})
            data = "".join(
                "data: " + json.dumps(dict(event, sequence_number=i)) + "\n\n"
                for i, event in enumerate(events)
            ).encode()
            mime = "text/event-stream"
        else:
            data, mime = json.dumps(result).encode(), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def python_call(code):
    return [("run_python", json.dumps({"code": code}))]


class SegmentHarnessTest(unittest.TestCase):
    def run_episode(self, backend, script, steps, *, segment=True):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "out"
        self.folder.mkdir()
        self.sources = []

        def execute(source, state, jpeg, invoke):
            self.sources.append(source)
            if source == SOURCE:
                _, now, end = invoke("MoveForward", [0.25], {})
                self.assertFalse(end)
                self.assertNotEqual(now, jpeg)
                old, _, _ = invoke("GetFrontVideoFrame", [], {"time_s": 0})
                self.assertEqual(base64.b64decode(old["_images"][0]), jpeg)
                state["n"] = 1
            elif source == SECOND:
                self.assertEqual(state["n"], 1)
                invoke("MoveBackward", [0.25], {})
            else:
                self.assertEqual(source, RETURN)
            return {"ok": True, "stdout": "", "error": None, "state": state}

        sdk = Go2SDK2(Episode(), None, {"queries": "video"})
        env = {
            "GO2_AGENT_MODE": "segment" if segment else "",
            "GO2_SEGMENT_OPTIONS": json.dumps({"max_fpv_views": None}),
            "GO2_VERIFIED_REPLAY": "0",
        }
        with HTTPServer(("127.0.0.1", 0), Provider) as server:
            server.inputs = self.inputs = []
            server.script = script
            thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            try:
                with (
                    patch.dict(os.environ, env),
                    patch("segment_tools.execute_segment", execute),
                ):
                    config = {
                        "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                        "model": MODEL,
                        "api_key": "offline-secret",
                        "context_window": 65536,
                        "timeout_s": 15,
                    }
                    common = {
                        "task": "path",
                        "sdk2": sdk,
                        "output": self.folder,
                        "max_steps": steps,
                    }
                    if backend == "react":
                        result = react.run_react_episode(
                            **common,
                            task_description="Path to cafe.",
                            config=react.ReActConfig(**config, provider="local_react"),
                        )
                    else:
                        result = run_sdk2_codex(
                            **common,
                            description="Path to cafe.",
                            config=CodexAgentConfig(**config, codex_bin=CODEX),
                            submit_answer=None,
                            submit_target_image=None,
                            single_submission=False,
                        )
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result["status"], "step_limit", result)
        self.assertEqual(result["api_steps"], steps)
        self.assertEqual(len(self.inputs), len(script))
        for i, body in enumerate(self.inputs, 1):
            self.assertEqual(read_input(self.folder, i), body)
            if backend == "react":
                self.assertEqual(react.reconstruct_request(self.folder, i), body)
            if segment:
                self.assertEqual([x["name"] for x in body["tools"]], ["run_python"])
                self.assertEqual(body["tools"][0]["parameters"]["required"], ["code"])
                self.assertNotIn("go2_rejected_turn", str(body))
                self.assertEqual([t["type"] for t in body["tools"]], ["function"])
                self.assertIs(body["parallel_tool_calls"], False)
                self.assertNotIn("Select exactly one useful tool", str(body))
                prompt = (
                    body["instructions"]
                    if backend == "react"
                    else body["input"][0]["content"][0]["text"]
                )
                self.assertEqual(
                    prompt.strip(),
                    (self.folder / "task_prompt.txt").read_text().strip(),
                )
                self.assertIn("run_python", prompt)
                self.assertNotIn("never expose", str(body))
                self.assertNotIn("frame_id", str(body))
        return result

    def verify_text(self, backend):
        result = self.run_episode(
            backend,
            [
                [("@source", SOURCE)],
                [("@source", chr(96) * 3 + "python\n" + SECOND + "\n" + chr(96) * 3)],
            ],
            3,
        )
        self.assertEqual(self.sources, [SOURCE, SECOND])
        self.assertEqual(result["text_segments"], 2)
        self.assertEqual(result["robot_tool_calls"], 3)
        self.assertEqual(result["no_call_turns"], 0)
        self.assertEqual(result["tool_calls"], 2)
        raw = [
            json.loads(line)
            for line in (self.folder / "raw_tool_calls.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(raw), 2)
        self.assertEqual([row["transport"] for row in raw], ["text", "text"])
        self.assertEqual([row["name"] for row in raw], ["run_python", "run_python"])
        self.assertEqual([row["step"] for row in raw], [1, 3])
        self.assertEqual(
            [
                r["transport"]
                for r in map(
                    json.loads,
                    (self.folder / "segments.jsonl").read_text().splitlines(),
                )
            ],
            ["text", "text"],
        )

    def test_react_text(self):
        self.verify_text("react")

    @unittest.skipUnless(CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_codex_text(self):
        self.verify_text("codex")

    def verify(self, backend):
        steps = 7
        script = [
            python_call(SOURCE),
            [("MoveForward", "{}")],
            [("run_python", "{}"), ("run_python", ARG)],
            [],
            python_call(SECOND),
        ]
        result = self.run_episode(backend, script, steps)
        self.assertEqual(self.sources, [SOURCE, SECOND])
        self.assertEqual(result["robot_tool_calls"], 3)
        self.assertEqual(result["non_robot_steps"], 4)
        self.assertEqual(result["tool_calls"], 5)
        self.assertEqual(result["no_call_turns"], 1)
        self.assertEqual(result["unsupported_calls"], 1)
        self.assertEqual(result["actions_executed"], 2)
        self.assertEqual(result["sdk2_queries"], 1)
        self.assertEqual((self.folder / "segment_001.py").read_text(), SOURCE)
        raw = [
            json.loads(s)
            for s in (self.folder / "raw_tool_calls.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["step"] for r in raw], [1, 3, 4, 5, 7])
        self.assertEqual(raw[0]["raw_arguments"], ARG)
        self.assertIn("run_python", str(self.inputs[2]["input"]))
        self.assertIn("No tools executed", str(self.inputs[3]["input"]))
        self.assertIn("Call run_python once", str(self.inputs[4]["input"]))
        if backend == "codex":
            self.assertEqual(result["mcp_receipts"], len(script))
        # Both live and historical frames are kept in order. Rejection
        # adds its own receipt without adding or removing any frame.
        def images(body):
            return [
                base64.b64decode(part["image_url"].split(",")[1])
                for item in body["input"]
                for part in (item.get("content") or item.get("output") or [])
                if isinstance(part, dict) and part.get("type") == "input_image"
            ]
        frames = [(self.folder / name).read_bytes() for name in
                  ("agent_step_01.jpg", "agent_step_02.jpg", "sdk2_query_0001.jpg")]
        self.assertEqual(frames[0], frames[2])
        self.assertNotEqual(frames[1], frames[0])
        for body in self.inputs[1:]:
            self.assertEqual(images(body), frames)

    def test_react(self):
        self.verify("react")

    @unittest.skipUnless(CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_codex(self):
        self.verify("codex")

    def malformed(self, backend):
        wrong = [
            "{}",
            '{"code":1}',
            '{"code":null}',
            '{"wrong":"x"}',
            '{"code":"bad\n"}',
        ]
        script = [[("run_python", raw)] for raw in wrong] + [python_call(RETURN)]
        result = self.run_episode(backend, script, len(script))
        self.assertEqual(self.sources, [RETURN])
        self.assertEqual(result["non_robot_steps"], len(script))
        self.assertEqual(result["argument_parse_errors"], 1)
        self.assertEqual(result["robot_tool_calls"], 0)

    def test_malformed_react(self):
        self.malformed("react")

    @unittest.skipUnless(CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_malformed_codex(self):
        self.malformed("codex")

    def test_action_mode(self):
        result = self.run_episode(
            "react", [[("MoveForward", '{"speed_m_s":0.2}')]], 1, segment=False
        )
        self.assertEqual(result["actions_executed"], 1)
        self.assertNotIn("run_python", str(self.inputs))
        self.assertEqual(self.sources, [])

    def window(self, backend):
        count = 100
        result = self.run_episode(backend, [python_call(RETURN)] * count, count)
        self.assertEqual(result["context_trims"], 0)
        self.assertEqual(result["history_policy"], "full")
        for n, body in enumerate(self.inputs):
            rows = body["input"]
            ids = [r["call_id"] for r in rows if r["type"] == "function_call"]
            self.assertEqual(ids, [f"call_{t}_0" for t in range(1, n+1)])
            self.assertEqual(
                [r["call_id"] for r in rows if r["type"] == "function_call_output"], ids
            )
            if n:
                previous = self.inputs[n-1]["input"]
                self.assertEqual(previous, rows[:len(previous)])

    def test_react_window(self):
        self.window("react")

    @unittest.skipUnless(CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_codex_window(self):
        self.window("codex")

    def test_budget_guards(self):
        from types import SimpleNamespace

        for mode, total in [("direct", 2), ("segment", 9), ("segment", 0)]:
            report = {
                "agent_mode": mode,
                "raw_tool_calls": 0,
                "api_steps": 0,
                "tool_calls": 0,
                "step_cap": 100,
            }
            sim = SimpleNamespace(
                report=report,
                status=None,
                frame=0,
                chunk=8,
                call=lambda *args, report=report, total=total: report.update(
                    api_steps=total
                ),
            )
            with self.assertRaises(RuntimeError):
                dispatch_tools(
                    sim,
                    1,
                    [
                        {
                            "type": "function_call",
                            "name": "run_python",
                            "call_id": "cid",
                            "arguments": ARG,
                        }
                    ],
                    {"run_python": {"required": ["code"]}},
                    set(),
                    "",
                    lambda row: None,
                )
