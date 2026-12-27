"""Offline regression tests for the private Codex CLI and MCP connection."""

import base64
from contextlib import ExitStack
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_codex_tools as bridge
from pole_codex_agent import CodexAgentConfig, _codex_command, _tool_result


CODEX = os.environ.get("GO2_TEST_CODEX")
QWEN = "Qwen/Qwen4-35B-A3B-FP8"


def options(config, name):
    with TemporaryDirectory() as temp:
        cli = _codex_command(
            config, temp, "/tmp/mock", None, Path(temp) / "instructions.txt",
            False, False, "fixture", sdk2_tools=[{"name": name}],
        )
        return dict(cli[i + 1].split("=", 1) for i, v in enumerate(cli) if v == "-c")


def camera(i):
    stream = io.BytesIO()
    Image.new("RGB", (384, 256), (2 * i, i, 255 - i)).save(stream, "JPEG")
    return stream.getvalue()


class CodexFullHistoryTest(unittest.TestCase):
    def test_same_cli_history_settings_for_both_modes(self):
        for model, flags in [
            (QWEN, {}),
            ("google/gemma-4-26B-A4B-it", {}),
            ("qwen3.8-flash", {"bailian_direct": True}),
            ("deepseek-v4.1-flash-1214", {"bailian_direct": True}),
            ("go2-terra", {"terra_direct": True}),
        ]:
            with self.subTest(model=model), patch.dict(os.environ, GO2_HISTORY_POLICY="full"):
                cfg = CodexAgentConfig(
                    base_url="http://127.0.0.1:1/v1", model=model, context_window=65536,
                    timeout_s=1200, **flags,
                )
                action = options(cfg, "MoveForward")
                code = options(cfg, "run_python")
                for key in ("model_context_window", "model_auto_compact_token_limit", "tool_output_token_limit"):
                    self.assertEqual(action[key], code[key])
                    self.assertGreater(int(code[key]), 65536)
                self.assertNotIn("model_catalog_json", code)
                provider = next(k for k in action if k.startswith("model_providers."))
                self.assertEqual(action[provider], code[provider])
                self.assertIn("stream_idle_timeout_ms=1230000", action[provider])
                self.assertEqual(cfg.context_window, 65536)

    def test_direct_calls_keep_full_history_without_launcher(self):
        with patch.dict(os.environ):
            os.environ.pop("GO2_HISTORY_POLICY", None)
            for name in ("MoveForward", "run_python"):
                cfg = CodexAgentConfig(
                    base_url="http://127.0.0.1:1/v1", model=QWEN, context_window=65536,
                )
                direct = options(cfg, name)
                with patch.dict(os.environ, GO2_HISTORY_POLICY="full"):
                    launched = options(cfg, name)
                for key in ("model_context_window", "model_auto_compact_token_limit", "tool_output_token_limit"):
                    self.assertEqual(direct[key], launched[key])

    @unittest.skipUnless(CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_pinned_cli_keeps_100_views_and_long_receipts(self):
        for name in ("MoveForward", "run_python"):
            with self.subTest(name=name):
                self.check_native_history(name)

    def check_native_history(self, name):
        # Drive the real CLI / MCP relay with local synthetic SSE only. A high
        # token count triggers implicit compaction with the old 65,536 window.
        # A long first receipt tests per-tool clipping independently of turns.
        tool = dict(
            name=name, description="Test tool.",
            inputSchema=dict(type="object", properties={}, required=[], additionalProperties=False),
        )
        frames = [camera(i) for i in range(100)]
        message = "start:" + "Z" * 75000 + ":end"
        sim = SimpleNamespace(
            catalog=[tool], instructions="Invoke the test tool.", _jpeg=frames[0],
            initial=lambda: _tool_result({"ready": True}), status=None,
            report={"single_submission": False},
        )
        cfg = CodexAgentConfig(
            base_url="http://127.0.0.1:1/v1", model="qwen3.8-flash", context_window=65536,
            bailian_direct=True, codex_bin=CODEX, timeout_s=15,
        )
        calls = []

        def respond(body):
            tools = bridge._mcp_names(body.get("tools", []))
            self.assertIn(name, tools, "Codex tried a tool-free compaction request")
            items = body["input"]
            self.assertEqual([i["call_id"] for i in items if i["type"] == "function_call"], calls)
            outputs = [i for i in items if i["type"] == "function_call_output"]
            self.assertEqual([i["call_id"] for i in outputs], calls)
            images = [
                base64.b64decode(p["image_url"].split(",")[1])
                for item in items for p in (item.get("content") or item.get("output") or [])
                if isinstance(p, dict) and p["type"] == "input_image"
            ]
            turn = len(calls) + 1
            self.assertEqual(images, frames[:turn])
            if outputs:
                self.assertTrue(any(message in p.get("text", "") for p in outputs[0]["output"]))
            ident = f"call_{turn}"
            calls.append(ident)
            out = dict(type="function_call", id=f"fc_{turn}", call_id=ident,
                       name=name, status="completed", arguments="{}")
            usage = dict(input_tokens=120000, output_tokens=20, total_tokens=120020)
            response = dict(id=f"resp_{turn}", object="response", model=cfg.model,
                            status="completed", usage=usage, output=[out])
            events = [dict(type="response.output_item.done", output_index=0, item=out),
                      dict(type="response.completed", response=response)]
            return bridge._route_stream(events, tools[name])

        def invoke(request):
            self.assertEqual(request["name"], name)
            turn = len(calls)
            if turn == len(frames):
                sim.status = "step_limit"
                return _tool_result({"episode_ended": True})
            return _tool_result({"value": message if turn == 1 else str(turn)}, frames[turn])

        link = SimpleNamespace(model_turn=respond, invoke=invoke, nonce="offline")
        with patch.dict(os.environ, GO2_HISTORY_POLICY="full"), \
                patch.object(bridge, "_Tools", return_value=link), ExitStack() as stack:
            bridge._run_cli(cfg, sim, stack)
        self.assertEqual(len(calls), 100)


if __name__ == "__main__":
    unittest.main()
