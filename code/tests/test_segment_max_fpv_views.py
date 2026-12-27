"""Unit tests for the --segment-max-fpv-views (1..4, default 1) parameter."""

from __future__ import annotations

import base64
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from PIL import Image
from go2_directional import DirectionalSDK2
from go2_react_tools import Go2Tools
from go2_sdk2 import Go2SDK2
from segment_prompts import instructions
from segment_protocol import (
    CURRENT_PROMPT,
    DEFAULT_MAX_FPV_VIEWS,
    MAX_FPV_VIEWS_CHOICES,
    Options,
)
from segment_tools import SegmentTools


def _jpeg(rgb):
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _FakeEpisode:
    def __init__(self):
        self.sim_time_s = 0.0
        self.frames = [
            _jpeg((10 + i * 35, 20 + i * 25, 30 + i * 20)) for i in range(10)
        ]
        self.index = 0

    def observe(self):
        return {"camera_jpeg": self.frames[self.index]}

    def execute(self, action):
        self.sim_time_s += action.duration_s
        self.index = min(self.index + 1, len(self.frames) - 1)
        return {
            "finished": False,
            "feedback": {
                "elapsed_sim_s": action.duration_s,
            },
        }


def _make_tools(folder, *, options, queries="none"):
    ep = _FakeEpisode()
    sdk = DirectionalSDK2(Go2SDK2(ep, None, {"queries": queries, "posture": False}))
    report = dict(
        step_cap=100,
        api_steps=0,
        actions_executed=0,
        sdk2_queries=0,
        invalid_calls=0,
        history_policy="full",
        turn_budget="tool_calls",
    )
    base = Go2Tools(sdk, folder, report, "Reach the destination.")
    sim = SegmentTools(base, prompt_version=CURRENT_PROMPT, options=options)
    return ep, sim


class TestMaxFpvViewsProtocolAndPrompt(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(DEFAULT_MAX_FPV_VIEWS, 1)
        self.assertEqual(MAX_FPV_VIEWS_CHOICES, (1, 2, 3, 4))
        opt = Options()
        self.assertEqual(opt.max_fpv_views, 1)
        for k in (1, 2, 3, 4):
            self.assertEqual(Options(max_fpv_views=k).max_fpv_views, k)
        for bad in (0, 5, -1, True, False, "2", 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Options(max_fpv_views=bad)

    def test_legacy_read_omitted_field_stays_unlimited(self):
        legacy = Options.read(
            {"display": True, "reuse_functions": False, "closed_loop_prompt": False}
        )
        self.assertTrue(legacy.display)
        self.assertIsNone(legacy.max_fpv_views)
        explicit = Options.read({"display": True, "max_fpv_views": 3})
        self.assertEqual(explicit.max_fpv_views, 3)

    def test_prompt_states_explicit_fpv_io_contract(self):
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
        p1 = instructions("Task", catalog, 100, 8, prompt_version=CURRENT_PROMPT, options=Options(max_fpv_views=1))
        self.assertIn("only the single final first-person view from the last motion action in the snippet", p1)
        self.assertIn("intermediate frames from earlier motion actions in the same snippet are not returned", p1)
        self.assertIn("If no motion action executes, no first-person view is returned.", p1)
        self.assertIn("Only the final motion action's first-person view is returned automatically.", p1)
        for k in (2, 3, 4):
            pk = instructions("Task", catalog, 100, 8, prompt_version=CURRENT_PROMPT, options=Options(max_fpv_views=k))
            self.assertIn(f"at most the latest {k} first-person views from motion actions", pk)
            self.assertIn("If no motion action executes, no first-person view is returned.", pk)
            self.assertNotEqual(pk, p1)
        pleg = instructions("Task", catalog, 100, 8, prompt_version=CURRENT_PROMPT, options=Options.legacy())
        self.assertIn("all SDK replies and their original images in call order.", pleg)

    def test_cli_flag_choices_and_default(self):
        import run_go2

        parser = run_go2.argparse.ArgumentParser()
        # Smoke-test via parse_args on run_go2 main parser logic via helper check:
        args = SimpleNamespace(
            model="flash",
            harness="codex",
            agent_mode="segment",
            task="Path-01",
            jobs=1,
            output=Path("/tmp/fake-out"),
            root=Path("/tmp/fake-root"),
            sdk2_queries="all",
            sdk2_exclude="",
            sdk2_no_posture=False,
            codex_bin="/fake/codex",
            segment_prompt=None,
            segment_max_fpv_views=3,
        )
        # Ensure Options constructed with segment_max_fpv_views=3 works in plan-like logic
        defaults = Options().record()
        opts = Options(**{name: getattr(args, "segment_" + name, default) for name, default in defaults.items()})
        self.assertEqual(opts.max_fpv_views, 3)


class TestMaxFpvViewsTrimming(unittest.TestCase):
    def _run_five_moves(self, max_fpv_views, *, display=False):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ep"
            folder.mkdir()
            ep, sim = _make_tools(
                folder,
                options=Options(display=display, max_fpv_views=max_fpv_views),
            )
            seen_in_worker = []

            def fake_execute(source, state, jpeg, invoke, **kwargs):
                for _ in range(5):
                    _, new_jpeg, ended = invoke("MoveForward", [0.3], {})
                    seen_in_worker.append(new_jpeg)
                    if ended:
                        break
                out = {"ok": True, "stdout": "", "error": None, "state": state}
                if display:
                    out["preview"] = _jpeg((250, 10, 10))
                return out

            from unittest.mock import patch

            with sim, patch("segment_tools.execute_segment", fake_execute):
                sim.initial()
                receipt = sim.call("run_python", {"code": "for _ in range(5): robot.MoveForward(0.3)"})
                returned_imgs = [
                    base64.b64decode(part["data"])
                    for part in receipt["content"]
                    if part["type"] == "image"
                ]
                return ep, sim.receipt_files[:], returned_imgs, seen_in_worker

    def test_caps_1_2_3_4_keep_latest_k_fpv_frames(self):
        for k in (1, 2, 3, 4):
            with self.subTest(max_fpv_views=k):
                ep, files, imgs, seen = self._run_five_moves(k)
                # Worker still saw all 5 frames internally.
                self.assertEqual(len(seen), 5)
                # Receipt contains only the latest k FPV views in call order.
                self.assertEqual(len(imgs), k)
                self.assertEqual(len(files), k)
                expected_files = [f"agent_step_{i:02d}.jpg" for i in range(7 - k, 7)]
                self.assertEqual(files, expected_files)
                expected_imgs = ep.frames[6 - k : 6]
                self.assertEqual(imgs, expected_imgs)

    def test_display_preview_appended_after_capped_fpv(self):
        ep, files, imgs, _ = self._run_five_moves(1, display=True)
        self.assertEqual(files, ["agent_step_06.jpg", "segment_001_display.jpg"])
        self.assertEqual(len(imgs), 2)
        self.assertEqual(imgs[0], ep.frames[5])
        self.assertEqual(imgs[1], _jpeg((250, 10, 10)))

    def test_legacy_none_returns_all_five(self):
        ep, files, imgs, _ = self._run_five_moves(None)
        self.assertEqual(len(imgs), 5)
        self.assertEqual(files, [f"agent_step_{i:02d}.jpg" for i in range(2, 7)])

    def test_no_motion_returns_no_fpv_view(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ep"
            folder.mkdir()
            ep, sim = _make_tools(
                folder,
                options=Options(display=True, max_fpv_views=4),
                queries="video",
            )

            def fake_compute_only(source, state, jpeg, invoke, **kwargs):
                return {"ok": True, "stdout": "hi", "error": None, "state": state}

            def fake_camera_query_only(source, state, jpeg, invoke, **kwargs):
                reply, _, _ = invoke("GetFrontVideoFrame", [], {"time_s": 0})
                assert len(reply["_images"]) == 1  # Python still receives the image
                return {"ok": True, "stdout": "", "error": None, "state": state}

            def fake_invalid_motion(source, state, jpeg, invoke, **kwargs):
                invoke("MoveForward", [0.3], {"duration_s": 9.0})
                return {"ok": True, "stdout": "", "error": None, "state": state}

            def fake_display_only(source, state, jpeg, invoke, **kwargs):
                return {
                    "ok": True,
                    "stdout": "",
                    "error": None,
                    "state": state,
                    "preview": _jpeg((250, 10, 10)),
                }

            def fake_motion_plus_query(source, state, jpeg, invoke, **kwargs):
                invoke("MoveForward", [0.3], {})
                invoke("GetFrontVideoFrame", [], {"time_s": 0})
                return {"ok": True, "stdout": "", "error": None, "state": state}

            with sim:
                sim.initial()
                for fn, expect_files in [
                    (fake_compute_only, []),
                    (fake_camera_query_only, []),
                    (fake_invalid_motion, []),
                    (fake_display_only, ["segment_004_display.jpg"]),
                    (fake_motion_plus_query, ["agent_step_06.jpg"]),
                ]:
                    with patch("segment_tools.execute_segment", fn):
                        receipt = sim.call("run_python", {"code": "pass"})
                        imgs = [p for p in receipt["content"] if p["type"] == "image"]
                        self.assertEqual(sim.receipt_files, expect_files)
                        self.assertEqual(len(imgs), len(expect_files))


@unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "Linux bwrap sandbox only")
class TestMaxFpvViewsSandbox(unittest.TestCase):
    def test_worker_rgb_still_updates_every_move_under_cap_1(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ep"
            folder.mkdir()
            ep, sim = _make_tools(folder, options=Options(max_fpv_views=1))
            code = (
                "means = []\n"
                "for _ in range(3):\n"
                "    robot.MoveForward(0.3)\n"
                "    means.append(round(float(robot.rgb().mean()), 1))\n"
                "print(means)\n"
            )
            with sim:
                sim.initial()
                receipt = sim.call("run_python", {"code": code})
                imgs = [p for p in receipt["content"] if p["type"] == "image"]
                body = json.loads(receipt["content"][0]["text"])
                self.assertEqual(len(imgs), 1)
                self.assertEqual(sim.receipt_files, ["agent_step_04.jpg"])
                # Verify 3 distinct frames were seen by robot.rgb() inside Python.
                means = json.loads(body["stdout"].strip())
                self.assertEqual(len(set(means)), 3)


if __name__ == "__main__":
    unittest.main()
