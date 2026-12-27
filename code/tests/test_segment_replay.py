"""Exercise actual journals, native dispatch and code segments without sending model requests."""

import base64
import io
import json
import os
import sys
import unittest
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import segment_replay as replay
import test_segment_harness as fixture


class Preempted(Exception):
    pass


class PrefixTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "episodes" / "Path-01"
        self.arch = self.root / "archive" / self.out.name / "1" / self.out.name
        self.server = HTTPServer(("127.0.0.1", 0), fixture.Provider)
        self.server.inputs = []
        self.server.script = [
            fixture.python_call(fixture.SOURCE),
            [("@source", fixture.SECOND)],
            fixture.python_call(fixture.RETURN),
        ]
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.config = {
            "base_url": f"http://127.0.0.1:{self.server.server_port}/v1",
            "model": fixture.MODEL,
            "api_key": "offline-secret",
            "context_window": 65536,
            "timeout_s": 15,
        }
        for mock in (
            patch.dict(
                os.environ, GO2_AGENT_MODE="segment", GO2_VERIFIED_REPLAY="1", GO2_SEGMENT_REPLAY_FROM=""
            ),
            patch("segment_tools.execute_segment", self.execute),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def execute(self, source, state, jpeg, invoke):
        self.sources.append(source)
        if self.interrupt == len(self.sources):
            raise Preempted
        if source == fixture.SOURCE:
            invoke("MoveForward", [0.25], {})
            invoke("GetFrontVideoFrame", [], {"time_s": 0})
            state["n"] = 1
        elif source == fixture.SECOND:
            self.assertEqual(state["n"], 1)
            invoke("MoveBackward", [0.25], {})
        else:
            self.assertEqual(source, fixture.RETURN)
        return {"ok": True, "error": None, "state": state, "stdout": ""}

    def episode(self, interrupt=0):
        self.sources, self.interrupt = [], interrupt
        self.out.mkdir(parents=True)
        for name in ("qualification", "acceptance", "sdk2_manifest"):
            (self.out / (name + ".json")).write_text("{}")
        with replay.replay_prefix(self.out):
            sdk = fixture.Go2SDK2(fixture.Episode(), None, {"queries": "video"})
            common = {"task": "path", "sdk2": sdk, "output": self.out, "max_steps": 4}
            if self.backend == "react":
                return fixture.react.run_react_episode(
                    **common,
                    task_description="Path to cafe.",
                    config=fixture.react.ReActConfig(**self.config, provider="local_react"),
                )
            return fixture.run_sdk2_codex(
                **common,
                description="Path to cafe.",
                config=fixture.CodexAgentConfig(**self.config, codex_bin=fixture.CODEX),
                submit_answer=None,
                submit_target_image=None,
                single_submission=False,
            )

    def preempt(self, backend="react", turn=2):
        self.backend = backend
        (self.root / "deployment.json").write_text(
            json.dumps(
                {
                    "model": fixture.MODEL,
                    "steps": 4,
                    "base_url": self.config["base_url"],
                    "backend": backend,
                    "agent_mode": "segment",
                    "verified_replay": True,
                    "provider": "local_" + backend,
                    "ids": [self.out.name],
                }
            )
        )
        with self.assertRaises(Preempted):
            self.episode(interrupt=turn)
        self.assertEqual(len(self.server.inputs), turn)
        self.arch.parent.mkdir(parents=True)
        self.out.rename(self.arch)
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(self.arch)

    def resume(self, replayed=2):
        result = self.episode()
        self.assertEqual(result["status"], "step_limit", result)
        self.assertEqual(self.sources, [fixture.SOURCE, fixture.SECOND, fixture.RETURN])
        self.assertEqual(len(self.server.inputs), 3)
        self.assertEqual(result["api_steps"], 4)
        self.assertEqual(result["model_responses"], 3)
        self.assertEqual(result["live_http_requests"], 3 - replayed)
        self.assertEqual(result["replayed_responses"], replayed)
        if self.backend == "react":
            self.assertEqual(
                [t["turn"] for t in replay._rows(self.out / "provider_http_requests.jsonl")],
                list(range(replayed + 1, 4)),
            )
        self.assertEqual(result["robot_tool_calls"], 3)
        self.assertEqual(result["text_segments"], 1)
        self.assertEqual(len(replay._load(self.out, self.backend, fixture.MODEL)), 3)
        for i in range(1, replayed + 1):
            replay._match(
                fixture.read_input(self.arch, i),
                replay._json(fixture.read_input(self.out, i)).encode(),
                self.backend == "codex",
            )
        self.assertEqual(
            [
                row["replayed"]
                for row in replay._rows(self.out / "segment_replay.jsonl")
                if row["source"] == "1"
            ],
            [i < replayed for i in range(max(2, replayed))],
        )

    def test_react(self):
        self.preempt()
        self.resume()

    @unittest.skipUnless(fixture.CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_codex(self):
        self.preempt("codex")
        self.resume()

    def second_interruption(self, backend="react"):
        self.preempt(backend)
        with self.assertRaises(Preempted):
            self.episode(interrupt=1)
        second = self.arch.parents[1] / "2" / self.out.name
        second.parent.mkdir()
        self.out.rename(second)
        return second

    def test_double_interruption(self):
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(self.second_interruption())
        self.resume()

    @unittest.skipUnless(fixture.CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_double_interruption_codex(self):
        os.environ["GO2_SEGMENT_REPLAY_FROM"] = str(self.second_interruption("codex"))
        self.resume()

    def test_cherry_pick_forbidden(self):
        self.second_interruption()
        self.rejects("not the latest checkpoint")

    @unittest.skipUnless(fixture.CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_codex_ends_during_stream(self):
        self.preempt("codex")
        events = self.arch / "raw_response_events.jsonl"
        events.write_bytes(b"".join(events.read_bytes().splitlines(True)[:-1]))
        model = self.arch / "model_responses.jsonl"
        model.write_bytes(
            model.read_bytes().splitlines(True)[0] + b'{"turn":2,"status":"interrupted"}\n'
        )
        (self.arch / "segment_002.py").unlink()
        self.server.inputs.pop()
        self.resume(1)

    @unittest.skipUnless(fixture.CODEX, "Set GO2_TEST_CODEX to run the native CLI test.")
    def test_no_new_request_if_last_response_completed(self):
        self.preempt("codex", turn=3)
        self.resume(3)

    def test_raw_first_before_secondary_log(self):
        self.preempt()
        log = self.arch / "model_responses.jsonl"
        log.write_bytes(log.read_bytes().splitlines(True)[0] + b'{"turn":')
        self.resume()

    def test_open_request(self):
        self.preempt()
        for log in ("model_responses.jsonl", "raw_provider_responses.jsonl"):
            path = self.arch / log
            path.write_bytes(path.read_bytes().splitlines(True)[0])
        (self.arch / "segment_002.py").unlink()
        self.server.inputs.pop()
        self.resume(1)

    def rejects(self, why):
        with self.assertRaisesRegex(ValueError, why):
            self.episode()
        self.assertEqual(len(self.server.inputs), 2)

    def test_changed_prompt(self):
        self.preempt()
        (self.arch / "task_prompt.txt").write_text("other task")
        self.rejects("task_prompt")

    def test_changed_action(self):
        self.preempt()
        (self.arch / "agent_transcript.jsonl").write_text('{"step":1}\n')
        self.rejects("execution diverged")

    def test_missing_wire_reply(self):
        self.preempt()
        (self.arch / "raw_provider_responses.jsonl").unlink()
        self.rejects("response count")

    def test_result_present(self):
        self.preempt()
        (self.arch / "result.json").write_text('{"agent_status":"step_limit"}')
        self.rejects("scored episode")

    def test_provider_refusal(self):
        self.preempt()
        (self.arch / "agent_result.json").write_text(
            '{"status":"provider_error","provider_retryable":false}'
        )
        self.rejects("non-retryable")

    def test_changed_request(self):
        self.preempt()
        frame = next((self.arch / "wire-images").iterdir())
        frame.write_bytes(b"altered")
        self.rejects("image was modified")

    def test_only_small_image_drift(self):
        def body(color, state=1):
            stream = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(stream, "JPEG")
            pic = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()
            return {
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": pic},
                            {"type": "input_text", "text": str(state)},
                        ],
                    }
                ]
            }

        for codex in (False, True):
            self.assertEqual(
                replay._match(body("black"), json.dumps(body("#010101")), codex)[0]["mae"], 1
            )
            with self.assertRaisesRegex(ValueError, "drift"):
                replay._match(body("black"), json.dumps(body("white")), codex)
            with self.assertRaisesRegex(ValueError, "request changed"):
                replay._match(body("black"), json.dumps(body("#010101", 2)), codex)

    def test_pixel_dependent_worker_only_for_accepted_prefix(self):
        def jpeg(color):
            stream = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(stream, "JPEG")
            return stream.getvalue()

        prefix = replay.Prefix.__new__(replay.Prefix)
        prefix.new = self.root
        prefix.done = False
        prefix.cursor = 1
        prefix.checkpoints = [replay.Checkpoint(self.arch, 1)]
        self.arch.mkdir(parents=True, exist_ok=True)
        (self.arch / "agent_step_51.jpg").write_bytes(jpeg("black"))
        self.assertEqual(prefix.worker_frame(50, jpeg("#010101")), jpeg("black"))
        self.assertEqual(prefix.worker_frame(51, jpeg("#010101")), jpeg("#010101"))
        event = json.loads((self.root / "segment_worker_frames.jsonl").read_text())
        self.assertEqual(event["image"], "agent_step_51.jpg")
        self.assertEqual(event["mae"], 1)
        with self.assertRaisesRegex(ValueError, "drift"):
            prefix.worker_frame(50, jpeg("white"))
        prefix.done = True
        self.assertEqual(prefix.worker_frame(50, jpeg("white")), jpeg("white"))

    def test_open_request_compares_inputs_but_cannot_supply_worker_pixels(self):
        def photo(color):
            stream = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(stream, "JPEG")
            return stream.getvalue()

        prefix = replay.Prefix.__new__(replay.Prefix)
        prefix.new, prefix.done = self.root, False
        first = self.arch
        second = self.arch.parents[1] / "2" / self.arch.name
        prefix.checkpoints = [replay.Checkpoint(first, 13, 12), replay.Checkpoint(second, 15, 14)]
        for folder, color in [(first, "black"), (second, "#010101")]:
            folder.mkdir(parents=True)
            (folder / "agent_step_13.jpg").write_bytes(photo(color))
        fresh = photo("#020202")
        prefix.cursor = 12
        self.assertEqual(prefix.worker_frame(12, fresh), photo("black"))
        prefix.cursor = 13
        self.assertEqual(prefix.worker_frame(12, fresh), photo("#010101"))
        prefix.cursor = 15
        self.assertEqual(prefix.worker_frame(12, fresh), fresh)
        records = (self.root / "segment_worker_frames.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["source"] for row in records], ["1", "2"])

    def test_lighting_requires_both_gates_and_rejects_chroma_and_displacement(self):
        import numpy as np

        def photo(scene):
            stream = io.BytesIO()
            Image.fromarray(scene).save(stream, "JPEG", quality=100, subsampling=0)
            return base64.b64encode(stream.getvalue())

        scene = np.random.default_rng(3).integers(20, 100, size=(256, 384, 3), dtype=np.uint8)
        scene[:, 192:] += 90
        lit = scene.copy()
        lit[-16:, -16:] += 18
        before, after = photo(scene), photo(lit)
        for geometry, lighting in ((False, False), (False, True), (True, False)):
            with self.assertRaisesRegex(ValueError, "drift"):
                replay._compare_views(before, after, geometry, lighting)
        with patch.dict(os.environ, GO2_SEGMENT_VERIFY_GEOMETRY="1", GO2_SEGMENT_VERIFY_LIGHTING="1"):
            r = replay._image_deviation(before, after)
            self.assertTrue(r["lighting_verified"] and r["geometry_verified"])
            self.assertLess(r["residual_tile_mae"], 2)
            color = scene.copy()
            color[-16:, -16:, 0] += 54
            for changed in (color, np.roll(lit, 1, axis=0), scene + 4):
                with self.assertRaisesRegex(ValueError, "drift"):
                    replay._image_deviation(before, photo(changed))

        mild = scene.copy()
        mild[:16, :16] += np.array([30, 18, 12], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "drift"):
            replay._compare_views(before, photo(mild), True, True)
        with patch.dict(os.environ, GO2_SEGMENT_VERIFY_GEOMETRY="1", GO2_SEGMENT_VERIFY_ALIGNMENT="1"):
            proof = replay._image_deviation(before, photo(mild))
            self.assertTrue(proof["alignment_verified"] and proof["geometry_verified"])
            self.assertGreaterEqual(proof["tracked"], 120)
            for changed in (color, np.roll(mild, 1, axis=1), scene + 4):
                with self.assertRaisesRegex(ValueError, "drift"):
                    replay._image_deviation(before, photo(changed))

    def test_optional_subpixel_checks_are_scoped(self):
        import numpy as np

        def photo(pixels):
            stream = io.BytesIO()
            Image.fromarray(pixels).convert("RGB").save(stream, "JPEG", quality=100)
            return base64.b64encode(stream.getvalue())

        scene = np.random.default_rng(10).integers(30, 110, size=(256, 384), dtype=np.uint8)
        scene[:, 192:] += 100
        brighter = scene.copy()
        brighter[:16, :16] += 14
        old, new = photo(scene), photo(brighter)
        with patch.dict(os.environ, GO2_SEGMENT_VERIFY_GEOMETRY="1"):
            r = replay._image_deviation(old, new)
            self.assertTrue(r["geometry_verified"])
            self.assertGreaterEqual(r["tracked"], 80)
            with self.assertRaisesRegex(ValueError, "drift"):
                replay._image_deviation(old, photo(np.roll(scene, 1, axis=1)))
        with patch.dict(os.environ, GO2_SEGMENT_VERIFY_GEOMETRY="0"):
            with self.assertRaisesRegex(ValueError, "drift"):
                replay._image_deviation(old, new)
