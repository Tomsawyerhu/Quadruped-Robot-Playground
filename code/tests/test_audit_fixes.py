"""Regression tests for QuadrupedCodeBench grading, prompt, and CaP harness fixes."""

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftbench_acceptance import Judge, make_rule, zone
from craftbench_front import compare, make_reference, read_sample
from craftbench_spatial_answers import check_spatial_answer
from go2_directional import DirectionalSDK2
from go2_react_tools import Go2Tools
from go2_sdk2 import Go2SDK2, tool
from pole_codex_agent import _MAX_ANSWER_LENGTH
from segment_prompts import instructions
from segment_tools import SegmentTools
import segment_worker


def _dummy_jpeg():
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 140, 160)).save(stream, "JPEG")
    return stream.getvalue()


class AuditFixesTest(unittest.TestCase):
    def test_answer_length_cap_supports_5_anomaly_inspection_json(self):
        self.assertGreaterEqual(_MAX_ANSWER_LENGTH, 1024)
        self.assertEqual(segment_worker._MAX_ANSWER_LENGTH, _MAX_ANSWER_LENGTH)
        five_en = json.dumps({
            "anomalies": [
                ["concrete roadblock", "blocking the diversion passage"],
                ["isolation post", "fallen to the ground"],
                ["handcart", "rolled over on its side"],
                ["dumpster", "blocking the road"],
                ["no-parking sign", "fallen to the ground"],
            ]
        })
        self.assertGreater(len(five_en), 160)
        self.assertLessEqual(len(five_en), _MAX_ANSWER_LENGTH)

    def test_submit_answer_normalizes_list_and_dict_in_cap(self):
        self.assertEqual(
            segment_worker._normalize_submit_answer((["trash bag", "black"],), {}),
            (('["trash bag","black"]',), {}),
        )
        self.assertEqual(
            segment_worker._normalize_submit_answer(("trash bin", "blue"), {}),
            (('["trash bin","blue"]',), {}),
        )
        self.assertEqual(
            segment_worker._normalize_submit_answer((), {"answer": {"anomalies": [["dog", "on the walkway"]]}}),
            ((), {"answer": '{"anomalies":[["dog","on the walkway"]]}'}),
        )
        self.assertEqual(segment_worker._normalize_submit_answer(([],), {}), (([],), {}))

        with TemporaryDirectory() as tmp:
            native = Mock(
                actions={"StopMove", "Move"},
                queries=set(),
                observation_instructions="",
                tools=[tool("StopMove", False), tool("Move", False)],
            )
            native.observe.return_value = {"camera_jpeg": _dummy_jpeg(), "sensors": {}}
            seen = []

            def submit_cb(frame_id, answer):
                seen.append(answer)
                ok = answer == '["trash bag","black"]'
                return {"passed": ok, "answer_correct": ok}

            stats = {"step_cap": 100, "turn_budget": "tool_calls"}
            with Go2Tools(
                DirectionalSDK2(native),
                Path(tmp),
                stats,
                "task",
                submit_answer=submit_cb,
                single_submission=True,
            ) as base:
                seg = SegmentTools(base)
                receipt = seg._dispatch("submit_answer", [["trash bag", "black"]], {})
                self.assertFalse(receipt["isError"])
                self.assertEqual(seen, ['["trash bag","black"]'])

    def test_state_encoder_converts_small_ndarray_and_rejects_images_clearly(self):
        with patch.object(segment_worker, "np", np, create=True):
            raw = segment_worker._encode_state({
                "pos": np.array([1.0, 2.0, 3.0]),
                "trail": np.zeros((20, 2), dtype=np.float32),
                "ok": np.bool_(True),
            })
            parsed = json.loads(raw)
            self.assertEqual(parsed["pos"], [1.0, 2.0, 3.0])
            self.assertEqual(len(parsed["trail"]), 20)
            with self.assertRaisesRegex(TypeError, r"state\['last_img'\]: ndarray shape \(32, 32, 3\) is not JSON data"):
                segment_worker._encode_state({"last_img": np.zeros((32, 32, 3), dtype=np.uint8)})

    def test_prose_filtered_from_text_segment_call_while_code_and_json_pass(self):
        from go2_react_tools import text_segment_call

        def msg(text):
            return [{"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": text}]}]

        for prose in (
            "OK. DONE.",
            "OK. Task complete.",
            "Successfully visited markers A, B, and C in order. Mission complete.",
            "I have successfully navigated through the first ring (A) and attempted to locate rings B and C (A -> B -> C).",
            "I have navigated through rings A, B, and C. Although my final search for ring C resulted in no yellow detected, mission complete.",
            "Understood. I will follow the provided instructions.",
        ):
            self.assertIsNone(text_segment_call(msg(prose), 1), prose)

        for code in (
            "robot.MoveForward(0.3, duration_s=1.0)",
            "```python\nrobot.StopMove()\n```",
            '{"code": "robot.StopMove()"}',
            "import numpy np\nimg = robot.rgb()",
            "x = 1 + ",
        ):
            self.assertIsNotNone(text_segment_call(msg(code), 1), code)

    def test_text_transport_syntax_error_adds_non_termination_reminder(self):
        with TemporaryDirectory() as tmp:
            native = Mock(
                actions={"StopMove", "Move"},
                queries=set(),
                observation_instructions="",
                tools=[tool("StopMove", False), tool("Move", False)],
            )
            native.observe.return_value = {"camera_jpeg": _dummy_jpeg(), "sensors": {}}
            stats = {"step_cap": 100, "turn_budget": "tool_calls"}
            base = Go2Tools(DirectionalSDK2(native), Path(tmp), stats, "task")
            with SegmentTools(base) as seg:
                fake = {
                    "ok": False,
                    "stdout": "",
                    "error": "SyntaxError at line 1, column 5: invalid syntax.",
                    "state": {},
                }
                with patch("segment_tools.execute_segment", return_value=fake):
                    reply = seg.call("run_python", {"code": "OK. Task complete."}, transport="text")
                payload = json.loads(reply["content"][0]["text"])
                self.assertIn("episode has NOT ended", payload["error"])
                self.assertIn("Do NOT output plain-text summaries", payload["error"])

    def test_spatial_answers_accept_parens_and_color_prefix_but_reject_hedging(self):
        groups_rack = [["bollard with ring", "bicycle rack"], ["red", "dark red"]]
        self.assertTrue(
            check_spatial_answer(groups_rack, "bicycle rack (red ring stand), main color is red", object_and_color=True)
        )
        groups_sign = [["no-parking sign", "signboard"], ["black", "dark black"]]
        self.assertTrue(
            check_spatial_answer(groups_sign, '["standing signboard (street warning board)", "black"]', object_and_color=True)
        )
        self.assertFalse(
            check_spatial_answer(groups_sign, '["signboard", "black/white"]', object_and_color=True)
        )
        self.assertFalse(
            check_spatial_answer(groups_sign, '["trash bin", "black"]', object_and_color=True)
        )

    def test_inspection_partial_credit_and_modifier_containment(self):
        rule = make_rule(
            "inspection",
            route_zones=[zone("A", (1, 0), 0.4), zone("B", (2, 0), 0.4), zone("C", (3, 0), 0.4)],
            references={"patrol": [[0, 0], [3, 0]]},
            anomalies=[
                {"id": "A", "prim": "/CraftBenchExtended/Bike", "xy_m": [1, 1], "radius_m": 2.0,
                 "category": "fallen bike", "object": "bicycle", "object_aliases": ["bike"],
                 "state": "fallen", "state_aliases": ["overturned", "fallen to the ground"]},
                {"id": "B", "prim": "/CraftBenchExtended/Hydrant", "xy_m": [2, 1], "radius_m": 2.0,
                 "category": "leaking hydrant", "object": "fire hydrant", "object_aliases": ["hydrant"],
                 "state": "leaking", "state_aliases": ["water leak", "continuous water leak"]},
                {"id": "C", "prim": "/CraftBenchExtended/Dog", "xy_m": [3, 1], "radius_m": 2.0,
                 "category": "dog on walkway", "object": "dog", "object_aliases": ["stray dog"],
                 "state": "on the walkway", "state_aliases": ["blocking walkway", "defecating"]},
            ],
        )
        j_pass = Judge(rule)
        ans_ok = json.dumps({
            "anomalies": [
                ["green bicycle", "overturned on the road"],
                ["red fire hydrant", "continuous water leak"],
                ["black dog", "on the walkway blocking access"],
            ]
        })
        row = j_pass.answer(5, ans_ok)
        self.assertTrue(row["passed"])
        self.assertEqual(row["partial_score"]["f1"], 1.0)
        self.assertEqual(row["partial_score"]["matched"], 3)

        j_part = Judge(rule)
        ans_part = json.dumps({
            "anomalies": [
                ["green bicycle", "fallen on the sidewalk"],
                ["black dog", "blocking walkway"],
                ["car", "normally parked"],
            ]
        })
        row2 = j_part.answer(5, ans_part)
        self.assertFalse(row2["passed"])
        self.assertEqual(row2["partial_score"]["matched"], 2)
        self.assertAlmostEqual(row2["partial_score"]["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(row2["partial_score"]["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(row2["partial_score"]["f1"], 2 / 3, places=3)
        rep = j_part.report([])
        self.assertEqual(rep["inspection_score"]["matched_ids"], ["A", "C"])

        j_neg = Judge(rule)
        self.assertFalse(j_neg.answer(5, json.dumps({
            "anomalies": [
                ["bicycle", "not fallen"],
                ["fire hydrant", "leaking"],
                ["dog", "on the walkway"],
            ]
        }))["passed"])

    def test_front_sparse_dilated_iou_and_tag_visibility(self):
        jpeg = _dummy_jpeg()
        scene_hash = "b" * 64
        ref_mask = np.zeros((64, 64), dtype=np.bool_)
        ref_mask[12:52, 12] = True
        ref_mask[12:52, 51] = True
        ref_mask[12, 12:52] = True
        ref_mask[51, 12:52] = True
        ref_mask[31, 12:52] = True
        ref_mask[12:52, 31] = True
        shifted_mask = np.zeros((64, 64), dtype=np.bool_)
        shifted_mask[12:52, 12] = True
        shifted_mask[12:52, 49] = True
        shifted_mask[12, 12:50] = True
        shifted_mask[51, 12:50] = True
        shifted_mask[32, 12:50] = True
        shifted_mask[12:52, 30] = True

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, m in (("front", ref_mask), ("initial", np.zeros_like(ref_mask))):
                info = {
                    "target_prim": "/CraftBenchExtended/ServiceBicycle",
                    "camera_xyz": [2.0, 0.0, 1.5],
                    "distance": 2.0,
                    "angle": 0.0,
                    "jpeg_sha256": sha256(jpeg).hexdigest(),
                    "scene_sha256": scene_hash,
                    "pixels": int(m.sum()),
                    "shape": list(m.shape),
                    "range_target_xy": [0.0, 0.0],
                }
                (folder / f"{name}.json").write_text(json.dumps(info))
                (folder / f"{name}.jpg").write_bytes(jpeg)
                np.save(folder / f"{name}.npy", m, allow_pickle=False)
            (folder / "result.json").write_text(json.dumps(
                {"passed": True, "contact_pairs": 0, "contact_telemetry_ok": True}
            ))
            rule = {"target_prim": "/CraftBenchExtended/ServiceBicycle", "zones": [{"xy_m": [0.0, 0.0]}]}
            ref = make_reference(folder, rule, scene_hash)
            base_info, _, _ = read_sample(folder, "front", target_xy=[0.0, 0.0])

        from craftbench_front import MIN_IOU
        shifted_info = {**base_info, "pixels": int(shifted_mask.sum()), "tag_prim": "/CraftBenchExtended/BikeTag", "tag_pixels": 30}
        res_ok = compare(ref, shifted_info, shifted_mask, jpeg, min_tag_pixels=12)
        self.assertLess(res_ok["mask_iou"], MIN_IOU)
        self.assertGreaterEqual(res_ok["dilated_mask_iou"], MIN_IOU)
        self.assertTrue(res_ok["checks"]["shape"])
        self.assertTrue(res_ok["checks"]["tag_visible"])
        self.assertTrue(res_ok["image_ok"])

        no_tag_info = {**shifted_info, "tag_pixels": 0}
        res_notag = compare(ref, no_tag_info, shifted_mask, jpeg, min_tag_pixels=12)
        self.assertFalse(res_notag["checks"]["tag_visible"])
        self.assertFalse(res_notag["image_ok"])

    def test_explicit_v3_prompt_documents_list_points_state_and_non_termination(self):
        native = Go2SDK2(None, None, None, reader=object())
        sdk = DirectionalSDK2(native)
        from pole_codex_agent import _available_tools, _sdk2_catalog
        catalog = _available_tools(False, False, True, True, False, _sdk2_catalog(sdk), True)
        prompt = instructions("desc", catalog, 100, 8, history_s=native.window, fields=native.fields)
        self.assertIn("Python list of [x, y, z]; wrap with np.asarray", prompt)
        self.assertIn("never store images or large NumPy arrays in state", prompt)
        self.assertIn("Never reply with plain-text summaries", prompt)
        self.assertIn("Strict parameter bounds", prompt)
        self.assertIn("NOT a dict; do not index ['image']", prompt)
        self.assertIn("Keep max_points in [1, 64]", prompt)
        self.assertIn("1..1024 characters", prompt)

    def test_action_mode_instructions_identical_between_react_and_codex(self):
        from go2_react import ReActConfig, _options

        for visual_mode in ("automatic", "on-demand"):
            with self.subTest(visual_mode=visual_mode), TemporaryDirectory() as tmp:
                native = Mock(
                    actions={"StopMove", "Move"},
                    queries=set(),
                    observation_instructions="",
                    tools=[tool("StopMove", False), tool("Move", False)],
                )
                native.observe.return_value = {"camera_jpeg": _dummy_jpeg(), "sensors": {}}
                sdk = DirectionalSDK2(native)
                react_report = {
                    "provider": "local_react",
                    "agent_mode": "action",
                    "step_cap": 100,
                    "turn_budget": "tool_calls",
                    "visual_mode": visual_mode,
                }
                codex_report = {
                    "provider": "local_codex",
                    "agent_mode": "action",
                    "step_cap": 100,
                    "turn_budget": "tool_calls",
                    "visual_mode": visual_mode,
                }
                react_sim = Go2Tools(sdk, Path(tmp) / "react", react_report, "Find target.")
                codex_sim = Go2Tools(sdk, Path(tmp) / "codex", codex_report, "Find target.")
                cfg = ReActConfig(base_url="http://127.0.0.1:1/v1", model="test", api_key="k", provider="local_react")
                react_instructions = _options(cfg, react_sim)["instructions"]
                self.assertEqual(react_instructions, codex_sim.instructions)
                self.assertIn("Observe the current image and the last tool result.", react_instructions)
                self.assertEqual(react_instructions.count("Observe the current image and the last tool result."), 1)
                seg_report = dict(react_report, agent_mode="segment", turn_budget="robot_calls")
                seg_sim = SegmentTools(Go2Tools(sdk, Path(tmp) / "seg", seg_report, "Find target."))
                self.assertNotIn("Observe the current image and the last tool result.", seg_sim.instructions)

    def test_codex_separate_tool_images_unifies_camera_wire_layout(self):
        from contextlib import ExitStack
        import go2_codex_tools as codex
        from pole_codex_agent import CodexAgentConfig

        frame = {"type": "input_image", "image_url": "data:image/jpeg;base64,AAA"}
        text_part = {"type": "input_text", "text": '{"ok":true}'}
        items = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "init"}, frame]},
            {"type": "function_call", "call_id": "c1", "name": "MoveForward", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [text_part, frame]},
            {"type": "function_call", "call_id": "c2", "name": "GetRobotOdom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [text_part]},
            {"type": "function_call", "call_id": "c3", "name": "StopMove", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": '{"ok":true}'},
        ]
        out = codex._separate_tool_images(items)
        self.assertEqual(len(out), len(items) + 1)
        self.assertEqual(out[2], {"type": "function_call_output", "call_id": "c1", "output": [text_part]})
        self.assertEqual(out[3], {"type": "message", "role": "user", "content": [frame]})
        self.assertEqual(out[5], items[4])
        self.assertEqual(out[7], items[6])
        self.assertEqual(len(items[2]["output"]), 2)
        with self.assertRaises(codex.ToolLinkError):
            codex._separate_tool_images([
                {"type": "function_call_output", "call_id": "bad", "output": [frame, text_part]}
            ])

        for base_url, model, strip_env, expect_strip in (
            ("https://api.deepseek.com/v1", "deepseek-flash", "0", False),
            ("https://api.openai.com/v1", "gpt-6.1-terra", "1", True),
        ):
            with self.subTest(model=model, strip_env=strip_env), TemporaryDirectory() as tmp, ExitStack() as stack:
                native = Mock(
                    actions={"StopMove"},
                    queries=set(),
                    observation_instructions="",
                    tools=[tool("StopMove", False)],
                )
                native.observe.return_value = {"camera_jpeg": _dummy_jpeg(), "sensors": {}}
                report = {
                    "provider": "local_codex",
                    "model": model,
                    "step_cap": 10,
                    "agent_mode": "action",
                    "turn_budget": "tool_calls",
                    "visual_mode": "automatic",
                    "live_http_requests": 0,
                    "model_responses": 0,
                    "response_usage": {},
                }
                sim = stack.enter_context(Go2Tools(DirectionalSDK2(native), Path(tmp), report, "task"))
                cfg = CodexAgentConfig(base_url=base_url, model=model, api_key="k")
                link = codex._Tools(cfg, sim, stack)
                sent = {}

                def fake_stream(body):
                    sent.update(body)
                    call = {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "StopMove",
                        "status": "completed",
                        "arguments": "{}",
                    }
                    row = {"turn": 1, "response_id": "resp_1", "status": "completed", "output": [call]}
                    events = [
                        {"type": "response.output_item.done", "output_index": 0, "item": call},
                        {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [call]}},
                    ]
                    return row, events

                body = {
                    "model": model,
                    "include": ["reasoning.encrypted_content"],
                    "reasoning": {"effort": "none", "summary": "auto"},
                    "tools": [
                        {"type": "function", "name": "go2_sim__StopMove"},
                        {"type": "function", "name": "go2_sim__go2_rejected_turn"},
                    ],
                    "input": [
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
                        {"type": "function_call", "call_id": "c0", "name": "go2_sim__StopMove", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": "c0", "output": [text_part, frame]},
                    ],
                }
                with patch.dict(os.environ, {"GO2_STRIP_REASONING_SUMMARY": strip_env}), patch.object(
                    link, "_stream", side_effect=fake_stream
                ):
                    link.model_turn(body)
                self.assertEqual(sent["input"][2]["output"], [text_part])
                self.assertEqual(sent["input"][3], {"type": "message", "role": "user", "content": [frame]})
                if expect_strip:
                    self.assertNotIn("include", sent)
                    self.assertNotIn("summary", sent["reasoning"])
                else:
                    self.assertIn("include", sent)
                    self.assertEqual(sent["reasoning"]["summary"], "auto")

    def test_rejected_tool_call_history_is_not_raw_json(self):
        from go2_react_tools import assistant_history

        call = {
            "type": "function_call",
            "name": "MoveForward",
            "call_id": "c1",
            "arguments": '{"speed_m_s":0.3}',
        }
        items = [
            {"type": "reasoning", "summary": "secret"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Moving now."}]},
            call,
        ]
        hist = assistant_history(items, None)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["content"][0]["text"], "Moving now.")
        rejected_text = hist[0]["content"][1]["text"]
        self.assertEqual(rejected_text, '[Rejected tool call: MoveForward({"speed_m_s":0.3})]')
        with self.assertRaises(json.JSONDecodeError):
            json.loads(rejected_text)
        self.assertNotIn("secret", str(hist))

    def test_text_segment_call_unwraps_xml_run_python_tags(self):
        from go2_react_tools import text_segment_call

        def msg(text):
            return [{"type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": text}]}]

        wrapped = text_segment_call(msg("<run_python>\nrobot.MoveForward(0.4)\n</run_python>"), 1)
        self.assertIsNotNone(wrapped)
        self.assertEqual(json.loads(wrapped["arguments"])["code"], "robot.MoveForward(0.4)")

        nested = text_segment_call(
            msg("<RUN_PYTHON>\n```python\nrobot.StopMove()\n```\n</RUN_PYTHON>"),
            2,
        )
        self.assertIsNotNone(nested)
        self.assertEqual(json.loads(nested["arguments"])["code"], "robot.StopMove()")

        for bad in (
            "<run_python>   \n  </run_python>",
            "<run_python>robot.StopMove()</run_python>\n<run_python>robot.StopMove()</run_python>",
            "<run_python>robot.StopMove()</run_python> done!",
        ):
            self.assertIsNone(text_segment_call(msg(bad), 3), bad)

    def test_spatial_qa_and_inspection_modifier_fixes(self):
        groups_bin = [["recycling bin", "trash bin"], ["gray", "dark gray"]]
        self.assertTrue(check_spatial_answer(groups_bin, '["public trash bin","gray"]', object_and_color=True))
        groups_sign = [["no-parking sign", "signboard"], ["black", "dark black"]]
        self.assertTrue(check_spatial_answer(groups_sign, '["standing signboard (street sign)","black"]', object_and_color=True))
        self.assertTrue(check_spatial_answer(groups_sign, '["folding signboard (display stand)","black"]', object_and_color=True))
        groups_rack = [["bollard with ring", "bicycle rack"], ["red", "dark red"]]
        self.assertTrue(check_spatial_answer(groups_rack, '["red ring bicycle rack","red"]', object_and_color=True))
        groups_cab = [["narrow upright equipment cabinet", "electrical box"], ["gray", "dark gray"]]
        self.assertTrue(check_spatial_answer(groups_cab, '"gray electrical box","gray"', object_and_color=True))
        self.assertFalse(check_spatial_answer(groups_sign, '["signboard/guardrail","black"]', object_and_color=True))
        self.assertFalse(check_spatial_answer(groups_bin, '["electrical box","gray"]', object_and_color=True))

        rule = make_rule(
            "inspection",
            route_zones=[zone("A", (1, 0), 0.4), zone("B", (2, 0), 0.4), zone("C", (3, 0), 0.4)],
            references={"patrol": [[0, 0], [3, 0]]},
            anomalies=[
                {"id": "A", "prim": "/CraftBenchExtended/Bike", "xy_m": [1, 1], "radius_m": 2.0,
                 "category": "fallen bike", "object": "bicycle", "object_aliases": ["bike"],
                 "state": "fallen", "state_aliases": ["overturned"]},
                {"id": "B", "prim": "/CraftBenchExtended/Bag", "xy_m": [2, 1], "radius_m": 2.0,
                 "category": "trash bag", "object": "trash bag", "object_aliases": ["waste bag"],
                 "state": "scattered on road", "state_aliases": ["scattered", "piled"]},
                {"id": "C", "prim": "/CraftBenchExtended/Hydrant", "xy_m": [3, 1], "radius_m": 2.0,
                 "category": "leaking hydrant", "object": "fire hydrant", "object_aliases": ["hydrant"],
                 "state": "leaking", "state_aliases": ["spraying water"]},
            ],
        )
        j = Judge(rule)
        row = j.answer(5, json.dumps({
            "anomalies": [
                ["roadside bicycle", "fallen on the sidewalk"],
                ["pile of black trash bags", "scattered across the road"],
                ["red fire hydrant", "continuously leaking water"],
            ]
        }))
        self.assertTrue(row["passed"])
        j2 = Judge(rule)
        self.assertFalse(j2.answer(5, json.dumps({
            "anomalies": [
                ["bicycle", "not fallen on the sidewalk"],
                ["black trash bags", "scattered"],
                ["fire hydrant", "leaking"],
            ]
        }))["passed"])

    def test_codex_stream_retries_transient_http_524_before_decision(self):
        from contextlib import ExitStack
        import go2_codex_tools as codex
        from pole_codex_agent import CodexAgentConfig

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            native = Mock(
                actions={"StopMove"},
                queries=set(),
                observation_instructions="",
                tools=[tool("StopMove", False)],
            )
            native.observe.return_value = {"camera_jpeg": _dummy_jpeg(), "sensors": {}}
            report = {
                "provider": "bailian_codex",
                "model": "qwen3.8-flash",
                "step_cap": 10,
                "agent_mode": "action",
                "turn_budget": "tool_calls",
                "visual_mode": "automatic",
                "live_http_requests": 0,
                "model_responses": 0,
                "response_usage": {},
            }
            sim = stack.enter_context(Go2Tools(DirectionalSDK2(native), Path(tmp), report, "task"))
            cfg = CodexAgentConfig(
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                model="qwen3.8-flash",
                api_key="k",
                bailian_direct=True,
            )
            link = codex._Tools(cfg, sim, stack)

            err_resp = io.BytesIO(b'{"error":{"message":"timeout","type":"server_error","param":"524"}}')
            err_resp.status = 524
            err_resp.headers = type("H", (), {"get_content_type": lambda self: "application/json"})()

            call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "StopMove", "status": "completed", "arguments": "{}"}
            ev = [
                {"type": "response.output_item.done", "output_index": 0, "item": call},
                {"type": "response.completed", "response": {"id": "resp_1", "model": "qwen3.8-flash", "status": "completed", "output": [call]}},
            ]
            ok_resp = io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in ev))
            ok_resp.status = 200
            ok_resp.headers = type("H", (), {"get_content_type": lambda self: "text/event-stream"})()

            with patch.object(codex, "HTTPSConnection") as conn_cls, patch.object(codex, "sleep") as sleep_mock:
                conn_cls.return_value.sock = None
                conn_cls.return_value.getresponse.side_effect = [err_resp, ok_resp]
                row, _ = link._stream({"model": "qwen3.8-flash", "input": []})
            self.assertEqual(row["status"], "completed")
            self.assertEqual(report.get("transient_retries"), 1)
            self.assertEqual(report["live_http_requests"], 2)
            sleep_mock.assert_called_once_with(4)

    def test_inspection_metal_prefix_smoke_phrases_and_qa_parenthetical(self):
        rule = make_rule(
            "inspection",
            route_zones=[zone("A", (1, 0), 0.4), zone("B", (2, 0), 0.4), zone("C", (3, 0), 0.4)],
            references={"patrol": [[0, 0], [3, 0]]},
            anomalies=[
                {"id": "A", "prim": "/CraftBenchExtended/Bin", "xy_m": [1, 1], "radius_m": 2.0,
                 "category": "smoking bin", "object": "garbage collection box", "object_aliases": ["dumpster"],
                 "state": "smoke is coming out", "state_aliases": ["smoking"]},
                {"id": "B", "prim": "/CraftBenchExtended/Rail", "xy_m": [2, 1], "radius_m": 2.0,
                 "category": "broken rail", "object": "isolation fence", "object_aliases": ["guardrail"],
                 "state": "broken and fallen over", "state_aliases": ["fallen over", "broken"]},
                {"id": "C", "prim": "/CraftBenchExtended/Ped", "xy_m": [3, 1], "radius_m": 2.0,
                 "category": "fallen ped", "object": "pedestrian", "object_aliases": ["person"],
                 "state": "injured, fallen, and bleeding", "state_aliases": ["fallen"]},
            ],
        )
        j = Judge(rule)
        ans = json.dumps({
            "anomalies": [
                ["dumpster", "emitting thick black smoke"],
                ["yellow metal isolation fence", "collapsed and lying on the ground"],
                ["pedestrian", "lying on the ground"],
            ]
        })
        self.assertTrue(j.answer(5, ans)["passed"])

        qa_rule = make_rule("qa", answers=["CHILI CHEESE DOG", "chili cheese hot dog"])
        self.assertTrue(Judge(qa_rule).answer(1, "Chili Cheese Hot Dog (Daily Special)")["passed"])
        self.assertFalse(Judge(qa_rule).answer(1, "Hot Dog (Plain)")["passed"])
        self.assertFalse(Judge(qa_rule).answer(1, "Chili Cheese Dog (or Roast Chicken)")["passed"])


if __name__ == "__main__":
    unittest.main()
