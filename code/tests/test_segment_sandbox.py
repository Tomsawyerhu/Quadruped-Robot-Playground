"""Unit and Linux containment tests for stateful SDK2 Python segments.

Run with python -m unittest discover -s code/tests -p test_segment_sandbox.py.
"""

import base64
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import segment_sandbox as jail


def call():
    return {
        "kind": "call",
        "name": "MoveForward",
        "args": [0.3],
        "kwargs": {"duration_s": 1},
    }


class ProtocolTest(unittest.TestCase):
    """Host-side checks that require no simulator, bwrap, or generated program execution."""

    def setUp(self):
        self.channel = Mock(deadline=0.0)
        self.invoke = Mock(return_value=({"ok": True}, b"new", True))

    def run_packets(self, *packets):
        self.channel.receive.side_effect = packets
        return jail._run(self.channel, b"request", self.invoke)

    def test_stopped_call_can_return_state(self):
        updated = self.run_packets(call(), {"kind": "done", "state": {"visits": 2}})
        self.assertEqual(updated, {"visits": 2})
        self.invoke.assert_called_once_with("MoveForward", [0.3], {"duration_s": 1})
        packet = json.loads(self.channel.send.call_args.args[0])
        self.assertTrue(packet["stop"])
        self.assertEqual(packet["reply"], {"ok": True})
        self.assertEqual(base64.b64decode(packet["jpeg"]), b"new")

    def test_stopped_call_blocks_all_further_dispatch(self):
        with self.assertRaises(jail.sandbox._Stop):
            self.run_packets(call(), call())
        self.assertEqual(self.invoke.call_count, 1)

    def test_call_validation(self):
        for invalid in (
            {"args": {}},
            {"kwargs": []},
            {"kwargs": {"key": "\ud800"}},
            {"kind": "advance"},
            {"name": "_private"},
            {"name": "MoveForward()"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(jail.sandbox._Stop):
                self.run_packets({**call(), **invalid})
        self.invoke.assert_not_called()

    def test_unencodable_calls_are_charged_and_never_dispatched_as_default_actions(
        self,
    ):
        import numpy as np
        import segment_worker
        from go2_directional import DirectionalSDK2
        from go2_react_tools import Go2Tools
        from go2_sdk2 import tool, validate

        for submit in ("submit_answer", "submit_target_image"):
            with self.subTest(submit=submit), tempfile.TemporaryDirectory() as tmp:
                native = Mock(
                    actions={"StopMove", "Move"},
                    queries=set(),
                    observation_instructions="",
                    tools=[tool(name, False) for name in ("StopMove", "Move")],
                )
                native.observe.return_value = {
                    "camera_jpeg": b"\xff\xd8\xffcamera",
                    "sensors": {},
                }
                actuate = Mock()
                grader = Mock()

                def invoke_checked(name, values, actuate=actuate):
                    validate(tool(name, False)["inputSchema"], values)
                    return actuate(name, values)

                native.invoke.side_effect = invoke_checked
                stats = {"step_cap": 100, "turn_budget": "tool_calls"}
                with (
                    patch.object(segment_worker, "np", np, create=True),
                    Go2Tools(
                        DirectionalSDK2(native),
                        Path(tmp),
                        stats,
                        "task",
                        single_submission=True,
                        **{submit: grader},
                    ) as episode,
                ):
                    for method, bad in (
                        ("MoveForward", np.nan),
                        ("StopMove", np.ones(2)),
                        (submit, np.zeros((8, 12, 3))),
                    ):
                        packet = segment_worker._packet(
                            "call", name=method, args=[bad], kwargs={}
                        )
                        msg = jail.sandbox._packet(packet)
                        self.assertEqual(msg["name"], method)
                        self.assertEqual(msg["args"], [])
                        receipt = episode.call(method, msg["kwargs"])
                        if method == submit:
                            self.assertTrue(receipt["isError"])
                        else:
                            data = json.loads(receipt["content"][0]["text"])
                            self.assertIn("invalid_action", data["execution_feedback"])
                    self.assertIsNotNone(episode.status)
                    self.assertTrue(stats["invalid_submission"]["invalid"])
                    self.assertEqual(stats["api_steps"], 3)
                    self.assertEqual(stats["invalid_actions"], 3)
                    self.assertEqual(stats["actions_executed"], 0)
                    actuate.assert_not_called()
                    grader.assert_not_called()

    def test_cannot_return_oversize_or_invalid_state(self):
        for value in (None, [], {"x": "x" * jail.MAX_STATE}):
            with self.subTest(value=type(value)), self.assertRaises(jail.sandbox._Stop):
                self.run_packets({"kind": "done", "state": value})

    def test_source_budget_and_no_fallback(self):
        with patch.object(
            jail.sandbox, "_launch", side_effect=RuntimeError("no sandbox")
        ) as launch:
            for source in ("   ", "x" * (jail.sandbox.MAX_SOURCE + 1)):
                self.assertFalse(
                    jail.execute_segment(source, {}, None, self.invoke)["ok"]
                )
            launch.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "no sandbox"):
                jail.execute_segment("robot.MoveForward(0.3)", {}, None, self.invoke)
        self.invoke.assert_not_called()

    def test_simulator_exceptions_propagate(self):
        self.invoke.side_effect = LookupError("broken simulator")
        with self.assertRaisesRegex(LookupError, "broken simulator"):
            self.run_packets(call())

    def test_utf8_stdout_bound(self):
        output = jail._Transcript()
        output("stdout", text="a" * 4 + "\u20ac" * 6000)
        output("stderr", text="secret")
        stdout = output.result({})["stdout"]
        self.assertLess(len(stdout.encode("utf-8")), 4096)
        self.assertTrue(stdout.endswith("\u20ac"))
        self.assertNotIn("secret", stdout)

    @unittest.skipUnless(os.name == "posix", "Requires pass_fds")
    def test_launch_failure_before_ready_is_infrastructure_error(self):
        # No submitted source runs here. Mimic an exited bwrap startup.
        def exit_early(python, fd, *, worker_path):
            self.assertEqual(worker_path.name, "segment_worker.py")
            return subprocess.Popen(
                [sys.executable, "-I", "-c", "raise SystemExit(1)"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(fd,),
            )

        with (
            patch.object(jail.sandbox, "_launch", side_effect=exit_early),
            self.assertRaisesRegex(RuntimeError, "startup failed"),
        ):
            jail.execute_segment("robot.StopMove()", {}, None, self.invoke)
        self.invoke.assert_not_called()


@unittest.skipUnless(
    sys.platform == "linux", "Requires Linux x86_64, bubblewrap and a policy venv"
)
class LiveWorkerTest(unittest.TestCase):
    def execute(self, script, *args):
        return jail.execute_segment(textwrap.dedent(script), *args)

    def test_rgb_dispatch_state_and_stop(self):
        import cv2
        import numpy as np

        def jpeg(bgr):
            ok, raw = cv2.imencode(".jpg", np.full((8, 12, 3), bgr, np.uint8))
            self.assertTrue(ok)
            return raw.tobytes()

        old, new, query = jpeg([0, 0, 255]), jpeg([0, 255, 0]), jpeg([255, 0, 0])
        invoke = Mock(
            side_effect=[
                (
                    {"ok": True, "_images": [base64.b64encode(query).decode()]},
                    None,
                    False,
                ),
                ({"ok": True, "distance": 0.3}, new, True),
            ]
        )
        result = self.execute(
            """
            assert robot.rgb().shape == (8,12,3)
            assert robot.rgb().dtype == np.uint8
            assert robot.rgb()[0,0,0] > 240
            robot.rgb()[:] = 0
            data = robot.GetFrontVideoFrame(time_s=np.int64(0))
            assert "_images" not in data
            assert data["images"][0][0,0,2] > 240
            assert robot.rgb()[0,0,0] > 240
            last=robot.MoveForward(np.float32(0.5),duration_s=math.sqrt(1))
            assert robot.rgb()[0,0,1] > 240
            state['distance'] = np.float64(last["distance"])
            state['steps'] += np.int32(1)
            state['updated'] = np.bool_(True)
            print("ok")
            robot.MoveBackward(0.5)
            raise AssertionError("Should already be stopped")
        """,
            {"steps": 2},
            old,
            invoke,
        )
        self.assertEqual(
            result,
            {
                "ok": True,
                "stdout": "ok\n",
                "error": None,
                "state": {"distance": 0.3, "steps": 3, "updated": True},
            },
        )
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(
            invoke.call_args_list[0].args, ("GetFrontVideoFrame", [], {"time_s": 0})
        )
        self.assertEqual(
            invoke.call_args_list[1].args, ("MoveForward", [0.5], {"duration_s": 1.0})
        )
        follow = self.execute(
            """
            assert 'last' not in globals()
            state['steps'] += 1
        """,
            result["state"],
            None,
            invoke,
        )
        self.assertTrue(follow["ok"], follow)
        self.assertEqual(follow["state"]["steps"], 4)
        self.assertEqual(result["state"]["steps"], 3)

    def test_exception_and_invalid_memory(self):
        for source, error in (
            ("state['x']=0\nprint('early')\n1/0", "line 3: ZeroDivisionError"),
            ("if :", "SyntaxError"),
            ("state['x'] = np.nan", "ValueError"),
            ("state['x'] = 'a' * 8192", "8192"),
            ("state['x'] = {1:2}", "keys"),
            ("state = []", "dictionary"),
        ):
            with self.subTest(source=source):
                result = self.execute(source, {"x": 3}, None, Mock())
                self.assertFalse(result["ok"], result)
                self.assertIn(error, result["error"])
                self.assertEqual(result["state"], {"x": 3})

    def test_unencodable_arguments_still_emit_one_invalid_robot_call(self):
        invoke = Mock(
            side_effect=[
                ({"error": "invalid"}, None, False),
                ({"error": "invalid"}, None, True),
            ]
        )
        result = self.execute(
            """
            assert "error" in robot.MoveForward(np.nan)
            assert "error" in robot.submit_target_image(np.zeros((5, 2, 3)))
            robot.submit_target_image()
        """,
            {},
            None,
            invoke,
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(
            invoke.call_args_list[0].args,
            ("MoveForward", [], {"invalid_arguments": True}),
        )
        self.assertEqual(
            invoke.call_args_list[1].args,
            ("submit_target_image", [], {"invalid_arguments": True}),
        )

    def test_no_project_or_host_env_or_network(self):
        source = """
            import os, socket
            assert 'SEGMENT_PRIVATE_ENV' not in os.environ
            assert not os.path.exists('/proc/self/environ')
            assert not os.path.exists('/etc/passwd')
            try:
                socket.socket()
            except PermissionError:
                pass
            else:
                raise AssertionError("socket creation was permitted")
            print("ok")
        """
        with patch.dict(os.environ, {"SEGMENT_PRIVATE_ENV": "secret"}):
            result = self.execute(source, {}, None, Mock())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["stdout"], "ok\n")

    def test_invoke_error_not_counted_as_segment_failure(self):
        invoke = Mock(side_effect=RuntimeError("camera unavailable"))
        with self.assertRaisesRegex(RuntimeError, "camera unavailable"):
            self.execute("robot.GetImageSample()", {}, None, invoke)

    def test_output_budget(self):
        result = self.execute("print('x'*6000)", {}, None, Mock())
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["stdout"]), jail.MAX_STDOUT)

    def test_idle_timeout(self):
        result = self.execute("while True: pass", {}, None, Mock())
        self.assertFalse(result["ok"])
        self.assertIn("time", result["error"])


if __name__ == "__main__":
    unittest.main()
