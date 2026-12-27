"""Regression tests for the automatic first-person visual mode."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go2_directional import _schema
from go2_react_tools import Go2Tools
from go2_sdk2 import tool



def jpeg(color):
    stream = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(stream, "JPEG")
    return stream.getvalue()


class AutomaticVisualModeTest(unittest.TestCase):
    def native(self):
        native = SimpleNamespace()
        native.actions = {"MoveForward"}
        native.instructions = "instructions"
        native.observation_instructions = "instructions"
        native.tools = [
            {"name": "MoveForward", "description": "move", "inputSchema": _schema()},
            tool("GetImageSample", False),
            tool("GetFrontVideoFrame", False),
        ]
        native.observe = Mock(side_effect=[
            {"camera_jpeg": jpeg((1, 2, 3)), "sensors": {"time_s": 0.0}},
            {"camera_jpeg": jpeg((4, 5, 6)), "sensors": {"time_s": 1.0}},
        ])
        native.invoke = Mock(return_value={
            "finished": False,
            "feedback": {"elapsed_sim_s": 1.0, "method": "MoveForward"},
        })
        return native

    def test_automatic_hides_camera_queries_but_keeps_action_frame_binding(self):
        native = self.native()
        stats = {"step_cap": 4, "turn_budget": "tool_calls", "visual_mode": "automatic"}
        with tempfile.TemporaryDirectory() as tmp, Go2Tools(
            native, Path(tmp), stats, "task"
        ) as episode:
            names = {item["name"] for item in episode.catalog}
            self.assertIn("MoveForward", names)
            self.assertNotIn("GetImageSample", names)
            self.assertNotIn("GetFrontVideoFrame", names)
            self.assertEqual(stats["visual_mode"], "automatic")
            initial = episode.initial()
            self.assertEqual(len(initial["content"]), 2)
            receipt = episode.call("MoveForward", {"speed_m_s": 0.1, "duration_s": 1.0})
            self.assertEqual(len(receipt["content"]), 2)
            self.assertEqual(stats["camera_steps"], 2)
            self.assertEqual(native.observe.call_count, 2)
            data = json.loads(receipt["content"][0]["text"])
            self.assertNotIn("frame_id", data)
            self.assertEqual(data["execution_feedback"]["method"], "MoveForward")

    def test_on_demand_preserves_camera_query_ablation(self):
        native = self.native()
        stats = {"step_cap": 4, "turn_budget": "tool_calls", "visual_mode": "on-demand"}
        with tempfile.TemporaryDirectory() as tmp, Go2Tools(
            native, Path(tmp), stats, "task"
        ) as episode:
            names = {item["name"] for item in episode.catalog}
            self.assertIn("GetImageSample", names)
            self.assertIn("GetFrontVideoFrame", names)
            self.assertFalse(stats["automatic_fpv"])

    def test_segment_robot_call_budget_charges_sensor_query(self):
        native = SimpleNamespace()
        native.actions = set()
        native.instructions = "instructions"
        native.observation_instructions = "instructions"
        native.tools = [tool("GetRobotPose", False)]
        native.observe = Mock(return_value={"camera_jpeg": jpeg((1, 2, 3)), "sensors": {}})
        native.invoke = Mock(return_value={"time_s": 0.0, "position": [0.0, 0.0, 0.0]})
        stats = {"step_cap": 4, "turn_budget": "robot_calls", "visual_mode": "automatic"}
        with tempfile.TemporaryDirectory() as tmp, Go2Tools(
            native, Path(tmp), stats, "task"
        ) as episode:
            episode.call("GetRobotPose", {})
            self.assertEqual(stats["api_steps"], 1)
            self.assertEqual(stats["sdk2_queries"], 1)


if __name__ == "__main__":
    unittest.main()
