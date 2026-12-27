"""No simulator, provider calls or real credentials needed."""
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_go2 as bench


class BailianPreflightTest(unittest.TestCase):
    def setUp(self):
        key_env = patch.dict(
            os.environ,
            {"BAILIAN_API_KEY": "test-only", "DEEPSEEK_API_KEY": "test-deepseek"},
        )
        key_env.start()
        self.addCleanup(key_env.stop)
        session = patch.object(bench, "HTTPSConnection")
        self.connection = session.start()
        self.addCleanup(session.stop)
        self.client = self.connection.return_value

    def test_unauthorized_before_start(self):
        self.client.getresponse.return_value.status = 401
        with TemporaryDirectory() as d, patch.object(bench, "launch") as start:
            for model in ("flash", "deepseek"):
                args = SimpleNamespace(model=model, output=Path(d) / model)
                with self.assertRaisesRegex(ValueError, "401") as exc:
                    bench.run(args, {})
                self.assertNotIn("test-only", str(exc.exception))
                self.assertNotIn("test-deepseek", str(exc.exception))
                self.assertFalse(args.output.exists())
            start.assert_not_called()
        self.client.close.assert_called()

    def test_no_generation_or_redirect(self):
        self.client.getresponse.return_value.status = 200
        bench.preflight_bailian("flash")
        self.connection.assert_called_once_with("dashscope.aliyuncs.com", None, timeout=15)
        self.client.request.assert_called_once_with(
            "GET", "/compatible-mode/v1/models", headers={"Authorization": "Bearer test-only"}
        )
        self.client.getresponse.return_value.status = 302
        with self.assertRaisesRegex(ValueError, "302"):
            bench.preflight_bailian("deepseek")
        self.assertEqual(self.connection.call_count, 2)

    def test_non_bailian_and_missing_key(self):
        for m in ("gemma", "qwen4", "terra"):
            bench.preflight_bailian(m)
        for bad in ("", "test-only\n", "test only", "test\x01only"):
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": bad}), self.assertRaises(ValueError):
                bench.preflight_bailian("deepseek")
        self.connection.assert_not_called()

    def test_restricted_catalog_independent_of_generation(self):
        for status in (403, 404, 405):
            self.client.getresponse.return_value.status = status
            bench.preflight_bailian("flash")

    def test_transport_error_redacted(self):
        self.client.request.side_effect = OSError("test-deepseek")
        with self.assertRaises(ValueError) as exc:
            bench.preflight_bailian("deepseek")
        self.assertNotIn("test-deepseek", str(exc.exception))
        self.client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
