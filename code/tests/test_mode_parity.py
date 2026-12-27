"""Offline action/segment deployment parity for the unified 108-task QuadrupedCodeBench."""

from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_go2 as bench


MODELS = {
    "qwen4": ("local", "Qwen/Qwen4-35B-A3B-FP8"),
    "gemma": ("local", "google/gemma-4-26B-A4B-it"),
    "flash": ("bailian", "qwen3.8-flash"),
    "deepseek": ("deepseek", "deepseek-flash"),
    "terra": ("terra", "gpt-6.1-terra"),
}
TASKS = (
    [f"{fam}-{n:02d}" for fam in ("Path", "Order", "Search", "QA") for n in range(1, 25)]
    + [f"Inspection-{n:02d}" for n in range(1, 13)]
)
MODE_KEYS = {"agent_mode", "segment_limit", "outer_tool", "turn_budget", "segment_prompt", "segment_options"}
KEYS = {
    "bailian": "BAILIAN_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "terra": "TERRA_API_KEY",
}
FAKE_ENV = {
    "KIT_ROOT": "/fake/kit",
    "BAILIAN_API_KEY": "fake-bailian",
    "DEEPSEEK_API_KEY": "fake-deepseek",
    "TERRA_API_KEY": "fake-terra",
    "OPENAI_API_KEY": "fake-unrelated",
    "GO2_CODEX_API_KEY": "fake-unrelated",
    "GO2_HISTORY_POLICY": "legacy",
    "GO2_AGENT_MODE": "stale",
    "GO2_SEGMENT_PROMPT": "stale",
}


class ModeParityTest(unittest.TestCase):
    def check_plan(self, args, family, model_id):
        cfg = bench.plan(args)
        codex = args.harness == "codex"
        expected = dict(
            provider=f"{family}_{args.harness}",
            backend=args.harness,
            model=model_id,
            concurrency=8,
            steps=100,
            seed=42,
            ids=TASKS,
            timeout_s=180,
            history_policy="full",
            context_window=65536,
            reasoning_effort="none",
            thinking=False,
            stream=codex,
            wire_api="responses",
            codex_version="0.177.4" if codex else None,
            verified_replay=family == "local",
            motion_interface="directional-v1",
            agent_interface="sdk2",
            search_protocol="target-pixel-v2",
            single_submission=True,
            qa_protocol="open-v2",
            version=5,
            sdk2_queries="all",
            sdk2_exclude="",
            sdk2_posture=True,
        )
        for key, value in expected.items():
            self.assertEqual(cfg[key], value, key)
        if args.agent_mode == "segment":
            self.assertEqual(
                {k: cfg[k] for k in MODE_KEYS},
                dict(
                    agent_mode="segment",
                    segment_limit=8,
                    outer_tool="run_python",
                    turn_budget="robot_calls",
                    segment_prompt="explicit-v3",
                    segment_options=dict(
                        display=False,
                        reuse_functions=False,
                        closed_loop_prompt=False,
                        submit_guard=False,
                        bev_map=False,
                        hires_zoom=False,
                        api_turn_budget=False,
                        max_fpv_views=1,
                    ),
                ),
            )
        else:
            self.assertEqual(cfg.get("agent_mode", "action"), "action")
            self.assertEqual(cfg["turn_budget"], "tool_calls")
            self.assertFalse({"segment_limit", "outer_tool", "segment_prompt", "segment_options"} & cfg.keys())
        return cfg

    def check_launch(self, args, cfg, task, family, popen, driver):
        cmd = bench.command(args, cfg, task)
        fields = {
            "--task": task,
            "--output": str(args.output / "episodes" / task),
            "--model": cfg["model"],
            "--base-url": cfg["base_url"],
            "--task-specs": str(bench.default_catalog()),
            "--device": "cpu",
            "--agent-interface": "sdk2",
            "--max-steps": "100",
            "--timeout-s": "180",
            "--context-window": "65536",
            "--sdk2-queries": "all",
            "--sdk2-exclude": "",
        }
        for flag, value in fields.items():
            self.assertEqual(cmd.count(flag), 1, flag)
            self.assertEqual(cmd[cmd.index(flag) + 1], value, flag)
        self.assertIn("--" + cfg["provider"].replace("_", "-"), cmd)
        self.assertEqual("--codex-bin" in cmd, args.harness == "codex")
        self.assertNotIn("--sdk2-no-posture", cmd)
        kit = cmd[cmd.index("--kit_args") + 1]
        self.assertIn("--portable-root /fake/kit", kit)
        self.assertIn("--/rtx/verifyDriverVersion/enabled=false", kit)
        popen.reset_mock()
        with patch.object(Path, "open", mock_open()) as log:
            self.assertIs(bench.launch(args, cfg, task), popen.return_value)
            log.assert_called_once_with("xb")
        driver.assert_called_with(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        )
        env = popen.call_args.kwargs["env"].copy()
        popen.assert_called_once_with(
            cmd,
            cwd=bench.CODE,
            env=env,
            start_new_session=True,
            stdout=log.return_value,
            stderr=subprocess.STDOUT,
        )
        self.assertEqual(env["GO2_HISTORY_POLICY"], "full")
        self.assertEqual(env["GO2_QA_PROTOCOL"], "open-v2")
        self.assertEqual(env["GO2_BAILIAN_KEEPALIVE"], str(int(family == "bailian")))
        self.assertEqual(env["GO2_VERIFIED_REPLAY"], str(int(family == "local")))
        key = KEYS.get(family)
        self.assertEqual(
            {k: v for k, v in env.items() if k.endswith("_API_KEY")},
            {key: FAKE_ENV[key]} if key else {},
        )
        self.assertEqual(env.pop("GO2_AGENT_MODE"), args.agent_mode)
        self.assertEqual(env.pop("GO2_SEGMENT_PROMPT"), cfg.get("segment_prompt", bench.DEFAULT_PROMPT))
        self.assertEqual(
            env.pop("GO2_SEGMENT_OPTIONS"),
            '{"display": false, "reuse_functions": false, "closed_loop_prompt": false, "submit_guard": false, "bev_map": false, "hires_zoom": false, "api_turn_budget": false, "max_fpv_views": 1}',
        )
        return cmd, env

    @patch.dict(os.environ, FAKE_ENV, clear=True)
    @patch.object(bench, "load_eval_spec", lru_cache(maxsize=108)(bench.load_eval_spec))
    @patch.object(bench, "HTTPSConnection", side_effect=AssertionError("unexpected network access"))
    @patch.object(subprocess, "check_output", return_value="535.309.01\n")
    @patch.object(subprocess, "Popen")
    def test_same_plan_and_worker_settings(self, popen, driver, connection):
        self.assertEqual(set(bench.MODELS), set(MODELS))
        for model, (family, model_id) in MODELS.items():
            for harness in ("react", "codex"):
                with self.subTest(model=model, harness=harness):
                    args = [
                        SimpleNamespace(
                            model=model,
                            harness=harness,
                            agent_mode=mode,
                            task="all",
                            jobs=8,
                            output=Path("/fake/run"),
                            root=Path("/fake/assets"),
                            sdk2_queries="all",
                            sdk2_exclude="",
                            sdk2_no_posture=False,
                            codex_bin="/fake/codex",
                            segment_prompt=None,
                        )
                        for mode in ("action", "segment")
                    ]
                    plans = [self.check_plan(a, family, model_id) for a in args]
                    common = [{k: v for k, v in cfg.items() if k not in MODE_KEYS} for cfg in plans]
                    self.assertEqual(*common)
                    for task in TASKS[:12]:
                        workers = [
                            self.check_launch(a, cfg, task, family, popen, driver)
                            for a, cfg in zip(args, plans)
                        ]
                        self.assertEqual(*workers, msg=task)
        connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
