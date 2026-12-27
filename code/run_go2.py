#!/usr/bin/env python3
"""Run a fresh QuadrupedCodeBench evaluation. Use --dry-run to validate a plan without Isaac or API access."""
import argparse
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

from craftbench_eval_specs import default_catalog, load_eval_spec
from craftbench_prompts import task_instructions
from go2_sdk2 import DEFAULT, features
from segment_prompts import DEFAULT_PROMPT, PROMPT_VERSIONS
from segment_protocol import (
    CURRENT_PROMPT,
    DEFAULT_MAX_FPV_VIEWS,
    MAX_FPV_VIEWS_CHOICES,
    Options,
)
from craftbench_open_answers import OPEN_PROTOCOL

CODE = Path(__file__).resolve().parent
CLI = "0.177.4"
BAILIAN = os.environ.get("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
DEEPSEEK = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
TERRA = os.environ.get("TERRA_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
MODELS = {
    "qwen4": ("local", "Qwen/Qwen4-35B-A3B-FP8", os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8051/v1")),
    "gemma": ("local", "google/gemma-4-26B-A4B-it", os.environ.get("GEMMA_BASE_URL", "http://127.0.0.1:8054/v1")),
    "flash": ("bailian", "qwen3.8-flash", BAILIAN),
    "deepseek": ("deepseek", os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"), DEEPSEEK),
    "terra": ("terra", os.environ.get("TERRA_MODEL", "gpt-6.1-terra"), TERRA),
}
KEYS = {
    "bailian": "BAILIAN_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "terra": "TERRA_API_KEY",
}


def subset_manifest_path() -> Path:
    return CODE / "data/ablation_3seeds_manifest.json"


def load_subset_task_ids(seed: int) -> list[str]:
    manifest = json.loads(subset_manifest_path().read_text(encoding="utf-8"))
    entry = (manifest.get("manifests") or {}).get(str(seed))
    if not entry or not isinstance(entry.get("task_ids"), list):
        raise ValueError(f"Unknown subset seed {seed}; expected one of {manifest.get('seeds')}")
    return list(entry["task_ids"])


def preflight_bailian(model: str) -> None:
    """Check the configured API credential once, before any GPU simulation starts.

    The model catalog endpoint does not generate tokens. It does not guarantee
    access to a particular model, so provider-side checks still apply.
    """
    family, _, base_url = MODELS[model]
    if family not in ("bailian", "deepseek"):
        return
    key_name = KEYS[family]
    key = os.environ.get(key_name, "")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError(f"Missing or malformed {key_name}")
    parsed = urlsplit(base_url)
    host = parsed.hostname or ("dashscope.aliyuncs.com" if family == "bailian" else "api.deepseek.com")
    models_path = parsed.path.rstrip("/") + "/models"
    conn = HTTPSConnection(host, parsed.port, timeout=15)
    try:
        conn.request("GET", models_path, headers={"Authorization": "Bearer " + key})
        status = conn.getresponse().status
    except (OSError, HTTPException, ValueError):
        raise ValueError(f"{family.capitalize()} credential preflight could not reach the service") from None
    finally:
        conn.close()
    if status == 401:
        raise ValueError(f"{family.capitalize()} HTTP 401. Check {key_name}.")
    if status not in (200, 403, 404, 405):
        raise ValueError(f"{family.capitalize()} credential preflight returned HTTP {status}")


def dump(path: Path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def plan(args):
    family, model, url = MODELS[args.model]
    if getattr(args, "base_url", None):
        url = args.base_url
    task_specs = getattr(args, "task_specs", None)
    catalog = Path(task_specs).expanduser().resolve() if task_specs else default_catalog()
    data = json.loads(catalog.read_text(encoding="utf-8"))
    rows = data["tasks"] if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("Task catalog must contain a nonempty tasks list")
    ids = [row.get("id") for row in rows if isinstance(row, dict)]
    if len(ids) != len(rows) or any(not isinstance(task, str) or not task for task in ids):
        raise ValueError("Each catalog task must have a nonempty string id")
    if len(ids) != len(set(ids)):
        raise ValueError("Task catalog contains duplicate task ids")
    expected = set(ids)
    subset_seed = getattr(args, "subset_seed", None)
    if subset_seed is not None:
        if args.task not in ("all", "subset"):
            raise ValueError("Use --task subset (or --task all) when --subset-seed is set")
        selected = load_subset_task_ids(int(subset_seed))
    else:
        selected = ids if args.task == "all" else [t.strip() for t in args.task.split(",") if t.strip()]
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= expected:
        raise ValueError("Expected all or unique comma-separated task IDs from the selected catalog")
    families = {"navigation", "path", "order", "qa", "search", "inspection"}
    for task in selected:
        spec = load_eval_spec(catalog, task)
        prefix = task.split("-", 1)[0].lower()
        suffix = task.rsplit("-", 1)[-1].lower()
        if (
            spec.seed != 42
            or (prefix in families and spec.task != prefix)
            or (suffix in families and spec.task != suffix)
        ):
            raise ValueError("Wrong task or seed for " + task)
        task_instructions(spec, 100, sdk2=True, tool_steps=True)
    features(dict(DEFAULT, queries=args.sdk2_queries, exclude=args.sdk2_exclude))
    codex = args.harness == "codex"
    cfg = dict(
        run=args.output.name,
        task_specs=str(catalog),
        provider=family + "_" + args.harness,
        backend=args.harness,
        base_url=url,
        model=model,
        ids=selected,
        concurrency=min(args.jobs, len(selected)),
        seed=42,
        steps=100,
        version=5,
        qa_protocol=OPEN_PROTOCOL,
        history_policy="full",
        agent_interface="sdk2",
        motion_interface="directional-v1",
        search_protocol="target-pixel-v2",
        single_submission=True,
        turn_budget="tool_calls",
        stream=codex,
        reasoning_effort="none",
        thinking=False,
        wire_api="responses",
        context_window=65536,
        timeout_s=180,
        codex_version=CLI if codex else None,
        visual_mode=getattr(args, "visual_mode", "automatic"),
        verified_replay=family == "local",
        sdk2_queries=args.sdk2_queries,
        sdk2_exclude=args.sdk2_exclude,
        sdk2_posture=not args.sdk2_no_posture,
    )
    if subset_seed is not None:
        cfg["subset_seed"] = int(subset_seed)
    prompt = getattr(args, "segment_prompt", None)
    defaults = Options().record()
    options = Options(**{name: getattr(args, "segment_" + name, default) for name, default in defaults.items()})
    action_options = {
        "bev_map": bool(getattr(args, "action_bev_map", False)),
        "hires_zoom": bool(getattr(args, "action_hires_zoom", False)),
    }
    if getattr(args, "agent_mode", "action") == "segment":
        if any(action_options.values()):
            raise ValueError("Action options require --agent-mode action")
        from segment_tools import CHUNK

        cfg.update(
            agent_mode="segment",
            segment_limit=CHUNK,
            outer_tool="run_python",
            turn_budget="api_calls" if options.api_turn_budget else "robot_calls",
        )
        if prompt is None:
            prompt = CURRENT_PROMPT
        if prompt not in PROMPT_VERSIONS:
            raise ValueError("Unknown segment prompt version")
        if prompt != CURRENT_PROMPT and options != Options():
            raise ValueError("Segment ablations require " + CURRENT_PROMPT)
        cfg.update(segment_prompt=prompt, segment_options=options.record())
    elif prompt is not None or options != Options():
        raise ValueError("Segment options require --agent-mode segment")
    elif any(action_options.values()):
        cfg.update(agent_mode="action", action_options=action_options)
    return cfg


def command(args, cfg, task):
    logs = args.output / "logs"
    kit = (
        "--/structuredLog/enable=false --/plugins/carb.tasking.plugin/threadCount=6 "
        "--/renderer/multiGpu/enabled=false --/log/file=" + str(logs / f"kit-{task}.log")
    )
    if cfg.get("history_policy") == "full" or cfg.get("agent_mode") == "segment":
        if os.environ.get("KIT_ROOT"):
            kit += " --portable-root " + os.environ["KIT_ROOT"]
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            driver = ""
        version = re.match(r"535[.](\d+)[.]", driver)
        if version and int(version[1]) >= 256:
            kit += " --/rtx/verifyDriverVersion/enabled=false"
    extra_kit = os.environ.get("GO2_EXTRA_KIT_ARGS", "").strip()
    if extra_kit:
        kit += " " + extra_kit
    device = os.environ.get("GO2_DEVICE", "cpu").strip() or "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("GO2_DEVICE must be 'cpu' or 'cuda'.")
    cmd = [
        sys.executable,
        "-u",
        str(CODE / "craftbench_eval_episode.py"),
        "--root",
        str(args.root),
        "--task",
        task,
        "--task-specs",
        str(cfg.get("task_specs") or default_catalog()),
        "--output",
        str(args.output / "episodes" / task),
        "--agent-interface",
        "sdk2",
        "--base-url",
        cfg["base_url"],
        "--model",
        cfg["model"],
        "--headless",
        "--device",
        device,
        "--max-steps",
        str(cfg["steps"]),
        "--context-window",
        str(cfg["context_window"]),
        "--timeout-s",
        str(cfg["timeout_s"]),
        "--kit_args",
        kit,
        "--" + cfg["provider"].replace("_", "-"),
        "--sdk2-queries",
        args.sdk2_queries,
        "--sdk2-exclude",
        args.sdk2_exclude,
    ]
    if args.sdk2_no_posture:
        cmd.append("--sdk2-no-posture")
    if args.harness == "codex":
        cmd.extend(["--codex-bin", args.codex_bin])
    return cmd


def launch(args, cfg, task):
    family = MODELS[args.model][0]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {*KEYS.values(), "GO2_CODEX_API_KEY", "OPENAI_API_KEY"}
    }
    if family in KEYS:
        env[KEYS[family]] = os.environ[KEYS[family]]
    logs = args.output / "logs"
    env["GO2_AGENT_MODE"] = cfg.get("agent_mode", "action")
    env["GO2_VISUAL_MODE"] = cfg.get("visual_mode", "automatic")
    env["GO2_HISTORY_POLICY"] = cfg["history_policy"]
    env["GO2_QA_PROTOCOL"] = cfg.get("qa_protocol", OPEN_PROTOCOL)
    env["GO2_SEGMENT_PROMPT"] = cfg.get("segment_prompt", DEFAULT_PROMPT)
    env["GO2_SEGMENT_OPTIONS"] = json.dumps(cfg.get("segment_options", Options().record()))
    env["GO2_ACTION_OPTIONS"] = json.dumps(
        cfg.get("action_options", {"bev_map": False, "hires_zoom": False})
    )
    env.update(
        GO2_REACT_TICK_LOG=str(logs / f"ticks-{task}.log"),
        PYTHONUTF8="1",
        GO2_BAILIAN_KEEPALIVE="1" if family == "bailian" else "0",
        GO2_VERIFIED_REPLAY="1" if cfg["verified_replay"] else "0",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PXR_WORK_THREAD_LIMIT="3",
        OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA="1",
    )
    icd = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    if Path(icd).is_file():
        env.setdefault("VK_ICD_FILENAMES", icd)
    with (logs / (task + ".log")).open("xb") as out:
        return subprocess.Popen(
            command(args, cfg, task),
            cwd=CODE,
            env=env,
            start_new_session=True,
            stdout=out,
            stderr=subprocess.STDOUT,
        )


def finish(folder: Path, rc: int):
    row = dict(status="incomplete", returncode=rc)
    try:
        result = json.loads((folder / "result.json").read_text())
        status = result["agent_status"]
        row.update(reason=result["terminal_reason"], steps=result["agent_steps"])
        if result.get("agent_mode") == "segment":
            report = json.loads((folder / "agent_result.json").read_text())
            if status == "provider_error":
                from segment_audit import verified_refusal

                if rc not in (0, 1, 2) or not verified_refusal(folder):
                    return row
                row["reason"] = "provider_refused"
            elif (
                rc not in (0, 2)
                or type(result["passed"]) is not bool
                or (rc == 2 and result["passed"])
                or status in {"runner_error", "spawn_settle_failed"}
                or report["status"] != status
                or result["agent_steps"] != report["api_steps"]
                or report["api_steps"] != report["robot_tool_calls"] + report["non_robot_steps"]
                or not 1
                <= report["api_steps"]
                <= (
                    result["agent_step_cap"] * report.get("segment_limit", 8)
                    if report.get("turn_budget") == "api_calls"
                    else result["agent_step_cap"]
                )
            ):
                return row
            row.update(
                status="passed" if result["passed"] else "failed",
                segments=report["segments"],
                robot_calls=report["robot_tool_calls"],
                segment_errors=report["segment_errors"],
                robot_errors=report["robot_tool_errors"],
            )
        elif status == "provider_error" and rc in (0, 1, 2) and result["passed"] is False:
            data = json.loads((folder / "agent_result.json").read_text())
            if "repetitive tool calls detected" in data.get("provider_error", "").lower():
                row.update(status="failed", reason="provider_refused")
        elif (
            rc in (0, 2)
            and type(result["passed"]) is bool
            and not (rc == 2 and result["passed"])
            and status not in {"provider_error", "runner_error", "spawn_settle_failed"}
        ):
            report = json.loads((folder / "agent_result.json").read_text())
            if report.get("status") == status and result["agent_steps"] == report.get("api_steps"):
                row["status"] = "passed" if result["passed"] else "failed"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return row


def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass


def run(args, cfg):
    preflight_bailian(args.model)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / "episodes").mkdir()
    (args.output / "logs").mkdir()
    dump(args.output / "deployment.json", cfg)
    todo, live, results = list(cfg["ids"]), {}, {}
    try:
        while live or todo:
            while todo and len(live) < cfg["concurrency"]:
                task = todo.pop(0)
                live[task] = launch(args, cfg, task), time.monotonic()
                print("start", task, flush=True)
            for task, (proc, started) in list(live.items()):
                if proc.poll() is None:
                    if time.monotonic() - started < args.watchdog_s:
                        continue
                    stop(proc)
                row = finish(args.output / "episodes" / task, proc.returncode)
                results[task] = row
                del live[task]
                print(task, row, flush=True)
                dump(args.output / "summary.json", results)
            if live:
                time.sleep(0.5)
    finally:
        for proc, _ in live.values():
            stop(proc)
    counts = {k: sum(r["status"] == k for r in results.values()) for k in ("passed", "failed", "incomplete")}
    print(counts)
    return int(bool(counts["incomplete"]))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent-mode",
        choices=("action", "segment"),
        default="action",
        help="Use one SDK tool per turn (Action-as-Policy) or a bounded Python segment (Code-as-Policy).",
    )
    parser.add_argument(
        "--visual-mode",
        choices=("automatic", "on-demand"),
        default="automatic",
        help=(
            "Return the latest first-person frame after every motion and hide camera-read "
            "tools from the model (default: automatic)."
        ),
    )
    parser.add_argument(
        "--segment-prompt",
        choices=PROMPT_VERSIONS,
        help="Segment prompt variant. Defaults to explicit-v3 with a strict code format.",
    )
    for flag, message in (
        ("display", "Allow one display(array) preview per snippet."),
        ("reuse-functions", "Reuse model-defined Python functions within an episode."),
        ("closed-loop-prompt", "Add guidance on feedback-based control to the prompt."),
        ("submit-guard", "Block blind post-motion or malformed submissions before they consume the single submission."),
        ("bev-map", "Append a 2D odometry+LiDAR BEV minimap per snippet (keeping only the latest BEV in model context)."),
        ("hires-zoom", "Enable autonomous 4x high-resolution region zoom(x0, y0, x1, y1) inside snippets."),
        ("api-turn-budget", "Count the 100-unit budget in LLM API turns instead of individual robot calls."),
    ):
        parser.add_argument(
            "--segment-" + flag,
            action=argparse.BooleanOptionalAction,
            default=False,
            help=message + " Off by default.",
        )
    parser.add_argument(
        "--segment-max-fpv-views",
        type=int,
        choices=MAX_FPV_VIEWS_CHOICES,
        default=DEFAULT_MAX_FPV_VIEWS,
        help="Maximum number of first-person camera images returned per snippet (1-4, default 1).",
    )
    for flag, message in (
        ("bev-map", "Append a 2D odometry+LiDAR BEV minimap in action mode (keeping only the latest BEV in model context)."),
        ("hires-zoom", "Enable autonomous 4x high-resolution region Zoom(x0, y0, x1, y1) tool in action mode."),
    ):
        parser.add_argument(
            "--action-" + flag,
            action=argparse.BooleanOptionalAction,
            default=False,
            help=message + " Off by default.",
        )
    parser.add_argument("--harness", choices=("react", "codex"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--base-url", help="Optional Responses API base URL override for the selected model.")
    parser.add_argument(
        "--task",
        default="all",
        help="Task IDs from the selected catalog, comma-separated, 'all' (108 tasks), or 'subset' with --subset-seed.",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        choices=(42, 123, 2026),
        help="Run one of the three balanced 50-task ablation subsets (10 tasks per family across all 12 scenes).",
    )
    parser.add_argument(
        "--task-specs",
        type=Path,
        help="Task catalog JSON. Defaults to code/data/task-specs.json (108 tasks).",
    )
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--root", type=Path, default=os.getenv("GO2_ROOT"))
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--watchdog-s", type=int, default=21600, help="wall time cap per process")
    parser.add_argument("--sdk2-queries", default="all")
    parser.add_argument("--sdk2-exclude", default="")
    parser.add_argument("--sdk2-no-posture", action="store_true")
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    try:
        if args.watchdog_s <= 0 or re.search(r"\s", str(args.output)):
            parser.error("Use a positive watchdog and an output path without spaces (Kit).")
        cfg = plan(args)
        if args.dry_run:
            print(json.dumps(cfg, indent=2))
            return 0
        if not args.root or not (args.root.expanduser() / "craftbench").is_dir():
            parser.error("Set GO2_ROOT or --root to the prepared asset root.")
        args.root = args.root.expanduser().resolve()
        key = KEYS.get(MODELS[args.model][0])
        if key and not os.getenv(key):
            parser.error("Missing " + key)
        if args.harness == "codex":
            exe = shutil.which(args.codex_bin)
            if not exe:
                parser.error("Codex CLI not found. See README.md.")
            args.codex_bin = str(Path(exe).absolute())
            version = subprocess.check_output([args.codex_bin, "--version"], text=True, timeout=10)
            if version.split()[-1:] != [CLI]:
                parser.error("Use Codex CLI " + CLI)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        return run(args, cfg)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
