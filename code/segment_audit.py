"""Read-only cross-check of run_go2 segment episodes. Never import or run saved Python.

Only the public SDK dispatch and private grading rules are replayed. The audit
assumes the saved inner calls, camera pixels and physics samples are genuine.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import io
import itertools
import json
import math
import re
import zlib
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

from codex_tool_trace import ToolTrace
from craftbench_acceptance import Judge
from craftbench_eval_specs import default_catalog, load_eval_spec
from craftbench_prompts import task_instructions
from go2_directional import DirectionalSDK2
from go2_react import _exchange
from go2_react_tools import assistant_history, public_call, Go2Tools, _public_reply, dispatch_tools, public_tools
from go2_sdk2 import CAMERA, Go2SDK2, validate
from pole_codex_agent import _tool_result
from segment_prompts import DEFAULT_PROMPT, PROMPT_VERSIONS, _task
from segment_protocol import CURRENT_PROMPT, Options
from segment_tools import CHUNK, RUN, SegmentTools, _compact, _json, python_feedback, run_catalog
from wire_inputs import request_stamp

INCOMPLETE = {"runner_error", "provider_error", "spawn_settle_failed"}
_AUDIT_ERRORS = (ArithmeticError, AttributeError, BadZipFile, EOFError, LookupError,
                 OSError, RuntimeError, StopIteration, TypeError, ValueError, csv.Error, zlib.error)
_HISTORY_ERROR = {
    "code": "InvalidParameter",
    "message": (
        "<400> InternalError.Algo.InvalidParameter: Repetitive tool calls detected in the "
        "conversation history. The same tool call with identical name and arguments has been "
        "repeated across multiple consecutive rounds. Please modify your request or adjust the "
        "tool call arguments to avoid infinite loops."
    ),
}
_TASK_ID = re.compile(
    r"(?:(?:Path|Order|Search|QA)-(?:0[1-9]|1[0-9]|2[0-4])|Inspection-(?:0[1-9]|1[0-2]))"
)


def check(test, label):
    if not test:
        raise ValueError(label)


def fields(row, label, **expected):
    for key, value in expected.items():
        check(key in row and row[key] == value, f"{label}.{key}")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as file:
        return list(map(json.loads, file))


def _catalog_shapes(catalog):
    """Return the stable public part of a tool catalog.

    Tool prose has changed as the SDK gained optional sensors.  An episode
    remains auditable when its recorded catalog has the same callable names
    and JSON schemas, even if a later build has improved the descriptions or
    exposes additional tools.  Descriptions are model-facing evidence, but
    they are not execution semantics.
    """
    if not isinstance(catalog, list):
        raise ValueError("tool catalog must be a list")
    shapes = {}
    for item in catalog:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("malformed tool catalog")
        schema = item.get("inputSchema", item.get("parameters"))
        if not isinstance(schema, dict):
            raise ValueError("missing tool schema")
        name = item["name"]
        if name in shapes:
            raise ValueError("duplicate tool catalog entry")
        shapes[name] = schema
    return shapes


def _catalog_compatible(recorded, current, label):
    """Check a recorded catalog as a backward-compatible subset.

    Older SDK2 manifests do not contain newer optional camera geometry tools.
    They must still be replayed with their original visible tool set.  Every
    old entry is checked against the current implementation by name and
    schema, while current-only entries are allowed.
    """
    try:
        recorded_shapes = _catalog_shapes(recorded)
        current_shapes = _catalog_shapes(current)
    except ValueError:
        raise
    for name, schema in recorded_shapes.items():
        check(name in current_shapes and current_shapes[name] == schema, f"{label}.{name}")


def _old_prompt_shape(prompt, prompt_version):
    """Keep version checks for legacy prompts without freezing their prose hash.

    v1 and explicit-v2 archives predate the camera/tool options.  Their
    wording legitimately differs from today's generated prompt, but the two
    versions have distinct history instructions that detect a mismatched
    recorded version.  Current explicit-v3 prompts remain byte-for-byte
    checked below.
    """
    if prompt_version == "explicit-v2":
        check("all SDK replies and their original images in call order" in prompt,
              "task_prompt.txt")
    elif prompt_version == DEFAULT_PROMPT:
        check("all SDK replies and their original images in call order" not in prompt,
              "task_prompt.txt")


def refusal_candidate(folder, result):
    """Recognize a final, unanswered Bailian request. Never score it without a full prefix audit."""
    if (result.get("agent_status") != "provider_error" or result.get("agent_mode") != "segment"
            or result.get("terminal_reason") != "provider_error" or result.get("passed") is not False
            or result.get("physical_outcome_passed") is not False):
        return None
    try:
        agent = read(folder / "agent_result.json")
        backend = agent["backend"]
        max_api_steps = (
            agent["step_cap"] * agent.get("segment_limit", CHUNK)
            if agent.get("turn_budget") == "api_calls"
            else agent["step_cap"]
        )
        if (backend not in ("react", "codex") or agent["provider"] != "bailian_" + backend
                or agent["status"] != "provider_error" or agent.get("history_policy") != "full"
                or agent.get("provider_retryable") or not 0 < agent["api_steps"] < max_api_steps):
            return None
        # ReAct saves HTTP errors separately. Codex saves response.failed as the
        # final model response, with no MCP invocation. Neither consumes a step.
        n = agent["model_responses"] + int(backend == "react")
        if not (1 < n <= agent["step_cap"] and 0 <= agent["replayed_responses"] < n
                and agent["live_http_requests"] == n - agent["replayed_responses"]):
            return None
        if backend == "react":
            record = rows(folder / "raw_provider_responses.jsonl")[-1]
            fields(record, "refusal", turn=n, stream=False, http_status=400, redacted=False)
            fields(agent, "refusal", provider_http_status=400, provider_requests=n, provider_responses=n)
            obj = record["response"]
            if (not isinstance(obj.get("request_id"), str) or not obj["request_id"]
                    or obj != dict(_HISTORY_ERROR, request_id=obj["request_id"])):
                return None
            evidence = [record]
        else:
            # No partial text, argument delta, completed call or second attempt
            # may occur between response.created and the final rejection.
            last = rows(folder / "model_responses.jsonl")[-1]
            fields(last, "refusal", turn=n, status="failed", error=_HISTORY_ERROR, output=[], usage=None)
            events = rows(folder / "raw_response_events.jsonl")
            evidence = events[last["event_start"] - 1:]
            kinds = [item["type"] for item in evidence]
            if (kinds not in (["response.created", "response.in_progress", "response.failed"],
                              ["response.created", "response.failed"])
                    or last["event_end"] != len(events) or not last["response_id"]):
                return None
            for item in evidence:
                fields(item["response"], "refusal", id=last["response_id"], model=agent["model"], output=[])
            fields(evidence[-1]["response"], "refusal", status="failed", error=_HISTORY_ERROR)
        return dict(
            reason="provider_refused", decision="score_refusal_as_failure", task=folder.name,
            step=agent["api_steps"], rejected_request=n,
            raw_result_sha256=sha256((folder / "result.json").read_bytes()).hexdigest(),
            rejection_sha256=sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        )
    except _AUDIT_ERRORS:
        return None


def verified_refusal(folder):
    """Used by the launcher only for a provider error. Unproven failures remain incomplete."""
    try:
        deployment = folder.parent.parent / "deployment.json"
        row = audit_episode(folder, read(deployment) if deployment.is_file() else None)
        return row.get("adjudication")
    except _AUDIT_ERRORS:
        return None


def jpeg(path):
    data = path.read_bytes()
    check(data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"), path.name)
    return data


def score(folder, result, judge):
    """Replay every policy tick, including settling and fall detection."""
    dt = result["physics_clock"]["policy_dt_s"]
    check(dt == 0.02, "policy clock")
    points = []
    inspection = judge.legacy_inspection
    views = iter(result["acceptance"].get("anomaly_visibility" if inspection else "frames", []))
    view = next(views, None)
    with (folder / "trajectory.csv").open() as file:
        for i, row in enumerate(csv.DictReader(file)):
            t, x, y, gravity = (float(row[k]) for k in ("time_s", "x_m", "y_m", "gravity_z"))
            check(not judge.finished and t == round(i * dt, 6), f"trajectory tick {i}")
            points.append((x, y))
            judge.tick(t, x, y, gravity, dt if i else 0)
            if view and view["time_s"] == t:
                if inspection:
                    pixels = view["anomaly_pixels"]
                    check(isinstance(pixels, dict)
                          and set(pixels) == {item["id"] for item in judge.rule["anomalies"]}
                          and all(type(count) is int and 0 <= count <= 384 * 256 for count in pixels.values()),
                          "inspection instance counts")
                    judge.view(t, x, y, 0, pixels)
                    check(judge.anomaly_visibility[-1] == view, "inspection view")
                else:
                    judge.view(t, x, y, view["target_pixels"])
                view = next(views, None)
    check(
        points and not view and t == result["sim_time_s"],
        "trajectory duration or scored camera views",
    )
    distance = sum(math.dist(a, b) for a, b in itertools.pairwise(points))
    check(
        math.isclose(distance, result["distance_travelled_m"], abs_tol=1e-7),
        "distance travelled",
    )
    return points


class RecordedRobot(Go2Tools):
    """Reuse the frame binder and submission validators with in-memory receipts."""

    def __init__(self, folder, result, agent, spec):
        self.folder = folder
        self.result = result
        self.judge = Judge(spec.acceptance, qa_protocol=result.get("acceptance", {}).get("qa_protocol", "open-v1"))
        self.points = score(folder, result, self.judge)
        self.ledger = rows(folder / "agent_transcript.jsonl")
        q = folder / "sdk2_queries.jsonl"
        self.queries = rows(q) if q.exists() else []
        manifest = read(folder / "sdk2_manifest.json")
        # The current SDK2 catalog is the same service surface used by the
        # archived runs. Recreate it from the recorded episode settings
        # without rewriting query groups, fields, history, or exclusions.
        # Reconstructing ``queries`` from the expanded manifest is unsafe:
        # fields such as ``imu`` implicitly enable GetLowState and an exclude
        # such as ``history`` changes the retention window.
        native = Go2SDK2(None, None, result["sdk2_settings"], reader=object())
        native_manifest = native.manifest()
        check(
            {key: manifest.get(key) for key in native_manifest} == native_manifest,
            "SDK2 manifest",
        )
        if "visual_mode" in manifest:
            check(manifest["visual_mode"] == agent.get("visual_mode", "on-demand"),
                  "SDK2 manifest visual_mode")
        # Native validation, posture transitions and directional conversion still run.
        # No simulator is constructed. The two sinks consume logged feedback only.
        native.ep = SimpleNamespace(execute=self.move, after_action=lambda outcome: outcome)
        native.posture.execute = self.posture
        limit = agent["step_cap"]
        self.now = 0.48
        self.times = []
        stats = {
            "step_cap": limit,
            "agent_mode": "segment",
            "turn_budget": agent.get("turn_budget", "robot_calls"),
            "visual_mode": agent.get("visual_mode", "on-demand"),
            "provider": agent["provider"],
            "raw_tool_calls": 0,
            "tool_calls": 0,
            "no_call_turns": 0,
            "unsupported_calls": 0,
            "argument_parse_errors": 0,
            "invalid_number_errors": 0,
        }
        super().__init__(
            DirectionalSDK2(native),
            None,
            stats,
            task_instructions(spec, limit, sdk2=True, tool_steps=True),
            self.judge.answer if spec.task in {"qa", "inspection"} else None,
            self.photo if spec.task == "search" else None,
            spec.acceptance.get("single_submission", False),
        )
        self._transcript = io.StringIO()
        self._observe()

    def _observe(self):
        self.frame = self.report["api_steps"]
        self._camera = f"agent_step_{self.frame + 1:02d}.jpg"
        self._jpeg = jpeg(self.folder / self._camera)
        self._observation = {"frame_id": self.frame, "sensors": {"time_s": self.now}}
        self.report["camera_steps"] += 1
        self.times.append(self.now)

    def move(self, command):
        return self.outcome([command.vx, command.vy, command.yaw_rate], command.duration_s)

    def posture(self, name, args):
        posture = self.sdk2.native.posture
        posture.mode = posture._request(name, args)
        return self.outcome([0, 0, 0])

    def outcome(self, velocity, duration=None):
        step = self.report["api_steps"]
        feedback = self.ledger[step - 1]["feedback"]
        fields(feedback, f"SDK motion {step}", applied_velocity_command=velocity)
        elapsed = feedback["elapsed_sim_s"]
        ticks = round(elapsed / 0.02)
        check(ticks > 0 and round(ticks * 0.02, 6) == elapsed, f"elapsed time {step}")
        self.now = round(self.now + elapsed, 6)
        terminal = self.now == self.result["sim_time_s"] and self.judge.finished
        if duration is not None:
            expected = max(1, round(duration / 0.02))
            check(ticks == expected or terminal and ticks < expected, f"duration {step}")
        return {"feedback": feedback, "finished": terminal}

    def photo(self, frame_id, camera):
        import numpy as np

        with np.load(self.folder / f"submission_{frame_id:03d}.npz", allow_pickle=False) as sample:
            return self.judge.submit_photo(
                frame_id,
                camera,
                (json.loads(str(sample["info"])), sample["mask"], self._jpeg),
            )

    def _query(self, name, bound):
        # Do not use the live SDK query writer. Bind its recorded reply to this step.
        stats = self.report
        index = stats["sdk2_queries"] + 1
        q = self.queries[index - 1]
        fields(
            q,
            f"query {index}",
            query=index,
            after_step=stats["api_steps"],
            frame_id=self.frame,
            name=name,
            args=bound,
        )
        error = "error" in q
        image = None
        if error:
            check("camera" not in q and "result" not in q, f"failed query {index}")
            data = {"error": q["error"], "frame_id": self.frame}
        else:
            validate(self.sdk2.schemas[name], bound)
            data = q["result"]
            check(("camera" in q) == (name in CAMERA), f"query image {index}")
            if name in CAMERA:
                fields(q, "query", camera=f"sdk2_query_{index:04d}.jpg")
                image = jpeg(self.folder / q["camera"])
                if data["time_s"] == self.now:
                    check(image == self._jpeg, f"query view {index}")
            start = max(self.now - self.sdk2.native.window, bound.get("start_time_s", 0))
            end = bound.get("time_s", self.now)
            times = [v["time_s"] for v in data.get("samples", [data]) if "time_s" in v]
            check(
                end <= self.now + 1e-6
                and end >= start - 1e-6
                and all(start - 1e-6 <= t <= end + 1e-6 for t in times)
                and times == sorted(set(times))
                and len(times) <= bound.get("max_samples", 4 if "start_time_s" in bound else 1),
                f"history window {index}",
            )
        stats["sdk2_queries"] = index
        stats["api_steps"] += 1
        stats["invalid_actions"] += int(error)
        self._write({"step": stats["api_steps"], "frame_id": self.frame, "tool": name, "query": index})
        self._finish()
        # SDK logs keep the private frame_id (also present in lidar payloads).
        # Apply the exact public projection used by the live query path.
        return _public_reply(_tool_result(data, image, error=error), **self._budget())

    def finish(self):
        stats = self.report
        check(
            [json.loads(row) for row in self._transcript.getvalue().splitlines()] == self.ledger,
            "agent_transcript.jsonl",
        )
        check(stats["sdk2_queries"] == len(self.queries), "sdk2_queries count")
        check(
            self.status and self.now == self.result["sim_time_s"],
            "episode status or clock",
        )
        stats["executed_sim_s"] = round(stats["executed_sim_s"], 6)
        judge = self.judge
        if "invalid_submission" in stats:
            judge.reject_invalid_submission(stats["invalid_submission"])
        if judge.family == "search" or judge.legacy_inspection:
            views = judge.views if judge.family == "search" else judge.anomaly_visibility
            check(
                [v["time_s"] for v in views]
                == self.times[: len(self.times) - int(judge.failure == "fallen")],
                f"{judge.family} camera times",
            )
        fields(
            self.result,
            "result",
            acceptance=judge.report(self.points),
            qa=judge.answers[0] if judge.answers else None,
            goals_visited=len(judge.visits),
            goal_count=len(judge.zones),
            physical_outcome_passed=judge.passed,
            passed=judge.passed,
            agent_status=self.status,
            failure=None if judge.passed else judge.failure or self.status,
            terminal_reason="success" if judge.passed else judge.failure or self.status,
            sdk2_query_count=stats["sdk2_queries"],
            agent_step_cap=self.limit,
            agent_steps=stats["api_steps"],
            **{
                k: stats[k]
                for k in (
                    "agent_mode",
                    "segments",
                    "segment_errors",
                    "robot_tool_calls",
                    "robot_tool_errors",
                    "non_robot_steps",
                )
            },
        )


class RecordedTurns:
    """dispatch_tools calls these two methods. Code is compared as bytes only."""

    chunk = CHUNK

    def __init__(self, base, prompt_version, options=Options()):
        self.base = base
        self.report = base.report
        self.folder = base.folder
        self.segment = SegmentTools(base, prompt_version=prompt_version, options=options)
        self.rows = rows(self.folder / "segments.jsonl")
        self.pos = 0
        self.images = []
        self.bev_turn_digest = []
        self._last_bev_digest = None
        self.exchanges = []
        self.assistant = []
        expected_outer = run_catalog(hires_zoom=options.hires_zoom)
        recorded_catalog = read(self.folder / "segment_catalog.json")
        check(isinstance(recorded_catalog, dict), "segment_catalog.json")
        _catalog_compatible(recorded_catalog.get("outer", []), [expected_outer],
                            "segment_catalog.outer")
        _catalog_compatible(recorded_catalog.get("robot", []), base.catalog,
                            "segment_catalog.robot")
        self.prompt = (self.folder / "task_prompt.txt").read_text().removesuffix("\n")
        # The 8-step pilot predates the explicit list of preloaded libraries.
        expected = self.segment.instructions
        pilot = re.sub(
            r"NumPy \(np\), OpenCV .*?never dump an image\.",
            "np, cv2 and math are ready. No files, network or model calls.",
            expected,
        )
        if prompt_version == CURRENT_PROMPT:
            check(self.prompt == expected, "task_prompt.txt")
        else:
            # v1 and explicit-v2 predate optional SDK2 tools and visual
            # options.  Their surrounding prose is allowed to drift, while
            # the task itself and version-specific history wording stay bound
            # to the recorded episode.
            task_text = _task(base.description)
            check(task_text in self.prompt, "task_prompt.txt")
            _old_prompt_shape(self.prompt, prompt_version)

    @property
    def frame(self):
        return self.base.frame

    @property
    def status(self):
        return self.base.status

    def consume(self, kind):
        check(not self.status and self.pos < len(self.rows), "extra model decision")
        row = self.rows[self.pos]
        self.pos += 1
        fields(
            row,
            f"segment row {self.pos}",
            kind=kind,
            start_step=self.report["api_steps"],
        )
        return row

    def end(self, row):
        fields(
            row,
            f"segment row {self.pos}",
            end_step=self.report["api_steps"],
            end_frame=self.frame,
            status=self.status,
        )

    def invalid(self, message):
        self.segment.begin_receipt()
        self._last_bev_digest = None
        row = self.consume("invalid_response")
        fields(row, "invalid response", error=message)
        self.base.invalid(message)
        self.report["non_robot_steps"] += 1
        self.base._turns_used += 1
        if self.segment.options.api_turn_budget and self.status is None and self.base._turns_used >= self.base.limit:
            self.base._finish("step_limit")
        self.end(row)
        return {
            "error": message,
            "instruction": "Use exactly one run_python call with Python code.",
        }

    def call(self, name, args, *, transport="tool"):
        if set(args) != {"code"} or not isinstance(args["code"], str):
            return self.invalid("run_python requires exactly one string argument named code.")
        self.segment.begin_receipt()
        self._last_bev_digest = None
        row = self.consume("python")
        check(row.get("transport", "tool") == transport, "segment transport")
        check(row["ok"] or row["state"] == self.segment.state, "state after failed segment")
        stats = self.report
        stats["segments"] += 1
        n = stats["segments"]
        file = f"segment_{n:03d}.py"
        fields(row, file, segment=n, start_frame=self.frame, source=file)
        check(
            (self.folder / file).read_bytes() == args["code"].encode("utf8", "backslashreplace"),
            file,
        )
        check(
            type(row["state"]) == dict
            and len(_json(row["state"])) <= 8192
            and len(row["stdout"].encode("utf8")) <= 4095
            and type(row["ok"]) is bool
            and row["ok"] == (row["error"] is None),
            f"state or error {n}",
        )
        self.segment.state = row["state"]
        stats["segment_errors"] += int(not row["ok"])
        calls = row["calls"]
        previews = []
        for c in calls:
            step = stats["api_steps"] + 1
            check(
                not self.status and step - row["start_step"] <= CHUNK,
                f"call after boundary at step {step}",
            )
            fields(c, f"call {step}", step=step, frame_before=self.frame)
            prev_frame = self.frame
            reads = stats["sdk2_queries"]
            receipt = self.segment._dispatch(c["tool"], c["args"], c["kwargs"])
            self.segment.capture(
                receipt,
                is_query=stats["sdk2_queries"] > reads,
                action=self.frame != prev_frame,
            )
            data = python_feedback(json.loads(receipt["content"][0]["text"]))
            error = (
                receipt["isError"]
                or "error" in data
                or bool((data.get("execution_feedback") or {}).get("invalid_action"))
            )
            fields(
                c,
                f"call {step}",
                frame_after=self.frame,
                reply=data,
                error=error,
                images=len(receipt["content"]) - 1,
            )
            stats["robot_tool_calls"] += 1
            stats["robot_tool_errors"] += int(error)
            previews.append(
                {"step": step, "tool": c["tool"], "ok": not error,
                 "result": data if self.segment.per_call else _compact(data, 1024),
                 **({"images": c["images"]} if self.segment.per_call else {})}
            )
        self.segment.trim_fpv_images()
        display_file = row.get("display_image")
        if display_file is not None:
            check(
                self.segment.options.display
                and row["ok"]
                and display_file == f"segment_{n:03d}_display.jpg"
                and (self.folder / display_file).is_file(),
                f"display image {n}",
            )
            blob = (self.folder / display_file).read_bytes()
            self.segment._images.append(
                dict(type="image", data=base64.b64encode(blob).decode("ascii"), mimeType="image/jpeg")
            )
            self.segment.receipt_files.append(display_file)
        zoom_file = row.get("zoom_image")
        zoom_box = row.get("zoom_box")
        if zoom_file is not None or zoom_box is not None:
            check(
                self.segment.options.hires_zoom
                and row["ok"]
                and zoom_file == f"segment_{n:03d}_zoom.jpg"
                and (self.folder / zoom_file).is_file()
                and isinstance(zoom_box, list)
                and len(zoom_box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in zoom_box),
                f"zoom image {n}",
            )
            blob = (self.folder / zoom_file).read_bytes()
            self.segment._images.append(
                dict(type="image", data=base64.b64encode(blob).decode("ascii"), mimeType="image/jpeg")
            )
            self.segment.receipt_files.append(zoom_file)
        bev_file = row.get("bev_map_image")
        if self.segment.options.bev_map or bev_file is not None:
            check(
                self.segment.options.bev_map
                and bev_file == f"segment_{n:03d}_bev.jpg"
                and (self.folder / bev_file).is_file(),
                f"bev image {n}",
            )
            blob = (self.folder / bev_file).read_bytes()
            bev_item = dict(type="image", data=base64.b64encode(blob).decode("ascii"), mimeType="image/jpeg")
            if isinstance(row.get("image_order"), list) and row["image_order"][:1] == ["bev_minimap"]:
                self.segment._images.insert(0, bev_item)
                self.segment.receipt_files.insert(0, bev_file)
            else:
                self.segment._images.append(bev_item)
                self.segment.receipt_files.append(bev_file)
            self._last_bev_digest = sha256(blob).hexdigest()
        if self.segment.options.reuse_functions:
            saved = row.get("saved_functions")
            check(
                isinstance(saved, list)
                and all(isinstance(k, str) and k.isidentifier() for k in saved)
                and saved == sorted(set(saved)),
                f"saved_functions {n}",
            )
        if not calls:
            stats["non_robot_steps"] += 1
            if row["ok"]:
                stats["api_steps"] += 1
                self.base._write(
                    {
                        "step": stats["api_steps"],
                        "frame_id": self.frame,
                        "segment": n,
                        "computation_only": True,
                    }
                )
                self.base._finish()
            else:
                self.base.invalid(row["error"])
        self.base._turns_used += 1
        if self.segment.options.api_turn_budget and self.status is None and self.base._turns_used >= self.base.limit:
            self.base._finish("step_limit")
        self.end(row)
        extra = {
            "steps_used": max(1, len(calls)),
            "calls": previews,
            "stdout": row["stdout"],
            "segment_limit_reached": len(calls) == CHUNK,
        }
        if display_file is not None:
            extra["display_image"] = display_file
        if zoom_file is not None:
            extra["zoom_image"] = zoom_file
            extra["zoom_box"] = zoom_box
        if bev_file is not None:
            extra["bev_map_image"] = bev_file
            if "bev_summary" in row:
                extra["bev_summary"] = row["bev_summary"]
            if "image_order" in row:
                extra["image_order"] = row["image_order"]
        if "zoom_warning" in row:
            extra["zoom_warning"] = row["zoom_warning"]
        if "compute_warning" in row:
            extra["compute_warning"] = row["compute_warning"]
        if "budget_warning" in row:
            extra["budget_warning"] = row["budget_warning"]
        if self.segment.options.reuse_functions:
            extra["saved_functions"] = row["saved_functions"]
        if not row["ok"]:
            extra["error"] = row["error"]
        return extra


def model_responses(folder, agent, refusal=None):
    saved = rows(folder / "model_responses.jsonl")
    check(saved and len(saved) == agent["model_responses"], "model response count")
    if agent["backend"] == "codex":
        # Feed the provider event decoder only memory buffers. Never open its on-disk log writers.
        trace = ToolTrace(folder, "", {})
        trace._defer_calls = True
        trace.events, trace.responses, trace.calls = (
            io.StringIO(),
            io.StringIO(),
            io.StringIO(),
        )
        chunks = {}
        with (folder / "raw_response_events.jsonl").open() as file:
            for line in file:
                event = trace._response_event(line.strip(), None)
                kind = event["type"]
                if kind.startswith(("response.function_call_arguments.", "response.output_text.")):
                    key = (event.get("item_id", event.get("output_index")), event.get("content_index", 0))
                    if kind.endswith(".delta"):
                        chunks.setdefault(key, []).append(event["delta"])
                    elif kind.endswith(".done") and key in chunks:
                        check(
                            "".join(chunks.pop(key)) == event.get("arguments", event.get("text")),
                            "Codex stream delta mismatch",
                        )
                if kind == "response.completed":
                    chunks.clear()
        check(
            not trace.current and agent["response_events"] == trace.report["response_events"],
            "Codex events",
        )
        fields(agent, "Codex", mcp_receipts=len(saved) - int(bool(refusal)))
        reconstructed = [json.loads(x) for x in trace.responses.getvalue().splitlines()]
        check(
            reconstructed == [dict(r, started=None) for r in saved],
            "raw_response_events.jsonl",
        )
        if refusal:
            rejected = saved.pop()
            check(all(row["response_id"] != rejected["response_id"] for row in saved), "reused refusal ID")
    else:
        records = rows(folder / "raw_provider_responses.jsonl")
        check(
            len(records) == len(saved) + int(bool(refusal)) == agent["provider_responses"],
            "provider response count",
        )
        for i, r in enumerate(records[:len(saved)], 1):
            fields(r, "provider", turn=i, http_status=200, stream=False)
            reply = r["response"]
            fields(
                saved[i - 1],
                f"raw_provider_responses.jsonl {i}",
                response_id=reply["id"],
                status=reply["status"],
                usage=reply.get("usage") or {},
                output=reply["output"],
            )
    for i, row in enumerate(saved, 1):
        fields(row, "model", turn=i, status="completed")
    check(len({r["response_id"] for r in saved}) == len(saved), "duplicate model response")
    return saved


def history(items):
    """Normalize CLI and ReAct packaging without changing call arguments or results."""
    calls = []
    replies = []
    images = []
    for msg in items:
        kind = msg["type"]
        if kind == "function_call":
            calls.append((msg["call_id"], msg["name"], msg["arguments"]))
            continue
        if kind == "function_call_output":
            output = msg["output"]
            if isinstance(output, str):
                replies.append((msg["call_id"], json.loads(output)))
                continue
            parts = output
        elif kind == "message" and msg.get("role") == "user":
            parts = msg["content"]
        else:
            continue
        for part in parts:
            if part["type"] == "input_image":
                images.append(part["image_url"]["$go2_image"])
            elif part["type"] == "input_text" and part["text"].startswith("{"):
                replies.append((msg.get("call_id"), json.loads(part["text"])))
    return calls, replies, images


def check_requests(sim, agent, refusal=None):
    # Decompress once per episode, even when all 100 requests contain images.
    cache = {}

    def expand(value):
        if isinstance(value, list):
            return [expand(x) for x in value]
        if isinstance(value, dict):
            if "$go2_image" in value:
                digest = value["$go2_image"]
                if digest not in cache:
                    check(re.fullmatch("[a-f0-9]{64}", digest), "wire image reference")
                    image = (sim.folder / "wire-images" / digest).read_bytes()
                    check(sha256(image).hexdigest() == digest, "wire image digest")
                    cache[digest] = base64.b64encode(image).decode()
                return value["prefix"] + "," + cache[digest]
            return {k: expand(v) for k, v in value.items()}
        return value

    codex = agent["backend"] == "codex"
    expected = refusal["rejected_request"] if refusal else agent["model_responses"]
    current_tools = public_tools(sim.segment)
    # Keep the exact recorded wire catalog for request hashes.  Historical
    # Codex/React logs may have older descriptions or omit camera geometry,
    # while every recorded schema must remain a valid subset of today's SDK.
    if codex:
        recorded_tools = read(sim.folder / "codex_tools.json").get("tools")
    else:
        recorded_tools = read(sim.folder / "react_config.json").get("tools")
    _catalog_compatible(recorded_tools, current_tools, "wire tools")
    tools = recorded_tools
    if codex:
        fields(read(sim.folder / "codex_tools.json"), "codex_tools", tools=recorded_tools, parallel_tool_calls=False)
    else:
        fields(read(sim.folder / "react_config.json"), "react_config", tools=recorded_tools, instructions=sim.prompt)
        requests = rows(sim.folder / "react_requests.jsonl")
        check(len(requests) == expected, "react_requests count")
    n = 0
    with gzip.open(sim.folder / "requests.jsonl.gz", "rb") as log:
        for n, req in enumerate(map(json.loads, log), 1):
            body = req["body"]
            items = body["input"]
            payload = json.dumps(
                expand(body), ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            fields(req, "request", turn=n, body_sha256=sha256(payload).hexdigest())
            if refusal and n == expected:
                if codex:
                    check(agent["codex_history_request"] == request_stamp(json.loads(payload)), "refused SSE request")
                else:
                    http = rows(sim.folder / "provider_http_requests.jsonl")
                    check(len(http) == agent["live_http_requests"], "refusal HTTP ledger")
                    fields(http[-1], "refused request", turn=n, body_sha256=req["body_sha256"])
                # This digest covers the actual complete input, including all prior
                # responses, SDK feedback and images. Nothing was executed for it.
                refusal["prefix_sha256"] = req["body_sha256"]
            fields(
                body,
                "wire",
                model=agent["model"],
                tools=tools,
                parallel_tool_calls=False,
                stream=codex,
            )
            prompt = items[0]["content"][0]["text"] if codex else body["instructions"]
            check(prompt == sim.prompt, f"wire prompt {n}")
            calls, replies, images = history(items)
            if sim.segment.per_call:
                check(agent["context_trims"] == 0, "unexpected full history trim")
                span = list(range(n))
                visible = [m for m in items if m.get("type") == "message" and m.get("role") == "assistant"]
                check(visible == [m for i in span for m in sim.assistant[i]], f"wire assistant history {n}")
            else:
                check(1 <= len(images) <= n and (n == 1 or len(images) >= 2), f"wire frame count {n}")
                start = n - len(images) + 1
                check(start == 1 or agent["context_trims"] > 0, f"missing history {n}")
                span = [0, *range(start, n)]
            check(
                calls == [sim.exchanges[i][0] for i in span if sim.exchanges[i][0]],
                f"wire tool history {n}",
            )
            check(replies == [sim.exchanges[i][1] for i in span], f"wire tool results {n}")
            latest_bev = max(
                (i for i in span if sim.bev_turn_digest[i] is not None),
                default=None,
            )
            expected_images = []
            for i in span:
                turn_images = sim.images[i]
                if sim.bev_turn_digest[i] is not None and i != latest_bev:
                    if turn_images and turn_images[0] == sim.bev_turn_digest[i]:
                        expected_images.extend(turn_images[1:])
                    else:
                        check(turn_images and turn_images[-1] == sim.bev_turn_digest[i], f"bev digest {i}")
                        expected_images.extend(turn_images[:-1])
                else:
                    expected_images.extend(turn_images)
            check(images == expected_images, f"wire frames {n}")
            if not codex:
                fields(
                    requests[n - 1],
                    "react_requests",
                    turn=n,
                    history_turns=span,
                    body_sha256=req["body_sha256"],
                    body_bytes=len(payload),
                )
    check(n == expected, "wire request count")


def audit_episode(folder, deployment=None, *, catalog=None):
    folder = Path(folder)
    agent = read(folder / "agent_result.json")
    # Historical runs predate the prompt field. Never infer a version from
    # ambient runner settings or choose one by matching the recorded text.
    prompt_version = agent.setdefault("segment_prompt", DEFAULT_PROMPT)
    check(prompt_version in PROMPT_VERSIONS, "agent.segment_prompt")
    options = Options.read(agent["segment_options"]) if "segment_options" in agent else Options.legacy()
    result = read(folder / "result.json")
    refusal = refusal_candidate(folder, result)
    task_id = result["task_id"]
    if catalog is None:
        catalog = default_catalog()
    spec = load_eval_spec(catalog, task_id)
    check(
        agent["backend"] in {"codex", "react"} and (agent["status"] not in INCOMPLETE or refusal),
        "incomplete or unknown backend",
    )
    fields(
        agent,
        "agent",
        task=spec.id,
        trace_errors=0,
        agent_mode="segment",
        motion_interface="directional-v1",
    )
    check(agent.get("visual_mode", "on-demand") in {"automatic", "on-demand"},
          "agent.visual_mode")
    fields(result, "result", task=spec.task, seed=spec.seed, agent_interface="sdk2-sim-v1")
    check(read(folder / "acceptance.json") == spec.acceptance, "acceptance.json")
    check(read(folder / "qualification.json") == spec.evidence, "qualification.json")
    check(
        Path(result["scene"]).parts[-len(Path(spec.scene_file).parts) :] == Path(spec.scene_file).parts,
        "scene path",
    )
    check(1 <= agent["step_cap"] <= 100, "task budget")
    check(type(result["passed"]) is bool and type(result["physical_outcome_passed"]) is bool, "score type")
    check(not any(p.is_symlink() for p in folder.iterdir()), "symlink in episode")
    if deployment is not None:
        check(folder.name == spec.id, "episode ID")
        check(deployment.get("segment_prompt", DEFAULT_PROMPT) == prompt_version, "deployment.segment_prompt")
        if "segment_options" in deployment or "segment_options" in agent:
            dep_options = Options.read(deployment["segment_options"]) if "segment_options" in deployment else Options.legacy()
            check(dep_options.record() == options.record(), "deployment.segment_options")
        fields(
            deployment,
            "deployment",
            backend=agent["backend"],
            model=agent["model"],
            provider=agent["provider"],
            steps=agent["step_cap"],
            seed=spec.seed,
            agent_mode="segment",
            outer_tool="run_python",
            segment_limit=CHUNK,
            turn_budget="api_calls" if options.api_turn_budget else "robot_calls",
            stream=agent["backend"] == "codex",
            sdk2_queries=result["sdk2_settings"]["queries"],
            sdk2_exclude=result["sdk2_settings"]["exclude"],
            sdk2_posture=result["sdk2_settings"]["posture"],
        )
        if "visual_mode" in deployment or "visual_mode" in agent:
            check(deployment.get("visual_mode", "on-demand") == agent.get("visual_mode", "on-demand"),
                  "deployment.visual_mode")
    robot = RecordedRobot(folder, result, agent, spec)
    policy = agent.get("history_policy", "legacy")
    check(policy in ("full", "legacy"), "unknown history policy")
    if deployment is not None and (deployment.get("version") in (4, 5) or "history_policy" in deployment):
        fields(deployment, "deployment", history_policy=policy)
        check(policy == "full", "aligned deployment requires full history")
    if policy == "full":
        robot.report["history_policy"] = policy
    sim = RecordedTurns(robot, prompt_version, options=options)
    stats = sim.report
    raw = []
    seen = set()
    # ReAct journals the delivered turn too, including the terminal receipt that
    # has no following model request. Codex journals only the request history.
    react_rows = rows(folder / "react_turns.jsonl") if agent["backend"] == "react" else None
    if react_rows is not None:
        check(len(react_rows) == agent["model_responses"] + 1, "react_turns length")

    def keep(call, receipt, output=()):
        if sim.segment.per_call:
            call = public_call(output, call)
        sim.assistant.append(assistant_history(output, call) if sim.segment.per_call else [])
        turn = len(sim.exchanges)
        reply = json.loads(receipt["content"][0]["text"])
        key = (call["call_id"], call["name"], call["arguments"]) if call else None
        sim.exchanges.append((key, (call["call_id"] if call else None, reply)))
        references = sim.segment.receipt_files if turn and sim.segment.per_call else [robot._camera]
        blobs = [base64.b64decode(p["data"], validate=True) for p in receipt["content"] if p["type"] == "image"]
        check(blobs == [(folder / file).read_bytes() for file in references], f"SDK images {turn}")
        sim.images.append([sha256(blob).hexdigest() for blob in blobs])
        sim.bev_turn_digest.append(sim._last_bev_digest if turn else None)
        sim._last_bev_digest = None
        files = iter(references)
        if react_rows is not None:
            items = sim.assistant[-1] + _exchange(call, receipt)
            for item in items:
                for part in item.get("content", []):
                    if part["type"] == "input_image":
                        part.pop("image_url")
                        part["file"] = next(files)
            fields(
                react_rows[turn],
                f"react_turns {turn}",
                turn=turn,
                items=items,
                frame=sim.frame,
                step=stats["api_steps"],
                queries=stats["sdk2_queries"],
                terminal=sim.status,
            )

    keep(None, robot.initial())
    completed = model_responses(folder, agent, refusal)
    for row in completed:
        check(not sim.status, "model call after terminal")
        call, extra = dispatch_tools(
            sim,
            row["turn"],
            row["output"],
            {RUN["name"]: RUN["inputSchema"]},
            seen,
            "",
            raw.append,
        )
        if call and agent["backend"] == "codex" and "frame_id" in json.loads(call["arguments"]):
            call = None
        keep(call, sim.segment._view(**extra), row["output"])
    recorded_raw = rows(folder / "raw_tool_calls.jsonl")
    if recorded_raw != raw:
        # Before plain-text Code-as-Policy submissions were added to the raw
        # ledger, those rows were present only in ``segments.jsonl``.  Accept
        # exactly that legacy shape and adjust the derived counters below. Any
        # other mismatch remains a tamper or replay error.
        text_rows = [row for row in raw if row.get("transport") == "text"]
        legacy_raw = []
        for row in raw:
            if row.get("transport") == "text":
                continue
            # ``index`` was a count of every raw invocation in the new
            # ledger.  Re-number the surviving native rows to match the old
            # ledger, which counted only native function calls.
            row = dict(row)
            row["index"] = len(legacy_raw) + 1
            legacy_raw.append(row)
        if text_rows and recorded_raw == legacy_raw:
            stats["raw_tool_calls"] -= len(text_rows)
            stats["tool_calls"] -= sum(row.get("step") is not None for row in text_rows)
        else:
            check(False, "raw_tool_calls.jsonl")
    check(sim.pos == len(sim.rows), "orphan segment")
    expected = {f"segment_{i:03d}.py" for i in range(1, stats["segments"] + 1)}
    check({p.name for p in folder.glob("segment_*.py")} == expected, "segment source set")
    check(
        stats["api_steps"] == stats["robot_tool_calls"] + stats["non_robot_steps"],
        "step budget",
    )
    if refusal:
        check(not sim.status and not robot.judge.finished and len(completed) + 1 == refusal["rejected_request"],
              "refusal after terminal or missing prefix")
        robot._finish("provider_error")
    robot.finish()
    normalized_agent = {"text_segments": 0, **agent}
    if "segment_options" in normalized_agent:
        normalized_agent["segment_options"] = Options.read(normalized_agent["segment_options"]).record()
    # ``visual_mode`` and ``automatic_fpv`` were added after the v5 segment
    # archives.  They are derivable defaults for old runs and therefore cannot
    # be required when those keys were never recorded.  All counters and
    # protocol fields that existed in the archive remain strict.
    report_stats = {
        key: value for key, value in stats.items()
        if key in normalized_agent or key not in {"visual_mode", "automatic_fpv"}
    }
    fields(normalized_agent, "agent_result", **report_stats)
    check_requests(sim, agent, refusal)
    return {
        "task": spec.id,
        "backend": agent["backend"],
        "segment_prompt": prompt_version,
        "passed": result["passed"],
        "reason": "provider_refused" if refusal else result["terminal_reason"],
        **({"adjudication": refusal, "raw_terminal_reason": result["terminal_reason"]} if refusal else {}),
        "steps": stats["api_steps"],
        "turns": len(completed),
        "segments": stats["segments"],
        "text_segments": stats["text_segments"],
        "segment_errors": stats["segment_errors"],
        "calls": stats["robot_tool_calls"],
        "tool_errors": stats["robot_tool_errors"],
        "queries": stats["sdk2_queries"],
        "non_robot_steps": stats["non_robot_steps"],
    }


def audit(path, partial=False, *, catalog=None):
    path = Path(path)
    deployment = None
    if (path / "deployment.json").is_file():
        deployment = read(path / "deployment.json")
        ids = deployment["ids"]
        check(
            ids
            and len(set(ids)) == len(ids)
            and all(_TASK_ID.fullmatch(task_id) for task_id in ids),
            "deployment task IDs",
        )
        episodes = [path / "episodes" / task for task in ids]
    else:
        check(
            (path / "agent_result.json").is_file()
            or (path / "segments.jsonl").is_file()
            or (path / "result.json").is_file(),
            "expected a run or episode directory",
        )
        episodes = [path]
    done = []
    errors = {}
    pending = []
    for folder in episodes:
        try:
            file = folder / "result.json"
            result = read(file) if file.exists() else None
            if result is None or (result.get("agent_status") in INCOMPLETE and not refusal_candidate(folder, result)):
                pending.append(folder.name)
                if not partial:
                    errors[folder.name] = "incomplete"
                continue
            done.append(audit_episode(folder, deployment, catalog=catalog))
        except _AUDIT_ERRORS as exc:
            errors[folder.name] = f"{type(exc).__name__} {str(exc)[:220]}"
    return {
        "total": len(episodes),
        "checked": len(done),
        "passed": sum(r["passed"] for r in done),
        "pending": pending,
        "errors": errors,
        "episodes": done,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="run_go2 directory or individual episode")
    parser.add_argument("--task-specs", type=Path, help="Catalog to use for verification")
    parser.add_argument("--partial", action="store_true", help="skip unfinished episodes")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary")
    args = parser.parse_args()
    try:
        result = audit(args.path, args.partial, catalog=args.task_specs)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print("task       backend    steps  turns  calls queries tool_err code_err outcome")
        for r in result["episodes"]:
            print(
                "{task:<11}{backend:<9}{steps:>5}{turns:>7}{calls:>7}{queries:>8}{tool_errors:>9}{segment_errors:>9} {reason}".format(
                    **r
                )
            )
        print(
            f"Verified {result['checked']}/{result['total']}   passed {result['passed']}   pending {len(result['pending'])}   audit errors {len(result['errors'])}"
        )
        for task, error in result["errors"].items():
            print(task, error)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
