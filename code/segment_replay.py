"""Resume an interrupted Python-segment episode without resampling completed turns.

Set GO2_SEGMENT_REPLAY_FROM to RUN/archive/TASK/N/TASK. Call
`with replay_prefix(output):` around the normal agent invocation. The runner
still owns SDK execution, budget accounting and all private grading. Only the
provider transport can return a previously committed decision.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from codex_tool_trace import ToolTrace
from wire_inputs import read_input, record_input, request_stamp, retryable_http_kind


def _require(condition, label):
    if not condition:
        raise ValueError(f"Segment replay refused: {label}")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(data):
    return sha256(data).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _lines(path):
    """Only a torn final line can be incomplete. Never skip malformed records."""
    if not path.exists():
        return
    with path.open("rb") as src:
        for line in src:
            try:
                yield line, json.loads(line)
            except ValueError:
                if line.endswith(b"\n"):
                    raise
                break


def _rows(path):
    return [row for _, row in _lines(path)]


def _react(folder):
    completed = []
    retry = False
    for _, row in _lines(folder / "raw_provider_responses.jsonl"):
        _require(
            not retry and row["turn"] == len(completed) + 1 and row["stream"] is False,
            "out-of-order ReAct response",
        )
        obj, status = row["response"], row["http_status"]
        if status != 200:
            _require(retryable_http_kind(status, obj), "non-retryable provider response")
            retry = True
            continue
        _require(
            not obj.get("error")
            and obj.get("status") == "completed"
            and isinstance(obj.get("output"), list),
            "invalid ReAct response",
        )
        entry = {
            "turn": row["turn"],
            "response_id": obj["id"],
            "status": obj["status"],
            "usage": obj.get("usage") or {},
            "output": obj["output"],
        }
        completed.append((entry, obj))
    return completed


def _codex(folder):
    """Use the ordinary SSE parser to verify responses and retain the exact events."""
    trace = ToolTrace(folder, "", {})
    trace._defer_calls = True
    trace.calls, trace.events, trace.responses = io.StringIO(), io.StringIO(), io.StringIO()
    completed, events = [], []
    trace.latest = None
    for raw, event in _lines(folder / "raw_response_events.jsonl"):
        _require(not events or event["type"] != "response.created", "abandoned Codex turn")
        text = raw.rstrip(b"\r\n").decode()
        trace._response_event(text, None)
        events.append(text)
        if trace.latest is not None:
            err = trace.latest.get("error")
            err_type = err.get("type") if isinstance(err, dict) else None
            if (event["type"] in ("response.failed", "error") and trace.latest["status"] == "failed"
                    and err_type in {"service_unavailable_error", "server_error", "rate_limit_error"}):
                events, trace.latest = [], None
                break
            _require(
                event["type"] == "response.completed"
                and trace.latest["status"] == "completed"
                and not trace.latest["error"],
                "invalid Codex completion",
            )
            completed.append((trace.latest, events))
            events, trace.latest = [], None
    # A partial, uncommitted SSE turn may follow the final complete one.
    return completed


def _load(folder, backend, model):
    codex = backend == "codex"
    responses = _codex(folder) if codex else _react(folder)
    logged = _rows(folder / "model_responses.jsonl")
    if codex and logged and logged[-1]["status"] in ("interrupted", "failed"):
        if logged[-1]["status"] == "failed":
            err = logged[-1].get("error")
            err_type = err.get("type") if isinstance(err, dict) else None
            _require(err_type in {"service_unavailable_error", "server_error", "rate_limit_error"}, "non-retryable failed Codex turn")
        _require(logged[-1]["turn"] == len(responses) + 1, "misplaced interrupted Codex turn")
        logged.pop()
    # The raw log is flushed first. A preemption between the two writes
    # leaves one more durable reply than entries in the decoded log.
    _require(len(logged) <= len(responses) <= len(logged) + 1, "inconsistent response count")
    seen = set()
    for n, (entry, raw) in enumerate(responses):
        ident = entry["response_id"]
        _require(entry["turn"] == n + 1 and ident and ident not in seen, "duplicate response ID")
        seen.add(ident)
        _require((entry if codex else raw).get("model", model) == model, "model mismatch")
        _require("[redacted]" not in _json(entry["output"]), "redacted decision")
        if n < len(logged):
            row = dict(logged[n], started=None) if codex else logged[n]
            _require(row == entry, f"response mismatch at turn {n + 1}")
    _require(
        all(1 <= t["turn"] <= len(responses) for t in _rows(folder / "raw_tool_calls.jsonl")),
        "robot call without complete response",
    )
    return responses


def _image_deviation(a, b):
    return _compare_views(
        a, b, os.getenv("GO2_SEGMENT_VERIFY_GEOMETRY") == "1",
        os.getenv("GO2_SEGMENT_VERIFY_LIGHTING") == "1",
        os.getenv("GO2_SEGMENT_VERIFY_ALIGNMENT") == "1",
    )


@lru_cache(maxsize=128)
def _compare_views(a, b, geometry, lighting=False, alignment=False):
    """Tolerate small renderer/JPEG noise, never replace a changed view."""
    import numpy as np
    from PIL import Image

    def pixels(raw):
        data = base64.b64decode(raw, validate=True)
        with Image.open(io.BytesIO(data)) as img:
            _require(img.format == "JPEG" and img.width * img.height <= 4096 * 2160, "unexpected image")
            return np.asarray(img.convert("RGB"), dtype=np.int16)

    left, right = pixels(a), pixels(b)
    _require(left.shape == right.shape, "camera size changed")
    diff = np.abs(left - right)
    height, width = left.shape[:2]
    blocks = np.add.reduceat(
        np.add.reduceat(diff.sum(axis=2), np.arange(0, height, 16), axis=0),
        np.arange(0, width, 16),
        axis=1,
    )
    area = np.outer(
        np.minimum(16, height - np.arange(0, height, 16)),
        np.minimum(16, width - np.arange(0, width, 16)),
    )
    mean = float(diff.mean())
    peak = float((blocks / (3 * area)).max())
    evidence = {"mae": mean, "max_tile_mae": peak}
    outliers = float(np.mean(diff > 32))
    if mean <= 2.0 and peak <= 12.0 and outliers <= 0.01:
        return evidence
    reason = "camera drift exceeds global or local tolerance"
    # Slight lighting differences can trip a single 16x16 block in otherwise
    # identical RTX renders. Require independent structure and motion checks
    # in addition to the tight coarse-image thresholds of verified rendering.
    _require(geometry and (width, height) == (384, 256), reason)
    # The action-mode baseline checks 5 / 2.5 full / downsampled RGB MAE.
    # An explicitly enabled replay may use those bounds only together with
    # correspondence, scene structure, local error and colour checks below.
    if alignment:
        _require(mean <= 5 and peak <= 32 and outliers <= 0.01, reason)
    else:
        _require(mean <= 2.5, reason)
    if mean > 2.5 or peak > 16.0 or outliers > 0.0015:
        # A local shadow can change the DC component of a JPEG block.
        # Test the residual with one *achromatic* offset per tile. Never
        # normalize the images sent to the model, worker or evaluator.
        _require(alignment or (lighting and peak <= 20 and outliers <= 0.0025), reason)
        delta = (left - right).reshape(16, 16, 24, 16, 3)
        offset = delta.mean((1, 3, 4), keepdims=True)
        residual = np.abs(delta - offset)
        res_peak = float(residual.mean((1, 3, 4)).max())
        res_tail = float((residual > 32).mean())
        chroma = float(np.ptp(delta.mean((1, 3)), axis=2).max())
        if (lighting and mean <= 2.5 and peak <= 20 and outliers <= 0.0025
                and res_peak <= 16 and res_tail <= 0.0015 and chroma <= 12):
            evidence["lighting_verified"] = True
        else:
            _require(alignment and chroma <= 24 and res_peak <= 24 and res_tail <= 0.01, reason)
            evidence["alignment_verified"] = True
        evidence.update(
            residual_tile_mae=res_peak,
            residual_outliers=res_tail, max_chroma_shift=chroma,
        )
    import cv2

    x, y = [
        np.asarray(Image.fromarray(p.astype(np.uint8)).resize((24, 16), Image.Resampling.BOX),
                   dtype=float).ravel()
        for p in (left, right)
    ]
    coarse = float(np.abs(x - y).mean())
    aligned = evidence.get("alignment_verified")
    _require(coarse <= (2.5 if aligned else 1.25) and x.std() > 0 and y.std() > 0, reason)
    corr = float(np.corrcoef(x, y)[0, 1])
    _require(corr >= (0.995 if aligned else 0.999), reason)
    gray = [cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8),
                         cv2.IMREAD_GRAYSCALE) for raw in (a, b)]
    points = cv2.goodFeaturesToTrack(gray[0], 180, 0.012, 9)
    _require(points is not None and len(points) >= 80, reason)
    new, valid, _ = cv2.calcOpticalFlowPyrLK(*gray, points, None, winSize=(21, 21), maxLevel=2)
    _require(valid is not None and valid.mean() >= 0.98, reason)
    drift = np.linalg.norm((new - points)[valid.ravel() == 1].reshape(-1, 2), axis=1)
    median, p90 = map(float, np.percentile(drift, [50, 90]))
    _require(median <= 0.1 and p90 <= 0.25, reason)
    if aligned:
        _require(valid.sum() >= 120, reason)
    if evidence.get("lighting_verified"):
        _require(
            coarse <= 1 and valid.sum() >= 120 and median <= 0.075 and p90 <= 0.18,
            reason,
        )
    return dict(**evidence, coarse_mae=coarse, correlation=corr, outliers=outliers,
                tracked=int(valid.sum()), median_px=median, p90_px=p90, geometry_verified=True)


def _images(body):
    for item in body["input"]:
        for field in ("content", "output"):
            values = item.get(field)
            if isinstance(values, list):
                for part in values:
                    if part.get("type") == "input_image":
                        yield part


def _match(old, payload, codex):
    current = json.loads(payload)
    drift = []
    # Normalize only independently checked input_image parts. All function
    # arguments, tool results, state, prompts and image positions must agree.
    for before, after in zip(_images(old), _images(current), strict=True):
        a, b = before["image_url"], after["image_url"]
        if a != b:
            prefix = "data:image/jpeg;base64,"
            _require(a.startswith(prefix) and b.startswith(prefix), "changed image type")
            drift.append(_image_deviation(a[len(prefix) :], b[len(prefix) :]))
            after["image_url"] = a
    if codex:
        # The pinned CLI changes scratch paths, message IDs and wall clocks.
        _require(
            request_stamp(old)["content_sha256"] == request_stamp(current)["content_sha256"],
            "Codex request changed",
        )
    else:
        _require(_json(old) == _json(current), "ReAct request changed")
    return drift


def _request_count(folder):
    count = 0
    path = folder / "requests.jsonl.gz"
    if path.is_file():
        try:
            with gzip.open(path) as log:
                for line in log:
                    count += 1
                    _require(json.loads(line)["turn"] == count, "out-of-order request")
        except EOFError:
            # A final gzip member can be cut off before an HTTP request.
            pass
    return count


@dataclass
class Checkpoint:
    folder: Path
    requests: int
    responses: int | None = None

    def verify_run(self, output, backend):
        for name in (
            "task_prompt.txt",
            "qualification.json",
            "acceptance.json",
            "sdk2_manifest.json",
            "segment_catalog.json",
            "codex_provider.json" if backend == "codex" else "react_transport.json",
        ):
            _require(
                (self.folder / name).read_bytes() == (output / name).read_bytes(), f"different {name}"
            )

    def verify_execution(self, output):
        for name in (
            "segments.jsonl",
            "agent_transcript.jsonl",
            "sdk2_queries.jsonl",
            "raw_tool_calls.jsonl",
        ):
            actual = _lines(output / name)
            for index, (_, old) in enumerate(_lines(self.folder / name), 1):
                current = next(actual, None)
                _require(current and current[1] == old, f"execution diverged in {name} at row {index}")
        for saved in self.folder.glob("segment_*.py"):
            _require(
                saved.read_bytes() == (output / saved.name).read_bytes(), f"changed code in {saved.name}"
            )


class Prefix:
    def __init__(self, archive, output):
        source, self.new = Path(archive).resolve(), Path(output).resolve()
        task = self.new.name
        root = self.new.parents[1]
        _require(
            self.new.parent.name == "episodes"
            and source.name == task
            and source.parent.name.isdigit()
            and source.parents[1] == root / "archive" / task,
            "different task, deployment or archive layout",
        )
        cfg = _read(root / "deployment.json")
        self.backend = cfg["backend"]
        _require(
            os.getenv("GO2_AGENT_MODE") == cfg.get("agent_mode") == "segment"
            and self.backend in {"react", "codex"}
            and task in cfg["ids"],
            "different experiment",
        )
        # Another preemption can strike before the previous prefix has even
        # finished replaying. Verify every overlapping reply, never restart
        # from the shorter attempt or allow a caller to cherry-pick a prefix.
        archives = sorted(
            (p / task for p in source.parents[1].iterdir() if p.name.isdigit() and (p / task).is_dir()),
            key=lambda p: int(p.parent.name),
        )
        _require(archives and archives[-1] == source, "not the latest checkpoint")
        self.checkpoints, self.replies = [], []
        previous = None
        for folder in archives:
            _require(folder == folder.resolve(), "aliased checkpoint")
            marker = folder / "segment_replay.json"
            result = folder / "result.json"
            if result.is_file():
                _require(
                    _read(result)["agent_status"]
                    in {"provider_error", "runner_error", "spawn_settle_failed"},
                    "cannot replay a scored episode",
                )
            report_path = folder / "agent_result.json"
            if report_path.exists():
                report = _read(report_path)
                perr = str(report.get("provider_error", ""))
                retryable_sse = any(k in perr for k in ("service_unavailable_error", "server_error", "rate_limit_error"))
                _require(
                    report.get("status") != "provider_error" or report.get("provider_retryable") is True or retryable_sse,
                    "non-retryable provider result",
                )
            replies = _load(folder, self.backend, cfg["model"])
            requests = _request_count(folder)
            _require(
                len(replies) <= requests <= len(replies) + 1,
                "missing request or more than one open turn",
            )
            if marker.is_file():
                link = _read(marker)
                _require(
                    link["source"] == previous
                    and link["task"] == task
                    and link["backend"] == self.backend
                    and link["prefix"] == len(self.replies),
                    "broken replay chain",
                )
            else:
                _require(not requests or not self.checkpoints, "missing replay provenance")
            previous = folder.parent.name
            if requests:
                self.checkpoints.append(Checkpoint(folder, requests, len(replies)))
            for original, repeated in zip(self.replies, replies):
                _require(original == repeated, "different replies in overlapping checkpoints")
            self.replies.extend(replies[len(self.replies) :])
        self.cursor = 0
        self.done = False
        with (self.new / "segment_replay.json").open("x") as out:
            json.dump(
                {
                    "source": source.parent.name,
                    "prefix": len(self.replies),
                    "task": task,
                    "backend": self.backend,
                    "requests": max((p.requests for p in self.checkpoints), default=0),
                },
                out,
            )

    def worker_frame(self, frame, jpeg):
        """Reproduce RGB-dependent code in previously sampled responses.

        Keep the actual renderer output and the model history checks intact.
        Do not substitute a single pixel in a new turn, submission or score.
        """
        if self.done or not self.cursor or jpeg is None:
            return jpeg
        for checkpoint in self.checkpoints:
            # An open request belongs to the input comparison only. Its
            # screenshot never reached the Python worker on that attempt.
            # The first attempt with a complete response owns the pixels.
            completed = checkpoint.responses
            if self.cursor > (checkpoint.requests if completed is None else completed):
                continue
            name = f"agent_step_{frame + 1:02d}.jpg"
            original = checkpoint.folder / name
            if not original.is_file():
                continue
            data = original.read_bytes()
            if data == jpeg:
                return jpeg
            drift = _image_deviation(base64.b64encode(data), base64.b64encode(jpeg))
            record = dict(
                turn=self.cursor, source=checkpoint.folder.parent.name, image=name,
                original_sha256=_sha(data), rendered_sha256=_sha(jpeg), **drift,
            )
            with (self.new / "segment_worker_frames.jsonl").open("a") as audit:
                audit.write(_json(record) + "\n")
            return data
        return jpeg

    def finish(self):
        if self.done:
            return
        _require(self.cursor == len(self.replies), "an archived decision was not replayed")
        for checkpoint in self.checkpoints:
            checkpoint.verify_execution(self.new)
        self.done = True

    def next(self, payload, report):
        if self.done:
            return None
        turn = self.cursor + 1
        cached = turn <= len(self.replies)
        for checkpoint in self.checkpoints:
            if turn > checkpoint.requests:
                continue
            if turn == 1:
                checkpoint.verify_run(self.new, self.backend)
            old = read_input(checkpoint.folder, turn)
            drift = _match(old, payload, self.backend == "codex")
            record = {
                "turn": turn,
                "source": checkpoint.folder.parent.name,
                "replayed": cached,
                "original_sha256": _sha(_json(old).encode()),
                "replay_sha256": _sha(payload),
                "image_drift": drift,
            }
            with (self.new / "segment_replay.jsonl").open("a") as audit:
                audit.write(_json(record) + "\n")
        if not cached:
            self.finish()
            return None
        self.cursor = turn
        report["replayed_responses"] += 1
        return self.replies[turn - 1][1]


@contextmanager
def replay_prefix(output):
    """Install only for the duration of one single-threaded simulator episode."""
    archive = os.getenv("GO2_SEGMENT_REPLAY_FROM")
    if not archive:
        yield
        return
    prefix = Prefix(archive, output)
    if prefix.backend == "react":
        import go2_react as react

        request, post = react.Journal.request, react._post

        def replay_request(journal, *args, **kwargs):
            def replay_post(config, payload, *a, **kw):
                saved = prefix.next(payload, journal.report)
                if saved is None:
                    return post(config, payload, *a, **kw)
                journal.report["live_http_requests"] -= 1
                return 200, "application/json", _json(saved)

            # Journal writes a separate outbound-HTTP ledger before _post.
            # Keep reconstructed model inputs in the regular request logs,
            # but only genuinely live requests belong in this one ledger.
            overrides = {}
            if prefix.cursor < len(prefix.replies):
                overrides["provider_http_requests"] = io.BytesIO()
            with patch.object(react, "_post", replay_post), patch.dict(journal.logs, overrides):
                return request(journal, *args, **kwargs)

        hook = patch.object(react.Journal, "request", replay_request)
    else:
        import go2_codex_tools as codex

        stream = codex._Tools._stream

        def replay_stream(link, body):
            payload = codex._encode(body)
            events = prefix.next(payload, link.report)
            if events is None:
                return stream(link, body)
            turn = link.report["model_responses"] + 1
            record_input(link.sim.output, turn, payload, link.config.api_key)
            link.trace.latest = None
            stamp = datetime.now(timezone.utc).isoformat()  # noqa: UP017 - support Python 3.10
            parsed = [link.trace._response_event(event, stamp) for event in events]
            _require(
                link.trace.latest and link.trace.latest["status"] == "completed",
                "invalid replayed Codex event stream",
            )
            return link.trace.latest, parsed

        hook = patch.object(codex._Tools, "_stream", replay_stream)
    from segment_tools import SegmentTools

    def worker_frame(sim):
        return prefix.worker_frame(sim.frame, sim._jpeg)

    with hook, patch.object(SegmentTools, "_worker_frame", worker_frame):
        yield
        prefix.finish()
