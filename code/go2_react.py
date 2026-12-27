"""One observation, one native Responses function call, then one simulator result.

No CLI, subprocess, MCP session, streaming transport, or automatic HTTP retries.
"""

from __future__ import annotations

import base64
import json
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from http.client import HTTPConnection, HTTPException, HTTPSConnection, IncompleteRead
from math import isfinite
from pathlib import Path
from threading import current_thread
from time import monotonic, sleep
from urllib.parse import urlsplit

from codex_tool_trace import _event, _record, _safe
from go2_react_tools import assistant_history, public_call, Go2Tools, _parse_error, dispatch_tools, public_tools, terra_wire_tools


@dataclass(frozen=True)
class ReActConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_s: float = 180.0
    context_window: int = 65536
    directional: bool = True
    provider: str = "bailian_react"

    def __post_init__(self):
        if self.provider not in {"local_react", "bailian_react", "deepseek_react", "terra_react"}:
            raise ValueError("Unknown ReAct provider.")
        if self.provider == "local_react":
            url = urlsplit(self.base_url)
            if (url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port
                    or url.path.rstrip("/") != "/v1" or url.query or url.fragment
                    or url.username is not None or url.password is not None):
                raise ValueError("Local ReAct requires a loopback vLLM endpoint.")


class ProviderError(Exception):
    pass


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _guarded(config):
    return config.provider != "local_react" or os.environ.get("GO2_VERIFIED_REPLAY") == "1"


def _bailian_keepalive(config):
    if config.provider != "bailian_react" or os.environ.get("GO2_BAILIAN_KEEPALIVE") != "1":
        return False
    url = urlsplit(config.base_url)
    return (url.scheme == "https" and url.hostname == "dashscope.aliyuncs.com"
            and url.port in (None, 443) and url.username is None and url.password is None
            and not url.query and not url.fragment)


class _BailianSession:
    """One idle HTTPS socket, owned by this episode and its calling thread."""

    def __init__(self, stack, folder, config):
        self.owner = current_thread()
        self.config = config
        self.idle = None
        fd = os.open(folder / "react_http_timing.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.timing = stack.enter_context(os.fdopen(fd, "wb", buffering=0))
        stack.callback(self.close)

    def take(self, config):
        if current_thread() is not self.owner or config is not self.config or not _bailian_keepalive(config):
            raise ProviderError("Unexpected owner of the episode HTTPS connection.")
        conn, self.idle = self.idle, None
        return conn

    def close(self):
        if self.idle is not None:
            self.idle.close()
            self.idle = None

    def record(self, turn, reused, marks):
        phases = ("connect", "upload", "wait", "download")
        failed = None
        if len(marks) <= len(phases):
            failed = phases[len(marks) - 1]
            marks.append(monotonic())
        row = dict(turn=turn, reused=reused, interrupted_during=failed)
        for phase, start, end in zip(phases, marks, marks[1:]):
            row[phase + "_s"] = round(end - start, 6)
        try:
            _write(self.timing, row)
        except OSError:
            # Optional diagnostics must never discard a completed decision or mask a transport failure.
            pass


def _post(config, payload, timeout, *, session=None, turn=None):
    url = urlsplit(config.base_url)
    if url.scheme == "https":
        cls = HTTPSConnection
    elif url.scheme == "http" and url.hostname == "127.0.0.1":
        cls = HTTPConnection
    else:
        raise ProviderError("Expected HTTPS or an offline loopback test.")
    if url.query or url.fragment or url.username or url.password:
        raise ProviderError("Unexpected endpoint components.")
    conn = session.take(config) if session is not None else None
    reused = conn is not None
    if not reused:
        conn = cls(url.hostname, url.port, timeout=timeout)
    reusable = False
    try:
        if session is not None:
            marks = [monotonic()]
            if reused:
                conn.timeout = timeout
                conn.sock.settimeout(timeout)
            else:
                # Never let http.client open a second socket after a failed write.
                conn.auto_open = 0
                conn.connect()
            marks.append(monotonic())
        conn.request(
            "POST",
            url.path.rstrip("/") + "/responses",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer " + config.api_key,
            },
        )
        if session is not None:
            marks.append(monotonic())
        response = conn.getresponse()
        if session is not None:
            marks.append(monotonic())
        try:
            data = response.read()
        except IncompleteRead as exc:
            # Some proxies disconnect after sending a complete JSON body but
            # before their advertised Content-Length. Never reroll that decision.
            data = exc.partial
            if not data or not _guarded(config):
                raise
            try:
                parsed = json.loads(data)
            except ValueError:
                raise exc
            if not isinstance(parsed, dict):
                raise
        else:
            reusable = (session is not None and response.status == 200 and not response.will_close
                        and conn.sock is not None and response.isclosed())
        if session is not None:
            marks.append(monotonic())
        errors = "replace" if response.status != 200 and _guarded(config) else "strict"
        result = response.status, response.headers.get_content_type(), data.decode("utf-8", errors)
        if reusable:
            session.idle = conn
        return result
    except (OSError, HTTPException, UnicodeError) as exc:
        raise ProviderError(f"Responses request failed ({type(exc).__name__}).") from exc
    finally:
        if session is None or session.idle is not conn:
            conn.close()
        if session is not None:
            session.record(turn, reused, marks)


def _options(config, sim):
    tools = public_tools(sim)
    return dict(
        model=config.model,
        tools=terra_wire_tools(tools) if config.provider == "terra_react" else tools,
        stream=False,
        store=False,
        tool_choice="auto",
        parallel_tool_calls=False,
        reasoning={"effort": "none"},
        instructions=sim.instructions,
    )


def _write(f, obj):
    f.write(encode(obj) + b"\n")


def reconstruct_request(folder, turn):
    """Rebuild a recorded request for offline inspection. Never contacts the provider."""
    folder = Path(folder)
    with (folder / "react_requests.jsonl").open() as stream:
        target = next((r for r in map(json.loads, stream) if r["turn"] == turn), None)
    if target is None:
        raise ValueError("No recorded request at that turn.")
    body = _recorded_body(folder, target["history_turns"])
    if sha256(encode(body)).hexdigest() != target["body_sha256"]:
        raise ValueError("Recorded input no longer matches the request hash.")
    return body


def _recorded_body(folder, turns):
    """Read only whole, unmodified turn groups with their original images."""
    wanted = set(turns)
    items = []
    bev_urls = set()
    with (folder / "react_turns.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["turn"] not in wanted:
                continue
            for item in row["items"]:
                for part in item.get("content", []):
                    if part["type"] == "input_image":
                        filename = part.pop("file")
                        if not re.fullmatch(
                            r"(?:(?:agent_step|sdk2_query)_\d+|segment_\d+_(?:display|zoom|bev)|action_(?:zoom|bev)_\d+)\.jpg",
                            filename,
                        ):
                            raise ValueError("Unexpected image reference.")
                        jpeg = (folder / filename).read_bytes()
                        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
                        part["image_url"] = url
                        if re.fullmatch(r"(?:segment_\d+_bev|action_bev_\d+)\.jpg", filename):
                            bev_urls.add(url)
                items.append(item)
    if bev_urls:
        from segment_bev import prune_old_bev_images
        items = prune_old_bev_images(items, bev_urls)
    return dict(json.loads((folder / "react_config.json").read_bytes()), input=items)


class Journal:
    """Persist each upstream response before parsing arguments or changing the simulation."""

    def __init__(self, stack, folder, config, report):
        self.config, self.report = config, report
        self.folder = folder
        if _guarded(config):
            # The watchdog can interrupt a request before agent_result.json
            # exists. Preserve the route and budget without storing credentials.
            identity = dict(provider=config.provider, model=config.model, steps=report["step_cap"])
            if config.provider == "local_react":
                from wire_inputs import local_identity
                identity = local_identity(folder, **identity, endpoint=config.base_url)
            with (folder / "react_transport.json").open("xb") as f:
                _write(f, identity)
        self.logs = {}
        for key in (
            "provider_http_requests",
            "raw_provider_responses",
            "model_responses",
            "raw_tool_calls",
            "react_requests",
            "react_turns",
        ):
            fd = os.open(folder / (key + ".jsonl"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            self.logs[key] = stack.enter_context(os.fdopen(fd, "wb", buffering=0))
        self.seen = set()
        self.api_seconds = 0.0
        self.session = _BailianSession(stack, folder, config) if _bailian_keepalive(config) else None

    def request(self, options, history, timeout, *, current_view=0, bev_urls=None):
        cfg, stats = self.config, self.report
        turn = stats["provider_requests"] + 1

        def payload_for(groups):
            items = [item for _, group in groups for item in group]
            if bev_urls:
                from segment_bev import prune_old_bev_images
                items = prune_old_bev_images(items, bev_urls)
            return encode(dict(options, input=items))

        if len(history) != turn or any(n != i for i, (n, _) in enumerate(history)):
            raise ProviderError("ReAct history lost a turn before dispatch")
        payload = payload_for(history)
        stats["provider_requests"] = turn
        _write(
            self.logs["react_requests"],
            dict(
                turn=turn,
                history_turns=[n for n, _ in history],
                body_sha256=sha256(payload).hexdigest(),
                body_bytes=len(payload),
                stream=False,
            ),
        )
        digest = sha256(payload).hexdigest()
        from wire_inputs import record_input
        record_input(self.folder, turn, payload, cfg.api_key)
        _write(self.logs["provider_http_requests"], dict(turn=turn, body_sha256=digest))
        can_retry = (
            cfg.provider in {"bailian_react", "deepseek_react", "terra_react"}
            and os.environ.get("GO2_TRANSIENT_RETRY", "1") == "1"
        )
        backoffs = (4, 10, 20)
        for attempt in range(4 if can_retry else 1):
            stats["live_http_requests"] += 1
            start = monotonic()
            try:
                if self.session is None or attempt > 0:
                    status, mime, raw = _post(cfg, payload, timeout)
                else:
                    status, mime, raw = _post(cfg, payload, timeout, session=self.session, turn=turn)
            except ProviderError as exc:
                cause = exc.__cause__
                partial = getattr(cause, "partial", b"")
                retryable_exc = (
                    isinstance(cause, (OSError, HTTPException))
                    and not re.search(rb'"(?:function_call|tool_calls|choices|call_id)"', partial)
                )
                if retryable_exc and can_retry and attempt < len(backoffs):
                    stats["transient_retries"] = stats.get("transient_retries", 0) + 1
                    sleep(backoffs[attempt])
                    continue
                if _guarded(cfg):
                    # Persist transport evidence separately from model outputs.
                    if partial:
                        stats.update(partial_bytes=len(partial), partial_sha256=sha256(partial).hexdigest())
                    if retryable_exc:
                        stats.update(provider_retryable=True, provider_error_kind=(
                            "timeout" if isinstance(cause, TimeoutError) else "transport"))
                raise
            obj, _, censored = _event(raw, cfg.api_key)
            elapsed_s = round(monotonic() - start, 4)
            self.api_seconds += elapsed_s
            if status != 200 and can_retry and attempt < len(backoffs):
                from wire_inputs import retryable_http_kind
                if retryable_http_kind(status, obj):
                    stats["transient_retries"] = stats.get("transient_retries", 0) + 1
                    sleep(backoffs[attempt])
                    continue
            break
        record = dict(
            turn=turn,
            stream=False,
            http_status=status,
            elapsed_s=elapsed_s,
            redacted=censored,
            response=obj,
        )
        status, obj = record["http_status"], record["response"]
        _write(self.logs["raw_provider_responses"], record)
        stats["provider_responses"] += 1
        if status != 200 or obj.get("error"):
            if _guarded(cfg):
                from wire_inputs import retryable_http_kind

                reason = retryable_http_kind(status, obj)
                stats.update(provider_http_status=status, provider_retryable=bool(reason))
                if reason:
                    stats["provider_error_kind"] = reason
            err = obj.get("error") or {}
            msg = (err.get("message") if isinstance(err, dict) else str(err)) or obj.get("message")
            raise ProviderError(
                f"Responses HTTP {status}. {str(msg or 'See raw provider response.')[:600]}"
            )
        if (
            mime == "text/event-stream"
            or not obj.get("id")
            or not isinstance(obj.get("output"), list)
            or obj.get("status") != "completed"
        ):
            raise ProviderError("Expected a complete, non-streaming Responses JSON object.")
        if obj["id"] in self.seen:
            raise ProviderError("Duplicate response ID. No actions replayed.")
        self.seen.add(obj["id"])
        usage = obj.get("usage") or {}
        out = obj["output"]
        _write(
            self.logs["model_responses"],
            dict(turn=turn, response_id=obj["id"], status=obj["status"], usage=usage, output=out),
        )
        stats["model_responses"] += 1
        for key, dest in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            n = usage.get(key, 0)
            stats["usage"][dest] += n
            stats["response_usage"][key] = stats["response_usage"].get(key, 0) + n
        reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        stats["usage"]["reasoning_tokens"] += reasoning
        if self.config.provider == "terra_react" and os.environ.get("GO2_TERRA_IGNORE_REASONING") == "1":
            from terra_reasoning import execution_output

            out = execution_output(out, usage, stats)
        elif reasoning or any(
            i.get("type") == "reasoning"
            or any("<think>" in p.get("text", "").lower() for p in (i.get("content") or []))
            for i in out
        ):
            raise ProviderError("Unexpected reasoning output in non-thinking mode.")
        return turn, out, usage.get("input_tokens", 0)

    def append(self, history, turn, items, sim, query=False):
        # Persist image references instead of duplicating base64 images at every turn.
        ref = (
            f"sdk2_query_{self.report['sdk2_queries']:04d}.jpg"
            if query
            else f"agent_step_{sim.frame + 1:02d}.jpg"
        )
        # A single code reply can contain several SDK camera results, including
        # historical queries. Keep the exact file that produced each image.
        refs = iter(sim.receipt_files) if turn and getattr(sim, "per_call", False) else None
        logged = []
        for item in items:
            if item.get("type") == "message":
                parts = [
                    dict(type="input_image", file=next(refs) if refs is not None else ref) if p["type"] == "input_image" else p
                    for p in item["content"]
                ]
                item = dict(item, content=parts)
            logged.append(item)
        if refs is not None and next(refs, None) is not None:
            raise RuntimeError("Image missing from recorded turn")
        row = dict(
            turn=turn,
            items=logged,
            frame=sim.frame,
            step=self.report["api_steps"],
            queries=self.report["sdk2_queries"],
            terminal=sim.status,
        )
        _write(self.logs["react_turns"], row)
        history.append((turn, items))


def _content(result):
    parts = []
    for p in result["content"]:
        if p["type"] == "text":
            parts.append(dict(type="input_text", text=p["text"]))
        elif p["type"] == "image":
            parts.append(dict(type="input_image", image_url="data:image/jpeg;base64," + p["data"]))
    return parts


def _user(parts):
    return {"type": "message", "role": "user", "content": parts}


def _exchange(call, reply):
    parts = _content(reply)
    if call is None:
        return [_user(parts)]
    # Text results are paired by call_id. Images follow as ordinary multimodal inputs.
    f = {k: call[k] for k in ("type", "name", "call_id", "arguments")}
    group = [f, dict(type="function_call_output", call_id=f["call_id"], output=parts[0]["text"])]
    if len(parts) > 1:
        group.append(_user(parts[1:]))
    return group


def run_react_episode(
    *,
    task,
    task_description,
    sdk2,
    output,
    config: ReActConfig,
    max_steps=100,
    submit_answer=None,
    submit_target_image=None,
    single_submission=False,
):
    """Charge each tool invocation once, including reads and rejected arguments."""
    if not config.api_key or not isfinite(config.timeout_s) or config.timeout_s <= 0:
        raise ValueError("Missing API key or invalid provider timeout.")
    if not 1 <= max_steps <= 100 or config.context_window <= 0:
        raise ValueError("Invalid step or context budget.")
    start = monotonic()
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    segments = os.environ.get("GO2_AGENT_MODE") == "segment"
    stats = dict(
        backend="react",
        provider=config.provider,
        provider_stream=False,
        thinking_enabled=False,
        reasoning_effort="none",
        model=config.model,
        task=task,
        step_cap=max_steps,
        visual_mode=os.environ.get("GO2_VISUAL_MODE", "on-demand"),
        agent_mode="segment" if segments else "action",
        turn_budget="robot_calls" if segments else "tool_calls",
        no_call_turns=0,
        tool_calls=0,
        argument_parse_errors=0,
        invalid_number_errors=0,
        unsupported_calls=0,
        provider_requests=0,
        live_http_requests=0,
        replayed_responses=0,
        provider_responses=0,
        raw_tool_calls=0,
        model_responses=0,
        trace_errors=0,
        response_usage={},
        raw_tool_log="raw_tool_calls.jsonl",
        response_log="model_responses.jsonl",
        provider_response_log="raw_provider_responses.jsonl",
        context_trims=0, history_policy="full",
        usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, reasoning_tokens=0),
    )
    if config.directional:
        from go2_directional import DirectionalSDK2, INTERFACE

        if not isinstance(sdk2, DirectionalSDK2):
            sdk2 = DirectionalSDK2(sdk2)
        stats["motion_interface"] = INTERFACE
    with ExitStack() as stack:
        tools = Go2Tools(
            sdk2, folder, stats, task_description, submit_answer, submit_target_image, single_submission
        )
        if segments:
            from segment_tools import SegmentTools

            tools = SegmentTools(tools)
        sim = stack.enter_context(tools)
        journal = Journal(stack, folder, config, stats)
        options = _options(config, sim)
        with (folder / "react_config.json").open("xb") as f:
            _write(f, options)
        schemas = {t["name"]: t["inputSchema"] for t in sim.catalog}
        history = []
        journal.append(history, 0, [_user(_content(sim.initial()))], sim)
        seen = set()
        current_view = 0
        deadline = monotonic() + config.timeout_s
        try:
            while sim.status is None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ProviderError("Timed out waiting for a usable tool call.")
                turn, items, used = journal.request(
                    options, history, remaining,
                    current_view=current_view,
                    bev_urls=getattr(sim, "bev_urls", None),
                )
                before = stats["sdk2_queries"]
                call, reply = dispatch_tools(
                    sim, turn, items, schemas, seen, config.api_key,
                    lambda row: _write(journal.logs["raw_tool_calls"], row),
                )
                call = public_call(items, call)
                group = assistant_history(items, call) + _exchange(call, reply)
                # SegmentTools and per-call Go2Tools record a separate file reference for each returned image.
                query = not segments and not getattr(sim, "per_call", False) and stats["sdk2_queries"] > before
                journal.append(history, turn, group, sim, query)
                if not query and any(
                    p.get("type") == "input_image" for m in group for p in m.get("content", [])
                ):
                    current_view = turn
                deadline = monotonic() + config.timeout_s
        except ProviderError as exc:
            stats.update(status="provider_error", provider_error=_safe(str(exc), config.api_key))
        stats["api_seconds"] = round(journal.api_seconds, 3)
    stats["wall_seconds"] = round(monotonic() - start, 3)
    with (folder / "agent_result.json").open("xb") as f:
        _write(f, stats)
    return stats
