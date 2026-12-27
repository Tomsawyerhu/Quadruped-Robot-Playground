"""Record Codex's native inbound Responses events, each reply and the original tool calls."""

from collections import deque
from contextlib import ExitStack
from copy import deepcopy
import json
import os
import re
from threading import Condition, Thread


RUST_LOG = "error,codex_api::sse::responses=trace"
_EVENT = re.compile(r"^\S+\s+TRACE\s+codex_api::sse::responses:\s+SSE event:\s?(.*)$")
_PARSE = re.compile(r"^\S+ +ERROR codex_core::mcp_tool_call: failed to parse tool call arguments: (.*)$")
_SENSITIVE = re.compile(r"sk-[\w-]{12,}|Bearer\s+\S+|data:image/[^,\s]+,[\w+/=]+|[A-Za-z0-9+/]{512,}={0,2}", re.I)


def _safe(text, secret):
    if secret:
        text = text.replace(secret, "[redacted]")
    return _SENSITIVE.sub("[redacted]", text)


def _clean(value, secret):
    if isinstance(value, str):
        return _safe(value, secret)
    if isinstance(value, list):
        return [_clean(v, secret) for v in value]
    if isinstance(value, dict):
        private = {"authorization", "api_key", "access_token", "image_url", "image_base64"}
        return {key: "[redacted]" if key.lower() in private else _clean(v, secret)
                for key, v in value.items()}
    return value


def _event(payload, secret):
    """Preserve the SSE data line verbatim unless a credential or echoed input needs removal."""
    try:
        event = json.loads(payload)
    except ValueError:
        event = None
    if not isinstance(event, dict):
        event = {"type": "stream.done" if payload.strip() == "[DONE]" else "stream.unparsed",
                 "data": _safe(payload, secret)}
        return event, json.dumps(event), event["data"] != payload
    clean = _clean(event, secret)
    for obj in (clean, clean.get("response")):
        if isinstance(obj, dict):
            for key in ("input", "instructions", "request", "headers"):
                if obj.get(key):
                    obj[key] = "[redacted]"
    if clean != event:
        return clean, json.dumps(clean, ensure_ascii=True), True
    return event, payload, False


def _reject_constant(value):
    raise ValueError("invalid JSON constant: " + value)


def _record(item, secret):
    # Decode the envelope once. Do not reserialize the arguments string.
    raw = item.get("arguments")
    row = {k: _safe(str(item.get(k, "")), secret) for k in ("name", "namespace", "call_id")}
    if not isinstance(raw, str):
        row.update(raw_arguments=None, json_status="missing" if raw is None else "non_string")
        return row
    row["raw_arguments"] = _safe(raw, secret)
    if row["raw_arguments"] != raw:
        row["redacted"] = True
    try:
        value = json.loads(raw, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        row.update(json_status="invalid_json", json_line=error.lineno, json_column=error.colno)
    except (ValueError, RecursionError):
        row["json_status"] = "invalid_json"
    else:
        row["json_status"] = ("non_object" if not isinstance(value, dict)
                              else "empty_object" if not value else "valid")
    return row


class ToolTrace:
    """Drain stderr while the client runs, including calls rejected before MCP."""

    def __init__(self, output, secret, report, *, frame_source=None, schemas=None):
        self.path = output / "raw_tool_calls.jsonl"
        self.secret = secret
        self.report = report
        self.report.update(raw_tool_calls=0, raw_tool_log=self.path.name, trace_errors=0)
        self.report.update(response_events=0, model_responses=0, redacted_events=0,
                           response_usage={}, responses_with_usage=0,
                           response_event_log="raw_response_events.jsonl",
                           response_log="model_responses.jsonl")
        self.pending = deque()
        self.current = None
        self.frame_source = frame_source
        self.schemas = schemas or {}
        self._ready = Condition()
        self._dispatched = []
        self._defer_calls = False

    def bind(self, name, args):
        """Match a relay call to the observation seen when its model response began.

        Codex may dispatch reads in a different order than they appear in SSE.
        Never substitute the latest observation for a stale or unknown response.
        """
        def lookup():
            return next((item for item in self._dispatched
                         if item[0] == name and item[1] == args), None)
        with self._ready:
            item = self._ready.wait_for(lookup, timeout=2.)
            if not item:
                raise RuntimeError("Could not associate the SDK2 call with its model response.")
            self._dispatched.remove(item)
            return item[2]

    def _open(self, stack, mode):
        def private(path):
            return stack.enter_context(open(path, mode, encoding="utf-8", buffering=1,
                                            opener=lambda p, flags: os.open(p, flags, 0o600)))
        self.calls = private(self.path)
        self.events = private(self.path.with_name(self.report["response_event_log"]))
        self.responses = private(self.path.with_name(self.report["response_log"]))

    def open_tool_stream(self, stack):
        """Record upstream SSE before MCP routing. The shared dispatcher logs each charged call."""
        self._defer_calls = True
        self.latest = None
        self._open(stack, "x")
        stack.callback(lambda: self._finish("interrupted", self.report["response_events"]))

    def start(self, pipe, stderr):
        self._dispatched.clear()
        self.before_start = self.report["model_responses"]
        with ExitStack() as stack:
            self._open(stack, "a" if hasattr(self, "thread") else "x")
            self._files = stack.pop_all()
        self.thread = Thread(target=self._drain, args=(pipe, stderr), daemon=True)
        self.thread.start()

    def join(self):
        self.thread.join()

    def _flush(self, log, *, final=False):
        while self.pending:
            row = self.pending[0]
            if not final and row["json_status"] == "invalid_json" and not row.get("codex_error"):
                break
            log.write(json.dumps(self.pending.popleft(), ensure_ascii=True) + "\n")

    def _save_call(self, index, item):
        if self._defer_calls or item.get("type") != "function_call":
            return
        key = item.get("call_id") or item.get("id") or index
        if key in self.seen_calls:
            return
        self.seen_calls.add(key)
        row = _record(item, self.secret)
        if self.frame_source is not None:
            name = row["name"].split("__")[-1]
            schema = self.schemas.get(name)
            row.update(frame_binding="automatic", bound_frame=self.response_frame,
                       accepts_empty=schema is not None and not schema.get("required"))
            if schema is not None and row["json_status"] in ("valid", "empty_object"):
                with self._ready:
                    self._dispatched.append((name, json.loads(item["arguments"]), self.response_frame))
                    self._ready.notify_all()
        self.report["raw_tool_calls"] += 1
        row.update(index=self.report["raw_tool_calls"], turn=self.current["turn"])
        self.pending.append(row)
        self._flush(self.calls)

    def _finish(self, status, last, response=None):
        if self.current is None:
            return
        response = response or {}
        for i, item in enumerate(response.get("output") or []):
            if isinstance(item, dict):
                self.items[i] = item
                self._save_call(i, item)
        self.current.update(status=status, event_end=last,
                            output=[self.items[i] for i in sorted(self.items)])
        # A credential echoed in a partial message can span several SSE deltas.
        clean = _clean(self.current, self.secret)
        if self._defer_calls:
            self.latest = clean
        self.responses.write(json.dumps(clean, ensure_ascii=True) + "\n")
        # Keep provider totals even when Codex never emits turn.completed.
        if isinstance(clean.get("usage"), dict):
            self.report["responses_with_usage"] += 1
            totals = self.report["response_usage"]
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = clean["usage"].get(key)
                if isinstance(value, int):
                    totals[key] = totals.get(key, 0) + value
        self.report["model_responses"] += 1
        self.current = None

    def _response_event(self, payload, timestamp):
        event, encoded, redacted = _event(payload, self.secret)
        self.events.write(encoded + "\n")
        self.report["response_events"] += 1
        self.report["redacted_events"] += int(redacted)
        n = self.report["response_events"]
        kind = event.get("type", "")
        if kind == "stream.done":
            self._finish("interrupted", n)
            return
        response = event.get("response") or {}
        rid = response.get("id") or event.get("response_id")
        if self.current and (kind == "response.created" or
                             (rid and self.current["response_id"] not in (None, rid))):
            self._finish("interrupted", n - 1)
        if self.current is None:
            # CLI parse diagnostics do not carry a call id. Never match across turns.
            self._flush(self.calls, final=True)
            if self.frame_source is not None:
                self.response_frame = self.frame_source()
            self.current = dict(turn=self.report["model_responses"] + 1, response_id=None,
                                event_start=n, started=timestamp, error=None, usage=None)
            self.items, self.seen_calls = {}, set()
            self.item_indices = {}
        if rid:
            self.current["response_id"] = rid
        for key in ("usage", "error", "incomplete_details", "model", "created_at"):
            if response.get(key) is not None:
                self.current[key] = response[key]

        i = event.get("output_index")
        item_id = event.get("item_id") or (event.get("item") or {}).get("id")
        if i is None:
            i = self.item_indices.get(item_id)
            if i is None:
                i = len(self.items) if item_id or kind.startswith("response.output_item.") else 0
        if item_id:
            self.item_indices[item_id] = i
        if kind in ("response.output_item.added", "response.output_item.done"):
            # Accumulating deltas must not mutate the original event passed to Codex.
            self.items[i] = deepcopy(event["item"])
            if kind.endswith(".done"):
                self._save_call(i, self.items[i])
        elif kind.startswith("response.function_call_arguments."):
            item = self.items.setdefault(i, {"type": "function_call"})
            if kind.endswith(".delta"):
                item["arguments"] = (item.get("arguments") or "") + (event.get("delta") or "")
            elif "arguments" in event:
                item["arguments"] = event["arguments"]
        elif kind.startswith(("response.output_text.", "response.content_part.")):
            item = self.items.setdefault(i, {"type": "message", "role": "assistant"})
            parts = item.setdefault("content", [])
            pos = event.get("content_index", 0)
            while len(parts) <= pos:
                parts.append({"type": "output_text", "text": ""})
            if event.get("part"):
                parts[pos] = event["part"]
            elif kind.endswith(".delta"):
                parts[pos]["text"] = (parts[pos].get("text") or "") + (event.get("delta") or "")
            elif "text" in event:
                parts[pos]["text"] = event["text"]
        elif kind in ("response.completed", "response.failed", "response.incomplete", "response.cancelled"):
            self._finish(response.get("status") or kind.split(".")[-1], n, response)
        elif kind == "error":
            self.current["error"] = event.get("error") or event
            self._finish("failed", n)
        return event

    def _consume(self, line, stderr):
        event = _EVENT.match(line)
        if event:
            self._response_event(event[1], line.split(" ", 1)[0])
            return
        # Trace records may contain assistant text or other response metadata.
        # Never pass them to the normal error log, even on an unrecognized event.
        if "codex_api::sse" in line or "SSE event:" in line:
            if "SSE event:" in line:
                self.report["trace_errors"] += 1
            return
        failure = _PARSE.match(line)
        if failure:
            candidates = [r for r in self.pending if r["json_status"] == "invalid_json"
                          and not r.get("codex_error")]
            if len(candidates) == 1:
                candidates[0]["codex_error"] = _safe(failure[1], self.secret)
            else:
                self.report.setdefault("unmatched_parse_errors", []).append(
                    {"turn": self.current["turn"] if self.current else self.report["model_responses"],
                     "error": _safe(failure[1], self.secret)})
            self._flush(self.calls)
        stderr.write(line)

    def _drain(self, pipe, stderr):
        with pipe, self._files:
            for line in pipe:
                try:
                    self._consume(line, stderr)
                except (ValueError, AttributeError, TypeError, RecursionError, KeyError, IndexError):
                    self.report["trace_errors"] += 1
            self._finish("interrupted", self.report["response_events"])
            self._flush(self.calls, final=True)
