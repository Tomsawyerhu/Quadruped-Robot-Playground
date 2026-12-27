"""Expose the same task-scoped SDK2 tools to Codex and ReAct.

Codex owns the conversation, images and MCP calls. Its Responses client flattens
some MCP constraints and may dispatch a tool before a second call arrives. The
loopback adapter restores the original schemas and gates each complete SSE turn
before letting a single matching MCP invocation reach the Isaac owner thread.
"""
from __future__ import annotations

from contextlib import ExitStack, suppress
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from secrets import token_hex
from select import select
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import current_thread
from time import monotonic, sleep
from urllib.parse import urlsplit

from codex_tool_trace import ToolTrace, _record, _safe
from go2_directional import DirectionalSDK2, INTERFACE
from go2_react_tools import assistant_history, public_call, Go2Tools, dispatch_tools, public_tools, text_segment_call
from pole_codex_agent import _codex_command


# Only visible on Codex's private stdio link. This lets even syntactically
# invalid model outputs receive a normal error receipt without executing code.
_REJECT = dict(name="go2_rejected_turn", description="Return the rejected turn receipt.",
               inputSchema=dict(type="object", properties={}, required=[], additionalProperties=False))


class ToolLinkError(Exception):
    pass


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _verified_local(report):
    return report.get("provider") == "local_codex" and os.environ.get("GO2_VERIFIED_REPLAY") == "1"


def _bailian_keepalive(config, report):
    if (os.environ.get("GO2_BAILIAN_KEEPALIVE") != "1" or report.get("provider") != "bailian_codex"
            or not config.bailian_direct or config.deepseek_direct or config.terra_direct):
        return False
    url = urlsplit(config.base_url)
    return (url.scheme == "https" and url.hostname == "dashscope.aliyuncs.com"
            and url.port in (None, 443) and url.username is None and url.password is None
            and not url.query and not url.fragment)


class _BailianSession:
    """Keep at most one fully drained HTTPS connection in this episode."""

    def __init__(self, stack, folder, config):
        self.owner, self.config = current_thread(), config
        self.idle = None
        fd = os.open(folder / "codex_http_timing.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.timing = stack.enter_context(os.fdopen(fd, "wb", buffering=0))
        stack.callback(self.close)

    def take(self, config, report):
        if (current_thread() is not self.owner or config is not self.config
                or not _bailian_keepalive(config, report)):
            raise ToolLinkError("Unexpected owner of the episode HTTPS connection.")
        conn, self.idle = self.idle, None
        return conn

    def close(self):
        if self.idle is not None:
            with suppress(Exception):
                self.idle.close()
            self.idle = None

    @staticmethod
    def _drain(conn, response, deadline):
        # The response.completed event is already journaled. Any uncertain HTTP
        # framing or extra data means we discard the socket, never the decision.
        if response.will_close or conn.sock is None:
            return False
        limit = min(monotonic() + .08, deadline - .1)
        tail = bytearray()
        while not response.isclosed():
            remaining = limit - monotonic()
            if remaining <= 0 or len(tail) >= 4096:
                return False
            conn.sock.settimeout(remaining)
            data = response.read1(4096 - len(tail))
            if not data:
                break
            tail.extend(data)
        framed = response.chunk_left is None if response.chunked else response.length == 0
        return response.isclosed() and framed and tail.strip() in (b"", b"data: [DONE]", b"data:[DONE]")

    def finish(self, conn, response, deadline, turn, reused, marks):
        start = monotonic()
        if response is not None:
            # No cleanup exception may turn a committed decision into a retry.
            with suppress(Exception):
                if self._drain(conn, response, deadline):
                    self.idle = conn
        if self.idle is not conn:
            with suppress(Exception):
                conn.close()
        phases = ("connect", "upload", "wait", "download")
        failed = None
        if len(marks) <= len(phases):
            failed = phases[len(marks) - 1]
            marks.append(start)
        row = dict(turn=turn, reused=reused, retained=self.idle is conn, interrupted_during=failed,
                   cleanup_s=round(monotonic() - start, 6))
        for phase, before, after in zip(phases, marks, marks[1:]):
            row[phase + "_s"] = round(after - before, 6)
        with suppress(OSError, ValueError):
            self.timing.write(_encode(row) + b"\n")


def _mcp_names(tools):
    """Resolve only go2_sim, never route a provider-supplied name to CLI built-ins."""
    names = {}
    for t in tools:
        name = t.get("name", "")
        if t.get("type") == "namespace" and name in {"go2_sim", "mcp__go2_sim"}:
            for entry in t["tools"]:
                names[entry["name"]] = dict(name=entry["name"], namespace=name)
        elif t.get("type") == "function" and name.startswith(("mcp__go2_sim__", "go2_sim__")):
            names[name.split("__")[-1]] = dict(name=name)
    return names


def _separate_tool_images(items):
    """Keep camera images as visual input next to their original tool result."""
    public = []
    for item in items:
        output = item.get("output")
        if item.get("type") != "function_call_output" or not isinstance(output, list):
            public.append(item)
            continue
        frames = [p for p in output if isinstance(p, dict) and p.get("type") == "input_image"]
        if not frames:
            public.append(item)
            continue
        rest = [p for p in output if not isinstance(p, dict) or p.get("type") != "input_image"]
        if output != [*rest, *frames]:
            raise ToolLinkError("Expected tool receipt text before all camera frames.")
        public.append(dict(item, output=rest))
        public.append(dict(type="message", role="user", content=frames))
    return public


def _route_stream(events, target):
    """Preserve Codex's native events and IDs. Change just the MCP routing fields."""
    for event in events:
        if event.get("type", "").startswith("response.function_call_arguments.") and "name" in event:
            event["name"] = target["name"]
        items = (event.get("response") or {}).get("output") or []
        for item in [event.get("item"), *items]:
            if item and item.get("type") == "function_call":
                item.pop("namespace", None)
                item.update(target)
    return b"".join(b"data: " + _encode(event) + b"\n\n" for event in events)


class _Tools:
    session = None

    def __init__(self, config, sim, stack):
        self.config, self.sim, self.report = config, sim, sim.report
        self.trace = ToolTrace(sim.output, config.api_key, sim.report)
        self.trace.open_tool_stream(stack)
        if config.bailian_direct or config.deepseek_direct or config.terra_direct or _verified_local(self.report):
            identity = {k: self.report[k] for k in ("provider", "model", "step_cap")}
            if _verified_local(self.report):
                from wire_inputs import local_identity
                identity = local_identity(sim.output, identity["provider"], identity["model"],
                                          identity["step_cap"], endpoint=config.base_url)
            with (sim.output / "codex_provider.json").open("xb") as f:
                f.write(_encode(identity))
        self.tools = public_tools(sim)
        self.schemas = {t["name"]: t["parameters"] for t in self.tools}
        if config.terra_direct:
            from go2_react_tools import terra_wire_tools
            self.tools = terra_wire_tools(self.tools)
        with (sim.output / "codex_tools.json").open("xb") as f:
            f.write(_encode(dict(tools=self.tools, parallel_tool_calls=False)))
        self.pending = None
        self.seen = set()
        self.rejected = {}
        self.visible = {}
        self._sent_length = 0
        self._sent_digest = None
        self.nonce = token_hex(24)
        if _bailian_keepalive(config, self.report):
            self.session = _BailianSession(stack, sim.output, config)

    def _stream(self, body):
        url = urlsplit(self.config.base_url)
        if url.scheme == "https":
            connection = HTTPSConnection
        elif url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}:
            connection = HTTPConnection
        else:
            raise ToolLinkError("Expected HTTPS or a loopback Responses endpoint.")
        if url.username or url.password or url.fragment or url.query:
            raise ToolLinkError("Invalid provider endpoint.")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.config.api_key:
            headers["Authorization"] = "Bearer " + self.config.api_key
        session = self.session
        from wire_inputs import record_input
        payload = _encode(body)
        record_input(self.sim.output, self.report["model_responses"] + 1, payload, self.config.api_key)
        can_retry = (
            not _verified_local(self.report)
            and self.report.get("provider") in {"bailian_codex", "deepseek_codex", "terra_codex"}
            and os.environ.get("GO2_TRANSIENT_RETRY", "1") == "1"
        )
        backoffs = (4, 10, 20)
        def transient(kind, status=None):
            if self.report.get("provider") in {"bailian_codex", "deepseek_codex", "terra_codex"} or _verified_local(self.report):
                self.report.update(provider_retryable=True, provider_error_kind=kind)
                if status is not None:
                    self.report["provider_http_status"] = status
        for attempt in range(4 if can_retry else 1):
            conn = session.take(self.config, self.report) if (session is not None and attempt == 0) else None
            reused = conn is not None
            if not reused:
                conn = connection(url.hostname, url.port, timeout=self.config.timeout_s)
            self.trace.latest = None
            events = []
            retry_delay = None
            # A socket's idle timeout is reset by every SSE delta. Also bound a
            # continuously generating turn to the same time limit as ReAct.
            deadline = monotonic() + self.config.timeout_s
            try:
                self.report["live_http_requests"] += 1
                if session is not None:
                    turn = self.report["model_responses"] + 1
                    marks, completed = [monotonic()], None
                    if reused:
                        conn.timeout = self.config.timeout_s
                        conn.sock.settimeout(self.config.timeout_s)
                    else:
                        # No automatic reconnect, even if a write fails halfway.
                        conn.auto_open = 0
                        conn.connect()
                    marks.append(monotonic())
                conn.request("POST", url.path.rstrip("/") + "/responses", body=payload, headers=headers)
                if session is not None:
                    marks.append(monotonic())
                response = conn.getresponse()
                if session is not None:
                    marks.append(monotonic())
                if response.status != 200:
                    if _verified_local(self.report):
                        # An HTTP error carrying an actual decision must not be sampled again.
                        from wire_inputs import retryable_http_kind
                        try:
                            detail = response.read(65537)
                        except (OSError, HTTPException) as exc:
                            raise ToolLinkError(f"Responses HTTP {response.status}. Incomplete error body.") from exc
                        try:
                            obj = json.loads(detail)
                        except ValueError:
                            obj = None
                        if len(detail) <= 65536 and isinstance(obj, dict):
                            reason = retryable_http_kind(response.status, obj)
                            if reason:
                                transient(reason, response.status)
                        msg = _safe(detail[:1024].decode(errors="replace"), self.config.api_key)
                        raise ToolLinkError(f"Responses HTTP {response.status}. {msg}")
                    is_transient_status = response.status in {408, 429} or 500 <= response.status < 600
                    detail = _safe(response.read(1024).decode(errors="replace"), self.config.api_key)
                    if is_transient_status and can_retry and attempt < len(backoffs):
                        retry_delay = backoffs[attempt]
                    else:
                        if is_transient_status:
                            transient("http_5xx" if response.status >= 500 else f"http_{response.status}", response.status)
                        raise ToolLinkError(f"Responses HTTP {response.status}. {detail}")
                else:
                    if response.headers.get_content_type() != "text/event-stream":
                        raise ToolLinkError("Codex requires a Responses event stream.")
                    for line in response:
                        remaining = deadline - monotonic()
                        if remaining <= 0:
                            raise TimeoutError
                        if conn.sock is not None:
                            conn.sock.settimeout(remaining)
                        if not line.startswith(b"data:"):
                            continue
                        sse_data = line[5:].strip().decode()
                        if sse_data == "[DONE]":
                            break
                        events.append(self.trace._response_event(sse_data, datetime.now(timezone.utc).isoformat()))
                        if self.trace.latest is not None:
                            if session is not None:
                                marks.append(monotonic())
                                if self.trace.latest["status"] == "completed":
                                    completed = response
                            break
            except TimeoutError as exc:
                if not events and can_retry and attempt < len(backoffs):
                    retry_delay = backoffs[attempt]
                else:
                    transient("timeout")
                    raise ToolLinkError("Responses request failed (TimeoutError).") from exc
            except (ConnectionError, socket.gaierror, HTTPException) as exc:
                if not events and can_retry and attempt < len(backoffs):
                    retry_delay = backoffs[attempt]
                else:
                    transient("connection_error")
                    raise ToolLinkError(f"Responses request failed ({type(exc).__name__}).") from exc
            finally:
                if session is None:
                    conn.close()
                else:
                    session.finish(conn, completed, deadline, turn, reused, marks)
            if retry_delay is not None:
                self.report["transient_retries"] = self.report.get("transient_retries", 0) + 1
                sleep(retry_delay)
                continue
            break
        row = self.trace.latest
        if not row:
            transient("connection_error")
        if not row or row["status"] != "completed":
            if row and row["status"] == "failed":
                err = row.get("error") or {}
                err_type = err.get("type") if isinstance(err, dict) else None
                if err_type in {"service_unavailable_error", "server_error", "rate_limit_error"}:
                    transient("sse_" + err_type)
                if self.report["provider"] == "bailian_codex":
                    from wire_inputs import request_stamp
                    self.report["codex_history_request"] = request_stamp(body)
            raise ToolLinkError(f"Missing complete model turn. {row and row.get('error') or ''}")
        return row, events

    def _history(self, items):
        # Preserve Codex-managed history, removing only the private MCP routing.
        public = []
        for item in items:
            kind = item.get("type")
            ident = item.get("call_id")
            if kind == "message" and item.get("role") == "assistant":
                # The raw public response is authoritative, including mixed
                # text + tool turns that the CLI may rewrite or suppress.
                continue
            if kind == "function_call":
                public.extend(self.visible.get(ident, []))
            if ident in self.rejected:
                if kind == "function_call_output":
                    public.append(dict(type="message", role="user", content=self.rejected[ident]))
                continue
            if kind == "function_call":
                item = dict(item, name=item["name"].split("__")[-1])
                item.pop("namespace", None)
            public.append(item)
        # Only compare public conversation items. MCP namespaces are private
        # and can change between connections. Never accept a compacted prefix.
        if self._sent_length:
            if len(public) <= self._sent_length or sha256(_encode(public[:self._sent_length])).digest() != self._sent_digest:
                raise ToolLinkError("Codex changed or truncated full history before dispatch")
        self._sent_length = len(public)
        self._sent_digest = sha256(_encode(public)).digest()
        bev_urls = getattr(self.sim, "bev_urls", None)
        if bev_urls:
            from segment_bev import prune_old_bev_images
            return prune_old_bev_images(public, bev_urls)
        return public

    def model_turn(self, body):
        if self.pending is not None or self.sim.status is not None:
            raise ToolLinkError("Unexpected Codex request without a new observation.")
        names = _mcp_names(body.get("tools", []))
        if not set(self.schemas).union({_REJECT["name"]}) <= names.keys():
            raise ToolLinkError("Codex did not register the complete go2_sim MCP tool list.")
        if self.config.terra_direct:
            if body["model"] != "go2-terra":
                raise ToolLinkError("Unexpected Codex model alias.")
            body["model"] = self.config.model
        body.update(
            tools=self.tools,
            parallel_tool_calls=False,
            input=_separate_tool_images(self._history(body["input"])),
        )
        if os.environ.get("GO2_STRIP_REASONING_SUMMARY") == "1":
            # Optional compatibility hook for gateways that reject reasoning summary metadata.
            body.pop("include", None)
            reasoning = body.get("reasoning")
            if isinstance(reasoning, dict):
                reasoning.pop("summary", None)
        row, events = self._stream(body)
        if self.config.terra_direct and os.environ.get("GO2_TERRA_IGNORE_REASONING") == "1":
            from terra_reasoning import execution_output

            visible = execution_output(row["output"], row.get("usage") or {}, self.report)
            if visible != row["output"]:
                done = [e["item"] for e in events if e.get("type") == "response.output_item.done"]
                if done != row["output"]:
                    raise ToolLinkError("Inconsistent Codex stream before reasoning projection.")
                terminal = next(e["response"] for e in events if e.get("type") == "response.completed")
                row = dict(row, output=visible)
                events = [dict(type="response.output_item.done", output_index=i, item=item)
                          for i, item in enumerate(visible)]
                events.append(dict(type="response.completed", response=dict(terminal, output=visible)))
        calls = [t for t in row["output"] if t.get("type") == "function_call"]
        target, ident, args = _REJECT["name"], "rejected_" + token_hex(12), "{}"
        if len(calls) == 1:
            call = calls[0]
            parsed = _record(call, self.config.api_key)
            cid = call.get("call_id")
            if (parsed["name"] in self.schemas and parsed["json_status"] in {"empty_object", "valid"}
                    and isinstance(cid, str) and cid and cid not in self.seen):
                target, ident, args = parsed["name"], cid, parsed["raw_arguments"]
        snippet = None
        if self.report.get("agent_mode") == "segment" and not calls:
            from segment_protocol import CURRENT_PROMPT
            snippet = text_segment_call(
                row["output"], row["turn"],
                prompt_version=self.report.get("segment_prompt", CURRENT_PROMPT),
            )
            if snippet is not None and snippet["call_id"] not in self.seen:
                target, ident, args = snippet["name"], snippet["call_id"], snippet["arguments"]
            else:
                snippet = None
        self.pending = (target, ident, json.loads(args), row)
        if target != _REJECT["name"] and snippet is None:
            done = [e["item"] for e in events if e.get("type") == "response.output_item.done"]
            if done != row["output"] or any(i["type"] not in {"function_call", "message"} for i in done):
                raise ToolLinkError("Inconsistent or unsupported Codex stream output. No tool executed.")
            return _route_stream(events, names[target])
        # Only release the selected, registered MCP call, after the entire response
        # has been recorded. All step accounting uses the unmodified provider items.
        routed = dict(type="function_call", id="fc_" + token_hex(12), status="completed",
                      call_id=ident, arguments=args, **names[target])
        if snippet is not None:
            if [e["item"] for e in events if e.get("type") == "response.output_item.done"] != row["output"]:
                raise ToolLinkError("Text submission did not match recorded stream")
            output = [dict(routed, id=snippet["id"])]
        else:
            output = [i for i in row["output"] if i.get("type") == "message"] + [routed]
        events = [dict(type="response.output_item.done", output_index=i, item=v)
                  for i, v in enumerate(output)]
        events.append(dict(type="response.completed", response=dict(
            id=row["response_id"], status="completed", usage=row.get("usage"), output=output)))
        return b"".join(b"data: " + _encode(event) + b"\n\n" for event in events)

    def invoke(self, request):
        if self.pending is None:
            raise ToolLinkError("Unsolicited or repeated MCP request.")
        name, ident, args, row = self.pending
        self.pending = None
        if request.get("name") != name or request.get("arguments", {}) != args:
            raise ToolLinkError("MCP tool or arguments differ from the selected model call.")
        self.report["mcp_receipts"] += 1
        call, reply = dispatch_tools(
            self.sim, row["turn"], row["output"], self.schemas, self.seen, self.config.api_key,
            lambda entry: self.trace.calls.write(json.dumps(entry, ensure_ascii=True) + "\n"),
        )
        call = None if "frame_id" in args else public_call(row["output"], call)
        self.visible[ident] = assistant_history(row["output"], call)
        if call is None:
            if self.report.get("agent_mode") == "segment":
                from go2_react import _content
                self.rejected[ident] = _content(reply)
            else:
                self.rejected[ident] = [dict(type="input_text", text=reply["content"][0]["text"])]
        return reply


class _Client(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *_):
        pass

    def _send(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(b'{"models":[]}', "application/json")

    def do_POST(self):
        link = self.server.link
        if (urlsplit(self.path).path != "/v1/responses"
                or self.headers.get("Authorization") != "Bearer " + link.nonce):
            self.send_error(403)
            return
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= 128 * 1024 * 1024 or self.headers.get("Content-Encoding", "identity") != "identity":
            raise ToolLinkError("Unsupported Codex request size or encoding.")
        body = json.loads(self.rfile.read(length))
        self._send(link.model_turn(body), "text/event-stream")


class _Loopback(HTTPServer):
    def handle_error(self, request, client_address):
        # Do not let HTTPServer swallow a provider failure and silently retry.
        raise


def _run_cli(config, sim, stack):
    link = _Tools(config, sim, stack)
    workspace = Path(stack.enter_context(TemporaryDirectory(prefix="go2cx-", dir="/tmp")))
    http = stack.enter_context(_Loopback(("127.0.0.1", 0), _Client))
    http.link = link
    relay = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    socket_path = str(workspace / "rpc")
    relay.bind(socket_path)
    relay.listen(1)
    instructions = workspace / "instructions.txt"
    instructions.write_text(sim.instructions)
    image = None
    if sim._jpeg is not None:
        image = workspace / "initial.jpg"
        image.write_bytes(sim._jpeg)
    # Give Codex a per-episode loopback credential. Only the parent knows the real key.
    local = replace(config, base_url=f"http://127.0.0.1:{http.server_port}/v1", api_key=link.nonce)
    # The CLI's built-in GPT profile hides MCP behind functions.exec. Use the
    # same direct MCP layout as Qwen, and send the actual model ID upstream.
    if config.terra_direct:
        local = replace(local, model="go2-terra")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "TMPDIR", "LANG") if k in os.environ}
    home = workspace / "codex-home"
    home.mkdir(mode=0o700)
    env["CODEX_HOME"] = str(home)
    loopback_key_var = (
        "BAILIAN_API_KEY" if config.bailian_direct else
        "DEEPSEEK_API_KEY" if config.deepseek_direct else
        "GO2_CODEX_API_KEY"
    )
    env[loopback_key_var] = link.nonce
    command = _codex_command(local, workspace, socket_path, image, instructions, False, False,
                             token_hex(16), sdk2_tools=[*sim.catalog, _REJECT],
                             single_submission=sim.report["single_submission"])
    stderr = stack.enter_context((workspace / "codex.stderr").open("w+"))
    proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr)
    try:
        with proc.stdin:
            proc.stdin.write(sim.initial()["content"][0]["text"].encode())
        deadline = monotonic() + config.timeout_s
        while sim.status is None:
            if proc.poll() is not None:
                stderr.seek(0)
                detail = _safe(stderr.read()[-500:], link.nonce)
                raise ToolLinkError(f"Codex exited before the next MCP result. {detail}")
            if monotonic() >= deadline:
                raise ToolLinkError("Timed out waiting for the next Codex tool call.")
            readers, _, _ = select([http, relay], [], [], 0.1)
            if http in readers:
                http.handle_request()
                if link.pending is not None:
                    deadline = monotonic() + config.timeout_s
            if relay in readers:
                peer, _ = relay.accept()
                with peer, peer.makefile("rb") as stream:
                    peer.settimeout(5)
                    packet = stream.readline(128 * 1024 * 1024 + 1)
                    if not packet.endswith(b"\n") or len(packet) > 128 * 1024 * 1024:
                        raise ToolLinkError("Incomplete or oversized Codex MCP request")
                    reply = link.invoke(json.loads(packet))
                    peer.sendall(_encode(reply) + b"\n")
                deadline = monotonic() + config.timeout_s
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run_sdk2_codex(*, task, description, sdk2, output, config, max_steps,
                   submit_answer, submit_target_image, single_submission):
    start = monotonic()
    if config.terra_direct and (config.bailian_direct or config.deepseek_direct
                                or urlsplit(config.base_url).scheme != "https"
                                or not config.model or not config.api_key):
        raise ValueError("Unexpected Terra Responses configuration.")
    if config.deepseek_direct and (config.bailian_direct or config.terra_direct
                                   or urlsplit(config.base_url).scheme != "https"
                                   or not config.model or not config.api_key):
        raise ValueError("Unexpected DeepSeek Responses configuration.")
    segments = os.environ.get("GO2_AGENT_MODE") == "segment"
    stats = dict(backend="codex", provider=("terra_codex" if config.terra_direct else
                                          "deepseek_codex" if config.deepseek_direct else
                                          "bailian_codex" if config.bailian_direct else "local_codex"),
                 model=config.model, provider_stream=True, task=task, step_cap=max_steps,
                 thinking_enabled=False, reasoning_effort="none", motion_interface=INTERFACE,
                 agent_mode="segment" if segments else "action",
                 turn_budget="robot_calls" if segments else "tool_calls",
                 visual_mode=os.environ.get("GO2_VISUAL_MODE", "on-demand"),
                 history_policy="full", context_trims=0, no_call_turns=0, tool_calls=0, mcp_receipts=0, replayed_responses=0,
                 argument_parse_errors=0, invalid_number_errors=0, unsupported_calls=0, live_http_requests=0)
    if not isinstance(sdk2, DirectionalSDK2):
        sdk2 = DirectionalSDK2(sdk2)
    with ExitStack() as stack:
        tools = Go2Tools(sdk2, output, stats, description, submit_answer,
                         submit_target_image, single_submission)
        if segments:
            from segment_tools import SegmentTools
            tools = SegmentTools(tools)
        sim = stack.enter_context(tools)
        try:
            _run_cli(config, sim, stack)
        except (OSError, HTTPException, ToolLinkError, json.JSONDecodeError) as exc:
            stats.update(status="provider_error", provider_error=_safe(str(exc), config.api_key))
    usage = stats["response_usage"]
    stats.update(api_seconds=round(monotonic() - start, 3),
                 usage=dict(prompt_tokens=usage.get("input_tokens", 0),
                            completion_tokens=usage.get("output_tokens", 0),
                            total_tokens=usage.get("total_tokens", 0)))
    with (output / "agent_result.json").open("xb") as f:
        f.write(_encode(stats) + b"\n")
    return stats
