"""Isolated Python segments for the SDK2 simulator.

Only JSON tool calls cross from the untrusted process. The host callback owns
the tool registry, argument validation, budget, framing and physical state.
"""

from __future__ import annotations

import base64
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from segment_protocol import MAX_DISPLAY_SIDE, MAX_FUNCTION_BYTES, MAX_ZOOM_SPAN, MIN_ZOOM_SPAN

# The original CraftBench runner executes scripts from code/, not the repo root.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from quadbench import sandbox

_WORKER = Path(__file__).with_name("segment_worker.py")
MAX_STATE = 8192
MAX_STDOUT = 4095
MAX_REPLY = 16 * 1024**2
_MAX_CALLS = 100  # Absolute ceiling, even if the callback forgets to stop.


def _image(jpeg):
    return None if jpeg is None else base64.b64encode(jpeg).decode("ascii")


def _prepare(
    source,
    state,
    jpeg,
    *,
    display=False,
    functions=None,
    submit_guard=False,
    hires_zoom=False,
):
    if type(source) is not str or not source.strip():
        return None, "Submit a nonempty Python segment."
    if len(source.encode("utf-8", "surrogatepass")) > sandbox.MAX_SOURCE:
        return None, "Python segment exceeds 128 KiB."
    if type(state) is not dict or len(sandbox._json_bytes(state)) - 1 > MAX_STATE:
        raise ValueError("Invalid initial segment state")
    data = {
        "source": source,
        "state": state,
        "jpeg": _image(jpeg),
        "max_state": MAX_STATE,
    }
    if display:
        data["display_side"] = MAX_DISPLAY_SIDE
    if functions is not None:
        _validate_functions(functions)
        data.update(functions=functions, max_functions=MAX_FUNCTION_BYTES)
    if submit_guard:
        data["submit_guard"] = True
    if hires_zoom:
        data["hires_zoom"] = True
        data["min_zoom_span"] = MIN_ZOOM_SPAN
        data["max_zoom_span"] = MAX_ZOOM_SPAN
    return sandbox._json_bytes(data), None


def _validate_functions(functions):
    if (type(functions) is not dict or len(sandbox._json_bytes(functions)) - 1 > MAX_FUNCTION_BYTES
            or not all(k.isidentifier() and type(v) is str and v.strip() for k, v in functions.items())):
        sandbox._invalid("Invalid saved function library")


def _preview(shape, pixels):
    if (type(shape) is not list or len(shape) != 2
            or any(type(x) is not int or not 1 <= x <= MAX_DISPLAY_SIDE for x in shape)
            or len(pixels) != 3 * shape[0] * shape[1]):
        sandbox._invalid("Invalid display dimensions")
    import numpy as np
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(*shape, 3)
    try:
        import cv2
    except ModuleNotFoundError:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    ok, encoded = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Could not encode display preview")
    return encoded.tobytes()


class _Transcript:
    """Limit retained bytes independently from the worker's hard I/O bound."""

    def __init__(self):
        self.stdout = bytearray()
        self.stderr = bytearray()

    def __call__(self, stream, *, text):
        dest = self.stdout if stream == "stdout" else self.stderr
        dest.extend(text.encode("utf-8")[: MAX_STDOUT - len(dest)])

    def result(self, state, error=None):
        return {
            "ok": error is None,
            "state": state,
            "stdout": self.stdout.decode("utf-8", "ignore"),
            "error": error,
        }


def _run(
    channel,
    payload,
    invoke,
    *,
    display=False,
    functions=None,
    hires_zoom=False,
    on_zoom=None,
    output=None,
):
    channel.reset_tick()
    channel.send(payload)
    stopped = False
    calls = 0
    pixels = bytearray()
    zoom_jpeg = None
    zoom_box = None
    while True:
        msg = channel.receive()
        # Reject lone surrogates before they reach the simulator or UTF-8 logs.
        try:
            json.dumps(msg, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            sandbox._invalid("Segment messages must be valid Unicode")
        if msg["kind"] == "pixels":
            if not display or type(msg.get("data")) is not str:
                sandbox._invalid("Unexpected display data")
            try:
                chunk = base64.b64decode(msg["data"], validate=True)
            except ValueError:
                sandbox._invalid("Malformed display data")
            if not 1 <= len(chunk) <= 32768 or len(pixels) + len(chunk) > 3 * MAX_DISPLAY_SIDE**2:
                sandbox._invalid("Display exceeds the pixel limit")
            pixels.extend(chunk)
            continue
        if msg["kind"] == "zoom":
            box = msg.get("box")
            if (
                not hires_zoom
                or on_zoom is None
                or zoom_jpeg is not None
                or pixels
                or type(box) is not list
                or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
            ):
                sandbox._invalid("Invalid or unexpected zoom request")
            lx, ty, rx, by = (float(v) for v in box)
            if (
                not (0.0 <= lx < rx <= 1.0 and 0.0 <= ty < by <= 1.0)
                or (rx - lx) > MAX_ZOOM_SPAN + 1e-9
                or (by - ty) > MAX_ZOOM_SPAN + 1e-9
                or (rx - lx) < MIN_ZOOM_SPAN - 1e-9
                or (by - ty) < MIN_ZOOM_SPAN - 1e-9
            ):
                sandbox._invalid("Zoom box out of bounds")
            channel.drain()
            start = time.monotonic()
            try:
                cropped_jpeg = on_zoom([lx, ty, rx, by])
            except ValueError as exc:
                raise sandbox._Stop("exception", f"ValueError: {exc}"[:750]) from None
            channel.deadline += time.monotonic() - start
            if not isinstance(cropped_jpeg, (bytes, bytearray)):
                raise TypeError("Invalid zoom image reply")
            zoom_jpeg = bytes(cropped_jpeg)
            zoom_box = [lx, ty, rx, by]
            packet = sandbox._json_bytes({"jpeg": _image(zoom_jpeg)})
            if len(packet) > MAX_REPLY:
                raise ValueError("Zoom reply exceeds 16 MiB")
            channel.reset_tick()
            channel.send(packet)
            continue
        if msg["kind"] == "done":
            state = msg.get("state")
            if (
                type(state) is not dict
                or len(sandbox._json_bytes(state)) - 1 > MAX_STATE
            ):
                sandbox._invalid(
                    "state must be a JSON dictionary of at most 8192 bytes"
                )
            if ("functions" in msg) != (functions is not None):
                sandbox._invalid("Unexpected or missing function library")
            if functions is not None:
                _validate_functions(msg["functions"])
                output["functions"] = msg["functions"]
            if pixels or "display_shape" in msg:
                if not display:
                    sandbox._invalid("Display is disabled")
                output["preview"] = _preview(msg.get("display_shape"), pixels)
            if zoom_jpeg is not None or "zoom_box" in msg:
                if not hires_zoom or zoom_jpeg is None or msg.get("zoom_box") != zoom_box:
                    sandbox._invalid("Inconsistent zoom state")
                output["zoom_jpeg"] = zoom_jpeg
                output["zoom_box"] = zoom_box
            return state
        if msg["kind"] == "exception" and type(msg.get("error")) is str:
            raise sandbox._Stop("exception", msg["error"][:750])
        name, args, kwargs = msg.get("name"), msg.get("args"), msg.get("kwargs")
        if (
            msg["kind"] != "call"
            or pixels
            or stopped
            or calls >= _MAX_CALLS
            or type(name) is not str
            or not name.isascii()
            or not name.isidentifier()
            or name.startswith("_")
            or len(name) > 128
            or type(args) is not list
            or type(kwargs) is not dict
        ):
            sandbox._invalid("Invalid or out-of-budget robot call")
        channel.drain()
        calls += 1
        start = time.monotonic()
        reply, jpeg, stopped = invoke(name, args, kwargs)
        # Simulation latency is independent of generated code's computation budget.
        channel.deadline += time.monotonic() - start
        if type(reply) is not dict or type(stopped) is not bool:
            raise TypeError("Invalid simulator reply")
        packet = sandbox._json_bytes({"reply": reply, "jpeg": _image(jpeg), "stop": stopped})
        if len(packet) > MAX_REPLY:
            raise ValueError("Simulator reply exceeds 16 MiB")
        channel.reset_tick()
        channel.send(packet)


def execute_segment(
    source: str,
    state: dict,
    jpeg: bytes | None,
    invoke: Callable[[str, list, dict], tuple[dict, bytes | None, bool]],
    *,
    python=None,
    display=False,
    functions=None,
    submit_guard=False,
    hires_zoom=False,
    on_zoom=None,
) -> dict:
    """Execute one segment. Uncaught program errors leave JSON memory unchanged.

    Already dispatched robot actions are never rolled back. Startup and simulator
    failures propagate to the runner. There is no local fallback for a missing jail.
    """
    transcript = _Transcript()
    payload, error = _prepare(
        source,
        state,
        jpeg,
        display=display,
        functions=functions,
        submit_guard=submit_guard,
        hires_zoom=hires_zoom,
    )
    if error is not None:
        return transcript.result(state, error)
    python = python or os.getenv("GO2_SEGMENT_PYTHON") or sys.executable
    sock, child = socket.socketpair()
    with sock, child:
        proc = sandbox._launch(python, child.fileno(), worker_path=_WORKER)
        child.close()
        channel = None
        try:
            channel = sandbox._Channel(
                sock, proc, transcript, idle_seconds=6.0, wall_seconds=36.0
            )
            try:
                if channel.receive() != {"kind": "ready"}:
                    sandbox._invalid("Unexpected worker handshake")
            except sandbox._Stop as exc:
                detail = transcript.stderr.decode("utf-8", "ignore")[-500:]
                raise RuntimeError(
                    f"Segment sandbox startup failed: {exc} {detail}"
                ) from exc
            # The startup allowance is separate from user computation.
            channel.deadline = time.monotonic() + 16.0
            try:
                extra = {}
                updated = _run(
                    channel,
                    payload,
                    invoke,
                    display=display,
                    functions=functions,
                    hires_zoom=hires_zoom,
                    on_zoom=on_zoom,
                    output=extra,
                )
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    raise sandbox._Stop(
                        "timeout", "Segment worker did not exit"
                    ) from None
                channel.drain()
                if proc.returncode:
                    raise sandbox._Stop(
                        "resource_limit", "Segment worker exited abnormally"
                    )
                return {**transcript.result(updated), **extra}
            except sandbox._Stop as exc:
                if proc.poll() in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
                    return transcript.result(state, "Segment CPU limit exceeded")
                return transcript.result(state, str(exc))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if channel is not None:
                channel.close()
            else:
                proc.stdout.close()
                proc.stderr.close()
