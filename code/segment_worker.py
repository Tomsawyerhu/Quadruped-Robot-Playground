"""Trusted bootstrap mounted as /worker.py by segment_sandbox. Linux jail only."""

import __future__
import ast
import base64
import json
import math
import os
import sys
from types import FunctionType



def _scalar(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON data")


def _encode(value):
    return json.dumps(
        value, default=_scalar, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def _packet(kind, **fields):
    try:
        packet = _encode(dict(kind=kind, **fields))
        if len(packet) > 65536:
            raise ValueError("Robot call exceeds 64 KiB")
        return packet
    except (TypeError, ValueError, OverflowError, RecursionError):
        if kind != "call":
            raise
        # A malformed call still costs a step. The SDK rejects this unknown
        # field on all methods, including zero-argument actions and submissions.
        return _encode(
            {
                "kind": "call",
                "name": fields["name"],
                "args": [],
                "kwargs": {"invalid_arguments": True},
            }
        )


def _send(kind, **fields):
    packet = _packet(kind, **fields)
    if len(packet) > 65536:
        raise ValueError("Robot call exceeds 64 KiB")
    buf = memoryview(packet + b"\n")
    while buf:
        buf = buf[os.write(_fd, buf) :]


def _read():
    return json.loads(_reader.readline())


def _decode(image):
    raw = np.frombuffer(base64.b64decode(image, validate=True), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Cannot decode camera image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class _Ended(BaseException):
    pass


_MOTION_METHODS = frozenset({
    "MoveForward",
    "MoveBackward",
    "StopMove",
    "Sit",
    "RiseSit",
    "StandDown",
    "StandUp",
    "Pose",
    "Euler",
})
def _state_scalar(obj):
    if isinstance(obj, np.ndarray):
        if obj.ndim <= 2 and obj.size <= 256:
            return obj.tolist()
        raise TypeError(
            f"ndarray shape {tuple(obj.shape)} is not JSON data (do NOT store robot.rgb() images "
            "or large arrays in state — images are already sent automatically; use .tolist() for small vectors)"
        )
    return _scalar(obj)


def _check_state_arrays(value, path="state"):
    if isinstance(value, np.ndarray):
        if not (value.ndim <= 2 and value.size <= 256):
            raise TypeError(
                f"{path}: ndarray shape {tuple(value.shape)} is not JSON data "
                "(do NOT store robot.rgb() images or large arrays in state — images are already "
                "sent automatically; store only small numbers/strings/lists or use .tolist())"
            )
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_state_arrays(v, f"{path}[{k!r}]")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_state_arrays(v, f"{path}[{i}]")


def _encode_state(value):
    _check_state_arrays(value)
    return json.dumps(
        value, default=_state_scalar, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def _normalize_submit_answer(args, kwargs):
    """Serialize a Python list/dict or 2-string pair passed to submit_answer into a compact JSON string."""
    if len(args) == 1 and not kwargs and isinstance(args[0], (list, dict)) and args[0]:
        return (json.dumps(args[0], ensure_ascii=False, allow_nan=False, separators=(",", ":")),), kwargs
    if len(args) == 2 and not kwargs and all(isinstance(a, str) and a.strip() for a in args):
        return (json.dumps([a.strip() for a in args], ensure_ascii=False, allow_nan=False, separators=(",", ":")),), kwargs
    if not args and set(kwargs) == {"answer"} and isinstance(kwargs["answer"], (list, dict)) and kwargs["answer"]:
        return args, {"answer": json.dumps(kwargs["answer"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))}
    return args, kwargs


_MAX_ANSWER_LENGTH = 1024


class Robot:
    def __init__(self, jpeg, *, submit_guard=False, zoom_fn=None):
        self._jpeg = jpeg
        self._rgb = None
        self._stopped = False
        self._submit_guard = bool(submit_guard)
        self._acted = False
        if zoom_fn is not None:
            self.zoom = zoom_fn

    def rgb(self):
        if self._jpeg is None:
            return None
        if self._rgb is None:
            self._rgb = _decode(self._jpeg)
        return self._rgb.copy()

    def _guard_submit(self, name, args, kwargs):
        if self._acted:
            raise ValueError(
                f"submit_guard: do not call robot.{name}() in the same snippet after "
                "moving or changing posture. End the snippet first, visually inspect "
                "the updated camera frame, then submit in the next turn."
            )
        if name == "submit_target_image":
            if args or kwargs:
                raise ValueError("submit_guard: robot.submit_target_image() takes no arguments.")
        elif name == "submit_answer":
            if len(args) > 1 or (args and kwargs) or (not args and set(kwargs) != {"answer"}):
                raise ValueError(
                    "submit_guard: robot.submit_answer(answer) requires exactly one string argument."
                )
            answer = args[0] if args else kwargs["answer"]
            if not isinstance(answer, str) or not answer.strip() or len(answer) > _MAX_ANSWER_LENGTH:
                raise ValueError(
                    f"submit_guard: robot.submit_answer(answer) requires a nonempty string (<= {_MAX_ANSWER_LENGTH} chars)."
                )

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            if self._stopped:
                raise _Ended()
            if name == "submit_answer":
                try:
                    args, kwargs = _normalize_submit_answer(args, kwargs)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    pass
            if self._submit_guard and name in ("submit_answer", "submit_target_image"):
                self._guard_submit(name, args, kwargs)
            _send("call", name=name, args=args, kwargs=kwargs)
            packet = _read()
            self._stopped = packet["stop"]
            if name in _MOTION_METHODS:
                self._acted = True
            if packet["jpeg"] is not None:
                self._jpeg = packet["jpeg"]
                self._rgb = None
                self._acted = True
            reply = packet["reply"]
            if "_images" in reply:
                reply["images"] = [_decode(image) for image in reply.pop("_images")]
            return reply

        return call


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("state keys must be strings")
            _keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _keys(item)


class FormatError(ValueError):
    """Valid Python which is only an inert response envelope."""


def _compile(source, *, reusable=False):
    stripped = source.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            raise FormatError(
                "JSON input is not allowed. Write executable Python statements directly "
                "(e.g. robot.MoveForward(0.3)), not a JSON object or array."
            )
    # Compile the whole snippet before restoring definitions or dispatching
    # anything. compile() also catches e.g. a top-level return, unlike parse().
    tree = ast.parse(source, filename="segment.py")
    flags = __future__.annotations.compiler_flag if reusable else 0
    compiled = compile(tree, "segment.py", "exec", flags=flags, dont_inherit=True)
    if not tree.body:
        raise FormatError("Write executable Python directly (no empty snippet).")
    for node in tree.body:
        if not isinstance(node, ast.Expr):
            continue
        expr = node.value
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "run_python":
            raise FormatError("Use run_python as the tool. Put Python statements directly in code.")
        if isinstance(expr, (ast.Dict, ast.List, ast.Tuple, ast.Set, ast.Constant)):
            try:
                ast.literal_eval(expr)
            except (ValueError, TypeError):
                # JSON true/null and expressions like {"code": variable}
                # are still invalid wrappers. A list of real calls is valid.
                if not isinstance(expr, ast.Dict) or not any(
                    isinstance(k, ast.Constant) and k.value == "code" for k in expr.keys
                ):
                    continue
            if len(tree.body) > 1 and isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                if node is tree.body[0]:  # module docstring
                    continue
            raise FormatError(
                f"Line {node.lineno} is a literal, not executable instructions. "
                "Put Python directly in code, e.g. print(robot.rgb().shape). "
                "Do not wrap it in another JSON object or string."
            )
    return tree, compiled


def _check_def(node):
    # No expressions may call the SDK while functions are being restored.
    # Annotations are postponed by _compile. Restore only standalone defs.
    if not isinstance(node, ast.FunctionDef) or node.decorator_list or getattr(node, "type_params", ()):
        raise FormatError("Reusable functions require plain top-level def without decorators.")
    if node.name in {"robot", "display", "zoom", "state", "np", "cv2", "math", "__builtins__"}:
        raise FormatError("Choose a helper name that does not replace the runtime API.")
    for default in [*node.args.defaults, *node.args.kw_defaults]:
        if default is not None:
            try:
                if any(isinstance(n, ast.Call) for n in ast.walk(default)):
                    raise ValueError
                ast.literal_eval(default)
            except (ValueError, TypeError):
                raise FormatError("Use literals for default arguments of reusable functions.") from None


def _restore(functions, scope):
    for name, source in functions.items():
        tree, compiled = _compile(source, reusable=True)
        if len(tree.body) != 1 or getattr(tree.body[0], "name", None) != name:
            raise FormatError("Invalid saved function")
        _check_def(tree.body[0])
        exec(compiled, scope)  # noqa: S102 - inside the restricted worker


def _display_sink(limit, pending):
    def display(image):
        if pending:
            raise ValueError("Only one display(image) is allowed per snippet.")
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("display expects a uint8 RGB or grayscale NumPy array.")
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("display expects H×W or H×W×3 RGB.")
        h, w = image.shape[:2]
        if h < 1 or w < 1:
            raise ValueError("display image must be non-empty.")
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        if h > limit or w > limit:
            scale = limit / float(max(h, w))
            new_w = max(1, min(limit, int(round(w * scale))))
            new_h = max(1, min(limit, int(round(h * scale))))
            cv2_mod = globals().get("cv2")
            if cv2_mod is not None:
                image = cv2_mod.resize(image, (new_w, new_h), interpolation=cv2_mod.INTER_AREA)
            else:
                ys = np.linspace(0, h - 1, new_h).round().astype(np.intp)
                xs = np.linspace(0, w - 1, new_w).round().astype(np.intp)
                image = image[np.ix_(ys, xs)]
            h, w = image.shape[:2]
        pending.append((h, w, np.ascontiguousarray(image).tobytes()))
    return display


def _zoom_fn(min_span, max_span, pending):
    def zoom(x0, y0, x1, y1):
        if pending:
            raise ValueError("Only one zoom(x0, y0, x1, y1) is allowed per snippet.")
        coords = []
        for value in (x0, y0, x1, y1):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError("zoom(x0, y0, x1, y1) requires four finite numbers in [0, 1].")
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError("zoom(x0, y0, x1, y1) requires four finite numbers in [0, 1].")
            coords.append(fval)
        lx, ty, rx, by = coords
        if not (0.0 <= lx < rx <= 1.0 and 0.0 <= ty < by <= 1.0):
            raise ValueError(
                "zoom(x0, y0, x1, y1) requires 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1."
            )
        if (rx - lx) > max_span + 1e-9 or (by - ty) > max_span + 1e-9:
            raise ValueError(
                f"zoom box width and height must each be at most {max_span:g}."
            )
        if (rx - lx) < min_span - 1e-9 or (by - ty) < min_span - 1e-9:
            raise ValueError(
                f"zoom box width and height must each be at least {min_span:g}."
            )
        _send("zoom", box=coords)
        packet = _read()
        if "error" in packet:
            raise RuntimeError(packet["error"])
        pending.append(coords)
        return _decode(packet["jpeg"])
    return zoom


def _run():
    _send("ready")
    spec = _read()
    zoom_boxes = []
    zoom_fn = (
        _zoom_fn(float(spec["min_zoom_span"]), float(spec["max_zoom_span"]), zoom_boxes)
        if spec.get("hires_zoom")
        else None
    )
    scope = {
        "__name__": "__main__",
        "robot": Robot(spec["jpeg"], submit_guard=bool(spec.get("submit_guard")), zoom_fn=zoom_fn),
        "state": spec["state"],
        "np": np,
        "cv2": cv2,
        "math": math,
    }
    try:
        preview = []
        if spec.get("display_side"):
            scope["display"] = _display_sink(spec["display_side"], preview)
        if zoom_fn is not None:
            scope["zoom"] = zoom_fn
        functions = spec.get("functions")
        source = spec["source"]
        tree, compiled = _compile(source, reusable=functions is not None)
        definitions = []
        if functions is not None:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    _check_def(node)
                    definitions.append(node)
            _restore(functions, scope)
        try:
            # Source is executed only inside the already restricted worker.
            exec(compiled, scope)  # noqa: S102
        except _Ended:
            pass
        state = scope.get("state")
        if type(state) is not dict:
            raise TypeError("state must remain a JSON dictionary")
        _keys(state)
        encoded_state = _encode_state(state)
        if len(encoded_state) > spec["max_state"]:
            raise ValueError("state exceeds 8192 bytes")
        state = json.loads(encoded_state)
        extra = {}
        if functions is not None:
            for node in definitions:
                value = scope.get(node.name)
                if (isinstance(value, FunctionType) and value.__code__.co_firstlineno == node.lineno
                        and value.__code__ in compiled.co_consts):
                    functions[node.name] = ast.get_source_segment(source, node)
            if len(_encode(functions)) > spec["max_functions"]:
                raise ValueError("Saved functions exceed 16 KiB. Shorten the definitions.")
            extra["functions"] = functions
        if preview:
            h, w, rgb = preview[0]
            # Bounded raw pixels. Host never decodes an untrusted image file.
            for i in range(0, len(rgb), 32768):
                _send("pixels", data=base64.b64encode(rgb[i:i+32768]).decode("ascii"))
            extra["display_shape"] = [h, w]
        if zoom_boxes:
            extra["zoom_box"] = zoom_boxes[0]
        _send("done", state=state, **extra)
    except BaseException as exc:  # noqa: BLE001 - include SystemExit from a segment
        line = getattr(exc, "lineno", None)
        tb = exc.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_filename == "segment.py":
                line = tb.tb_lineno
            tb = tb.tb_next
        where = f"line {line}: " if line else ""
        if isinstance(exc, SyntaxError):
            _send("exception", error=(
                f"SyntaxError at line {line or 1}, column {exc.offset or 1}: {exc.msg}. "
                "No actions executed. Fix the Python in run_python's code field."
            )[:750])
            return
        _send("exception", error=f"{where}{type(exc).__name__}: {exc}"[:750])


if __name__ == "__main__":
    _fd = int(sys.argv[1])
    _reader = os.fdopen(_fd, "rb", closefd=False)
    sys.path.extend(("/packages", "/"))
    import cv2
    import numpy as np
    from policy_worker import _restrict

    cv2.setNumThreads(1)
    _restrict()
    _run()
