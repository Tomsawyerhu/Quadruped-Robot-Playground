"""One model-facing Python tool. The original Go2Tools owns every robot action."""

from __future__ import annotations

from base64 import b64encode
import json
import os
from contextlib import ExitStack

from pole_codex_agent import _tool_result
from segment_bev import BevMapTracker, _read_pose_and_scan
from segment_prompts import DEFAULT_PROMPT, instructions
from segment_protocol import CURRENT_PROMPT, MAX_ZOOM_SIDE, MAX_ZOOM_SPAN, MIN_ZOOM_SPAN, Options
from segment_sandbox import execute_segment

CHUNK = 8
RUN_DESCRIPTION = (
    "Execute one short top-level Python snippet on the current robot. "
    "Use robot.<method>(...), robot.rgb(), state and print(). "
    "Return source code, without markdown or a wrapper function."
)
RUN_ZOOM_DESCRIPTION = (
    f" High-res zoom is enabled: call robot.zoom(x0, y0, x1, y1) (or zoom(...)) only when a distant "
    f"detail is genuinely unclear (do not call routinely every step), with normalized [0, 1] coordinates "
    f"and width/height in [{MIN_ZOOM_SPAN:g}, {MAX_ZOOM_SPAN:g}]. A zoomed crop only magnifies the view "
    "and does NOT mean the object is physically close."
)
RUN = {
    "name": "run_python",
    "description": RUN_DESCRIPTION,
    "inputSchema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Nonempty Python source."}
        },
        "required": ["code"],
        "additionalProperties": False,
    },
}


def run_catalog(*, hires_zoom=False):
    """Return the model-facing outer tool schema for one segment configuration.

    Keep the frozen base ``RUN`` schema unchanged for old archives. The zoom
    affordance is added only to runs that actually pass the high-resolution
    camera option to the sandbox, so disabled experiments cannot advertise a
    function that would raise ``NameError``.
    """
    if not hires_zoom:
        return RUN
    return {**RUN, "description": RUN_DESCRIPTION + RUN_ZOOM_DESCRIPTION}


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _compact(value, limit):
    # Full query values are available in Python and on disk. Bound the text
    # replayed to the next model turn, especially for lidar and motor telemetry.
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(text) <= limit:
        return value
    return {"truncated": True, "preview": text[:limit], "characters": len(text)}


def _crop_hires_zoom(rgb_or_jpeg, box):
    """Crop normalized [x0, y0, x1, y1] from high-res RGB (or fallback JPEG) into crisp JPEG bytes."""
    import io
    import numpy as np
    from PIL import Image

    if rgb_or_jpeg is None:
        raise RuntimeError("High-resolution camera frame is unavailable")
    if isinstance(rgb_or_jpeg, (bytes, bytearray)):
        with Image.open(io.BytesIO(rgb_or_jpeg)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(rgb_or_jpeg, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("High-resolution frame must be HxWx3 RGB")
    rgb = rgb[:, :, :3]
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("zoom box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    if (x1 - x0) > MAX_ZOOM_SPAN + 1e-9 or (y1 - y0) > MAX_ZOOM_SPAN + 1e-9:
        raise ValueError(f"zoom box width and height must each be at most {MAX_ZOOM_SPAN:g}")
    if (x1 - x0) < MIN_ZOOM_SPAN - 1e-9 or (y1 - y0) < MIN_ZOOM_SPAN - 1e-9:
        raise ValueError(f"zoom box width and height must each be at least {MIN_ZOOM_SPAN:g}")
    c0 = max(0, min(w - 1, int(round(x0 * w))))
    r0 = max(0, min(h - 1, int(round(y0 * h))))
    c1 = max(c0 + 1, min(w, int(round(x1 * w))))
    r1 = max(r0 + 1, min(h, int(round(y1 * h))))
    crop = np.ascontiguousarray(rgb[r0:r1, c0:c1])
    ch, cw = crop.shape[:2]
    if max(ch, cw) > MAX_ZOOM_SIDE:
        scale = MAX_ZOOM_SIDE / float(max(ch, cw))
        new_w = max(1, min(MAX_ZOOM_SIDE, int(round(cw * scale))))
        new_h = max(1, min(MAX_ZOOM_SIDE, int(round(ch * scale))))
        try:
            import cv2
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        except ModuleNotFoundError:
            crop = np.asarray(
                Image.fromarray(crop, mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
    buf = io.BytesIO()
    Image.fromarray(crop, mode="RGB").save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def python_feedback(data):
    """Translate SDK correction hints to the Python calling convention."""
    feedback = data.get("execution_feedback")
    if isinstance(feedback, dict) and isinstance(feedback.get("invalid_action"), str):
        detail = feedback["invalid_action"]
        for old, new in [
            ('Pose({"flag":false})', "robot.Pose(False)"),
            ("Pose(true)", "robot.Pose(True)"),
            ("StandUp({})", "robot.StandUp()"),
            ("RiseSit({})", "robot.RiseSit()"),
        ]:
            detail = detail.replace(old, new)
        feedback["invalid_action"] = detail
    return data


class SegmentTools:
    chunk = CHUNK

    def __init__(self, base, *, prompt_version=None, options=None):
        self.base = base
        self.output = base.output
        self.report = base.report
        self.per_call = self.report.get("history_policy") == "full"
        self.receipt_files = []
        self._images = []
        self.sdk2 = base.sdk2
        self.limit = base.limit
        self.schemas = {e["name"]: e["inputSchema"] for e in base.catalog}
        if prompt_version is None:
            prompt_version = os.environ.get(
                "GO2_SEGMENT_PROMPT", CURRENT_PROMPT if self.per_call else DEFAULT_PROMPT
            )
        if options is None:
            raw_options = os.environ.get("GO2_SEGMENT_OPTIONS")
            options = Options.read(json.loads(raw_options)) if raw_options else (
                Options() if prompt_version == CURRENT_PROMPT else Options.legacy()
            )
        elif isinstance(options, dict):
            options = Options.read(options)
        self.options = options
        self.catalog = [run_catalog(hires_zoom=self.options.hires_zoom)]
        self.instructions = instructions(
            base.description,
            base.catalog,
            self.limit,
            self.chunk,
            history_s=base.sdk2.native.window,
            fields=base.sdk2.native.fields,
            prompt_version=prompt_version,
            options=self.options,
        )
        if self.report.get("visual_mode") == "automatic":
            self.instructions += (
                "\nFirst-person vision is included in the initial observation and from motion "
                "actions. RGB camera-read methods are unavailable, so do not request a duplicate "
                "RGB frame."
            )
        self.state = {}
        self.functions = {} if self.options.reuse_functions else None
        self._bev_tracker = BevMapTracker() if self.options.bev_map else None
        self.bev_urls: set[str] = set()
        self.report.update(
            agent_mode="segment",
            segment_prompt=prompt_version,
            segment_limit=self.chunk,
            segments=0,
            text_segments=0,
            segment_errors=0,
            robot_tool_calls=0,
            robot_tool_errors=0,
            non_robot_steps=0,
            segment_log="segments.jsonl",
        )
        if self.options.api_turn_budget:
            self.report["turn_budget"] = "api_calls"
        if prompt_version == CURRENT_PROMPT or self.options != Options.legacy():
            self.report["segment_options"] = self.options.record()

    @property
    def status(self):
        return self.base.status

    @property
    def frame(self):
        return self.base.frame

    @property
    def _jpeg(self):
        return self.base._jpeg

    def __enter__(self):
        with ExitStack() as stack:
            stack.enter_context(self.base)
            self.log = stack.enter_context(
                (self.output / "segments.jsonl").open("x", encoding="utf8", buffering=1)
            )
            (self.output / "task_prompt.txt").write_text(
                self.instructions + "\n", encoding="utf8"
            )
            (self.output / "segment_catalog.json").write_text(
                _json({"outer": self.catalog, "robot": self.base.catalog}) + "\n",
                encoding="utf8",
            )
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)

    def initial(self):
        if self._bev_tracker is not None:
            self._update_bev()
        return self.base.initial()

    def _update_bev(self):
        if self._bev_tracker is None:
            return
        pose, points_m = _read_pose_and_scan(self.base, self.sdk2)
        self._bev_tracker.update(self.frame, pose, points_m)

    def _capture_hires_source(self):
        hook = getattr(self.base, "_hires_rgb", None)
        if callable(hook):
            return hook()
        native = getattr(self.sdk2, "native", self.sdk2)
        ep = getattr(native, "ep", None)
        cap = getattr(ep, "capture_hires_rgb", None)
        if callable(cap):
            return cap()
        return self._worker_frame()

    def begin_receipt(self):
        self.receipt_files.clear()
        self._images.clear()

    def capture(self, receipt, *, is_query, action=True):
        """Forward only images the corresponding single SDK call returned."""
        if not self.per_call:
            return
        if self.options.max_fpv_views is not None and (is_query or not action):
            return
        for item in receipt["content"]:
            if item["type"] == "image":
                self._images.append(item)
                self.receipt_files.append(
                    f"sdk2_query_{self.report['sdk2_queries']:04d}.jpg"
                    if is_query else self.base._camera
                )

    def trim_fpv_images(self):
        """Retain at most the latest max_fpv_views first-person camera images for this snippet."""
        cap = self.options.max_fpv_views
        if self.per_call and cap is not None and len(self._images) > cap:
            self._images = self._images[-cap:]
            self.receipt_files = self.receipt_files[-cap:]

    def _view(self, **extra):
        obs = {k: v for k, v in self.base._observation.items() if k != "frame_id"}
        result = _tool_result(
            dict(**obs, **self.base._budget(), state=self.state, **extra),
            None if self.per_call else self._jpeg,
            error="error" in extra,
        )
        result["content"].extend(self._images)
        return result

    def _record(self, row):
        n = self.report["api_steps"]
        if n != self.report["robot_tool_calls"] + self.report["non_robot_steps"]:
            raise RuntimeError("Inconsistent segment budget")
        row.update(end_step=n, end_frame=self.frame, status=self.status)
        self.log.write(_json(row) + "\n")

    def invalid(self, message):
        self.begin_receipt()
        if self.status is not None:
            return self._view()
        index = self.report["api_steps"]
        self.base.invalid(message)
        self.report["non_robot_steps"] += 1
        self.base._turns_used = getattr(self.base, "_turns_used", 0) + 1
        if self.options.api_turn_budget and self.status is None and self.base._turns_used >= self.limit:
            self.base._finish("step_limit")
        self._record(dict(start_step=index, kind="invalid_response", error=message))
        return self._view(
            error=message,
            instruction=(
                "Episode has NOT ended (episode_ended=False). Do not output plain-text summaries; "
                "use exactly one run_python call with executable Python code."
            ),
        )

    def _dispatch(self, name, args, kwargs):
        schema = self.schemas.get(name)
        if schema is None:
            return self.base.invalid(
                "Unknown robot method. Use the declared Python methods."
            )
        names = list(schema["properties"])
        if name == "submit_answer":
            if len(args) == 1 and not kwargs and isinstance(args[0], (list, dict)) and args[0]:
                try:
                    args = [json.dumps(args[0], ensure_ascii=False, allow_nan=False, separators=(",", ":"))]
                except (TypeError, ValueError, OverflowError, RecursionError):
                    pass
            elif len(args) == 2 and not kwargs and all(isinstance(a, str) and a.strip() for a in args):
                args = [json.dumps([a.strip() for a in args], ensure_ascii=False, allow_nan=False, separators=(",", ":"))]
            elif not args and set(kwargs) == {"answer"} and isinstance(kwargs["answer"], (list, dict)) and kwargs["answer"]:
                try:
                    kwargs = {"answer": json.dumps(kwargs["answer"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))}
                except (TypeError, ValueError, OverflowError, RecursionError):
                    pass
        values = dict(zip(names, args))
        if len(args) > len(names) or values.keys() & kwargs.keys():
            # Malformed submissions still consume the single submission chance.
            if name in ("submit_answer", "submit_target_image"):
                return self.base.call(name, {"invalid_arguments": True})
            return self.base.invalid(
                "Extra or duplicated positional argument. Use named arguments."
            )
        return self.base.call(name, {**values, **kwargs})

    def _worker_frame(self):
        """Only a verified interrupted prefix can supply a historical worker frame."""
        return self._jpeg

    def call(self, name, args, *, transport="tool"):
        self.begin_receipt()
        if self.status is not None:
            return self._view()
        if (
            name != RUN["name"]
            or type(args) is not dict
            or set(args) != {"code"}
            or not isinstance(args["code"], str)
        ):
            return self.invalid(
                "run_python requires exactly one string argument named code."
            )
        report = self.report
        start = report["api_steps"]
        frame = self.frame
        report["segments"] += 1
        number = report["segments"]
        calls = []
        preview = []
        source = args["code"]
        # Capture the source before any physical actions. Keep the wire response
        # intact in the existing transport logs, including any malformed calls.
        file = f"segment_{number:03d}.py"
        (self.output / file).write_bytes(source.encode("utf-8", "backslashreplace"))

        def invoke(tool, positional, keywords):
            before = report["api_steps"]
            previous = self.frame
            if self.status is not None or before - start >= self.chunk:
                raise RuntimeError("Sandbox requested a call beyond segment boundary")
            reads = report["sdk2_queries"]
            receipt = self._dispatch(tool, positional, keywords)
            action = self.frame != previous
            self.capture(receipt, is_query=report["sdk2_queries"] > reads, action=action)
            if action and self._bev_tracker is not None:
                self._update_bev()
            if report["api_steps"] != before + 1:
                raise RuntimeError("Robot call did not charge one step")
            data = json.loads(receipt["content"][0]["text"])
            python_feedback(data)
            invalid = (
                receipt["isError"]
                or "error" in data
                or bool((data.get("execution_feedback") or {}).get("invalid_action"))
            )
            report["robot_tool_calls"] += 1
            report["robot_tool_errors"] += int(invalid)
            images = [v["data"] for v in receipt["content"] if v["type"] == "image"]
            calls.append(
                dict(
                    step=before + 1,
                    tool=tool,
                    args=positional,
                    kwargs=keywords,
                    frame_before=previous,
                    frame_after=self.frame,
                    error=invalid,
                    reply=data,
                    images=len(images),
                )
            )
            preview.append(
                dict(
                    step=before + 1,
                    tool=tool,
                    ok=not invalid,
                    result=data if self.per_call else _compact(data, 1024),
                    **({"images": len(images)} if self.per_call else {}),
                )
            )
            ended = self.status is not None or len(calls) >= self.chunk
            frame_jpeg = self._worker_frame() if action or images else None
            if images and frame_jpeg is not self._jpeg and self._jpeg is not None:
                # Motion receipts include the camera too. Historical query images
                # with different contents are left intact.
                from base64 import b64encode
                live = b64encode(self._jpeg).decode("ascii")
                archived = b64encode(frame_jpeg).decode("ascii")
                images = [archived if item == live else item for item in images]
            return (
                dict(data, _images=images) if images else data,
                frame_jpeg if action else None,
                ended,
            )

        if self._bev_tracker is not None and self._bev_tracker._last_frame is None:
            self._update_bev()
        exec_kwargs = {}
        if self.options.display:
            exec_kwargs["display"] = True
        if self.options.reuse_functions:
            exec_kwargs["functions"] = self.functions
        if self.options.submit_guard:
            exec_kwargs["submit_guard"] = True
        if self.options.hires_zoom:
            exec_kwargs["hires_zoom"] = True
            exec_kwargs["on_zoom"] = lambda box: _crop_hires_zoom(self._capture_hires_source(), box)
        result = execute_segment(
            source,
            self.state,
            self._worker_frame(),
            invoke,
            **exec_kwargs,
        )
        self.trim_fpv_images()
        display_jpeg = result.pop("preview", None)
        zoom_jpeg = result.pop("zoom_jpeg", None)
        zoom_box = result.pop("zoom_box", None)
        updated_functions = result.pop("functions", None)
        display_file = None
        if display_jpeg is not None:
            if not self.options.display or not result["ok"]:
                raise RuntimeError("Unexpected display preview from segment sandbox")
            display_file = f"segment_{number:03d}_display.jpg"
            (self.output / display_file).write_bytes(display_jpeg)
            self._images.append(
                dict(
                    type="image",
                    data=b64encode(display_jpeg).decode("ascii"),
                    mimeType="image/jpeg",
                )
            )
            self.receipt_files.append(display_file)
            result["display_image"] = display_file
        zoom_file = None
        if zoom_jpeg is not None:
            if not self.options.hires_zoom or not result["ok"]:
                raise RuntimeError("Unexpected zoom image from segment sandbox")
            zoom_file = f"segment_{number:03d}_zoom.jpg"
            (self.output / zoom_file).write_bytes(zoom_jpeg)
            self._images.append(
                dict(
                    type="image",
                    data=b64encode(zoom_jpeg).decode("ascii"),
                    mimeType="image/jpeg",
                )
            )
            self.receipt_files.append(zoom_file)
            result["zoom_image"] = zoom_file
            result["zoom_box"] = zoom_box
        bev_file = None
        if self._bev_tracker is not None:
            self._update_bev()
            bev_jpeg = self._bev_tracker.render_jpeg()
            bev_file = f"segment_{number:03d}_bev.jpg"
            (self.output / bev_file).write_bytes(bev_jpeg)
            bev_b64 = b64encode(bev_jpeg).decode("ascii")
            self.bev_urls.add("data:image/jpeg;base64," + bev_b64)
            self._images.append(
                dict(
                    type="image",
                    data=bev_b64,
                    mimeType="image/jpeg",
                )
            )
            self.receipt_files.append(bev_file)
            result["bev_map_image"] = bev_file
        if self.options.reuse_functions:
            if result["ok"] and updated_functions is not None:
                self.functions = updated_functions
            result["saved_functions"] = sorted(self.functions)
        if transport == "text" and not result["ok"] and isinstance(result.get("error"), str):
            if result["error"].startswith("SyntaxError"):
                result["error"] += (
                    " Do NOT output plain-text summaries or claim completion — the episode has NOT ended "
                    "(episode_ended=False). Call run_python with executable Python code to continue or submit."
                )
        if not calls:
            # A local vision-only computation is legal. Like a malformed reply
            # it costs one step, but it is not an invalid movement.
            report["non_robot_steps"] += 1
            if not result["ok"]:
                self.base.invalid(result["error"])
            else:
                report["api_steps"] += 1
                self.base._write(
                    dict(
                        step=report["api_steps"],
                        frame_id=self.frame,
                        segment=number,
                        computation_only=True,
                    )
                )
                self.base._finish()
        self.base._turns_used = getattr(self.base, "_turns_used", 0) + 1
        if self.options.api_turn_budget and self.status is None and self.base._turns_used >= self.limit:
            self.base._finish("step_limit")
        self.state = result["state"]
        report["segment_errors"] += int(not result["ok"])
        self._record(
            dict(
                start_step=start,
                start_frame=frame,
                kind="python",
                transport=transport,
                segment=number,
                source=file,
                calls=calls,
                **result,
            )
        )
        extra = dict(
            steps_used=report["api_steps"] - start,
            calls=preview,
            stdout=result["stdout"],
            segment_limit_reached=len(calls) == self.chunk,
        )
        if display_file is not None:
            extra["display_image"] = display_file
        if zoom_file is not None:
            extra["zoom_image"] = zoom_file
            extra["zoom_box"] = zoom_box
        if bev_file is not None:
            extra["bev_map_image"] = bev_file
        if self.options.reuse_functions:
            extra["saved_functions"] = sorted(self.functions)
        if not result["ok"]:
            extra["error"] = result["error"]
        return self._view(**extra)
