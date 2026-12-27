"""Synchronous, in-process Go2 simulator tools for a one-call-per-turn agent."""

import ast
import json
import os
import re
from collections import deque
from base64 import b64encode
from copy import deepcopy
from math import isfinite
from segment_protocol import CURRENT_PROMPT, MAX_ZOOM_SPAN, MIN_ZOOM_SPAN, text_source

from codex_tool_trace import _record
from pole_codex_agent import (
    _EXTENDED_MOTION_STEP_CAP,
    _SDK2_FRAME_QUERIES,
    _available_tools,
    _sdk2_catalog,
    _sdk2_instructions,
    _sdk2_query,
    _snapshot,
    _submit_answer,
    _submit_target_image,
    _tool_result,
)
from go2_sdk2 import CAMERA


def public_tools(sim):
    return [
        dict(
            type="function",
            name=t["name"],
            description=t["description"],
            parameters=t["inputSchema"],
            strict=True,
        )
        for t in sim.catalog
    ]


_TERRA = {"terra_react", "terra_codex"}
_DEFAULT = "Use JSON null for the default."


def terra_wire_tools(tools):
    """Serialize the flat SDK2 tool catalog for Terra's all-properties-required strict mode."""
    wire = deepcopy(tools)
    for tool in wire:
        schema = tool["parameters"]
        props = schema["properties"]
        optional = props.keys() - set(schema["required"])
        for key in optional:
            spec = props[key]
            types = spec["type"]
            types = [types] if isinstance(types, str) else types
            spec["type"] = types if "null" in types else [*types, "null"]
            if "enum" in spec and None not in spec["enum"]:
                spec["enum"].append(None)
            description = spec.get("description", "").replace("Omit for 1 second.", "Default 1 second.")
            spec["description"] = (description + " " + _DEFAULT).strip()
        if optional:
            tool["description"] = tool["description"].replace(
                "Omit unused pairs.", "Set both fields of each unused pair to null."
            ) + " Include every field. " + _DEFAULT
        schema["required"] = list(props)
        schema["additionalProperties"] = False
        tool["strict"] = True
    return wire


def execution_arguments(provider, schema, args):
    """Resolve Terra's explicit defaults only at execution, leaving model text intact.

    Accept the SDK schema or its saved strict wire equivalent for offline verification.
    Unknown and required arguments still go through ordinary validation.
    """
    if provider not in _TERRA:
        return args
    optional = set(schema["properties"]) - set(schema["required"])
    for name, spec in schema["properties"].items():
        if (isinstance(spec["type"], list) and "null" in spec["type"]
                and spec.get("description", "").endswith(_DEFAULT)):
            optional.add(name)
    return {k: v for k, v in args.items() if v is not None or k not in optional}


def _parse_error(record):
    status = record["json_status"]
    if status in ("valid", "empty_object"):
        return None
    raw = record.get("raw_arguments") or ""
    if status == "invalid_json":
        num = re.search(r'"([a-zA-Z_]+)"\s*:\s*(-?00\.\d+)', raw)
        if num:
            return (
                f"invalid number in {num[1]} ({num[2]}). JSON fractions use one leading zero, "
                "for example 0.25 or -0.25. Retry with all required fields."
            )
        return f"Invalid JSON at column {record.get('json_column', '?')}. Send one JSON object."
    return "Arguments must be one JSON object. Send all required fields."


_CODE_HINT_RE = re.compile(
    r"\b(?:robot|np|cv2|math)\.[A-Za-z_]|\bstate\s*[\.\[]|"
    r"^\s*(?:import|from|def|class|for|while|elif|except|return)\b|"
    r"print\s*\(|^\s*[\{\[]|^\s*[A-Za-z_]\w*\s*=(?!=)",
    re.MULTILINE,
)


def _looks_like_code(source):
    try:
        ast.parse(source)
        return True
    except SyntaxError:
        return bool(_CODE_HINT_RE.search(source))


def text_segment_call(output, turn, *, prompt_version=CURRENT_PROMPT):
    """Bind one plain Python submission to the same tool, preserving wire logs.

    Python parsing and execution happen in the worker. JSON wrappers are not
    unwrapped; the isolated worker rejects JSON inputs with a format error.
    Obvious natural-language prose summaries (e.g. "OK. DONE.") are not routed
    as fake Python snippets; they fall through to the no-call-turn hint instead.
    """
    from hashlib import sha256

    if len(output) != 1:
        return None
    message = output[0]
    if (message.get("type") != "message" or message.get("role") != "assistant"
            or message.get("status", "completed") != "completed"):
        return None
    parts = message.get("content")
    if not isinstance(parts, list) or len(parts) != 1 or parts[0].get("type") != "output_text":
        return None
    source = parts[0].get("text")
    if not isinstance(source, str) or not source.strip():
        return None
    fenced = False
    if re.match(r"\s*<run_python\b", source, re.IGNORECASE):
        xml_wrapped = re.fullmatch(
            r"\s*<run_python\b[^>]*>\s*(.*?)\s*</run_python>\s*",
            source,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not xml_wrapped:
            return None
        inner = xml_wrapped[1]
        if (
            not inner.strip()
            or "</run_python>" in inner.lower()
            or re.search(r"<run_python\b", inner, re.IGNORECASE)
        ):
            return None
        source = inner
        fenced = True
    fence = chr(96) * 3
    if fence in source:
        found = re.fullmatch(r"\s*" + fence + r"(?:python|py)?[ \t]*\r?\n(.*?)(?:\r?\n)?" + fence + r"\s*",
                             source, flags=re.IGNORECASE | re.DOTALL)
        if not found or fence in found[1] or not found[1].strip():
            return None
        source = found[1]
        fenced = True
    if not fenced and not _looks_like_code(source):
        return None
    ident = f"seg_{turn}_" + sha256(source.encode("utf8", "surrogatepass")).hexdigest()[:18]
    return dict(type="function_call", name="run_python", call_id="call_" + ident, id="fc_" + ident,
                status="completed", arguments=json.dumps({"code": source}, separators=(",", ":")))


def assistant_history(output, call):
    """Retain visible model text. Rejected calls cannot be sent as unmatched functions."""
    parts = []
    for item in output:
        if item.get("type") == "message" and item.get("role") == "assistant":
            for part in item.get("content", []):
                if part.get("type") == "output_text" and isinstance(part.get("text"), str) and part["text"]:
                    parts.append(dict(type="output_text", text=part["text"]))
        elif item.get("type") == "function_call" and call is None:
            name = item.get("name") or "unknown"
            args = item.get("arguments")
            args_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            parts.append(dict(type="output_text", text=f"[Rejected tool call: {name}({args_text})]"))
    return [dict(type="message", role="assistant", content=parts)] if parts else []


def public_call(output, call):
    # A plain-text Python submission has a private MCP routing ID only.
    return call if any(item.get("type") == "function_call" for item in output) else None


def dispatch_tools(sim, turn, output, schemas, seen, secret, write_call):
    """Apply one completed model response. Return the public call (if usable) and its MCP receipt."""
    stats = sim.report
    segment = stats.get("agent_mode") == "segment"
    hint = (
        'Episode has NOT ended (episode_ended=False). Do NOT output plain-text summaries or claim completion. '
        'Call run_python once with {"code": "..."} containing executable Python code to continue or submit.'
    )
    calls = [item for item in output if item.get("type") == "function_call"]
    if not calls and segment:
        snippet = text_segment_call(output, turn, prompt_version=stats.get("segment_prompt", CURRENT_PROMPT))
        if snippet is not None and snippet["call_id"] not in seen:
            seen.add(snippet["call_id"])
            stats["text_segments"] = stats.get("text_segments", 0) + 1
            # Keep plain-text Python submissions in the same raw invocation
            # ledger as native function calls.  The transport marker preserves
            # the distinction while making tool-call counts and replay evidence
            # comparable across provider response formats.
            row = _record(snippet, secret)
            stats["raw_tool_calls"] += 1
            row.update(
                index=stats["raw_tool_calls"],
                step=stats["api_steps"] + 1 if sim.status is None else None,
                turn=turn,
                frame_binding="automatic",
                bound_frame=sim.frame,
                accepts_empty=False,
                transport="text",
            )
            before = stats["api_steps"]
            result = sim.call("run_python", json.loads(snippet["arguments"]), transport="text")
            if row["step"] is not None:
                stats["tool_calls"] += 1
            # Commit the raw text call only after the segment has produced its
            # complete simulator receipt. This keeps interrupted requests out
            # of the durable call ledger and preserves verified replay prefixes.
            write_call(row)
            step_cap = stats["step_cap"] * sim.chunk if stats.get("turn_budget") == "api_calls" else stats["step_cap"]
            if not 1 <= stats["api_steps"] - before <= sim.chunk or stats["api_steps"] > step_cap:
                raise RuntimeError("Incorrect text segment charge")
            return snippet, result
    if not calls:
        stats["no_call_turns"] += 1
        return None, sim.invalid(hint if segment else "No tool call. Select one available tool.")
    # Preserve every raw invocation, even if the episode ends partway through a batch.
    # Parallel calls are prohibited. Charge each rejected call in provider order.
    group = None
    for item in calls:
        row = _record(item, secret)
        name, ident = row["name"], row["call_id"]
        stats["raw_tool_calls"] += 1
        row.update(
            index=stats["raw_tool_calls"],
            step=stats["api_steps"] + 1 if sim.status is None else None,
            turn=turn,
            frame_binding="automatic",
            bound_frame=sim.frame,
            accepts_empty=name in schemas and not schemas[name]["required"],
        )
        if sim.status is not None:
            row["skipped"] = "episode_ended"
        elif len(calls) != 1:
            row["dispatch_error"] = "Send only one tool call per response. No tools executed."
        elif name not in schemas:
            row["dispatch_error"] = "Unknown tool. Choose a declared tool by its exact name."
            stats["unsupported_calls"] += 1
        elif not isinstance(item.get("call_id"), str) or not ident or ident in seen:
            row["dispatch_error"] = "Missing or duplicate call ID. Send a new call."
        else:
            error = _parse_error(row)
            if error:
                row["parser_error"] = error
                stats["argument_parse_errors"] += 1
                stats["invalid_number_errors"] += int("invalid number" in error)
        if segment:
            for key in ("parser_error", "dispatch_error"):
                if key in row:
                    row[key] += " " + hint
        seen.add(ident)
        write_call(row)
        if row["step"] is None:
            continue
        stats["tool_calls"] += 1
        error = row.get("dispatch_error") or row.get("parser_error")
        if not error:
            args = execution_arguments(stats.get("provider"), schemas[name], json.loads(row["raw_arguments"]))
            group = item, sim.call(name, args)
        elif (
            stats["single_submission"]
            and name in schemas
            and name in {"submit_answer", "submit_target_image"}
        ):
            # A malformed one-shot submission must never earn an extra try.
            group = None, sim.call(name, {"invalid_arguments": True})
        else:
            group = None, sim.invalid(error)
        if segment and not error:
            # A code submission may run several SDK commands. A submission
            # with no command still consumes one step, including syntax errors.
            charged = stats["api_steps"] - row["step"] + 1
            step_cap = stats["step_cap"] * sim.chunk if stats.get("turn_budget") == "api_calls" else stats["step_cap"]
            if not 1 <= charged <= sim.chunk or stats["api_steps"] > step_cap:
                raise RuntimeError("Segment exceeded its tool budget or consumed no steps.")
        elif not (
            not error
            and name == "Zoom"
            and getattr(sim, "hires_zoom", False)
            and stats["api_steps"] in (row["step"] - 1, row["step"])
        ) and stats["api_steps"] != row["step"]:
            raise RuntimeError("Tool call did not consume exactly one step.")
    return group


def _public_reply(result, **extra):
    """Keep internal frame bindings in the local logs only."""
    text = result["content"][0]
    data = json.loads(text["text"])
    data.pop("frame_id", None)
    if "frame_id" in str(data.get("error", "")):
        data["error"] = "Use only the declared arguments. The current view is selected automatically."
    data.update(extra)
    text["text"] = json.dumps(data, ensure_ascii=False, allow_nan=False)
    return result


_MAX_ACTION_ZOOMS_PER_FRAME = 2
ACTION_ZOOM_TOOL = {
    "name": "Zoom",
    "description": (
        f"Crop and magnify a region of the current first-person view from a 4x high-resolution "
        f"camera using normalized [0, 1] coordinates (0 <= x0 < x1 <= 1 left-to-right, "
        f"0 <= y0 < y1 <= 1 top-to-bottom, width and height each in [{MIN_ZOOM_SPAN:g}, {MAX_ZOOM_SPAN:g}]). "
        f"Does not move the robot or consume a step from your budget (up to {_MAX_ACTION_ZOOMS_PER_FRAME} free zooms "
        "per camera frame). Use selectively when a distant detail (small text, symbols, or a candidate target) "
        "is unclear. A magnified zoom crop does NOT mean the robot is physically close; submit_target_image "
        "evaluates only the full unzoomed first-person camera frame."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "x0": {"type": "number", "description": "Left normalized boundary in [0, 1)."},
            "y0": {"type": "number", "description": "Top normalized boundary in [0, 1)."},
            "x1": {
                "type": "number",
                "description": f"Right normalized boundary in (0, 1], with {MIN_ZOOM_SPAN:g} <= x1 - x0 <= {MAX_ZOOM_SPAN:g}.",
            },
            "y1": {
                "type": "number",
                "description": f"Bottom normalized boundary in (0, 1], with {MIN_ZOOM_SPAN:g} <= y1 - y0 <= {MAX_ZOOM_SPAN:g}.",
            },
        },
        "required": ["x0", "y0", "x1", "y1"],
        "additionalProperties": False,
    },
}


def _read_action_options(action_options=None):
    raw = action_options
    if raw is None:
        env = os.environ.get("GO2_ACTION_OPTIONS")
        raw = json.loads(env) if env else {}
    if not isinstance(raw, dict):
        raise ValueError("action_options must be a JSON object.")
    unknown = set(raw) - {"bev_map", "hires_zoom"}
    if unknown:
        raise ValueError(f"Unknown action_options: {sorted(unknown)}")
    for k, v in raw.items():
        if type(v) is not bool:
            raise ValueError(f"action_options.{k} must be a boolean.")
    return {
        "bev_map": bool(raw.get("bev_map", False)),
        "hires_zoom": bool(raw.get("hires_zoom", False)),
    }


def _tool_instructions(
    description, sdk2, limit, photo, answer, single, *, provider=None, hires_zoom=False
):
    example = "0.25" if "MoveForward" in sdk2.actions else "0.25 and -0.25"
    protocol = sdk2.instructions
    if provider in _TERRA:
        protocol = protocol.replace(
            "For straight motion send only speed_m_s and optionally duration_s.",
            "For straight motion set lateral, lateral_m_s, turn and yaw_rad_s to null.",
        ).replace(
            '{"speed_m_s":0,"turn":"right","yaw_rad_s":0.5}',
            '{"speed_m_s":0,"lateral":null,"lateral_m_s":null,"turn":"right","yaw_rad_s":0.5,"duration_s":null}',
        )
        protocol += " Supply every listed argument. Use unquoted JSON null for optional defaults."
    cost_clause = (
        f"Every robot tool call costs one step, including sensor queries, actions, submissions and "
        f"invalid calls (valid Zoom calls do not cost a step, up to {_MAX_ACTION_ZOOMS_PER_FRAME} per camera frame). "
        if hires_zoom
        else "Every tool call costs one step, including sensor queries, actions, submissions and invalid calls. "
    )
    text = (
        f"You are operating a simulated Unitree Go2. {description}\n{protocol}\n"
        "Use only the provided tools and egocentric observations. Each call uses the current "
        "observation automatically. Never supply a frame number. Make one call at a time. "
        f"Use valid JSON numbers with a leading zero for fractions such as {example}. "
        f"You have {limit} steps. {cost_clause}"
        "A turn without a usable call also costs one step. "
        "Queries do not advance simulation time. After a rejection, correct the indicated fields."
    )
    if photo:
        text += " Obtain a clear, unobstructed, front-facing view and call submit_target_image with {}."
    if answer:
        text += " Call submit_answer with only the answer field."
    if photo or answer:
        text += " Reserve one step for submission."
        if single:
            text += " Your first submission ends the episode, even if invalid."
        elif photo:
            text += " If the episode continues, move to a new view before retrying."
    return text + " After contact you may change course. Continue until episode_ended is true."


class Go2Tools:
    """Own a single SDK2 episode. The caller owns model transport and model logs."""

    def __init__(
        self,
        sdk2,
        output,
        report,
        description,
        submit_answer=None,
        submit_target_image=None,
        single_submission=False,
        action_options=None,
    ):
        self.limit = report["step_cap"]
        if type(self.limit) is not int or not 1 <= self.limit <= _EXTENDED_MOTION_STEP_CAP:
            raise ValueError(f"step_cap must be an integer from 1 to {_EXTENDED_MOTION_STEP_CAP}.")
        answer, photo = submit_answer is not None, submit_target_image is not None
        if single_submission and answer == photo:
            raise ValueError("Single submission needs exactly one answer or photo tool.")
        self.sdk2 = sdk2
        self.description = description
        self._tool_steps = report.get("turn_budget") == "tool_calls"
        # Code-as-Policy uses the inner robot-call budget. Every SDK2 method,
        # including a read-only query, consumes one of those calls and one
        # benchmark step. The old action harness keeps its per-frame free-read
        # allowance under ``tool_calls``.
        self._segment_steps = report.get("turn_budget") in ("robot_calls", "api_calls")
        is_segment = report.get("agent_mode") == "segment"
        act_opts = {"bev_map": False, "hires_zoom": False} if is_segment else _read_action_options(action_options)
        self.action_options = act_opts
        self.bev_map = act_opts["bev_map"]
        self.hires_zoom = act_opts["hires_zoom"]
        self.per_call = bool(self.bev_map or self.hires_zoom)
        self.receipt_files = []
        self.bev_urls = set()
        self._bev_count = 0
        self._bev_dirty = False
        self._frame_zooms = 0
        if self.bev_map:
            from segment_bev import BevMapTracker
            self._bev_tracker = BevMapTracker()
        else:
            self._bev_tracker = None
        self.output = output
        self.report = report
        self._answer = submit_answer
        self._photo = submit_target_image
        self._submitted = set()
        self._recent = deque(maxlen=12)
        self._transcript = None
        self._reads = 0
        self._turns_used = 0
        self.frame = 0
        self.status = None
        visual_mode = report.get("visual_mode", os.environ.get("GO2_VISUAL_MODE", "on-demand"))
        if visual_mode not in {"automatic", "on-demand"}:
            raise ValueError("visual_mode must be 'automatic' or 'on-demand'.")
        # In automatic mode the simulator binds the latest first-person frame to
        # every motion receipt. Keeping camera reads out of the model-facing
        # catalog prevents redundant calls that consume a decision step. The
        # SDK2 camera implementation remains enabled internally, so the same
        # frame is still captured and returned after every action.
        tools = _sdk2_catalog(sdk2)
        exposed_tools = [
            tool for tool in tools
            if visual_mode != "automatic" or tool["name"] not in CAMERA
        ]
        self.catalog = _available_tools(
            False, False, answer, True, photo, exposed_tools, single_submission
        )
        if self.hires_zoom:
            self.catalog = [*self.catalog, deepcopy(ACTION_ZOOM_TOOL)]
        if self._tool_steps:
            self.instructions = _tool_instructions(
                description, sdk2, self.limit, photo, answer,
                single_submission, provider=report.get("provider"),
                hires_zoom=self.hires_zoom,
            )
        else:
            self.instructions = _sdk2_instructions(
                description, sdk2.instructions, self.limit, photo, answer, True, single_submission
            )
        if visual_mode == "automatic":
            self.instructions += (
                " First-person vision is included in the initial observation and after every "
                "motion action. RGB camera-read methods are unavailable, so do not request a duplicate "
                "RGB frame."
            )
        if not is_segment:
            self.instructions += (
                "\nObserve the current image and the last tool result. "
                "Select exactly one useful tool per response. Reassess progress after every action. "
                "Use a native function call. A text-only response wastes one decision."
            )
            if self.hires_zoom:
                self.instructions += (
                    f"\nHigh-resolution visual zoom is enabled via Zoom(x0, y0, x1, y1) using normalized "
                    f"coordinates 0 <= x0 < x1 <= 1 (left to right) and 0 <= y0 < y1 <= 1 (top to bottom), "
                    f"with width and height each in [{MIN_ZOOM_SPAN:g}, {MAX_ZOOM_SPAN:g}] (e.g. "
                    f'{{"x0":0.30,"y0":0.20,"x1":0.65,"y1":0.55}}). Use Zoom selectively only when a specific '
                    "distant detail (such as small text, symbols, or a candidate target) is genuinely unclear "
                    "in the first-person view; do not call it routinely on every step. Use a slightly generous "
                    f"box with margin on your first zoom so the target is not clipped. Up to {_MAX_ACTION_ZOOMS_PER_FRAME} "
                    "Zoom calls per camera frame are free (do not move the robot or cost a step from your budget). "
                    "Important: Zoom returns a magnified crop, so an object appearing large in a zoomed image "
                    "does NOT mean the robot is physically close; submit_target_image evaluates only the full "
                    "unzoomed first-person camera frame, so always move physically close enough before submitting."
                )
            if self.bev_map:
                self.instructions += (
                    "\nA 2D top-down odometry+LiDAR minimap (BEV) is also appended with observations "
                    "(only the latest minimap is kept in context): +X forward (up), +Y left, green circle = "
                    "start (0, 0), blue polyline = driven path, orange arrow = current robot pose and heading, "
                    "gray dots = accumulated LiDAR obstacles, red dots = current LiDAR obstacles."
                )
        self._allowed = {tool["name"] for tool in self.catalog}
        self._queries = {tool["name"] for tool in exposed_tools} - set(sdk2.actions)
        report.update(
            api_steps=0,
            actions_executed=0,
            invalid_actions=0,
            camera_steps=0,
            executed_sim_s=0.0,
            frame_binding="automatic",
            visual_mode=visual_mode,
            automatic_fpv=visual_mode == "automatic",
            sdk2_queries=0,
            sdk2_query_log="sdk2_queries.jsonl",
            sdk2_tools=[t["name"] for t in exposed_tools],
            answer_submissions=[],
            single_submission=single_submission,
        )
        if self.per_call:
            report["action_options"] = dict(self.action_options)
        if self.hires_zoom:
            report["zoom_calls"] = 0
        if photo:
            report["target_image_submissions"] = []

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self._transcript = (self.output / "agent_transcript.jsonl").open("x", encoding="utf-8", buffering=1)
        if self.per_call:
            (self.output / "task_prompt.txt").write_text(self.instructions + "\n", encoding="utf-8")
        try:
            self._observe()
        except BaseException:
            self._transcript.close()
            raise
        return self

    def __exit__(self, *exc):
        self._transcript.close()
        self.report["executed_sim_s"] = round(self.report["executed_sim_s"], 6)

    def _observe(self):
        self.frame = self.report["api_steps"]
        self._observation, self._jpeg, self._camera = _snapshot(self.sdk2.observe, self.output, self.frame)
        self.report["camera_steps"] += int(self._jpeg is not None)
        self._reads = 0
        self._frame_zooms = 0
        if self._bev_tracker is not None:
            self._update_bev()
            self._bev_dirty = True

    def _update_bev(self):
        if self._bev_tracker is None:
            return
        from segment_bev import _read_pose_and_scan
        pose, points_m = _read_pose_and_scan(self, self.sdk2)
        self._bev_tracker.update(self.frame, pose, points_m)

    def _capture_hires_source(self):
        hook = getattr(self, "_hires_rgb", None)
        if callable(hook):
            return hook()
        native = getattr(self.sdk2, "native", self.sdk2)
        ep = getattr(native, "ep", None)
        cap = getattr(ep, "capture_hires_rgb", None)
        if callable(cap):
            return cap()
        return self._jpeg

    def _attach_bev_if_needed(self, receipt):
        if (
            self._bev_tracker is None
            or self.status is not None
            or receipt.get("isError")
            or not (self._bev_dirty or self._bev_count == 0)
        ):
            return receipt
        self._update_bev()
        bev_jpeg = self._bev_tracker.render_jpeg()
        self._bev_count += 1
        self._bev_dirty = False
        bev_file = f"action_bev_{self._bev_count:04d}.jpg"
        (self.output / bev_file).write_bytes(bev_jpeg)
        bev_b64 = b64encode(bev_jpeg).decode("ascii")
        self.bev_urls.add("data:image/jpeg;base64," + bev_b64)
        receipt["content"].append(
            {"type": "image", "mimeType": "image/jpeg", "data": bev_b64}
        )
        self.receipt_files.append(bev_file)
        text_part = receipt["content"][0]
        data = json.loads(text_part["text"])
        data["bev_map_image"] = bev_file
        text_part["text"] = json.dumps(data, ensure_ascii=False, allow_nan=False)
        return receipt

    def _finalize_receipt(self, receipt):
        if not self.per_call:
            return receipt
        receipt = self._attach_bev_if_needed(receipt)
        expected = sum(1 for item in receipt["content"] if item.get("type") == "image")
        if len(self.receipt_files) != expected:
            raise RuntimeError(
                f"Action receipt_files mismatch: files={self.receipt_files} vs images={expected}"
            )
        return receipt

    def _finish(self, status=None):
        if status is None and self.report.get("turn_budget") != "api_calls" and self.report["api_steps"] >= self.limit:
            status = "step_limit"
        if status is not None:
            self.status = self.report["status"] = status

    def _budget(self):
        used = self._turns_used if self.report.get("turn_budget") == "api_calls" else self.report["api_steps"]
        return {
            "motion_decisions_left": max(0, self.limit - used),
            "episode_ended": self.status is not None,
        }

    def _view(self, **extra):
        data = {k: v for k, v in self._observation.items() if k != "frame_id"}
        return _tool_result({**data, **self._budget(), **extra}, self._jpeg)

    def initial(self):
        return self._view()

    def invalid(self, message):
        """Charge a turn with no usable tool without advancing simulation time."""
        self.receipt_files.clear()
        if self.status is not None:
            return _tool_result({"episode_ended": True, "motion_decisions_left": 0})
        self.report["api_steps"] += 1
        self.report["invalid_actions"] += 1
        self._write({"step": self.report["api_steps"], "frame_id": self.frame, "error": message})
        self._finish()
        return _tool_result({"error": message, **self._budget()}, error=True)

    def _write(self, record):
        self._transcript.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _zoom(self, args):
        if not isinstance(args, dict) or "frame_id" in args or set(args) != {"x0", "y0", "x1", "y1"}:
            return self.invalid("Zoom requires exactly x0, y0, x1, and y1.")
        if self._frame_zooms >= _MAX_ACTION_ZOOMS_PER_FRAME:
            return self.invalid(
                f"Zoom limit reached for the current camera frame (max {_MAX_ACTION_ZOOMS_PER_FRAME} per frame). "
                "Execute a motion action, sensor query, or submission instead of repeating Zoom."
            )
        vals = []
        for k in ("x0", "y0", "x1", "y1"):
            v = args[k]
            if type(v) not in (int, float) or not isfinite(float(v)):
                return self.invalid(f"Zoom {k} must be a finite number in [0, 1].")
            vals.append(float(v))
        from segment_tools import _crop_hires_zoom
        try:
            zoom_jpeg = _crop_hires_zoom(self._capture_hires_source(), vals)
        except ValueError as exc:
            return self.invalid(str(exc))
        self._frame_zooms += 1
        self.report["zoom_calls"] = self.report.get("zoom_calls", 0) + 1
        zoom_file = f"action_zoom_{self.report['zoom_calls']:04d}.jpg"
        (self.output / zoom_file).write_bytes(zoom_jpeg)
        box = [round(v, 4) for v in vals]
        self._write(
            {
                "step": self.report["api_steps"],
                "frame_id": self.frame,
                "tool": "Zoom",
                "zoom": self.report["zoom_calls"],
                "zoom_box": box,
                "zoom_image": zoom_file,
            }
        )
        self.receipt_files.append(zoom_file)
        reply = _tool_result(
            {
                "zoom_image": zoom_file,
                "zoom_box": box,
                "frame_zooms_left": _MAX_ACTION_ZOOMS_PER_FRAME - self._frame_zooms,
                **self._budget(),
            },
            zoom_jpeg,
        )
        return self._finalize_receipt(reply)

    def call(self, name, args):
        self.receipt_files.clear()
        if self.status is not None:
            return _tool_result({"episode_ended": True, "motion_decisions_left": 0})
        if name not in self._allowed:
            return self.invalid("Invalid simulator tool call.")
        if name == "Zoom" and self.hires_zoom:
            return self._zoom(args)
        # An explicit binding must never select a frame, even if the number matches.
        # An invalid binding goes through the usual query/submission rejection paths.
        bound = dict(args, frame_id=self.frame if "frame_id" not in args else None)
        if name in self._queries and (
            self._tool_steps or self._segment_steps or self._reads < _SDK2_FRAME_QUERIES
        ):
            return self._query(name, bound)
        if name == "submit_answer":
            reply, status = _submit_answer(
                bound,
                self.frame,
                self._camera,
                self._answer,
                self._transcript,
                self.report,
                self._recent,
                True,
            )
        elif name == "submit_target_image":
            reply, status = _submit_target_image(
                bound,
                self.frame,
                self._camera,
                self._jpeg,
                self._photo,
                self._submitted,
                self._transcript,
                self.report,
                self._recent,
            )
        else:
            return self._action(name, bound)
        self._finish(status)
        if self.per_call:
            for item in reply["content"]:
                if item.get("type") == "image":
                    self.receipt_files.append(self._camera)
        return self._finalize_receipt(_public_reply(reply))

    def _query(self, name, bound):
        # The query log records the number of decisions completed before this read.
        result = _sdk2_query(self.sdk2, name, bound, self.frame, self.output, self.report)
        if self.per_call:
            qfile = f"sdk2_query_{self.report['sdk2_queries']:04d}.jpg"
            for item in result["content"]:
                if item.get("type") == "image":
                    self.receipt_files.append(qfile)
        if not (self._tool_steps or self._segment_steps):
            self._reads += 1
            return self._finalize_receipt(_public_reply(result))
        self.report["api_steps"] += 1
        if result["isError"]:
            self.report["invalid_actions"] += 1
        self._write({
            "step": self.report["api_steps"],
            "frame_id": self.frame,
            "tool": name,
            "query": self.report["sdk2_queries"],
        })
        self._finish()
        return self._finalize_receipt(_public_reply(result, **self._budget()))

    def _action(self, name, bound):
        self.report["api_steps"] += 1
        row = dict(
            step=self.report["api_steps"],
            input=self._observation,
            response=bound,
            tool=name,
            name=name,
            args=bound,
        )
        if self._camera is not None:
            row["camera"] = self._camera
        status = None
        try:
            if name in self._queries:
                raise ValueError("Query limit reached. Use an action to get a new frame.")
            if bound["frame_id"] is None:
                raise ValueError("Omit the frame number. The current view is selected automatically.")
            outcome = self.sdk2.invoke(name, dict(bound))
        except ValueError as exc:
            self.report["invalid_actions"] += 1
            feedback = {"invalid_action": str(exc), "advanced_simulation": False}
        else:
            row["action"] = {"name": name, "args": bound}
            self.report["actions_executed"] += 1
            feedback = outcome.get("feedback")
            if isinstance(feedback, dict):
                self.report["executed_sim_s"] += feedback.get("elapsed_sim_s", 0.0)
            self._observe()
            if outcome.get("finished"):
                status = "evaluator_terminated"
        self._write({**row, "feedback": feedback})
        self._finish(status)
        reply = self._view(execution_feedback=feedback)
        if self.per_call and self._jpeg is not None:
            self.receipt_files.append(self._camera)
        return self._finalize_receipt(reply)
