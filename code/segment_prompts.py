"""Public prompts for the incremental Python interface shared by ReAct and Codex."""

from __future__ import annotations

from go2_directional import NAMES
from go2_sdk2 import CAMERA, DEVICE, LIDAR, MOTIONS, STATE
from segment_protocol import (
    CURRENT_PROMPT,
    MAX_DISPLAY_SIDE,
    MAX_ZOOM_SIDE,
    MAX_ZOOM_SPAN,
    MIN_ZOOM_SPAN,
    ZOOM_GRID_STEP,
    Options,
)

DEFAULT_PROMPT = "v1"
PROMPT_VERSIONS = (DEFAULT_PROMPT, "explicit-v2", CURRENT_PROMPT)


def _task(description):
    # task_instructions(..., sdk2=True, tool_steps=True) ends in a protocol line.
    # Retain the original question and public acceptance rules verbatim except
    # for qualifying the two calls with their Python receiver.
    head, _, tail = description.rpartition("\n")
    if tail.startswith("All tools share a "):
        _, sep, stop = tail.partition("Collisions do not terminate")
        if not sep:
            raise ValueError("Missing benchmark stopping rules")
        description = head + "\n" + sep + stop
    return description.replace(
        "Call submit_", "In Python code, call robot.submit_"
    ).replace("submission tool", "submission method")


def _constraint(name, field):
    if "enum" in field:
        bounds = " or ".join(map(repr, field["enum"]))
    elif field["type"] == "boolean":
        bounds = "True or False"
    elif field["type"] == "string":
        bounds = f"str of {field['minLength']}..{field['maxLength']} characters"
    else:
        kind = "int " if field["type"] == "integer" else ""
        bounds = f"{kind}[{field['minimum']:.12g}, {field['maximum']:.12g}]"
    return f"{name} {bounds}"


def _returns(name, fields, *, explicit=False):
    sport, low = name.endswith("SportModeState"), name.endswith("LowState")
    if sport or low:
        keys = ["position, velocity, yaw_speed, sim_posture"] if sport else ["tick"]
        if "imu" in fields:
            keys.append("imu_state (rpy, gyroscope, accelerometer)")
        if "feet" in fields:
            keys.append("foot_force")
            if sport:
                keys.append("foot_position_body, foot_speed_body, body_height")
        if low and "motors" in fields:
            keys.append("motor_state (q, dq, ddq, tau_est)")
        return ", ".join(keys) + (" at 10 Hz" if name.startswith("GetLF") else "")
    if name in CAMERA:
        return "images[0] (RGB)"
    if name in DEVICE:
        return (
            "services"
            if name == "ServiceList"
            else "enable, running (inactive in simulation)"
        )
    list_hint = " (Python list of [x, y, z]; wrap with np.asarray(...) for NumPy)" if explicit else ""
    return {
        "GetRobotPose": "position, orientation_wxyz",
        "GetRobotOdom": "position, orientation_wxyz, linear_velocity_body, angular_velocity_body",
        "GetLidarImu": "rpy, quaternion, gyroscope, accelerometer at scanner mount",
        "GetCloud": "points_m (scanner XYZ)" + list_hint,
        "GetCloudBase": "points_m (body XYZ)" + list_hint,
        "GetCloudDeskewed": "points_m (instantaneous body XYZ)" + list_hint,
        "GetHeightMapArray": "cells of [ix, iy, max_z_m], origin_m, resolution_m",
        "GetVoxelMapCompressed": "voxels of [ix, iy, iz], origin_m, resolution_m",
        "GetLidarState": "scan_shape, cloud_size, range_m",
    }[name]


def _reference(
    tools,
    history_s,
    fields,
    *,
    explicit,
    display=False,
    hires_zoom=False,
    max_fpv_views=None,
):
    """Render the same enabled methods, grouped or with per-method options."""
    motion = set(NAMES) | (set(MOTIONS) - {"Move"})
    queries = tools.keys() & (
        STATE.keys() | CAMERA.keys() | LIDAR.keys() | DEVICE.keys()
    )
    submit = {"submit_answer", "submit_target_image"}
    groups = {}
    if explicit:
        zoom_rule = (
            f"robot.zoom(x0, y0, x1, y1) (alias zoom(x0, y0, x1, y1)) crops a region of the current "
            f"first-person view from a 4× high-resolution camera using normalized coordinates "
            f"0 <= x0 < x1 <= 1 (left to right) and 0 <= y0 < y1 <= 1 (top to bottom), with width "
            f"and height each in [{MIN_ZOOM_SPAN:g}, {MAX_ZOOM_SPAN:g}] (e.g. robot.zoom(0.30, 0.20, 0.65, 0.55)). "
            "Use robot.zoom selectively — only when a specific distant detail (such as small text, symbols, "
            "or a candidate target) is genuinely unclear in the first-person view; do not call it routinely "
            "on every step. Use a slightly generous box with margin on your first zoom so the target is not clipped. "
            "Important: robot.zoom returns a magnified crop, so an object appearing large in a zoomed "
            "image does NOT mean the robot is physically close; robot.submit_target_image() evaluates only the "
            "full unzoomed first-person camera frame, so always move physically close enough before submitting. "
            "It always captures the latest frame at the moment it runs (so you may call it after motion "
            "in the same snippet), returns the crisp uint8 RGB array in Python, and appends the clear "
            f"zoomed image (capped at {MAX_ZOOM_SIDE} px per side) after any returned views on a "
            "successful snippet. Call zoom at most once per snippet. It does not move the robot, "
            "cost an SDK call, replace the camera, or submit evidence. "
            if hires_zoom else ""
        )
        if max_fpv_views is None:
            views_rule = "After each snippet you receive all SDK replies and their original images in call order. "
            display_rule = (
                f"display(rgb) appends one processed image after the SDK images on a successful snippet. "
                f"Use a uint8 H×W×3 RGB or H×W grayscale array (images larger than {MAX_DISPLAY_SIDE} pixels on either side are automatically downscaled preserving aspect ratio). "
                "Call display at most once per snippet. It does not move the robot, cost an SDK call, "
                "replace the camera, or submit evidence. print(crop.shape) sends only dimensions. "
                if display else ""
            )
            fallback_rule = (
                ""
                if (display or hires_zoom) else
                "Only methods returning images add a view. Processed images stay in Python. "
                "print(crop.shape) sends only the dimensions. It does not display the crop. "
            )
            tail_rule = "Without a robot action the view stays the same.\n"
        else:
            if max_fpv_views == 1:
                views_rule = (
                    "After each snippet you receive all SDK replies and only the single final "
                    "first-person view from the last motion action in the snippet (intermediate "
                    "frames from earlier motion actions in the same snippet are not returned). "
                    "If no motion action executes, no first-person view is returned. "
                )
            else:
                views_rule = (
                    f"After each snippet you receive all SDK replies and at most the latest "
                    f"{max_fpv_views} first-person views from motion actions during the snippet "
                    "(earlier frames beyond that limit are not returned). If no motion action "
                    "executes, no first-person view is returned. "
                )
            display_rule = (
                f"display(rgb) appends one processed image after any returned views on a successful snippet. "
                f"Use a uint8 H×W×3 RGB or H×W grayscale array (images larger than {MAX_DISPLAY_SIDE} pixels on either side are automatically downscaled preserving aspect ratio). "
                "Call display at most once per snippet. It does not move the robot, cost an SDK call, "
                "replace the camera, or submit evidence. print(crop.shape) sends only dimensions. "
                if display else ""
            )
            fallback_rule = (
                ""
                if (display or hires_zoom) else
                "Processed images stay in Python. "
                "print(crop.shape) sends only the dimensions. It does not display the crop. "
            )
            tail_rule = "\n"
        image_rule = display_rule + zoom_rule + fallback_rule
        yield (
            views_rule
            + image_rule
            + tail_rule
            + "Each method lists required arguments in parentheses. Optional arguments follow "
            "on the same line in positional order. Use keywords to skip earlier options. "
            "Omit unused arguments instead of passing None."
        )
    for name, schema in tools.items():
        if name not in motion | queries | submit:
            raise ValueError(f"Undocumented Python method {name}")
        props = schema["properties"]
        if "frame_id" in props:
            raise ValueError("Use the public SDK2 catalog")
        req = [k for k in props if k in schema["required"]]
        optional = [_constraint(k, v) for k, v in props.items() if k not in req]
        method = f"robot.{name}({', '.join(req)})"
        if req:
            method += " — " + ", ".join(_constraint(k, props[k]) for k in req)
        if explicit and optional:
            method += " • optional arguments in order — " + ", ".join(optional)
        if name in queries:
            method += " → " + _returns(name, fields, explicit=explicit)
        if explicit:
            yield method
            continue
        group = "Read" if name in queries else "Submit" if name in submit else "Act"
        groups.setdefault((group, tuple(optional)), []).append(method)

    for (group, optional), lines in groups.items():
        heading = group
        if optional:
            heading += " • optional arguments in order — " + ", ".join(optional)
        yield "\n".join([heading, *lines])

    if set(NAMES).intersection(tools):
        yield (
            "MoveForward and MoveBackward take nonnegative magnitudes. Directions are body-relative "
            "even in reverse. Pair lateral with lateral_m_s and turn with yaw_rad_s. Omit unused pairs. "
            "Use speed_m_s=0 for pure turning or strafing. Default duration is 1 s for motion and "
            "0.6 s for StopMove (zero velocity). Travel can differ from the signed command "
            "reply['execution_feedback']['applied_velocity_command'] (forward, left, left yaw)."
            + (
                " Strict parameter bounds (out-of-range calls fail and cost a step): "
                "speed_m_s <= 0.65, lateral_m_s <= 0.35, yaw_rad_s <= 1.0, duration_s in [0.15, 2.0] "
                "(never pass duration_s > 2; use multiple calls or a short loop to move farther)."
                if explicit else ""
            )
        )
        yield 'Example turn in place — robot.MoveForward(0, turn="right", yaw_rad_s=0.5)'
    if "Euler" in tools:
        yield (
            "Move only when standing. Use robot.RiseSit() after robot.Sit() and robot.StandUp() "
            "after robot.StandDown(). For body angles call robot.Pose(True), then robot.Euler(0, 0.1, 0) "
            "(positive pitch looks down), then robot.Pose(False) before walking."
            + (
                " Always pass all three arguments robot.Euler(roll, pitch, yaw) with roll/yaw in [-0.15, 0.15] "
                "and pitch in [-0.25, 0.25], and ONLY after calling robot.Pose(True)."
                if explicit else ""
            )
        )
    if queries:
        yield "Queries do not advance time. Check each reply for error before using its fields."
    if any("time_s" in tools[k]["properties"] for k in queries):
        window = "" if history_s is None else f" within the last {history_s:g} s"
        yield f"Omit time_s for now or request a sample at or before a past simulation time{window}."
    if any("max_samples" in tools[k]["properties"] for k in queries):
        yield "Use start_time_s for a window. One sample has direct keys. Multiple samples use reply['samples']."
    if queries.intersection(LIDAR) - {"GetLidarState"}:
        yield (
            "Scan azimuth is in degrees, 0 forward, positive left. Pages default to 24 returns. "
            "Use offset=reply['next_offset'] until None. Missing returns are unknown."
            + (" Keep max_points in [1, 64] (never > 64)." if explicit else "")
        )
    if queries.intersection(STATE):
        yield "Positions are local to the start. Velocities use body axes. Quaternions use wxyz."
    if "GetRobotOdom" in tools:
        yield (
            "Example code for storing a reading in state\n"
            "r = robot.GetRobotOdom()\n"
            "if 'position' in r:\n"
            "    state['last_position'] = r['position']\n"
            "    print(state['last_position'])"
        )
    if submit.intersection(tools):
        yield "Reserve one call for submission. Your first submission ends the episode even if invalid."


def instructions(
    description: str,
    catalog: list,
    limit: int,
    chunk: int,
    *,
    history_s=None,
    fields=None,
    prompt_version=CURRENT_PROMPT,
    options=Options(),
) -> str:
    """Build the shared prompt from the *inner*, enabled SDK2 catalog."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError("Unknown segment prompt version")
    if prompt_version != CURRENT_PROMPT and options not in (Options(), Options.legacy()):
        raise ValueError("Segment options require " + CURRENT_PROMPT)
    explicit = prompt_version in ("explicit-v2", CURRENT_PROMPT)
    fpv_cap = options.max_fpv_views if prompt_version == CURRENT_PROMPT else None
    tools = {t["name"]: t["inputSchema"] for t in catalog}
    text = "\n".join(
        (
            (
                (
                    "Operate a simulated Unitree Go2. Every turn, write one short, executable, top-level "
                    "Python snippet directly. No Markdown, prose, or JSON. Call robot methods only inside code."
                ) if prompt_version == CURRENT_PROMPT else (
                    "Operate a simulated Unitree Go2. Every turn, respond with exactly one run_python tool call. "
                    "Put one short, executable, top-level Python snippet in its code string. No Markdown or prose. "
                    "Call robot methods only inside code."
                )
            ),
            *(
                (
                    'Write executable Python source directly. Never send a JSON object or array (such as {"code": "..."}), quote the snippet a '
                    "second time, call run_python inside Python, or wrap code in Markdown. Never reply with plain-text "
                    "summaries or claim completion while episode_ended is False; keep writing executable Python until "
                    "episode_ended is True. JSON input or "
                    "syntax/format errors are rejected with an error message, cost one step, and execute "
                    "no actions. Correct the reported error in your next turn.",
                ) if prompt_version == CURRENT_PROMPT else ()
            ),
            _task(description),
            (
                (
                    f"You have {limit} turns (API calls) total and at most {chunk} robot API calls per snippet. "
                    f"Each turn costs 1 from your turn budget regardless of how many robot API calls (0 to {chunk}) "
                    "run in that snippet. Stop on episode_ended. No calls can execute past either limit."
                ) if options.api_turn_budget else (
                    f"You have {limit} steps total and at most {chunk} robot API calls per snippet. "
                    "Each motion, posture, query, submission or invalid call costs one step. "
                    "A turn with zero calls also costs one step. Stop on episode_ended. "
                    "No calls can execute past either limit."
                )
            ),
            (
                "Use the latest first-person view and previous results. You may branch and loop in code. "
                "Each snippet starts fresh at the current physical state. After it runs you receive results "
                "and the latest view. Only state, a small JSON dictionary (8 KiB), persists between snippets. "
                "Use print for brief diagnostics (4 KiB). NumPy (np), OpenCV (cv2) and math are preloaded. No IPython, PIL, matplotlib, GUI, "
                "files, network or model calls. The latest camera frame is sent automatically. "
                "Use print for numbers or short text, never dump an image."
            ),
            (
                "robot.rgb() reads the latest RGB image (H×W×3 uint8), refreshed after actions. "
                "This cached read is free. Other methods return dicts, with images as a list of RGB arrays when present. "
                "Use Python arguments in the order shown or pass keywords. Omit unused options. "
                "Units are metres, seconds and radians unless specified. Body axes point forward, left and up."
            ),
            *_reference(
                tools,
                history_s,
                fields or set(),
                explicit=explicit,
                display=options.display,
                hires_zoom=options.hires_zoom,
                max_fpv_views=fpv_cap,
            ),
        )
    )
    if explicit:
        text = text.replace(
            "robot.rgb() reads the latest RGB image (H×W×3 uint8), refreshed after actions. "
            "This cached read is free. Other methods return dicts, with images as a list of RGB arrays when present.",
            "robot.rgb() returns the latest RGB image directly as an H×W×3 uint8 NumPy array (NOT a dict; "
            "do not index ['image'] and never store it in state), refreshed after actions. "
            "Local variables (such as img) do not persist across snippets — call robot.rgb() again if needed. "
            "This cached read is free. Other methods return dicts, with images as a list of RGB arrays when present.",
        )
        if not options.reuse_functions:
            text = text.replace(
                "Only state, a small JSON dictionary (8 KiB), persists between snippets.",
                "Only state, a small JSON dictionary (8 KiB), persists between snippets "
                "(use JSON-native types or .tolist(); never store images or large NumPy arrays in state).",
            )
        if fpv_cap is None:
            text = text.replace("and the latest view.", "and all requested views.")
            text = text.replace("The latest camera frame is sent automatically.", "Motion returns the updated camera frame automatically.")
        elif fpv_cap == 1:
            text = text.replace(
                "and the latest view.",
                "and only the single final first-person view from the last motion action (if any).",
            )
            text = text.replace(
                "The latest camera frame is sent automatically.",
                "Only the final motion action's first-person view is returned automatically.",
            )
        else:
            text = text.replace(
                "and the latest view.",
                f"and up to the latest {fpv_cap} first-person views from motion actions.",
            )
            text = text.replace(
                "The latest camera frame is sent automatically.",
                f"Motion actions automatically return up to the latest {fpv_cap} first-person views.",
            )
    if options.reuse_functions:
        text = text.replace(
            "Only state, a small JSON dictionary (8 KiB), persists between snippets.",
            "The JSON dictionary state (8 KiB) and plain top-level def functions persist across "
            "successful snippets in this episode. Redefine a name to replace it. The combined "
            "function source limit is 16 KiB. Use literal defaults and no decorators. "
            "Functions use the current robot and state. Pass other values as arguments or "
            "import inside the function. Variables and imports do not persist.",
        )
    if options.closed_loop_prompt:
        text += (
            "\nUse feedback within your snippet. Measure a feature in robot.rgb() or an available "
            "sensor, use it to choose a bounded motion, and measure again. Use a short loop "
            "with an explicit stopping condition. Reassess when the feature disappears or "
            "motion makes little progress. Store useful measurements in state. Avoid repeatedly "
            "analyzing the same frame without changing the decision. Respect the remaining budget."
        )
    if options.submit_guard:
        text += (
            "\nSubmission guard is active: robot.submit_target_image() and robot.submit_answer(answer) "
            "are blocked if called in the same snippet after any motion or posture change, or with "
            "malformed/empty arguments. Finish moving first, inspect the returned camera image on the "
            "next turn, and only then call the submission method on its own turn."
        )
    if options.bev_map:
        text += (
            "\nA 2D top-down odometry+LiDAR minimap (BEV) is also appended at the end of each snippet "
            "(only the latest minimap is kept in context): +X forward (up), +Y left, green circle = "
            "start (0, 0), blue polyline = driven path, orange arrow = current robot pose and heading, "
            "gray dots = accumulated LiDAR obstacles, red dots = current LiDAR obstacles."
        )
    return text
