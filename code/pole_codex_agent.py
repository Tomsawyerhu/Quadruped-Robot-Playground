"""Let Codex operate a Go2 episode through a task-scoped MCP relay."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

_DISABLED_FEATURES = (
    "apps", "plugins", "shell_tool", "multi_agent", "goals", "view_image",
    "skill_search", "hooks", "image_generation", "browser_use", "computer_use",
    "api_key_model_discovery",
)
_EXTENDED_MOTION_STEP_CAP = 100
_MAX_ANSWER_LENGTH = 1024
_SDK2_FRAME_QUERIES = 32
# Codex 0.177.4 has no off switch for its client-side compactor. Give its
# token estimator headroom even for the largest 128 MiB loopback request.
# These private limits are never sent to the model server.
_CLI_HISTORY_LIMIT = 2 * 128 * 1024 * 1024
_SINGLE_SUBMISSION = (
    "You can submit only once. Reserve one decision for submission. "
    "Your first submission costs one decision and ends the episode, "
    "including invalid arguments or an outdated frame_id."
)
_SDK2_SINGLE = (
    "You can submit only once. Reserve one decision for submission. "
    "The first submission costs one decision and ends the episode, even if invalid."
)
_TOOLS = [
    {
        "name": "submit_answer",
        "description": "Submit a final answer supported by the current observation frame. Ends the episode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "integer", "minimum": 0},
                "answer": {"type": "string", "minLength": 1, "maxLength": _MAX_ANSWER_LENGTH},
            },
            "required": ["frame_id", "answer"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_target_image",
        "description": (
            "Submit the current first-person image as a clear front view of the target. "
            "Use only the current frame_id. Costs one decision. If the episode continues, "
            "move to get a new image before submitting again."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"frame_id": {"type": "integer", "minimum": 0}},
            "required": ["frame_id"],
            "additionalProperties": False,
        },
    },
]


@dataclass(frozen=True)
class CodexAgentConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_s: float = 120.0
    codex_bin: str = "codex"
    context_window: int = 16384
    bailian_direct: bool = False
    deepseek_direct: bool = False
    # Only historical signed-Move fixtures opt out of the shared SDK2 contract.
    sdk2_tool_steps: bool = True
    terra_direct: bool = False


def _tool_result(data, jpeg=None, *, error=False):
    content = [{"type": "text", "text": json.dumps(data, allow_nan=False, ensure_ascii=False)}]
    if jpeg is not None:
        content.append({"type": "image", "mimeType": "image/jpeg",
                        "data": base64.b64encode(jpeg).decode("ascii")})
    return {"content": content, "isError": error}


def _automatic_tool(tool):
    """The evaluator binds observations privately. Never ask for a client-supplied id."""
    schema = dict(tool["inputSchema"])
    schema["properties"] = {k:v for k,v in schema.get("properties", {}).items() if k != "frame_id"}
    schema["required"] = [k for k in schema.get("required", ()) if k != "frame_id"]
    return {**tool, "inputSchema": schema}


def _sdk2_catalog(sdk2):
    """Copy the selected schemas without exposing the internal observation binding."""
    used = {t["name"] for t in _TOOLS}
    catalog = []
    for tool in sdk2.tools:
        name = tool["name"]
        if not isinstance(name, str) or not name or name in used:
            raise ValueError("SDK2 tool names must be distinct and cannot replace built-in tools.")
        used.add(name)
        catalog.append(_automatic_tool(tool))
    return catalog


def _available_tools(expose_lidar, expose_history, expose_answer, continue_until_scored,
                     expose_target_image, sdk2_tools, single_submission=False):
    enabled_tools = set()
    if sdk2_tools is None:
        raise ValueError("CraftBench requires the SDK2 catalog.")
    if expose_answer:
        enabled_tools.add("submit_answer")
    if continue_until_scored and expose_target_image:
        enabled_tools.add("submit_target_image")
    tools = list(sdk2_tools or ())
    tools.extend(tool for tool in _TOOLS if tool["name"] in enabled_tools)
    if sdk2_tools is not None:
        submit = {
            "submit_answer": "Submit the answer as a single nonempty string in answer.",
            "submit_target_image": "Submit the current first-person image as a clear front view of the target. "
                                   "Call with an empty JSON object.",
        }
        suffix = _SDK2_SINGLE if single_submission else "Each submission costs one decision."
        return [_automatic_tool({**t, "description": submit[t["name"]] + " " + suffix})
                if t["name"] in submit else t for t in tools]
    if single_submission:
        descriptions = {
            "submit_answer": "Submit your answer with the current frame_id. ",
            "submit_target_image": "Submit a clear front view of the target using only the current frame_id. ",
        }
        tools = [{**t, "description": descriptions[t["name"]] + _SINGLE_SUBMISSION}
                 if t["name"] in descriptions else t for t in tools]
    elif continue_until_scored and expose_answer:
        tools = [
            {**tool, "description": "Submit an answer using the current frame_id. Costs one decision. "
                                    "Continue if episode_ended is false."}
            if tool["name"] == "submit_answer" else tool for tool in tools
        ]
    return tools


def _relay(socket_path, expose_lidar, expose_history, expose_answer=False, continue_until_scored=False,
           expose_target_image=False, sdk2_tools=None, single_submission=False):
    """Serve MCP stdio and delegate tool execution to the Isaac owner process."""
    tools = _available_tools(expose_lidar, expose_history, expose_answer, continue_until_scored,
                             expose_target_image, sdk2_tools, single_submission)
    names = {t["name"] for t in tools}
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request["method"]
        if method == "initialize":
            result = {
                "protocolVersion": request["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "go2_sim", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {"tools": tools}
        elif (method == "tools/call" and sdk2_tools is not None
              and (not isinstance(request.get("params"), dict)
                   or not isinstance(request["params"].get("name"), str)
                   or request["params"]["name"] not in names)):
            result = _tool_result({"error": "Invalid simulator tool call."}, error=True)
        elif method == "tools/call":
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(socket_path)
                    client.sendall((json.dumps(request["params"]) + "\n").encode())
                    with client.makefile("rb") as stream:
                        result = json.loads(stream.readline())
            except (OSError, ValueError):
                result = _tool_result({"error": "The simulation tool relay is closed."}, error=True)
        elif method == "ping":
            result = {}
        else:
            response = {"jsonrpc": "2.0", "id": request["id"],
                        "error": {"code": -32601, "message": "Method not found"}}
            print(json.dumps(response), flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)

def _codex_command(config, workspace, socket_path, initial_jpeg, instructions, expose_lidar,
                   expose_history, trace_id, *, expose_answer=False, continue_until_scored=False,
                   expose_target_image=False, sdk2_tools=None, single_submission=False):
    provider_id = "bailian" if config.bailian_direct else "deepseek" if config.deepseek_direct else "go2_fp8"
    provider_name = "Model Studio" if config.bailian_direct else "DeepSeek" if config.deepseek_direct else "Qwen FP8"
    key_name = "BAILIAN_API_KEY" if config.bailian_direct else "DEEPSEEK_API_KEY" if config.deepseek_direct else "GO2_CODEX_API_KEY"
    if config.terra_direct:
        provider_id, provider_name = "go2_terra", "GPT-6.1 Terra"
    env_key = f',env_key="{key_name}"' if config.api_key else ""
    query = "" if (config.bailian_direct or config.deepseek_direct or config.terra_direct) else f'query_params={{go2_episode="{trace_id}"}},'
    # The loopback adapter waits for the complete SSE response before routing
    # a single MCP tool. Allow the configured generation deadline plus framing.
    idle = f"stream_idle_timeout_ms={ceil(config.timeout_s * 1000) + 30000},"
    provider = (
        f'{{name="{provider_name}",base_url={json.dumps(config.base_url.rstrip("/"))},'
        'wire_api="responses",supports_websockets=false,requires_openai_auth=false,'
        f'{query}{idle}'
        f'request_max_retries=0,stream_max_retries=0{env_key}}}'
    )
    # Use the Python interpreter and relay source already available in this environment.
    relay_args = [str(Path(__file__).resolve()), "--relay", socket_path]
    if sdk2_tools is not None:
        relay_args.extend(("--sdk2-tools", json.dumps(sdk2_tools, ensure_ascii=False, separators=(",", ":"))))
    elif expose_lidar:
        relay_args.append("--lidar")
    if sdk2_tools is None and expose_history:
        relay_args.append("--sensor-history")
    if expose_answer:
        relay_args.append("--submit-answer")
    if continue_until_scored and expose_target_image:
        relay_args.append("--submit-target-image")
    if continue_until_scored:
        relay_args.append("--continue-until-scored")
    if single_submission:
        relay_args.append("--single-submission")
    mcp = (
        f'{{command={json.dumps(sys.executable)},args={json.dumps(relay_args)},'
        f'tool_timeout_sec={ceil(config.timeout_s)},required=true,'
        'supports_parallel_tool_calls=false,default_tools_approval_mode="approve"}'
    )
    options = {
        "model_provider": json.dumps(provider_id),
        f"model_providers.{provider_id}": provider,
        "model_reasoning_effort": '"none"',
        # The CLI clamps auto-compaction to its effective model window
        # and separately clips individual MCP replies. Keep both modes
        # intact here. Only the upstream provider enforces real capacity.
        "model_context_window": str(_CLI_HISTORY_LIMIT),
        "model_auto_compact_token_limit": str(_CLI_HISTORY_LIMIT),
        "tool_output_token_limit": str(_CLI_HISTORY_LIMIT),
        "model_instructions_file": json.dumps(str(instructions)),
        "mcp_servers": "{go2_sim=" + mcp + "}",
        "approval_policy": '"never"',
        "web_search": '"disabled"',
        "analytics.enabled": "false",
        "features.skip_host_skill_discovery": "true",
        "features.non_prefixed_mcp_tool_names": "true",
    }
    command = [
        config.codex_bin, "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
        "--skip-git-repo-check", "--sandbox", "read-only", "--cd", str(workspace),
        "--json", "--model", config.model,
    ]
    if initial_jpeg is not None:
        command.extend(["--image", str(initial_jpeg)])
    for key, value in options.items():
        command.extend(["-c", f"{key}={value}"])
    for feature in _DISABLED_FEATURES:
        command.extend(["--disable", feature])
    return [*command, "-"]


def _snapshot(observe, output, frame_id):
    snapshot = observe()
    jpeg = snapshot.get("camera_jpeg")
    camera = None
    if jpeg is not None:
        if not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8\xff"):
            raise ValueError("camera_jpeg must contain JPEG bytes.")
        camera = f"agent_step_{frame_id + 1:02d}.jpg"
        (output / camera).write_bytes(jpeg)
    observation = {"frame_id": frame_id, "sensors": snapshot["sensors"]}
    if "depth" in snapshot:
        observation["depth"] = snapshot["depth"]
    return observation, jpeg, camera


def _answer_request(args, frame_id):
    if args.keys() != {"frame_id", "answer"} or type(args["frame_id"]) is not int or args["frame_id"] != frame_id:
        raise ValueError("Submit an answer with the current frame_id.")
    answer = args["answer"]
    if not isinstance(answer, str) or not answer.strip() or len(answer) > _MAX_ANSWER_LENGTH:
        raise ValueError(f"Answer must contain 1 to {_MAX_ANSWER_LENGTH} characters.")
    return answer.strip()


def _invalid_submission(report, args, frame_id, reason, *, photo):
    """Record an attempted submission that failed validation before grading."""
    invalid = {"invalid": True, "passed": False, "frame_id": frame_id, "error": reason}
    if isinstance(args, dict):
        invalid["submitted_frame_id"] = args.get("frame_id")
    if not photo:
        invalid["answer"] = args.get("answer") if isinstance(args, dict) else None
        invalid["answer_correct"] = False
    record = {"step": report["api_steps"], "frame_id": frame_id, "evaluation": invalid}
    key = "target_image_submission" if photo else "answer_submission"
    report[key] = record
    report[key + "s"].append(record)
    report["invalid_submission"] = invalid
    return invalid


def _submit_answer(args, frame_id, camera, submit_answer, transcript, report,
                   recent_decisions, continue_until_scored):
    """Record private scoring details and return only a receipt and budget to the client."""
    if continue_until_scored:
        report["api_steps"] += 1
    step = report["api_steps"]
    reply = {"frame_id": frame_id}
    status = None
    try:
        if submit_answer is None:
            raise ValueError("Answer submission is unavailable for this task.")
        answer = _answer_request(args, frame_id)
    except ValueError as error:
        reply["error"] = str(error)
        if continue_until_scored:
            report["invalid_actions"] += 1
            record = {"step": step, "tool": "submit_answer", "response": args, "error": str(error)}
            if report.get("single_submission"):
                record["evaluation"] = _invalid_submission(report, args, frame_id, str(error), photo=False)
                reply["error"] = "Invalid answer submission. Episode ended."
            transcript.write(json.dumps(record) + "\n")
    else:
        evaluation = submit_answer(frame_id=frame_id, answer=answer)
        if not isinstance(evaluation, dict):
            raise TypeError("The answer evaluator must return a dict.")
        submitted = {"frame_id": frame_id, "answer": answer}
        submission = {**submitted, "evaluation": evaluation}
        if camera is not None:
            submission["camera"] = camera
        if continue_until_scored:
            if type(evaluation.get("passed")) is not bool:
                raise TypeError("The answer evaluator must return a boolean passed field.")
            submission["step"] = step
            report["answer_submissions"].append(submission)
            recent_decisions.append({"tool": "submit_answer", **submitted})
        report["answer_submission"] = submission
        transcript.write(json.dumps({"tool": "submit_answer", **submission}, allow_nan=False,
                                    ensure_ascii=False) + "\n")
        reply["answer_received"] = True
        if not continue_until_scored or evaluation["passed"]:
            status = "answer_submitted"
    if report.get("single_submission"):
        status = status or "wrong_answer"
        reply["motion_decisions_left"] = 0
    elif continue_until_scored:
        reply["motion_decisions_left"] = report["step_cap"] - step
        if step == report["step_cap"] and status is None:
            status = "step_limit"
    if continue_until_scored or status is not None:
        reply["episode_ended"] = status is not None
    return _tool_result(reply, error="error" in reply), status


def _submit_target_image(args, frame_id, camera, jpeg, submit_target_image, submitted_images,
                         transcript, report, recent_decisions):
    """Charge one decision, using only the simulator's latest RGB snapshot as evidence."""
    report["api_steps"] += 1
    step = report["api_steps"]
    reply = {"frame_id": frame_id, "motion_decisions_left": report["step_cap"] - step}
    status = None
    record = {"step": step, "tool": "submit_target_image", "frame_id": frame_id}
    if (not isinstance(args, dict) or args.keys() != {"frame_id"} or
            type(args["frame_id"]) is not int or args["frame_id"] != frame_id):
        reply["error"] = "Submit only the current integer frame_id."
    elif camera is None or jpeg is None:
        reply["error"] = "The current frame has no first-person image."
    elif (digest := sha256(jpeg).digest()) in submitted_images:
        reply["error"] = "This image was already submitted. Move to obtain a new view."
    else:
        evaluation = submit_target_image(frame_id=frame_id, camera=camera)
        if not isinstance(evaluation, dict) or type(evaluation.get("passed")) is not bool:
            raise TypeError("The target image evaluator must return a dict with a boolean passed field.")
        submitted_images.add(digest)
        recent_decisions.append({"tool": "submit_target_image", "frame_id": frame_id})
        submission = {"step": step, "frame_id": frame_id, "camera": camera, "evaluation": evaluation}
        report["target_image_submissions"].append(submission)
        report["target_image_submission"] = submission
        record.update(camera=camera, evaluation=evaluation)
        reply["image_received"] = True
        if evaluation["passed"]:
            status = "target_image_submitted"
    if "error" in reply:
        report["invalid_actions"] += 1
        record["error"] = reply["error"]
        if report.get("single_submission"):
            record["evaluation"] = _invalid_submission(report, args, frame_id, reply["error"], photo=True)
            reply["error"] = "Invalid photo submission. Episode ended."
    transcript.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
    if report.get("single_submission"):
        status = status or "photo_rejected"
        reply["motion_decisions_left"] = 0
    elif step == report["step_cap"] and status is None:
        status = "step_limit"
    reply["episode_ended"] = status is not None
    return _tool_result(reply, error="error" in reply), status


def _sdk2_query(sdk2, name, args, frame, output, report):
    """Log read-only calls separately so one transcript row still means one decision."""
    report["sdk2_queries"] += 1
    index = report["sdk2_queries"]
    row = {"query": index, "after_step": report["api_steps"], "frame_id": frame, "name": name, "args": args}
    try:
        if not isinstance(args, dict) or type(args.get("frame_id")) is not int or args["frame_id"] != frame:
            raise ValueError("Stale observation. Request the data again from the latest view. Omit frame_id.")
        data = dict(sdk2.invoke(name, dict(args)))
        jpeg = data.pop("camera_jpeg", None)
        if jpeg is not None and (not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8\xff")):
            raise ValueError("camera_jpeg must contain JPEG bytes.")
        result = _tool_result(data, jpeg)
    except ValueError as exc:
        row["error"] = str(exc)
        result = _tool_result({"error": str(exc), "frame_id": frame}, error=True)
    else:
        row["result"] = data
        if jpeg is not None:
            row["camera"] = f"sdk2_query_{index:04d}.jpg"
            (output / row["camera"]).write_bytes(jpeg)
    with (output / report["sdk2_query_log"]).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return result


def _sdk2_instructions(description, instructions, max_steps, image_task, answer_task, continue_until_scored,
                       single_submission=False):
    # Normalize any legacy apply_velocity protocol wording if present.
    description = (description.replace("calling apply_velocity", "executing an action")
                   .replace("Set done=false on motion actions.", "")
                   .replace("Sensor reads do not cost steps.", ""))
    completion = ""
    if image_task:
        completion += (
            " Obtain a clear, unobstructed, front-facing view and call submit_target_image with {}."
        )
        if not single_submission:
            completion += " If the episode continues, move to a new view before retrying."
    if answer_task:
        completion += " Call submit_answer with only the answer field."
    if single_submission:
        completion += " " + _SDK2_SINGLE
    elif image_task or answer_task:
        completion += (
            " Each submission also costs one decision. Reserve a decision for submission. "
            "If the episode continues, you can explore further and try again."
            if continue_until_scored else " You may submit after your last motion decision."
        )
    return (
        f"You are operating a simulated Unitree Go2. {description}\n{instructions}\n"
        "Use only the provided tools and egocentric observations. The evaluator binds each call to the "
        "current observation automatically. Never supply a frame number. Make one call at a time. "
        "After a rejection, correct the indicated fields before calling again. Use valid JSON numbers "
        "with a single leading zero for fractions such as 0.25 and -0.25. "
        f"You have {max_steps} decisions. Each action costs one decision, including invalid attempts. "
        f"Up to {_SDK2_FRAME_QUERIES} queries per frame are free and do not change the frame. "
        "Each extra query is rejected and costs one decision."
        f"{completion} After contact you may change course. Continue until episode_ended is true."
    )


def run_codex_episode(*, task, observe, execute, sample_lidar, output, config, max_steps,
                      task_description, motion_step_cap, submit_answer=None,
                      continue_until_scored=True, submit_target_image=None, sdk2=None, single_submission=False):
    from go2_codex_tools import run_sdk2_codex
    if not sdk2 or not config.sdk2_tool_steps or not 1 <= max_steps <= motion_step_cap <= 100:
        raise ValueError("Expected SDK2 with a budget between 1 and 100 steps.")
    if single_submission and (submit_answer is None) == (submit_target_image is None):
        raise ValueError("Single submission needs exactly one answer or photo tool.")
    return run_sdk2_codex(task=task, description=task_description, sdk2=sdk2,
                          output=Path(output), config=config, max_steps=max_steps,
                          submit_answer=submit_answer, submit_target_image=submit_target_image,
                          single_submission=single_submission)


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "--relay":
    sdk2_tools = json.loads(sys.argv[sys.argv.index("--sdk2-tools") + 1]) if "--sdk2-tools" in sys.argv else None
    _relay(sys.argv[2], "--lidar" in sys.argv[3:], "--sensor-history" in sys.argv[3:],
           "--submit-answer" in sys.argv[3:], "--continue-until-scored" in sys.argv[3:],
           "--submit-target-image" in sys.argv[3:], sdk2_tools, "--single-submission" in sys.argv[3:])
