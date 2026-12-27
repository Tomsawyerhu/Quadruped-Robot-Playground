"""Opt-in, evidence-bound PhysX subdivision for individually verified stalled ticks.

Enter split_tick(episode) *inside* replay_prefix(episode.output), after settling.
GO2_SEGMENT_SPLIT_TICK=1 enables it only on a verified stalled replay. Each
retry still replays and executes the original Python. Rebuilding physics is
opt-in. The separate cylinder diagnostic changes contact approximation for
the episode remainder and must be distinguished from original physics.
"""

from __future__ import annotations

import ast
import json
import os
import re
from contextlib import contextmanager
from hashlib import sha256
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
from unittest.mock import patch

from go2_directional import NAMES, to_sdk_move
from go2_react_tools import text_segment_call
from go2_sdk2 import tool as sdk_tool, validate as validate_sdk
from segment_replay import Checkpoint, _load, _read, _request_count, _rows

POLICY_DT = 0.02
NATIVE_DT = 0.005
SETTLE = 24
MOTIONS = "segment_motions.jsonl"
SUFFIX = "segment_contact_suffix.json"
SUFFIX_EVENTS = SUFFIX + "l"
MOVE = "segment_unfinished_move.json"
MOVE_EVENTS = MOVE + "l"
REFRESH = "segment_refresh.jsonl"
REBUILD = "segment_rebuild.jsonl"
FACTORS = (2, 4, 8, 16, 32, 64, 128)
PRECONTACT_LEADS = (2, 4, 8, 16, 32)
PRECONTACT_FACTOR = 16
FINAL_LEADS = (3, 5, 6, 7, 9, 10)
FINAL_FACTOR = 2


def _require(ok, detail):
    # SDK2 treats a ValueError as a failed user action. Infrastructure errors
    # must leave the episode incomplete instead.
    if not ok:
        raise RuntimeError(f"Segment tick recovery refused: {detail}")


def _validate_motion(velocity, seconds):
    _require(
        isinstance(velocity, list)
        and len(velocity) == 3
        and all(type(v) in (int, float) and isfinite(v) for v in [*velocity, seconds])
        and all(abs(v) <= cap for v, cap in zip(velocity, (0.65, 0.35, 1)))
        and 0.15 <= seconds <= 2,
        "invalid host movement",
    )


def record_motion(output, start_tick, command):
    """Journal the final host velocity after clamping, before stepping PhysX.

    The 0.48 s settle has no model decision. The sandbox has no access to
    this journal. A complete line is closed before returning to the host.
    """
    if start_tick == 0:
        return
    folder = Path(output).resolve()
    try:
        velocity = [command.vx, command.vy, command.yaw_rate]
        _validate_motion(velocity, command.duration_s)
        _require(
            type(start_tick) is int and start_tick >= SETTLE and not getattr(command, "done", False),
            "unexpected host action",
        )
        ledger = (folder / "agent_transcript.jsonl").read_bytes()
        models = (folder / "model_responses.jsonl").read_bytes()
        source = max(folder.glob("segment_[0-9][0-9][0-9].py"))
        _require(
            (not ledger or ledger.endswith(b"\n")) and models.endswith(b"\n"), "unfinished host logs"
        )
        row = {
            "start_tick": start_tick,
            "velocity": velocity,
            "duration_s": command.duration_s,
            "decision": ledger.count(b"\n") + 1,
            "turn": models.count(b"\n"),
            "source": source.name,
            "python_sha256": sha256(source.read_bytes()).hexdigest(),
            "ledger_sha256": sha256(ledger).hexdigest(),
        }
        path = folder / MOTIONS
        previous = _rows(path)
        _require(not previous or previous[-1]["start_tick"] < start_tick, "duplicated host command")
        if os.getenv("GO2_SEGMENT_REPLAY_FROM") and folder.parent.name == "episodes":
            # Check all overlapping attempts before executing even a single
            # tick of a different command. Old archives lack this optional file.
            history = folder.parents[1] / "archive" / folder.name
            for log in history.glob(f"*/{folder.name}/{MOTIONS}"):
                expected = _rows(log)
                if len(expected) > len(previous):
                    _require(expected[len(previous)] == row, "changed replay motion")
        with path.open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise RuntimeError("Cannot persist segment motion") from exc


def _text_decision(folder, output, turn):
    version = None
    if folder is not None:
        agent = folder / "agent_result.json"
        if agent.exists():
            version = _read(agent).get("segment_prompt")
        if version is None:
            catalog = folder / "segment_catalog.json"
            if catalog.exists():
                cat = _read(catalog)
                version = cat.get("prompt_version") or cat.get("segment_prompt")
        if version is None:
            for parent in folder.parents:
                dep = parent / "deployment.json"
                if dep.exists():
                    version = _read(dep).get("segment_prompt")
                    break
    return text_segment_call(output, turn, prompt_version=version)


def _bound_source(output, turn, folder=None):
    calls = [item for item in output if item["type"] == "function_call"]
    if not calls:
        calls = [_text_decision(folder, output, turn)]
    _require(len(calls) == 1 and calls[0] and calls[0]["name"] == "run_python", "missing Python action")
    return json.loads(calls[0]["arguments"])["code"].encode()


def _host_motion(folder, replies, start, decision, source):
    log = folder / MOTIONS
    if not log.exists():
        return None
    records = _rows(log)
    ledger = (folder / "agent_transcript.jsonl").read_bytes().splitlines(keepends=True)
    _require(
        log.read_bytes().count(b"\n") == len(records)
        and len(records)
        and log.read_bytes().endswith(b"\n"),
        "incomplete host motion log",
    )
    digest = sha256()
    index = 0
    for i, raw in enumerate([*ledger, None], 1):
        row = json.loads(raw) if raw is not None else None
        if row is None or row.get("action", {}).get("name") in (*NAMES, "StopMove"):
            _require(index < len(records), "missing host motion")
            motion = records[index]
            index += 1
            turn = motion["turn"]
            _require(
                type(turn) is int
                and 1 <= turn <= len(replies)
                and motion["decision"] == i
                and motion["ledger_sha256"] == digest.hexdigest(),
                "different motion ledger",
            )
            code = _bound_source(replies[turn - 1][0]["output"], turn, folder)
            _require(motion["python_sha256"] == sha256(code).hexdigest(), "host source changed")
            _validate_motion(motion["velocity"], motion["duration_s"])
            if row is None:
                _require(
                    i == decision
                    and motion["start_tick"] == start
                    and turn == len(replies)
                    and motion["source"] == source
                    and index == len(records),
                    "wrong pending host action",
                )
                return motion
            _check_receipt(row, motion["start_tick"], motion["velocity"], motion["duration_s"])
        digest.update(raw)


def _stop_duration(args):
    """Validate the bound SDK call. Only an omitted duration selects the default."""
    try:
        validate_sdk(sdk_tool("StopMove", False)["inputSchema"], args)
    except ValueError as exc:
        raise RuntimeError("Segment tick recovery refused: invalid StopMove arguments") from exc
    return args.get("duration_s", 0.6)


def _check_receipt(row, start, velocity, seconds):
    action = row["action"]
    name, args = action["name"], action["args"]
    _require(name in (*NAMES, "StopMove"), "expected a velocity receipt")
    if name == "StopMove":
        expected = [0, 0, 0]
        duration = _stop_duration(args)
    else:
        signed = to_sdk_move(name, args)
        expected = [signed[k] for k in ("vx", "vy", "vyaw")]
        duration = signed.get("duration_s", 1)
    feedback = row["feedback"]
    _require(
        _clock(row["input"]["sensors"]["time_s"]) == start
        and velocity == expected == feedback["applied_velocity_command"]
        and seconds == duration
        and _clock(feedback["elapsed_sim_s"]) == round(seconds / POLICY_DT),
        "different completed motion",
    )


class _DynamicMotion(RuntimeError):
    """A static binding is unavailable. Only a verified host log can resolve it."""


def _static(ok, detail):
    if not ok:
        raise _DynamicMotion(detail)


def _clock(seconds):
    count = round(seconds / POLICY_DT)
    _require(count >= 0 and isclose(count * POLICY_DT, seconds, abs_tol=1e-7), "off-clock receipt")
    return count


def _history(folder, decision, stalled):
    rows = _rows(folder / "agent_transcript.jsonl")
    _require(len(rows) == decision - 1, "pending SDK step")
    ticks = list(range(SETTLE + 1))
    now, frame = SETTLE, 0
    for step, row in enumerate(rows, 1):
        _require(row["step"] == step, "SDK history gap")
        if "action" not in row:
            _require(
                "query" in row
                or "error" in row
                or row.get("computation_only")
                or row.get("feedback", {}).get("advanced_simulation") is False,
                "missing motion result",
            )
            continue
        _require(
            _clock(row["input"]["sensors"]["time_s"]) == now and row["input"]["frame_id"] == frame,
            "changed command clock or frame",
        )
        name, args = row["action"]["name"], row["action"]["args"]
        length = _clock(row["feedback"]["elapsed_sim_s"])
        if name in (*NAMES, "StopMove"):
            duration = _stop_duration(args) if name == "StopMove" else args.get("duration_s", 1)
            _require(
                length == max(1, round(duration / POLICY_DT)),
                "incomplete earlier motion",
            )
            ticks.extend(range(now, now + length + 1))
        else:
            _require(
                name in {"StandDown", "Sit", "Euler", "StandUp", "RiseSit", "Pose"}, "unexpected motion"
            )
        frame = step
        now += length
    _require(now <= stalled < now + 100, "stall outside SDK movement")
    ticks.extend(range(now, stalled + 1))
    _require(
        (folder / "ticks.log").read_text().splitlines() == list(map(str, ticks)),
        "missing tick or different command boundary",
    )
    return now, frame


def _source(folder, turn, decision, output):
    segments = _rows(folder / "segments.jsonl")
    first = (segments[-1]["end_step"] if segments else 0) + 1
    index = sum(row["kind"] == "python" for row in segments) + 1
    name = f"segment_{index:03d}.py"
    _require(
        0 <= decision - first < 8 and (not segments or segments[-1]["status"] is None),
        "invalid pending segment",
    )
    calls = [item for item in output if item["type"] == "function_call"]
    raw = [r for r in _rows(folder / "raw_tool_calls.jsonl") if r["turn"] == turn]
    if calls:
        _require(
            len(calls) == len(raw) == 1
            and calls[0]["name"] == raw[0]["name"] == "run_python"
            and raw[0]["raw_arguments"] == calls[0]["arguments"]
            and raw[0]["step"] == first
            and raw[0]["call_id"] == calls[0]["call_id"]
            and raw[0]["json_status"] == "valid"
            and not {"dispatch_error", "parser_error", "skipped"}.intersection(raw[0]),
            "unverified tool call",
        )
        call = calls[0]
    else:
        call = _text_decision(folder, output, turn)
        _require(not raw and call, "ambiguous text submission")
    code = json.loads(call["arguments"])["code"]
    _require((folder / name).read_bytes() == code.encode(), "changed Python source")
    return code, decision - first, name


def _movement(code, offset, frame, catalog):
    # Never evaluate model code in the host. Accept only an unambiguous
    # straight-line prefix of robot calls with literal movement arguments.
    body = ast.parse(code).body
    _static(len(body) > offset, "cannot locate pending SDK action")
    for statement in body[: offset + 1]:
        _static(
            isinstance(statement, (ast.Expr, ast.Assign)) and isinstance(statement.value, ast.Call),
            "dynamic Python requires manual review",
        )
        call = statement.value
        method = call.func
        _static(
            isinstance(method, ast.Attribute)
            and isinstance(method.value, ast.Name)
            and method.value.id == "robot"
            and method.attr in catalog,
            "cannot bind robot action",
        )
        _static(
            all(
                isinstance(arg, ast.Constant)
                for arg in [*call.args, *(kw.value for kw in call.keywords)]
            ),
            "nonliteral movement arguments",
        )
    name = method.attr
    _require(name in (*NAMES, "StopMove"), "only velocity motion is eligible")
    keys = list(catalog[name]["properties"])[: len(call.args)]
    keys.extend(kw.arg for kw in call.keywords)
    values = [arg.value for arg in call.args] + [kw.value.value for kw in call.keywords]
    _require(
        len(keys) == len(set(keys)) == len(values) and "frame_id" not in keys and None not in keys,
        "ambiguous arguments",
    )
    args = dict(zip(keys, values))
    if name == "StopMove":
        return name, [0, 0, 0], _stop_duration(dict(args, frame_id=frame))
    signed = to_sdk_move(name, dict(args, frame_id=frame))
    return name, [signed[k] for k in ("vx", "vy", "vyaw")], signed.get("duration_s", 1.0)


def _evidence(folder, config):
    watch = _read(folder / "infra-watchdog.json")
    _require(
        watch.get("failure") == "simulator_lane_stalled"
        and watch.get("task") == folder.name
        and all(
            type(watch.get(k)) is int and watch[k] > 0
            for k in ("turn", "decision", "last_tick", "watchdog_seconds")
        )
        and not any((folder / p).exists() for p in ("agent_result.json", "result.json")),
        "not an unresolved simulator stall",
    )
    turn, decision, tick = watch["turn"], watch["decision"], watch["last_tick"]
    replies = _load(folder, config["backend"], config["model"])
    _require(
        turn == len(replies) == _request_count(folder) and decision <= config["steps"],
        "wrong decision boundary",
    )
    start, frame = _history(folder, decision, tick)
    code, offset, source = _source(folder, turn, decision, replies[-1][0]["output"])
    catalog = {
        tool["name"]: tool["inputSchema"] for tool in _read(folder / "segment_catalog.json")["robot"]
    }
    motion = _host_motion(folder, replies, start, decision, source)
    try:
        name, velocity, seconds = _movement(code, offset, frame, catalog)
    except _DynamicMotion:
        if motion is None:
            raise
        velocity, seconds = motion["velocity"], motion["duration_s"]
        # Direction cannot be inferred for pure turning, strafing or a stop.
        name = (
            "MoveBackward" if velocity[0] < 0 else "MoveForward" if velocity[0] > 0 else "VelocityAction"
        )
    if motion is not None:
        _require(
            velocity == motion["velocity"] and seconds == motion["duration_s"],
            "literal and host motion disagree",
        )
    end = start + max(1, round(seconds / POLICY_DT))
    _require(tick < end, "tick after movement")
    proof = sha256()
    for file in (
        "infra-watchdog.json",
        "ticks.log",
        "agent_transcript.jsonl",
        "segments.jsonl",
        "model_responses.jsonl",
        source,
    ):
        proof.update(sha256((folder / file).read_bytes()).digest())
    if motion is not None:
        proof.update(sha256((folder / MOTIONS).read_bytes()).digest())
    return {
        "turn": turn,
        "decision": decision,
        "name": name,
        "velocity": velocity,
        "duration_s": seconds,
        "start": start,
        "end": end,
        "tick": tick,
        "source": source,
        "archive": folder.parent.name,
        "sha256": proof.hexdigest(),
    }


def _pack(schedule):
    """A single recovery retains the original flat segment_tick.json schema."""
    if not schedule:
        return None
    return {**schedule[-1], "prior": schedule[:-1]} if len(schedule) > 1 else schedule[-1]


def _events(schedule, pending):
    expected = []
    for decision, group in groupby(schedule, key=lambda plan: plan["decision"]):
        motions = list(group)
        for item in motions:
            tick = item["tick"]
            expected.append({"event": "started", "tick": tick})
            if tick < pending["tick"]:
                expected.append({"event": "integrated", "tick": tick})
        if decision < pending["decision"]:
            expected.extend({"event": "completed", "tick": item["tick"]} for item in motions)
    return expected


def _tick_prefix(anchor, owner):
    """Drop only unacknowledged tick counters within the pending call."""
    raw = (anchor / "ticks.log").read_bytes()
    if owner.get("mode") != "unfinished_move":
        return raw
    skipped = owner["stalled_tick"] - owner["start"]
    if skipped:
        raw = b"".join(raw.splitlines(keepends=True)[:-skipped])
    _require(raw.endswith(f"{owner['start']}\n".encode()), "missing command boundary")
    # A precontact plan restores the native approach after the last SDK
    # receipt. The previous whole-move attempt may have hung earlier.
    return raw + b"".join(f"{i}\n".encode() for i in range(owner["start"] + 1, owner["tick"] + 1))


def _verify_crossing(folder, schedule, pending):
    """Distinguish a second hang from a failed retry at the same instant."""
    events = _rows(folder / "segment_tick.jsonl")
    _require(
        events == _events(schedule, pending),
        "no matching failed PhysX step or different stalled command",
    )
    rows = _rows(folder / "agent_transcript.jsonl")
    for prior in schedule:
        anchor = folder.parents[1] / prior["archive"] / folder.name
        _require(
            (folder / "ticks.log").read_bytes().startswith(_tick_prefix(anchor, prior)),
            "changed tick progression",
        )
        Checkpoint(anchor, prior["turn"]).verify_execution(folder)
        if (anchor / MOTIONS).exists():
            _require(
                _rows(folder / MOTIONS)[: len(_rows(anchor / MOTIONS))] == _rows(anchor / MOTIONS),
                "inconsistent host motion history",
            )
        if prior["decision"] == pending["decision"]:
            _require(
                all(
                    prior[k] == pending[k]
                    for k in ("name", "turn", "source", "velocity", "duration_s", "start", "end")
                ),
                "different stalled command",
            )
        else:
            _require(
                prior["decision"] < pending["decision"] and prior["end"] <= pending["start"],
                "stall before prior command ended",
            )
            row = rows[prior["decision"] - 1]
            _require(
                prior["name"] == "VelocityAction" or row["action"]["name"] == prior["name"],
                "changed motion method",
            )
            _check_receipt(row, prior["start"], prior["velocity"], prior["duration_s"])


def _suffix(item, factor):
    return {
        "decision": item["decision"],
        "turn": item["turn"],
        "from_tick": item["tick"],
        "to_tick": item["end"],
        "factor": factor,
        "archive": item["archive"],
        "sha256": item["sha256"],
    }


def _move(owner):
    return {
        **_suffix(owner, owner["factor"]),
        **{k: owner[k] for k in ("mode", "stalled_tick", "failed_factor", "replaces_sha256")},
        **{k: owner[k] for k in ("precontact", "refresh", "rebuild") if k in owner},
    }


def _manifest(ranges, file):
    return [r for r in ranges if (r.get("mode") == "unfinished_move") == (file == MOVE)]


def _stamp(evidence):
    return {k: evidence[k] for k in ("tick", "archive", "sha256")}


def _precontact_records(metadata):
    return (metadata["native"], *metadata["whole"], *metadata["trials"])


def _windows(start, native):
    """The native prefix must contain at least one whole policy tick.

    An interval starting at the SDK boundary was already attempted in the
    uniform sweep. Try all eligible 16x leads before the six unused 2x leads.
    """
    return tuple(lead for lead in (*PRECONTACT_LEADS, *FINAL_LEADS) if start < native + 1 - lead)


def _window_factor(lead):
    _require(lead in (*PRECONTACT_LEADS, *FINAL_LEADS), "unknown precontact window")
    return PRECONTACT_FACTOR if lead in PRECONTACT_LEADS else FINAL_FACTOR


def _verify_ladder(owner, *, refresh):
    """Verify the embedded proof structure. Archive replay also re-derives every field."""
    key = "refresh" if refresh else "precontact"
    meta = owner.get(key)
    fields = {"native", "whole", "trials"}
    if not refresh:
        fields.update(("attempt", "lead_ticks"))
    _require(
        isinstance(meta, dict)
        and {"refresh", "precontact", "rebuild"}.intersection(owner) == {key}
        and set(meta) == fields
        and isinstance(meta["whole"], list)
        and isinstance(meta["trials"], list)
        and len(meta["whole"]) == len(FACTORS)
        and isinstance(meta["native"], dict)
        and type(meta["native"].get("tick")) is int,
        "invalid precontact sequence",
    )
    start, end = owner["start"], owner["end"]
    _require(
        owner.get("mode") == "unfinished_move"
        and owner["policy_dt"] == POLICY_DT
        and owner["native_dt"] == NATIVE_DT
        and all(
            type(owner[k]) is int
            for k in ("start", "end", "tick", "factor", "failed_factor", "stalled_tick")
        )
        and SETTLE <= start < end
        and round(owner["duration_s"] / POLICY_DT) == end - start,
        "invalid precontact clock",
    )
    windows = _windows(start, meta["native"]["tick"])
    if refresh:
        _require(
            len(meta["trials"]) == len(windows) and owner["factor"] == 2 and owner["tick"] == start,
            "incomplete contact refresh ladder or incorrect integration",
        )
    else:
        _require(
            type(meta["attempt"]) is int
            and meta["attempt"] == len(meta["trials"]) + 1
            and type(meta["lead_ticks"]) is int
            and 1 <= meta["attempt"] <= len(windows)
            and meta["lead_ticks"] == windows[meta["attempt"] - 1]
            and owner["factor"] == _window_factor(meta["lead_ticks"]),
            "invalid precontact sequence",
        )
    prior = 0
    for i, entry in enumerate(_precontact_records(meta)):
        keys = {"tick", "archive", "sha256"}
        if i:
            keys.add("factor")
        if i > len(FACTORS):
            keys.add("from_tick")
        _require(
            isinstance(entry, dict)
            and set(entry) == keys
            and type(entry["tick"]) is int
            and start <= entry["tick"] < end
            and isinstance(entry["archive"], str)
            and re.fullmatch("[0-9]+", entry["archive"])
            and prior < int(entry["archive"])
            and isinstance(entry["sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", entry["sha256"]),
            "invalid precontact archive reference",
        )
        prior = int(entry["archive"])
        if i == 0:
            native = entry["tick"]
        elif i <= len(FACTORS):
            _require(
                type(entry["factor"]) is int and entry["factor"] == FACTORS[i - 1],
                "incomplete whole-movement ladder",
            )
        else:
            lead = windows[i - len(FACTORS) - 1]
            _require(
                type(entry["factor"]) is int
                and entry["factor"] == _window_factor(lead)
                and type(entry["from_tick"]) is int
                and entry["from_tick"] == native + 1 - lead
                and start < entry["from_tick"] <= entry["tick"],
                "invalid precontact trial",
            )
    _require(
        (refresh or start < owner["tick"] == native + 1 - meta["lead_ticks"] < native)
        and owner["archive"] == entry["archive"]
        and owner["sha256"] == entry["sha256"]
        and owner["failed_factor"] == entry["factor"]
        and owner["stalled_tick"] == entry["tick"],
        "invalid precontact anchor",
    )
    return True


def verify_precontact(owner):
    return _verify_ladder(owner, refresh=False)


def verify_refresh_plan(owner):
    return _verify_ladder(owner, refresh=True)


def verify_rebuild_plan(owner):
    """Bind the new anchor to the exact sequence of failed zero-time interventions."""
    meta = owner.get("rebuild")
    _require(
        isinstance(meta, dict)
        and set(meta) == {"backend", "refresh", "attempts"}
        and not {"refresh", "precontact"}.intersection(owner)
        and meta["backend"] in ("original", "cylinder")
        and isinstance(meta["refresh"], dict)
        and isinstance(meta["attempts"], list),
        "invalid physics rebuild plan",
    )
    history = meta["refresh"]
    # Check the entire preceding ladder at the original refresh anchor.
    try:
        last = (history["trials"] or history["whole"])[-1]
        previous = {k: v for k, v in owner.items() if k != "rebuild"}
        previous.update(
            refresh=history,
            archive=last["archive"],
            sha256=last["sha256"],
            stalled_tick=last["tick"],
            failed_factor=last["factor"],
        )
    except (IndexError, TypeError, KeyError) as exc:
        raise RuntimeError("Malformed rebuild history") from exc
    verify_refresh_plan(previous)
    stages = ("refresh",) if meta["backend"] == "original" else ("refresh", "original")
    attempts = meta["attempts"]
    _require(len(stages) == len(attempts), "incomplete physics rebuild sequence")
    for stage, entry in zip(stages, attempts):
        _require(
            isinstance(entry, dict)
            and set(entry) == {"stage", "archive", "tick", "sha256", "proof_sha256"}
            and entry["stage"] == stage
            and type(entry["tick"]) is int
            and owner["start"] <= entry["tick"] < owner["end"]
            and isinstance(entry["archive"], str)
            and re.fullmatch("[0-9]+", entry["archive"])
            and int(last["archive"]) < int(entry["archive"])
            and all(
                isinstance(entry[k], str) and re.fullmatch("[0-9a-f]{64}", entry[k])
                for k in ("sha256", "proof_sha256")
            ),
            "invalid physics rebuild sequence",
        )
        last = entry
    _require(
        owner["archive"] == last["archive"]
        and owner["sha256"] == last["sha256"]
        and type(owner["failed_factor"]) is int
        and owner["failed_factor"] == 2
        and type(owner["stalled_tick"]) is int
        and owner["stalled_tick"] == last["tick"],
        "invalid physics rebuild anchor",
    )
    return True


def _next_rebuild(folder, evidence, last):
    """Only called after validating the interrupted attempt and state receipt."""
    if "refresh" in last:
        stage, path = "refresh", folder / REFRESH
        history, attempts = last["refresh"], []
    else:
        meta = last["rebuild"]
        _require(meta["backend"] == "original", "cylinder recovery already exhausted")
        stage, path = "original", folder / REBUILD
        history, attempts = meta["refresh"], meta["attempts"]
    record = {**_stamp(evidence), "stage": stage, "proof_sha256": sha256(path.read_bytes()).hexdigest()}
    return {
        "backend": "original" if stage == "refresh" else "cylinder",
        "refresh": history,
        "attempts": [*attempts, record],
    }


def _precontact(history, start=SETTLE):
    count = len(history["trials"])
    windows = _windows(start, history["native"]["tick"])
    _require(windows, "whole movement subdivision retries exhausted; no distinct precontact window")
    _require(count < len(windows), "precontact retry limit reached")
    return {
        "native": history["native"],
        "whole": list(history["whole"]),
        "trials": list(history["trials"]),
        "attempt": count + 1,
        "lead_ticks": windows[count],
    }


def _replacement(folder, evidence, failed, whole, precontact=None, *, refresh=None, rebuild=None):
    """Abandon the unreturned motion only, never the previous SDK receipt."""
    special = sum(v is not None for v in (refresh, rebuild, precontact))
    _require(not special or (whole and special == 1), "incompatible recovery plans")
    factor = 2 if special or not whole else failed * 2
    if precontact is not None:
        factor = _window_factor(precontact["lead_ticks"])
    _require(factor in FACTORS, "whole movement subdivision retries exhausted")
    digest = sha256()
    for name in (
        "segment_tick.json",
        "segment_tick.jsonl",
        SUFFIX,
        SUFFIX_EVENTS,
        MOVE,
        MOVE_EVENTS,
        REFRESH,
        REBUILD,
    ):
        path = folder / name
        if path.exists():
            digest.update(name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    owner = {
        **evidence,
        "mode": "unfinished_move",
        "tick": evidence["start"],
        "stalled_tick": evidence["tick"],
        "failed_factor": failed,
        "replaces_sha256": digest.hexdigest(),
        "factor": factor,
        "policy_dt": POLICY_DT,
        "native_dt": NATIVE_DT,
    }

    if rebuild is not None:
        owner["rebuild"] = rebuild
        verify_rebuild_plan(owner)
    elif refresh is not None:
        owner["refresh"] = refresh
        verify_refresh_plan(owner)
    elif precontact:
        tick = precontact["native"]["tick"] + 1 - precontact["lead_ticks"]
        _require(
            tick > owner["start"],
            "whole movement subdivision retries exhausted; no distinct precontact window",
        )
        owner.update(precontact=precontact, tick=tick)
        verify_precontact(owner)
    return owner


def _suffix_event(interval, event, tick):
    return {"event": event, "tick": tick, "decision": interval["decision"], "factor": interval["factor"]}


def _suffix_history(folder, ranges, stall, *, events_file=SUFFIX_EVENTS):
    # Reconstruct every integration, not just an asserted end-of-range marker.
    events = _rows(folder / events_file)
    expected = []
    required = 0
    history = _rows(folder / "agent_transcript.jsonl")
    for interval in ranges:
        decision = interval["decision"]
        stop = interval["to_tick"]
        if decision <= len(history):
            row = history[decision - 1]
            stop = min(
                stop,
                _clock(row["input"]["sensors"]["time_s"]) + _clock(row["feedback"]["elapsed_sim_s"]),
            )
        for tick in range(interval["from_tick"], stop):
            if stall and tick > stall["tick"]:
                break
            expected.append(_suffix_event(interval, "started", tick))
            if stall and tick == stall["tick"]:
                break
            expected.append(_suffix_event(interval, "integrated", tick))
        else:
            expected.append(_suffix_event(interval, "completed", stop))
            if decision <= len(history):
                required = len(expected)
    _require(
        events == expected[: len(events)] and len(events) >= (len(expected) if stall else required),
        "inconsistent contact suffix evidence"
        if events_file == SUFFIX_EVENTS
        else "inconsistent whole movement evidence",
    )


def _refresh_history(folder, schedule, stall):
    _state_history(folder, schedule, stall, "refresh", REFRESH)


def _rebuild_history(folder, schedule, stall):
    _state_history(folder, schedule, stall, "rebuild", REBUILD)


def _state_history(folder, schedule, stall, key, name):
    owners = [row for row in schedule if key in row]
    if not owners:
        _require(not (folder / name).exists(), f"orphan contact {key} proof")
        return
    if key == "refresh":
        from segment_refresh import verify_refresh as verify
    else:
        from segment_rebuild import verify_rebuild as verify

        _require(len(owners) == 1, "multiple physics rebuilds in one episode")

    # A preemption can occur after the state proof is durable but before
    # "started" is emitted. No integration may precede its proof.
    receipts = len(_rows(folder / "agent_transcript.jsonl"))
    started = {r["tick"] for r in _rows(folder / "segment_tick.jsonl") if r["event"] == "started"}
    required = sum(
        owner["tick"] in started
        or owner["decision"] <= receipts
        or bool(stall and owner["decision"] <= stall["decision"])
        for owner in owners
    )
    proofs = _rows(folder / name)
    _require(required <= len(proofs) <= len(owners), f"missing or duplicate contact {key} proof")
    for proof, owner in zip(proofs, owners):
        _require(verify(proof, owner) is True, f"invalid contact {key} proof")


def _authorize_rebuild(meta):
    _require(
        os.getenv("GO2_SEGMENT_REBUILD") == "1",
        "one-time contact refresh already exhausted; physics rebuild is not enabled",
    )
    if meta["backend"] == "cylinder":
        _require(
            os.getenv("GO2_SEGMENT_CYLINDER") == "1",
            "original rebuild already exhausted; cylinder backend is not enabled",
        )


def _activate(schedule, ranges, offer):
    schedule[-1]["factor"] = offer["factor"]
    ranges.append(offer)


def _recovery(archive):
    archive = Path(archive).resolve()
    task = archive.name
    _require(
        archive.parent.name.isdigit()
        and archive.parents[1].name == task
        and archive.parents[2].name == "archive",
        "wrong archive",
    )
    config = _read(archive.parents[3] / "deployment.json")
    _require(task in config["ids"] and config.get("agent_mode") == "segment", "different task")
    folders = sorted(
        (p / task for p in archive.parents[1].iterdir() if p.name.isdigit() and (p / task).is_dir()),
        key=lambda p: int(p.parent.name),
    )
    _require(folders and folders[-1] == archive, "not the latest archive")
    schedule, ranges = [], []
    histories = {}
    previously_split = False
    pending_replacement = False
    offer = None
    for folder in folders:
        split = folder / "segment_tick.json"
        saved = folder / SUFFIX
        moves = folder / MOVE
        _require(
            split.exists()
            or not any(
                (folder / name).exists()
                for name in (SUFFIX, SUFFIX_EVENTS, MOVE, MOVE_EVENTS, REFRESH, REBUILD)
            ),
            "missing subdivision record",
        )
        if split.exists():
            # Historical choices are read from their own immutable evidence.
            # An opt-in today must not retroactively alter older attempts.
            recorded = _read(saved) if saved.exists() else []
            if offer and recorded == [*_manifest(ranges, SUFFIX), offer]:
                _activate(schedule, ranges, offer)
            _require(
                recorded == _manifest(ranges, SUFFIX)
                and (_read(moves) if moves.exists() else []) == _manifest(ranges, MOVE)
                and schedule
                and _read(split) == _pack(schedule),
                "changed subdivision history",
            )
            offer = None
            previously_split = True
            pending_replacement = False
        elif schedule and len(_rows(folder / "agent_transcript.jsonl")) >= schedule[0]["decision"]:
            _require(not previously_split, "missing prior subdivision record")
            schedule = []
            offer = None
        evidence = _evidence(folder, config) if (folder / "infra-watchdog.json").exists() else None
        if split.exists():
            _suffix_history(folder, _manifest(ranges, SUFFIX), evidence)
            _suffix_history(folder, _manifest(ranges, MOVE), evidence, events_file=MOVE_EVENTS)
            _refresh_history(folder, schedule, evidence)
            _rebuild_history(folder, schedule, evidence)
        if evidence is None:
            continue
        decision = evidence["decision"]
        history = histories.setdefault(decision, {"native": _stamp(evidence), "whole": [], "trials": []})
        factor = 2
        passed = None
        if split.exists():
            tick = evidence["tick"]
            _require(tick >= schedule[-1]["tick"], "stall before verified subdivision")
            _verify_crossing(folder, schedule, evidence)
            # A retry covers a complete motion only after a journaled 128x
            # failure. If this motion stalls again, double the uniform rate
            # even if the stall moved to a different tick in the same call.
            last = schedule[-1]
            active = (
                ranges[-1]
                if ranges and ranges[-1]["from_tick"] <= tick < ranges[-1]["to_tick"]
                else None
            )
            failed = active["factor"] if active else last["factor"] if tick == last["tick"] else 1
            whole = last.get("mode") == "unfinished_move"
            if decision == last["decision"] and (whole or failed == FACTORS[-1]):
                _require(
                    not whole or (active and active.get("mode") == "unfinished_move"),
                    "missing whole movement attempt",
                )
                precontact = refresh = rebuild = None
                if "refresh" in last or "rebuild" in last:
                    _require(
                        not any("rebuild" in prior for prior in schedule[:-1]),
                        "multiple physics rebuilds in one episode",
                    )
                    rebuild = _next_rebuild(folder, evidence, last)
                elif whole:
                    proof = {**_stamp(evidence), "factor": failed}
                    if "precontact" in last:
                        history["trials"].append({**proof, "from_tick": last["tick"]})
                    else:
                        history["whole"].append(proof)
                    if failed == FACTORS[-1] or "precontact" in last:
                        windows = _windows(evidence["start"], history["native"]["tick"])
                        if len(history["trials"]) == len(windows):
                            refresh = history
                        else:
                            precontact = _precontact(history, evidence["start"])
                item = _replacement(
                    folder, evidence, failed, whole, precontact, refresh=refresh, rebuild=rebuild
                )
                # A Python turn may contain several motions. Trim only this
                # decision, even when the earlier receipts share its turn.
                schedule = [p for p in schedule if p["decision"] < decision]
                ranges = [r for r in ranges if r["decision"] < decision]
                _require(
                    not schedule or schedule[-1]["end"] <= item["start"], "overlapping motion retry"
                )
                schedule.append(item)
                ranges.append(_move(item))
                offer = None
                pending_replacement = True
                continue
            # A stall inside an active suffix freezes its entire confirmed
            # prefix at the original rate. Never rewrite an integrated tick.
            if ranges and ranges[-1]["from_tick"] <= tick < ranges[-1]["to_tick"]:
                current = ranges.pop()
                _require(current["decision"] == evidence["decision"], "contact crossed command boundary")
                factor = current["factor"] * 2
                if current["from_tick"] < tick:
                    ranges.append({**current, "to_tick": tick})
                    passed = current["factor"]
            if tick == schedule[-1]["tick"]:
                factor = schedule.pop()["factor"] * 2
            if (
                schedule
                and schedule[-1]["tick"] + 1 == tick
                and schedule[-1]["decision"] == evidence["decision"]
            ):
                passed = schedule[-1]["factor"]
        elif schedule:
            _require(
                not previously_split
                and all(
                    schedule[-1][k] == v for k, v in evidence.items() if k not in ("archive", "sha256")
                ),
                "different stalled command or tick",
            )
            schedule = []
        _require(factor in FACTORS, "subdivision retries exhausted")
        item = {**evidence, "factor": factor, "policy_dt": POLICY_DT, "native_dt": NATIVE_DT}
        schedule.append(item)
        offer = _suffix(item, max(factor, passed)) if passed else None
    if pending_replacement and "rebuild" in schedule[-1]:
        _authorize_rebuild(schedule[-1]["rebuild"])
    elif pending_replacement and "refresh" in schedule[-1]:
        reason = (
            "precontact retry limit reached"
            if schedule[-1]["refresh"]["trials"]
            else "whole movement subdivision retries exhausted"
        )
        _require(
            os.getenv("GO2_SEGMENT_REFRESH") == "1", reason + "; one-time contact refresh is not enabled"
        )
    elif pending_replacement and schedule[-1].get("precontact", {}).get("lead_ticks") in FINAL_LEADS:
        _require(
            os.getenv("GO2_SEGMENT_PRECONTACT_FINAL") == "1",
            "precontact retry limit reached; final windows are not enabled",
        )
    elif pending_replacement and "precontact" in schedule[-1]:
        _require(
            os.getenv("GO2_SEGMENT_PRECONTACT") == "1",
            "whole movement subdivision retries exhausted; precontact retry is not enabled",
        )
    elif pending_replacement:
        _require(
            os.getenv("GO2_SEGMENT_UNFINISHED_MOVE") == "1",
            "subdivision retries exhausted; whole movement retry is not enabled",
        )
    if offer and os.getenv("GO2_SEGMENT_CONTACT_SUFFIX") == "1":
        _activate(schedule, ranges, offer)
    return _pack(schedule), ranges


def recovery_plan(archive):
    """Recreate ordered anchors, including explicitly authorized command starts."""
    return _recovery(archive)[0]


def _split(env, step, actions, factor):
    """Call the original env.step once with the original policy tensor."""
    ctx = env.sim.get_physics_context()
    native = ctx.get_physics_dt()
    _require(
        factor in FACTORS
        and isclose(env.step_dt, POLICY_DT, abs_tol=1e-8)
        and isclose(native, NATIVE_DT, abs_tol=1e-8),
        "unexpected PhysX clock",
    )
    count = 0

    def subdivide(current_time):
        nonlocal count
        _require(count < 4, "unexpected fifth physics iteration")
        count += 1
        dt = native / factor
        for j in range(factor):
            ctx._physx_sim_interface.simulate(dt, current_time + j * dt)
            ctx._physx_sim_interface.fetch_results()

    with patch.object(ctx, "_step", subdivide):
        result = step(actions)
        _require(count == 4, "incomplete physics step")
        return result


@contextmanager
def split_tick(episode):
    """Scope a single evidenced recovery to a verified prefix replay."""
    archive = os.getenv("GO2_SEGMENT_REPLAY_FROM")
    if not archive or os.getenv("GO2_SEGMENT_SPLIT_TICK") != "1":
        yield
        return
    archive = Path(archive).resolve()
    plan, ranges = _recovery(archive)
    if plan is None:
        yield
        return
    output = Path(episode.output).resolve()
    marker = _read(output / "segment_replay.json")
    _require(
        output == archive.parents[3] / "episodes" / archive.name
        and marker["source"] == archive.parent.name
        and marker["prefix"] >= plan["turn"]
        and episode.ticks == SETTLE,
        "unverified replay",
    )
    schedule = [*plan.get("prior", []), plan]
    by_start = {}
    for item in schedule:
        if "rebuild" in item:
            _authorize_rebuild(item["rebuild"])
        by_start.setdefault(item["start"], []).append(item)
    with (output / "segment_tick.json").open("x") as log:
        json.dump(plan, log)

    suffixes = {}
    if ranges:
        for name in (SUFFIX, MOVE):
            selected = _manifest(ranges, name)
            if selected:
                with (output / name).open("x") as log:
                    json.dump(selected, log)
        for interval in ranges:
            for t in range(interval["from_tick"], interval["to_tick"]):
                _require(t not in suffixes, "overlapping contact suffixes")
                suffixes[t] = interval

    def log_suffix(interval, event, tick):
        target = MOVE_EVENTS if interval.get("mode") == "unfinished_move" else SUFFIX_EVENTS
        with (output / target).open("a") as log:
            log.write(json.dumps(_suffix_event(interval, event, tick)) + "\n")

    def record(event, tick):
        with (output / "segment_tick.jsonl").open("a") as log:
            log.write(json.dumps({"event": event, "tick": tick}) + "\n")

    execute = episode.execute
    step = episode.env.step
    pending = {item["tick"]: item for item in schedule}

    def anchor(item):
        return archive.parents[1] / item["archive"] / archive.name

    owners = {item["tick"]: item for item in schedule}
    remaining = set(suffixes)
    state_pending = {p["decision"] for p in schedule if "refresh" in p or "rebuild" in p}
    backend = None

    def check_backend():
        if backend is not None:
            from segment_rebuild import check_backend as verify

            _require(verify(backend) is True, "changed physics backend")

    def guarded_step(actions):
        nonlocal backend
        tick = episode.ticks
        item = pending.get(tick)
        interval = suffixes.get(tick)
        if item is None and interval is None:
            return step(actions)
        owner = item if item else owners[interval["from_tick"]]
        original = anchor(owner)
        expected = _tick_prefix(original, owner)
        if interval:
            _require(
                tick in remaining
                and tick == min(remaining)
                and owner["decision"] == interval["decision"]
                and owner["tick"] <= tick < owner["end"]
                and interval["factor"] == owner["factor"],
                "invalid live contact suffix",
            )
            expected += b"".join(f"{i}\n".encode() for i in range(owner["tick"] + 1, tick + 1))
        _require(
            Path(os.environ["GO2_REACT_TICK_LOG"]).read_bytes() == expected, "different live tick log"
        )
        if (original / MOTIONS).exists():
            _require(_rows(output / MOTIONS) == _rows(original / MOTIONS), "different live host motions")
        if item and ("refresh" in item or "rebuild" in item):
            if "rebuild" in item:
                from segment_rebuild import rebuild as apply_state
                from segment_rebuild import verify_rebuild as verify

                _require(backend is None, "multiple physics rebuilds in one episode")
                verify_rebuild_plan(item)
                key, name = "rebuild", REBUILD
            else:
                from segment_refresh import refresh as apply_state
                from segment_refresh import verify_refresh as verify

                verify_refresh_plan(item)
                key, name = "refresh", REFRESH
            _require(
                item["decision"] in state_pending and tick == item["start"] and interval is not None,
                f"unexpected contact {key}",
            )
            proof = apply_state(episode, actions, item)
            _require(
                episode.ticks == tick and verify(proof, item) is True,
                f"failed live contact {key} verification",
            )
            if key == "rebuild":
                backend = proof
                check_backend()
            with (output / name).open("a") as log:
                log.write(json.dumps(proof, allow_nan=False) + "\n")
            state_pending.remove(item["decision"])
        if item:
            record("started", tick)
        if interval:
            log_suffix(interval, "started", tick)
        result = _split(episode.env, step, actions, owner["factor"])
        if item:
            del pending[tick]
            record("integrated", tick)
        if interval:
            remaining.remove(tick)
            log_suffix(interval, "integrated", tick)
            if tick + 1 == interval["to_tick"]:
                log_suffix(interval, "completed", tick + 1)
        return result

    def guarded_execute(action):
        check_backend()
        plans = by_start.get(episode.ticks)
        if not plans:
            _require(
                not pending
                or episode.ticks + max(1, round(action.duration_s / POLICY_DT))
                <= min(p["start"] for p in pending.values()),
                "skipped pending motion",
            )
            return execute(action)
        try:
            audit = _rows(output / "segment_replay.jsonl")
            for item in plans:
                _require(
                    item["tick"] in pending
                    and [action.vx, action.vy, action.yaw_rate] == item["velocity"]
                    and action.duration_s == item["duration_s"],
                    "different replayed command",
                )
                _require(
                    audit
                    and audit[-1]["turn"] == item["turn"]
                    and any(
                        r["turn"] == item["turn"] and r["source"] == item["archive"] and r["replayed"]
                        for r in audit
                    ),
                    "missing replayed response",
                )
                rebuild = item.get("rebuild", {})
                metadata = item.get("precontact") or item.get("refresh") or rebuild.get("refresh")
                if metadata:
                    verified = {
                        r["source"] for r in audit if r["turn"] == item["turn"] and r["replayed"]
                    }
                    records = (*_precontact_records(metadata), *rebuild.get("attempts", ()))
                    _require(
                        all(record["archive"] in verified for record in records),
                        "missing precontact replay evidence",
                    )
                Checkpoint(anchor(item), item["turn"]).verify_execution(output)
            with patch.object(episode.env, "step", guarded_step):
                outcome = execute(action)
            check_backend()
            for interval in ranges:
                if interval["decision"] != plans[0]["decision"]:
                    continue
                stop = interval["to_tick"]
                if episode.ticks < stop:
                    _require(
                        episode.finished and episode.ticks > interval["from_tick"],
                        "unexpected early stop",
                    )
                    remaining.difference_update(range(episode.ticks, stop))
                    log_suffix(interval, "completed", episode.ticks)
                _require(
                    not any(i in remaining for i in range(interval["from_tick"], stop)),
                    "missed suffix tick",
                )
            for item in plans:
                _require(
                    item["tick"] not in pending
                    and item["tick"] < episode.ticks <= item["end"]
                    and (episode.ticks == item["end"] or episode.finished),
                    "changed movement duration",
                )
                record("completed", item["tick"])
            return outcome
        except (ValueError, OSError) as exc:
            raise RuntimeError("Segment tick recovery failed") from exc

    with patch.object(episode, "execute", guarded_execute):
        yield
        check_backend()
        _require(
            not pending and not remaining and not state_pending,
            "replay did not reach the evidenced tick",
        )
