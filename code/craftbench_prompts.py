"""Public instructions for the QuadrupedCodeBench agent. Never format private evaluator records."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from craftbench_acceptance import LEGACY_INSPECTION_REPORT

if TYPE_CHECKING:
    from craftbench_eval_specs import CraftBenchEvalSpec


_OLD_SEARCH_END = re.compile(
    r"(?:Move within\s*\d+(?:\.\d+)?\s*m[,;]?\s*)?so the target appears in the first-person view[.!]?$",
    re.IGNORECASE,
)


def _answer_requirements(question: str) -> str:
    lowered = question.lower()
    if "5-digit" in lowered or "five-digit" in lowered:
        return (
            "Include both a clear answer and a single contiguous 5-digit code (preserving leading zeros) "
            "in the same submission. Both the answer and code must match to pass; do not attach extra "
            "numbers or candidate guesses."
        )
    if "four symbols" in lowered or ("left to right" in lowered and "color" in lowered and "shape" in lowered):
        return (
            "List all four color-and-shape pairs in left-to-right order in a single submission. "
            "Every pair and the left-to-right order must match to pass; do not list candidate alternatives."
        )
    return "Submit a single clear answer. A matching answer passes."


def task_instructions(spec: CraftBenchEvalSpec, max_steps: int = 100, *, sdk2=False, tool_steps=False) -> str:
    """Render only the question, public protocol, and applicable distance limits."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("Expected a positive integer decision budget.")
    rule = spec.acceptance
    if rule is None:
        raise ValueError("Expected a task with acceptance rules.")
    question = spec.prompt.strip()
    single = rule.get("single_submission", False)
    submits = False
    if spec.task == "search":
        question = _OLD_SEARCH_END.sub("", question).rstrip()
        radius = rule["zones"][0]["radius_m"]
        if "front_match" in rule:
            submits = True
            submit = (
                "Call submit_target_image() to proactively submit the current first-person view (no arguments)."
                if sdk2 else
                "Call submit_target_image(frame_id) with only the current frame_id to proactively submit the current first-person view."
            )
            criteria = (
                f"Move within {radius:g} m of the target and face it directly so the main object is complete, "
                f"unobstructed, and sufficiently large in the frame. Merely seeing the target does not pass "
                f"automatically. {submit} The evaluator aligns target pixels in your photo against a frontal "
                "reference view; both distance and image matching must pass."
            )
            if not single:
                criteria += " If rejected, move or turn to capture a new view and retry."
        else:
            criteria = (
                f"Move within {radius:g} m of the target while keeping it visible in the first-person view "
                "to pass automatically without submitting a photo."
            )
    elif spec.task == "order":
        radii = [z["radius_m"] for z in rule["zones"]]
        size = (
            f"Each target zone has radius {radii[0]:g} m"
            if len(set(radii)) == 1 else
            "Target zone radii in order are " + ", ".join(f"{r:g} m" for r in radii)
        )
        criteria = (
            f"{size}. Enter the target zones in the instructed order; each waypoint scores 1 point automatically "
            "with no need to stop or submit. Passing a later waypoint early does not advance progress, and you "
            f"may revisit it in order. Progress score equals ordered waypoints visited divided by {len(radii)}, "
            "and full success requires visiting all waypoints in order."
        )
    elif spec.task in ("path", "navigation"):
        radius = rule["zones"][0]["radius_m"]
        criteria = (
            f"Enter the destination zone of radius {radius:g} m to pass automatically without stopping or "
            "submitting. You may choose your own route. The evaluator records trajectory deviation against "
            "reference paths. Upon arrival, path efficiency (SPL) equals the shortest reference route length "
            "divided by actual horizontal travel distance (capped at 1, or 0 if unreached)."
        )
    elif spec.task == "qa":
        submits = True
        submit = (
            "Call submit_answer(answer) with the text answer only. "
            if sdk2 else
            "Call submit_answer(frame_id, answer) with the current frame_id and text answer. "
        )
        grading = rule.get("open_grading", {})
        if grading.get("kind") == "spatial":
            count = len(grading["answer_groups"])
            instructions = (
                "Provide a concise direct answer. "
                if count == 1 else
                f"Submit a JSON array string containing {count} concise answers in question order. "
            )
            if grading.get("color_ground_truth"):
                criteria = (
                    submit
                    + 'Submit the object name and requested color as a JSON string, e.g. '
                    '\'["object name","color"]\' (pass a string, not a raw list object).'
                )
            else:
                criteria = submit + instructions + "The answer passes if it matches the spatial relation in the scene."
        else:
            criteria = submit + _answer_requirements(question)
        criteria += " Reaching a specific location or submitting a photo is not required."
        if not single:
            criteria += " After an incorrect answer, you may continue observing and retry."
    elif spec.task == "inspection":
        submits = True
        submit = (
            " Call submit_answer(answer) passing the report as a JSON string."
            if sdk2 else
            " Call submit_answer(frame_id, answer) with the current frame_id and JSON report string."
        )
        if rule.get("report_schema") == LEGACY_INSPECTION_REPORT:
            route = rule["route_zones"]
            criteria = (
                f"Follow the patrol route through {len(route)} observation zones in order. Approach each anomaly "
                "so the abnormal object is clearly visible in the first-person view. "
                'Use JSON format {"reports":[["A","anomaly type"],["B","anomaly type"]]}. '
                "List each station letter and observed anomaly type once, omitting normal stations."
                + submit
            )
        else:
            criteria = (
                "The suggested route is for reference only; you may choose your own path and viewpoints. "
                "Evaluation checks only the objects and abnormal states in your report. "
                'Use compact JSON {"anomalies":[["object","abnormal state"]]} with one entry per anomaly. '
                "Report all anomalies and omit normal objects, stations, or photos. Maximum report length is 1024 characters."
                + submit
            )
    else:
        raise ValueError("Unsupported task family.")

    if tool_steps:
        budget = (
            f"All tools share a {max_steps}-step budget. Every tool call costs 1 step, including sensor queries, "
            "motion or posture actions, submissions, and invalid calls. A reply without a tool call also costs 1 step."
        )
        if submits:
            budget += " Reserve at least 1 step for submission."
        protocol = (
            " The system automatically binds each tool call to the current observation."
            if sdk2 else
            " Set done=false on motion actions."
        )
    else:
        motion_verb = "executing a motion or posture action" if sdk2 else "calling apply_velocity"
        budget = (
            f"Actions and submissions share a {max_steps}-step budget; {motion_verb} or submitting costs 1 step each, "
            "so reserve at least 1 step for submission."
            if submits else
            f"At most {max_steps} steps; {motion_verb} costs 1 step."
        )
        protocol = (
            " The system automatically binds each tool call to the current observation. "
            "Up to 32 sensor queries per frame are free; excess queries are rejected and cost 1 step each."
            if sdk2 else
            " Sensor reads do not cost steps. Set done=false on motion actions."
        )
    if single and submits:
        invalid = "Invalid arguments" if sdk2 else "Invalid arguments or an outdated frame_id"
        criteria += (
            " Only one submission opportunity is available; your first call to the submission tool terminates "
            f"the episode. {invalid} also consume this opportunity and count as a failure."
        )
    return "\n".join((
        question,
        criteria,
        budget + protocol + " Collisions do not terminate the episode; you may back up or adjust heading. "
        "The episode ends upon task success, body fall, or step budget exhaustion.",
    ))
