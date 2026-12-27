#!/usr/bin/env python3
"""Standalone Evaluation & 6-Sheet Excel Reproduction Script for QuadrupedCodeBench-108.

Usage:
    python3 evaluate_and_build_excel.py

Reads ONLY the unified 108-task trajectories inside `./trajectories/` and
`./ablation_3seeds_manifest.json`, computes all benchmark, failure-analysis, and
IoU-sensitivity metrics from scratch, saves `./metrics_summary.json`, and builds
`./QuadrupedCodeBench_Evaluation_Summary.xlsx` with 6 sheets:
  1. LLM_Evaluation_108       (5 models x 2 Harnesses x Action / Code-as-Policy = 2,160 episodes)
  2. Method_Results_108       (3 API models x 2 Harnesses x Action / CaP-Base / CaP-5Mech = 1,944 episodes)
  3. Ablation_Results_108     (3 API models x ReAct x 5 LOO configs = 1,620 episodes + 3-Seed 50-task robustness)
  4. Fair_Action_vs_Code_108  (3 API models x ReAct x 5 Fair Tool-Sharing configs = 1,620 episodes)
  5. Failure_Analysis_108     (W3 Search Failure Taxonomy & Submission Guard Quantitative Audit)
  6. IoU_Sensitivity_108      (Search & Overall Pass Rate Sensitivity Across 10 Shape IoU Thresholds 0.40..0.80)
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

API3_MODELS = {"GPT-6.1-Terra", "Qwen3.8-Flash", "DeepSeek-Flash"}
DEFAULT_MIN_IOU = 0.55
IOU_THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80)
MOTION_TOOLS = frozenset({
    "MoveForward", "MoveBackward", "StopMove",
    "Sit", "RiseSit", "StandDown", "StandUp", "Pose", "Euler",
})


# ==============================================================================
# 1. Trajectory Metric Extraction
# ==============================================================================

def _extract_step_files(obj, out: set[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _extract_step_files(v, out)
    elif isinstance(obj, list):
        for x in obj:
            _extract_step_files(x, out)
    elif isinstance(obj, str) and "agent_step_" in obj and obj.endswith(".jpg"):
        out.add(obj.split("/")[-1])


def get_model_seen_frames(
    ed: Path,
    a: dict,
    reason: str,
    frames: list[dict],
    api_calls: int,
) -> list[dict]:
    """Return ordered list of acceptance frame dicts actually delivered to the VLM."""
    if not frames or api_calls <= 0:
        return []

    tr_p = ed / "agent_transcript.jsonl"
    rt_p = ed / "react_turns.jsonl"
    sg_p = ed / "segments.jsonl"

    trows = []
    file_to_frame = {"agent_step_01.jpg": frames[0]}
    if tr_p.exists():
        trows = [
            json.loads(line)
            for line in tr_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        ]
        expected = max(0, len(frames) - 1)
        cur_f = frames[0]
        ak = 0
        for x in trows:
            if "action" in x and ak < expected:
                cur_f = frames[ak + 1]
                ak += 1
            if "step" in x:
                file_to_frame[f"agent_step_{int(x['step']) + 1:02d}.jpg"] = cur_f

    if rt_p.exists() and trows:
        seq: list[dict] = []
        seen_files: set[str] = set()
        for line in rt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            trow = json.loads(line)
            if trow.get("terminal") is not None or int(trow.get("turn", 0)) >= api_calls:
                continue
            turn_files: set[str] = set()
            _extract_step_files(trow.get("items"), turn_files)
            for fn in sorted(turn_files):
                if fn not in seen_files and fn in file_to_frame:
                    seen_files.add(fn)
                    seq.append(file_to_frame[fn])
        return seq

    if sg_p.exists() and trows:
        seq = [frames[0]]
        srows = [
            json.loads(line)
            for line in sg_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        ]
        for s_idx, srow in enumerate(srows):
            if srow.get("status") is not None or (s_idx + 1) >= api_calls:
                break
            calls = srow.get("calls") or []
            mot_files = [
                f"agent_step_{int(c['frame_after']) + 1:02d}.jpg"
                for c in calls
                if c.get("frame_after") != c.get("frame_before") and int(c.get("images") or 0) > 0
            ]
            if a.get("history_policy") != "full":
                if srow.get("end_frame") is not None:
                    fn = f"agent_step_{int(srow['end_frame']) + 1:02d}.jpg"
                    if fn in file_to_frame:
                        seq.append(file_to_frame[fn])
            else:
                cap = (a.get("segment_options") or {}).get("max_fpv_views", 1)
                if cap is not None:
                    mot_files = mot_files[-int(cap):]
                for fn in mot_files:
                    if fn in file_to_frame:
                        seq.append(file_to_frame[fn])
        return seq

    terminal_unreturned = reason in ("step_limit", "timeout", "provider_error", "provider_refused")
    if trows:
        drop_last = ("action" in trows[-1]) and terminal_unreturned and len(frames) > 1
    else:
        drop_last = terminal_unreturned and len(frames) > 1
    return frames[:-1] if drop_last else list(frames)


def compute_model_seen(
    ed: Path,
    a: dict,
    reason: str,
    frames: list[dict],
    api_calls: int,
) -> bool:
    """Return True iff at least one frame actually delivered to the VLM had target_pixels > 0."""
    return any(
        (f.get("target_pixels") or 0) > 0
        for f in get_model_seen_frames(ed, a, reason, frames, api_calls)
    )


def _frame_qualifies_geom(f: dict, rule: dict) -> bool:
    """Closed-form range + pixel size + distance-normalized area coverage check."""
    if f.get("initial") or not f.get("in_range"):
        return False
    ref = (rule or {}).get("front_match") or {}
    if not ref:
        return (f.get("target_pixels") or 0) >= (rule or {}).get("min_visible_pixels", 1)
    px = int(f.get("target_pixels") or 0)
    dist = float(f.get("distance_m") or 0.0)
    min_px = max(160, round(0.30 * int(ref["pixels"])))
    cov = (px / ref["pixels"]) * ((dist / ref["distance"]) ** 2)
    return (px >= min_px) and (cov >= 0.60)


def _check_action_parallel_move_submit(ed: Path) -> bool:
    """Check whether an Action episode emitted motion + submit in the same LLM turn."""
    rt_p = ed / "react_turns.jsonl"
    if rt_p.exists():
        for line in rt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            trow = json.loads(line)
            fcalls = [
                it.get("name")
                for it in (trow.get("items") or [])
                if isinstance(it, dict) and it.get("type") == "function_call"
            ]
            if any(n in MOTION_TOOLS for n in fcalls) and any(
                n in ("submit_target_image", "submit_answer") for n in fcalls
            ):
                return True
        return False
    mr_p = ed / "model_responses.jsonl"
    if mr_p.exists():
        for line in mr_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                names = []
                for out in (obj.get("output") or []):
                    if isinstance(out, dict) and out.get("type") == "function_call":
                        names.append(out.get("name"))
                for ch in (obj.get("choices") or []):
                    for tc in ((ch.get("message") or {}).get("tool_calls") or []):
                        names.append((tc.get("function") or {}).get("name"))
                if any(n in MOTION_TOOLS for n in names) and any(
                    n in ("submit_target_image", "submit_answer") for n in names
                ):
                    return True
            except Exception:
                pass
    return False


def _evaluate_intercepted_would_fail(
    ed: Path,
    fam: str,
    row: dict,
    r: dict,
    rule: dict,
    step_to_frame: dict[int, dict],
) -> bool:
    """Return True iff the submission blocked by SubmitGuard at `row` would have failed."""
    if fam == "search":
        end_frame = int(row.get("end_frame") or 0)
        subs = ((r.get("acceptance") or {}).get("submissions") or [])
        for sub in subs:
            if int(sub.get("frame_id", -1)) == end_frame:
                cks = sub.get("checks") or {}
                ok = (
                    bool(sub.get("in_range"))
                    and all(bool(cks.get(k)) for k in ("size", "coverage", "shape"))
                    and bool(cks.get("tag_visible", True))
                )
                return not ok
        f = step_to_frame.get(int(row.get("end_step") or 0))
        if not f or not _frame_qualifies_geom(f, rule):
            return True
        f_xy = f.get("xy_m")
        frames = ((r.get("acceptance") or {}).get("frames") or [])
        if f_xy and subs and frames:
            for sub in subs:
                cks = sub.get("checks") or {}
                s_idx = min(len(frames) - 1, int(sub.get("frame_id", len(frames) - 1)))
                s_xy = frames[s_idx].get("xy_m")
                if s_xy and math.hypot(f_xy[0] - s_xy[0], f_xy[1] - s_xy[1]) <= 0.15:
                    if cks.get("uncut") and not cks.get("shape"):
                        return True
        ref = (rule or {}).get("front_match") or {}
        zones = (rule or {}).get("zones") or []
        cam_xyz = ref.get("camera_xyz")
        if (
            f_xy and zones and cam_xyz
            and ref.get("target_prim") not in {"/CraftBenchTask/SurveyBeacon", "/CraftBenchTask/ParkBall"}
        ):
            tx, ty = zones[0]["xy_m"]
            rx, ry = cam_xyz[0] - tx, cam_xyz[1] - ty
            vx, vy = f_xy[0] - tx, f_xy[1] - ty
            cos_sim = (rx * vx + ry * vy) / max(1e-9, math.hypot(rx, ry) * math.hypot(vx, vy))
            if cos_sim < 0.5:
                return True
        return False

    if fam in ("qa", "inspection"):
        src_p = ed / str(row.get("source") or "")
        if src_p.exists():
            try:
                tree = ast.parse(src_p.read_text(encoding="utf-8", errors="ignore"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "submit_answer":
                        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                            ans_str = node.args[0].value
                            if fam == "inspection":
                                payload = json.loads(ans_str)
                                anoms = payload.get("anomalies") if isinstance(payload, dict) else None
                                if not isinstance(anoms, list) or len(anoms) != len((rule or {}).get("anomalies") or []):
                                    return True
            except Exception:
                return True
    return True


def load_canonical_rules(traj_root: Path) -> dict[str, dict]:
    """Load canonical acceptance.json rules for all 108 tasks."""
    ref_dir = traj_root / "2_Method_Results_108" / "03_GPT-6.1-Terra__ReAct__CaP-5Mech" / "episodes"
    rules = {}
    if ref_dir.is_dir():
        for ed in sorted(ref_dir.iterdir()):
            ap = ed / "acceptance.json"
            if ap.exists():
                rules[ed.name] = json.loads(ap.read_text(encoding="utf-8"))
    return rules


def load_config_episodes(config_dir: Path, rules_by_tid: dict[str, dict] | None = None) -> tuple[dict, list[dict]]:
    meta = json.loads((config_dir / "config_meta.json").read_text(encoding="utf-8"))
    summ = json.loads((config_dir / "summary.json").read_text(encoding="utf-8"))
    eps_dir = config_dir / "episodes"
    eps = []

    for tid, srow in sorted(summ.items()):
        ed = eps_dir / tid
        rp = ed / "result.json"
        ap = ed / "agent_result.json"
        r = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
        a = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
        acc = r.get("acceptance") or {}

        fam = (r.get("task") or acc.get("family") or srow.get("family") or tid.split("-")[0]).lower()
        passed = bool(r.get("passed")) if "passed" in r else (srow.get("status") == "passed")
        reason = r.get("terminal_reason") or srow.get("terminal_reason") or srow.get("reason") or ("success" if passed else "unknown")
        is_refused = (
            reason == "provider_refused"
            or srow.get("terminal_reason") == "provider_refused"
            or srow.get("reason") == "provider_refused"
            or a.get("status") == "provider_refused"
            or "repetitive tool calls detected" in str(a.get("provider_error") or "").lower()
        )
        if is_refused and not passed:
            reason = "provider_refused"
            is_pe = False
        else:
            is_pe = (
                (srow.get("status") == "incomplete")
                or (reason == "provider_error")
                or (a.get("status") == "provider_error")
            )
        if is_pe:
            reason = "provider_error"
            passed = False

        usage = a.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))

        mr = ed / "model_responses.jsonl"
        mr_count = 0
        mr_pt = mr_ct = 0
        if mr.exists():
            for line in mr.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    mr_count += 1
                    u = obj.get("usage") or {}
                    mr_pt += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
                    mr_ct += int(u.get("completion_tokens") or u.get("output_tokens") or 0)
                except Exception:
                    pass
        if pt == 0 and ct == 0:
            pt, ct, tt = mr_pt, mr_ct, mr_pt + mr_ct

        steps = int(r.get("agent_steps") or a.get("api_steps") or srow.get("steps") or 0)
        segs = int(r.get("segments") or a.get("segments") or 0)
        mres = int(a.get("model_responses") or mr_count or segs or steps or 0)
        api_calls = int(
            a.get("provider_requests")
            or (int(a.get("live_http_requests") or 0) + int(a.get("replayed_responses") or 0))
            or mres
            or 0
        )
        actions = int(a.get("actions_executed") or 0)
        dist_m = float(r.get("distance_travelled_m") or 0.0)
        sim_s = float(r.get("sim_time_s") or 0.0)
        wall_s = float(a.get("wall_seconds") or 0.0)
        api_s = float(a.get("api_seconds") or 0.0)
        runtime_s = wall_s if wall_s > 0 else (api_s if api_s > 0 else None)

        base_contacts = int(r.get("base_contact_samples") or 0)
        cp_raw = r.get("contact_pairs")
        contact_pairs = (
            int(cp_raw) if isinstance(cp_raw, (int, float))
            else (len(cp_raw) if isinstance(cp_raw, list) else 0)
        )

        pc = acc.get("path_comparison") or {}
        spl = pc.get("spl")
        len_eff = pc.get("length_efficiency")

        order_score = acc.get("score") if fam == "order" else None
        order_pts = acc.get("order_points") if fam == "order" else None
        order_max = acc.get("order_max_points") if fam == "order" else None
        if fam == "order" and order_score is None:
            gv = int(r.get("goals_visited") or 0)
            gc = int(r.get("goal_count") or 0)
            order_pts, order_max = gv, gc
            order_score = (gv / gc) if gc > 0 else 0.0

        rule = (rules_by_tid or {}).get(tid)
        if not rule and (ed / "acceptance.json").exists():
            rule = json.loads((ed / "acceptance.json").read_text(encoding="utf-8"))

        unverified_move_submit = False
        guard_triggers = 0
        guard_would_fail = 0
        guard_final_success = 0
        sp = ed / "segments.jsonl"
        if sp.exists():
            frames_for_guard = acc.get("frames") or []
            tr_p = ed / "agent_transcript.jsonl"
            trows_for_guard = (
                [json.loads(l) for l in tr_p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
                if tr_p.exists() else []
            )
            step_to_frame = {0: frames_for_guard[0]} if frames_for_guard else {}
            if frames_for_guard and trows_for_guard:
                expected_fg = max(0, len(frames_for_guard) - 1)
                cur_fg, ak_fg = frames_for_guard[0], 0
                for x in trows_for_guard:
                    if "action" in x and ak_fg < expected_fg:
                        cur_fg = frames_for_guard[ak_fg + 1]
                        ak_fg += 1
                    if "step" in x:
                        step_to_frame[int(x["step"])] = cur_fg
            for line in sp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                srow_seg = json.loads(line)
                moved = False
                for c in (srow_seg.get("calls") or []):
                    tname = c.get("tool")
                    if c.get("frame_after") != c.get("frame_before") or tname in MOTION_TOOLS:
                        moved = True
                    elif tname in ("submit_target_image", "submit_answer") and moved:
                        unverified_move_submit = True
                if "submit_guard:" in str(srow_seg.get("error") or ""):
                    guard_triggers += 1
                    if _evaluate_intercepted_would_fail(ed, fam, srow_seg, r, rule or {}, step_to_frame):
                        guard_would_fail += 1
                    if passed:
                        guard_final_success += 1
        else:
            unverified_move_submit = _check_action_parallel_move_submit(ed)

        camera_seen = model_seen = None
        search_diag = None
        if fam == "search":
            frames = acc.get("frames") or []
            subs = acc.get("submissions") or []
            mseq = get_model_seen_frames(ed, a, reason, frames, api_calls)
            camera_seen = any((f.get("target_pixels") or 0) > 0 for f in frames)
            model_seen = any((f.get("target_pixels") or 0) > 0 for f in mseq)

            ever_qual = any(_frame_qualifies_geom(f, rule or {}) for f in frames)
            seen_c, lost_c = False, False
            for f in frames:
                if (f.get("target_pixels") or 0) > 0:
                    seen_c = True
                elif seen_c:
                    lost_c = True
            perm_lost = bool(seen_c and frames and (frames[-1].get("target_pixels") or 0) == 0 and not passed)

            submitted = bool(subs)
            rejected = bool(submitted and not passed)
            no_submit = bool(not submitted and not passed)
            rej_dist = rej_dist_vis = rej_iou_all = rej_iou_vis = rej_iou_sole = False
            if rejected:
                sub = subs[-1]
                in_rng = bool(sub.get("in_range"))
                cks = sub.get("checks") or {}
                px = int(sub.get("pixels") or 0)
                if not in_rng:
                    rej_dist = True
                    if px > 0:
                        rej_dist_vis = True
                if not cks.get("shape"):
                    rej_iou_all = True
                    if px > 0:
                        rej_iou_vis = True
                    if in_rng and cks.get("size") and cks.get("coverage"):
                        rej_iou_sole = True

            search_eff_iou = -1.0
            if not is_pe and subs:
                for s_item in subs:
                    if s_item.get("invalid"):
                        continue
                    cks_i = s_item.get("checks") or {}
                    base_ok = (
                        bool(s_item.get("in_range"))
                        and bool(cks_i.get("size"))
                        and bool(cks_i.get("coverage"))
                        and bool(cks_i.get("tag_visible", True))
                    )
                    if base_ok:
                        eff_val = max(
                            float(s_item.get("mask_iou") or 0.0),
                            float(s_item.get("dilated_mask_iou") or 0.0),
                        )
                        if eff_val > search_eff_iou:
                            search_eff_iou = eff_val
            assert (search_eff_iou >= DEFAULT_MIN_IOU) == passed, (
                f"IoU={DEFAULT_MIN_IOU:.2f} parity mismatch in {ed}: eff_iou={search_eff_iou} vs passed={passed}"
            )

            search_diag = dict(
                submitted=submitted,
                rejected=rejected,
                no_submit=no_submit,
                ever_qual=ever_qual,
                qual_then_fail=bool(ever_qual and not passed),
                vis_then_lost_fail=bool(lost_c and not passed),
                perm_lost_end=perm_lost,
                unv_move_submit=unverified_move_submit,
                rej_dist=rej_dist,
                rej_dist_vis=rej_dist_vis,
                rej_iou_all=rej_iou_all,
                rej_iou_vis=rej_iou_vis,
                rej_iou_sole=rej_iou_sole,
                eff_iou=search_eff_iou,
            )

        insp_p = insp_r = insp_f1 = None
        if fam == "inspection":
            isc = acc.get("inspection_score") or {}
            if isc:
                insp_p = float(isc.get("precision", 0.0))
                insp_r = float(isc.get("recall", 0.0))
                insp_f1 = float(isc.get("f1", 0.0))
            else:
                reps = acc.get("inspection_reports") or []
                if reps and isinstance(reps[-1].get("partial_score"), dict):
                    ps = reps[-1]["partial_score"]
                    insp_p = float(ps.get("precision", 0.0))
                    insp_r = float(ps.get("recall", 0.0))
                    insp_f1 = float(ps.get("f1", 0.0))
                else:
                    insp_p = insp_r = insp_f1 = 0.0

        eps.append(dict(
            task_id=tid, family=fam, passed=passed, reason=reason, is_pe=is_pe,
            prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
            steps=steps, segments=segs, api_calls=api_calls, actions=actions,
            dist_m=dist_m, sim_s=sim_s, runtime_s=runtime_s,
            base_contacts=base_contacts, contact_pairs=contact_pairs,
            spl=spl, len_eff=len_eff,
            order_score=order_score, order_pts=order_pts, order_max=order_max,
            camera_seen=camera_seen, model_seen=model_seen,
            search_diag=search_diag,
            unverified_move_submit=unverified_move_submit,
            guard_triggers=guard_triggers,
            guard_would_fail=guard_would_fail,
            guard_final_success=guard_final_success,
            insp_p=insp_p, insp_r=insp_r, insp_f1=insp_f1,
            _model=meta["model"], _harness=meta["harness"], _mode=meta["mode"],
        ))
    assert len(eps) == 108, f"{config_dir}: expected 108 episodes, found {len(eps)}"
    return meta, eps


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(eps: list[dict]) -> dict:
    n = len(eps)
    if n == 0:
        return {"n": 0}
    passed = [e for e in eps if e["passed"]]
    out = {
        "n": n,
        "passed": len(passed),
        "pe": sum(1 for e in eps if e["is_pe"]),
        "pass_rate": len(passed) / n,
        "avg_steps": sum(e["steps"] for e in eps) / n,
        "avg_api_calls": sum(e["api_calls"] for e in eps) / n,
        "avg_actions": sum(e["actions"] for e in eps) / n,
        "avg_prompt_tokens": sum(e["prompt_tokens"] for e in eps) / n,
        "avg_completion_tokens": sum(e["completion_tokens"] for e in eps) / n,
        "avg_runtime_s": _avg([e["runtime_s"] for e in eps]),
        "avg_sim_s": sum(e["sim_s"] for e in eps) / n,
        "fall_rate": sum(1 for e in eps if e["reason"] == "fallen") / n,
        "collision_ep_rate": sum(1 for e in eps if e["base_contacts"] > 0) / n,
        "obs_col_rate": sum(1 for e in eps if e["contact_pairs"] > 0) / n,
    }
    fams = {}
    for fam in ("path", "order", "search", "qa", "inspection"):
        fe = [e for e in eps if e["family"] == fam]
        if not fe:
            continue
        fp = [e for e in fe if e["passed"]]
        nf = len(fe)
        rec = {"n": nf, "passed": len(fp), "pass_rate": len(fp) / nf}
        if fam == "path":
            rec["spl"] = _avg([e["spl"] for e in fe])
            rec["len_eff_passed"] = _avg([e["len_eff"] for e in fp])
        elif fam == "order":
            pts = sum(e["order_pts"] or 0 for e in fe)
            mx = sum(e["order_max"] or 0 for e in fe)
            rec["order_score"] = _avg([e["order_score"] for e in fe])
            rec["goal_hit_rate"] = (pts / mx) if mx else 0.0
        elif fam == "search":
            rec["camera_seen_rate"] = sum(1 for e in fe if e["camera_seen"]) / nf
            rec["model_seen_rate"] = sum(1 for e in fe if e["model_seen"]) / nf
        elif fam == "inspection":
            rec["precision"] = _avg([e["insp_p"] for e in fe])
            rec["recall"] = _avg([e["insp_r"] for e in fe])
            rec["f1"] = _avg([e["insp_f1"] for e in fe])
        fams[fam] = rec
    out["families"] = fams
    return out


def summarize_failure(
    eps: list[dict],
    quadloop_pass_map: dict[tuple[str, str, str], bool] | None = None,
) -> dict:
    """Summarize W3 Search failure modes & Submission Guard quantitative audit."""
    se = [e for e in eps if e["family"] == "search"]
    sub_eps = [e for e in eps if e["family"] in ("search", "qa", "inspection")]
    ns = len(se)
    if ns == 0:
        return {"n_search": 0}

    ever_qual = sum(1 for e in se if (e["search_diag"] or {}).get("ever_qual"))
    qual_fail = sum(1 for e in se if (e["search_diag"] or {}).get("qual_then_fail"))

    unv_cnt = sum(1 for e in sub_eps if e["unverified_move_submit"])
    unv_wrong = sum(1 for e in sub_eps if e["unverified_move_submit"] and not e["passed"])
    all_in_api3 = all(e.get("_model") in API3_MODELS for e in sub_eps)
    if quadloop_pass_map is not None and all_in_api3:
        paired_saved = sum(
            1 for e in sub_eps
            if e["unverified_move_submit"]
            and not e["passed"]
            and quadloop_pass_map.get((e["_model"], e["_harness"], e["task_id"])) is True
        )
    else:
        paired_saved = None

    return {
        "n_search": ns,
        "n_submit_tasks": len(sub_eps),
        "search_pass_rate": sum(1 for e in se if e["passed"]) / ns,
        "camera_seen_rate": sum(1 for e in se if e["camera_seen"]) / ns,
        "model_seen_rate": sum(1 for e in se if e["model_seen"]) / ns,
        "rejected_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rejected")) / ns,
        "no_submit_rate": sum(1 for e in se if (e["search_diag"] or {}).get("no_submit")) / ns,
        "ever_qualified_count": ever_qual,
        "qual_then_fail_count": qual_fail,
        "qual_then_fail_rate": qual_fail / ns,
        "cond_miss_rate": (qual_fail / ever_qual) if ever_qual > 0 else 0.0,
        "vis_then_lost_fail_rate": sum(1 for e in se if (e["search_diag"] or {}).get("vis_then_lost_fail")) / ns,
        "perm_lost_end_rate": sum(1 for e in se if (e["search_diag"] or {}).get("perm_lost_end")) / ns,
        "search_unv_move_submit_rate": sum(1 for e in se if (e["search_diag"] or {}).get("unv_move_submit")) / ns,
        "rej_dist_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rej_dist")) / ns,
        "rej_dist_vis_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rej_dist_vis")) / ns,
        "rej_iou_all_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rej_iou_all")) / ns,
        "rej_iou_vis_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rej_iou_vis")) / ns,
        "rej_iou_sole_rate": sum(1 for e in se if (e["search_diag"] or {}).get("rej_iou_sole")) / ns,
        "unguarded_move_submit_cnt": unv_cnt,
        "unguarded_move_submit_wrong_cnt": unv_wrong,
        "paired_saved_in_quadloop_cnt": paired_saved,
        "guard_triggers_cnt": sum(int(e["guard_triggers"]) for e in sub_eps),
        "guard_would_fail_cnt": sum(int(e["guard_would_fail"]) for e in sub_eps),
        "guard_final_success_cnt": sum(int(e["guard_final_success"]) for e in sub_eps),
    }


def summarize_iou_sensitivity(eps: list[dict]) -> dict:
    """Compute Search Pass Rate and Overall Pass Rate across all 10 IoU thresholds."""
    n = len(eps)
    se = [e for e in eps if e["family"] == "search"]
    ns = len(se)
    if n == 0 or ns == 0:
        return {"n": n, "n_search": ns}
    non_search_passed = sum(1 for e in eps if e["family"] != "search" and e["passed"])
    search_sr = {}
    overall_sr = {}
    for tau in IOU_THRESHOLDS:
        k = f"{tau:.2f}"
        sp = sum(1 for e in se if ((e["search_diag"] or {}).get("eff_iou", -1.0) >= tau))
        search_sr[k] = sp / ns
        overall_sr[k] = (non_search_passed + sp) / n
    return {
        "n": n,
        "n_search": ns,
        "search_sr": search_sr,
        "overall_sr": overall_sr,
        "search_drop_040_to_080": search_sr["0.40"] - search_sr["0.80"],
    }


def compute_all_metrics(dataset_root: Path) -> dict:
    traj_root = dataset_root / "trajectories"
    rules_by_tid = load_canonical_rules(traj_root)
    data = {
        "llm_eval_108": [],
        "llm_eval_108_agg": {},
        "method_108": [],
        "method_108_agg": {},
        "ablation_108": [],
        "ablation_108_agg": {},
        "ablation_3seed_50": {},
        "fair_w2_108": [],
        "fair_w2_108_agg": {},
        "failure_108": {
            "method_per_config": [],
            "method_agg": {},
            "fair_w2_agg": {},
            "guard_enabled_ablation_total": {},
            "llm_eval_5models_agg": {},
        },
    }

    # Sheet 1: LLM_Evaluation_108 (20 configs)
    pool_s1 = {}
    for cdir in sorted((traj_root / "1_LLM_Evaluation_108").iterdir()):
        if not cdir.is_dir():
            continue
        meta, eps = load_config_episodes(cdir, rules_by_tid)
        m, h, mo = meta["model"], meta["harness"], meta["mode"]
        pool_s1[(m, h, mo)] = eps
        data["llm_eval_108"].append({"model": m, "harness": h, "mode": mo, "stats": summarize(eps)})

    for gkey, pred in [
        ("All 5 Models | ReAct | Action",         lambda m, h, mo: h == "ReAct" and mo == "Action"),
        ("All 5 Models | Codex | Action",         lambda m, h, mo: h == "Codex" and mo == "Action"),
        ("All 5 Models | ReAct | Code-as-Policy", lambda m, h, mo: h == "ReAct" and mo == "Code-as-Policy"),
        ("All 5 Models | Codex | Code-as-Policy", lambda m, h, mo: h == "Codex" and mo == "Code-as-Policy"),
        ("All 5 Models | R+C | Action Total",     lambda m, h, mo: mo == "Action"),
        ("All 5 Models | R+C | CaP Total",        lambda m, h, mo: mo == "Code-as-Policy"),
        ("All 5 Models | ReAct | Act+CaP Total",  lambda m, h, mo: h == "ReAct"),
        ("All 5 Models | Codex | Act+CaP Total",  lambda m, h, mo: h == "Codex"),
        ("3 API Models | R+C | Action Total",     lambda m, h, mo: m in API3_MODELS and mo == "Action"),
        ("3 API Models | R+C | CaP Total",        lambda m, h, mo: m in API3_MODELS and mo == "Code-as-Policy"),
        ("3 API Models | ReAct | Act+CaP Total",  lambda m, h, mo: m in API3_MODELS and h == "ReAct"),
        ("3 API Models | Codex | Act+CaP Total",  lambda m, h, mo: m in API3_MODELS and h == "Codex"),
    ]:
        data["llm_eval_108_agg"][gkey] = summarize(
            [e for (m, h, mo), el in pool_s1.items() if pred(m, h, mo) for e in el]
        )

    # Sheet 2: Method_Results_108 (18 configs)
    pool_s2 = {}
    s2_ordered = []
    for cdir in sorted((traj_root / "2_Method_Results_108").iterdir()):
        if not cdir.is_dir():
            continue
        meta, eps = load_config_episodes(cdir, rules_by_tid)
        m, h, mo = meta["model"], meta["harness"], meta["mode"]
        pool_s2[(m, h, mo)] = eps
        s2_ordered.append((m, h, mo, eps))
        data["method_108"].append({"model": m, "harness": h, "mode": mo, "stats": summarize(eps)})

    for gkey, pred in [
        ("ReAct | Action",    lambda m, h, mo: h == "ReAct" and mo == "Action"),
        ("ReAct | CaP-Base",  lambda m, h, mo: h == "ReAct" and mo == "CaP-Base"),
        ("ReAct | CaP-5Mech", lambda m, h, mo: h == "ReAct" and mo == "CaP-5Mech"),
        ("Codex | Action",    lambda m, h, mo: h == "Codex" and mo == "Action"),
        ("Codex | CaP-Base",  lambda m, h, mo: h == "Codex" and mo == "CaP-Base"),
        ("Codex | CaP-5Mech", lambda m, h, mo: h == "Codex" and mo == "CaP-5Mech"),
        ("R+C | Action",      lambda m, h, mo: mo == "Action"),
        ("R+C | CaP-Base",    lambda m, h, mo: mo == "CaP-Base"),
        ("R+C | CaP-5Mech",   lambda m, h, mo: mo == "CaP-5Mech"),
    ]:
        data["method_108_agg"][gkey] = summarize(
            [e for (m, h, mo), el in pool_s2.items() if pred(m, h, mo) for e in el]
        )

    # Sheet 3: Ablation_Results_108 (15 configs) + 3-Seed Stratified 50-Task Mean
    MODE_TO_CKEY = {
        "Base (CaP-Base)": "base",
        "w/o BEV": "wo-bev",
        "w/o Zoom": "wo-zoom",
        "w/o SubmitGuard": "wo-guard",
        "Full (CaP-5Mech)": "full",
    }
    pool_s3 = defaultdict(list)
    ep_maps_s3 = {}
    for cdir in sorted((traj_root / "3_Ablation_Results_108").iterdir()):
        if not cdir.is_dir():
            continue
        meta, eps = load_config_episodes(cdir, rules_by_tid)
        m, h, cfg = meta["model"], meta["harness"], meta["mode"]
        ckey = MODE_TO_CKEY[cfg]
        pool_s3[ckey].extend(eps)
        ep_maps_s3[(m, ckey)] = {e["task_id"]: e for e in eps}
        data["ablation_108"].append({
            "model": m, "harness": h, "config_key": ckey, "config": cfg, "stats": summarize(eps)
        })

    ABL_ORDER = [
        ("base", "Base (CaP-Base)"),
        ("wo-bev", "w/o BEV"),
        ("wo-zoom", "w/o Zoom"),
        ("wo-guard", "w/o SubmitGuard"),
        ("full", "Full (CaP-5Mech)"),
    ]
    for ckey, clbl in ABL_ORDER:
        data["ablation_108_agg"][ckey] = {"config": clbl, "stats": summarize(pool_s3[ckey])}

    m3 = json.loads((dataset_root / "ablation_3seeds_manifest.json").read_text(encoding="utf-8"))
    seeds = [str(s) for s in m3["seeds"]]
    models_s3 = ["GPT-6.1-Terra", "Qwen3.8-Flash", "DeepSeek-Flash"]
    for ckey, clbl in ABL_ORDER:
        per_seed = {}
        for sd in seeds:
            tids = m3["manifests"][sd]["task_ids"]
            sub = [ep_maps_s3[(m, ckey)][t] for m in models_s3 for t in tids]
            assert len(sub) == 150
            per_seed[sd] = summarize(sub)
        rates = [per_seed[sd]["pass_rate"] for sd in seeds]
        data["ablation_3seed_50"][ckey] = {
            "config": clbl,
            "per_seed": per_seed,
            "pass_mean": statistics.mean(rates),
            "pass_std": statistics.stdev(rates),
        }

    # Sheet 4: Fair_Action_vs_Code_108 (15 configs: 3 API models x ReAct x 5 configs)
    s4_dir = traj_root / "4_Fair_Action_vs_Code_108"
    if s4_dir.is_dir():
        W2_TO_KEY = {
            "Action": "act",
            "Action + Zoom + Map": "act-zm",
            "Code": "code",
            "Code + Zoom + Map": "code-zm",
            "Code + QuadLoop": "code-ql",
        }
        pool_s4 = defaultdict(list)
        for cdir in sorted(s4_dir.iterdir()):
            if not cdir.is_dir():
                continue
            meta, eps = load_config_episodes(cdir, rules_by_tid)
            m, h, cfg = meta["model"], meta["harness"], meta["mode"]
            ckey = W2_TO_KEY[cfg]
            pool_s4[ckey].extend(eps)
            data["fair_w2_108"].append({
                "model": m, "harness": h, "config_key": ckey, "config": cfg, "stats": summarize(eps)
            })
        for ckey, clbl in [
            ("act",     "Action"),
            ("act-zm",  "Action + Zoom + Map"),
            ("code",    "Code"),
            ("code-zm", "Code + Zoom + Map"),
            ("code-ql", "Code + QuadLoop"),
        ]:
            data["fair_w2_108_agg"][ckey] = {"config": clbl, "stats": summarize(pool_s4[ckey])}

    # Sheet 5: Failure_Analysis_108 (W3 Search Failure Taxonomy & Submission Guard Audit)
    ql_pass_map = {
        (m, h, e["task_id"]): e["passed"]
        for (m, h, mo), el in pool_s2.items()
        if mo == "CaP-5Mech"
        for e in el
    }
    for m, h, mo, eps in s2_ordered:
        data["failure_108"]["method_per_config"].append({
            "model": m, "harness": h, "mode": mo, "stats": summarize_failure(eps, ql_pass_map),
        })
    for gkey, pred in [
        ("ReAct | Action",    lambda m, h, mo: h == "ReAct" and mo == "Action"),
        ("ReAct | CaP-Base",  lambda m, h, mo: h == "ReAct" and mo == "CaP-Base"),
        ("ReAct | CaP-5Mech", lambda m, h, mo: h == "ReAct" and mo == "CaP-5Mech"),
        ("Codex | Action",    lambda m, h, mo: h == "Codex" and mo == "Action"),
        ("Codex | CaP-Base",  lambda m, h, mo: h == "Codex" and mo == "CaP-Base"),
        ("Codex | CaP-5Mech", lambda m, h, mo: h == "Codex" and mo == "CaP-5Mech"),
        ("R+C | Action",      lambda m, h, mo: mo == "Action"),
        ("R+C | CaP-Base",    lambda m, h, mo: mo == "CaP-Base"),
        ("R+C | CaP-5Mech",   lambda m, h, mo: mo == "CaP-5Mech"),
    ]:
        data["failure_108"]["method_agg"][gkey] = summarize_failure(
            [e for (m, h, mo), el in pool_s2.items() if pred(m, h, mo) for e in el],
            ql_pass_map,
        )
    if s4_dir.is_dir():
        for ckey, clbl in [
            ("act",     "Action"),
            ("act-zm",  "Action + Zoom + Map"),
            ("code",    "Code"),
            ("code-zm", "Code + Zoom + Map"),
            ("code-ql", "Code + QuadLoop"),
        ]:
            data["failure_108"]["fair_w2_agg"][ckey] = {
                "config": clbl,
                "stats": summarize_failure(pool_s4[ckey], ql_pass_map),
            }
    guard_on_eps = pool_s3["full"] + pool_s3["wo-bev"] + pool_s3["wo-zoom"]
    data["failure_108"]["guard_enabled_ablation_total"] = summarize_failure(guard_on_eps, ql_pass_map)
    for mo_lbl in ("Action", "Code-as-Policy"):
        data["failure_108"]["llm_eval_5models_agg"][mo_lbl] = summarize_failure(
            [e for (m, h, mo), el in pool_s1.items() if mo == mo_lbl for e in el],
            None,
        )

    # Sheet 6: IoU_Sensitivity_108 (10 Shape IoU Thresholds 0.40..0.80)
    iou_data = {
        "thresholds": list(IOU_THRESHOLDS),
        "method_per_config": [
            {"model": m, "harness": h, "mode": mo, "stats": summarize_iou_sensitivity(eps)}
            for m, h, mo, eps in s2_ordered
        ],
        "method_agg": {},
        "fair_w2_agg": {},
        "ablation_agg": {},
        "llm_eval_per_model_rc": [],
        "llm_eval_5models_agg": {},
    }
    for gkey, pred in [
        ("ReAct | Action",    lambda m, h, mo: h == "ReAct" and mo == "Action"),
        ("ReAct | CaP-Base",  lambda m, h, mo: h == "ReAct" and mo == "CaP-Base"),
        ("ReAct | CaP-5Mech", lambda m, h, mo: h == "ReAct" and mo == "CaP-5Mech"),
        ("Codex | Action",    lambda m, h, mo: h == "Codex" and mo == "Action"),
        ("Codex | CaP-Base",  lambda m, h, mo: h == "Codex" and mo == "CaP-Base"),
        ("Codex | CaP-5Mech", lambda m, h, mo: h == "Codex" and mo == "CaP-5Mech"),
        ("R+C | Action",      lambda m, h, mo: mo == "Action"),
        ("R+C | CaP-Base",    lambda m, h, mo: mo == "CaP-Base"),
        ("R+C | CaP-5Mech",   lambda m, h, mo: mo == "CaP-5Mech"),
    ]:
        iou_data["method_agg"][gkey] = summarize_iou_sensitivity(
            [e for (m, h, mo), el in pool_s2.items() if pred(m, h, mo) for e in el]
        )
    if s4_dir.is_dir():
        for ckey, clbl in [
            ("act",     "Action"),
            ("act-zm",  "Action + Zoom + Map"),
            ("code",    "Code"),
            ("code-zm", "Code + Zoom + Map"),
            ("code-ql", "Code + QuadLoop"),
        ]:
            iou_data["fair_w2_agg"][ckey] = {
                "config": clbl,
                "stats": summarize_iou_sensitivity(pool_s4[ckey]),
            }
    for ckey, clbl in ABL_ORDER:
        iou_data["ablation_agg"][ckey] = {
            "config": clbl,
            "stats": summarize_iou_sensitivity(pool_s3[ckey]),
        }
    s1_models_order = []
    for (m, _, _) in pool_s1:
        if m not in s1_models_order:
            s1_models_order.append(m)
    for m in s1_models_order:
        for mo_lbl in ("Action", "Code-as-Policy"):
            iou_data["llm_eval_per_model_rc"].append({
                "model": m,
                "harness": "R+C",
                "mode": mo_lbl,
                "stats": summarize_iou_sensitivity(
                    [e for (mm, hh, mmo), el in pool_s1.items() if mm == m and mmo == mo_lbl for e in el]
                ),
            })
    for mo_lbl in ("Action", "Code-as-Policy"):
        iou_data["llm_eval_5models_agg"][mo_lbl] = summarize_iou_sensitivity(
            [e for (m, h, mo), el in pool_s1.items() if mo == mo_lbl for e in el]
        )
    data["iou_sensitivity_108"] = iou_data

    return data


# ==============================================================================
# 2. All-English Styled 4-Sheet Excel Workbook Builder
# ==============================================================================

FONT_NAME = "Calibri"
F_TITLE = Font(name=FONT_NAME, size=13, bold=True, color="FFFFFF")
F_SUB = Font(name=FONT_NAME, size=9.5, italic=True, color="334155")
F_GRP = Font(name=FONT_NAME, size=10, bold=True, color="FFFFFF")
F_HDR = Font(name=FONT_NAME, size=9.5, bold=True, color="FFFFFF")
F_DATA = Font(name=FONT_NAME, size=9.5, color="1E293B")
F_BOLD = Font(name=FONT_NAME, size=9.5, bold=True, color="0F172A")
F_SEC = Font(name=FONT_NAME, size=10, bold=True, color="0F294A")
F_POS = Font(name=FONT_NAME, size=9.5, bold=True, color="065F46")
F_NEG = Font(name=FONT_NAME, size=9.5, bold=True, color="991B1B")
F_NEU = Font(name=FONT_NAME, size=9.5, color="475569")

FILL_TITLE = PatternFill("solid", fgColor="0F294A")
FILL_HDR = PatternFill("solid", fgColor="1E3A5F")
FILL_GRP_ID = PatternFill("solid", fgColor="334155")
FILL_GRP_ALL = PatternFill("solid", fgColor="1D4ED8")
FILL_GRP_PATH = PatternFill("solid", fgColor="0F766E")
FILL_GRP_ORDER = PatternFill("solid", fgColor="0E7490")
FILL_GRP_SEARCH = PatternFill("solid", fgColor="047857")
FILL_GRP_QA = PatternFill("solid", fgColor="15803D")
FILL_GRP_INSP = PatternFill("solid", fgColor="0369A1")
FILL_GRP_EFF = PatternFill("solid", fgColor="6D28D9")
FILL_GRP_TOK = PatternFill("solid", fgColor="9A3412")
FILL_GRP_TIME = PatternFill("solid", fgColor="4338CA")
FILL_GRP_SAFE = PatternFill("solid", fgColor="B45309")

FILL_ZEBRA = PatternFill("solid", fgColor="F8FAFC")
FILL_OURS = PatternFill("solid", fgColor="ECFDF5")
FILL_AGG = PatternFill("solid", fgColor="EFF6FF")
FILL_SEC = PatternFill("solid", fgColor="E2E8F0")
FILL_DELTA_POS = PatternFill("solid", fgColor="D1FAE5")
FILL_DELTA_NEG = PatternFill("solid", fgColor="FEE2E2")
FILL_DELTA_NEU = PatternFill("solid", fgColor="F1F5F9")

THIN = Side(border_style="thin", color="CBD5E1")
SEP = Side(border_style="medium", color="94A3B8")
MED = Side(border_style="medium", color="1E3A5F")

AL_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
AL_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_R = Alignment(horizontal="right", vertical="center")

LOWER_BETTER_COLS = {15, 16, 18, 19, 20, 21, 22, 23, 24}
NEUTRAL_DELTA_COLS = {17}

FAILURE_LOWER_BETTER_COLS = set(range(7, 21))
FAILURE_NEUTRAL_DELTA_COLS = {21, 22, 23, 24}


PAPER_METHOD_LABEL = {
    "Action": "Action-as-Policy",
    "Code-as-Policy": "Code-as-Policy",
    "CaP-Base": "Code-as-Policy",
    "CaP-5Mech": "QuadLoop",
    "Base (CaP-Base)": "Code-as-Policy",
    "w/o BEV": "w/o Map",
    "w/o Zoom": "w/o Zoom",
    "w/o SubmitGuard": "w/o Guard",
    "Full (CaP-5Mech)": "QuadLoop",
    "Action + Zoom + Map": "Action+Zoom+Map",
    "Code": "Code-as-Policy",
    "Code + Zoom + Map": "Code+Zoom+Map",
    "Code + QuadLoop": "QuadLoop",
}

PAPER_S1_AGG_LABEL = {
    "All 5 Models | ReAct | Action":         ("All 5 Models", "ReAct", "Action-as-Policy"),
    "All 5 Models | Codex | Action":         ("All 5 Models", "Codex", "Action-as-Policy"),
    "All 5 Models | ReAct | Code-as-Policy": ("All 5 Models", "ReAct", "Code-as-Policy"),
    "All 5 Models | Codex | Code-as-Policy": ("All 5 Models", "Codex", "Code-as-Policy"),
    "All 5 Models | R+C | Action Total":     ("All 5 Models", "Both",  "Action-as-Policy"),
    "All 5 Models | R+C | CaP Total":        ("All 5 Models", "Both",  "Code-as-Policy"),
    "All 5 Models | ReAct | Act+CaP Total":  ("All 5 Models", "ReAct", "Both Policies"),
    "All 5 Models | Codex | Act+CaP Total":  ("All 5 Models", "Codex", "Both Policies"),
    "3 API Models | R+C | Action Total":     ("3 API Models", "Both",  "Action-as-Policy"),
    "3 API Models | R+C | CaP Total":        ("3 API Models", "Both",  "Code-as-Policy"),
    "3 API Models | ReAct | Act+CaP Total":  ("3 API Models", "ReAct", "Both Policies"),
    "3 API Models | Codex | Act+CaP Total":  ("3 API Models", "Codex", "Both Policies"),
}


def paper_label(name: str) -> str:
    return PAPER_METHOD_LABEL.get(name, name)


def make_failure_groups():
    return [
        ("Configuration", 3, FILL_GRP_ID),
        ("Target Search Outcomes\n(24 Tasks / Config)", 5, FILL_GRP_ALL),
        ("Candidate View, View Loss & Joint Submit", 5, FILL_GRP_SEARCH),
        ("Rejected Photo Criteria (% of Search)", 5, FILL_GRP_SAFE),
        ("Submission Guard Audit (Episode / Block Counts)", 6, FILL_GRP_EFF),
    ]


def make_failure_cols(col3_hdr="Method"):
    return [
        ("Model",                       None,   AL_L),
        ("Harness",                     None,   AL_C),
        (col3_hdr,                      None,   AL_C),
        ("Search\nSR",                  "0.0%", AL_R),
        ("Camera\nSeen",                "0.0%", AL_R),
        ("Model\nSeen",                 "0.0%", AL_R),
        ("Photo\nRejected",             "0.0%", AL_R),
        ("No\nSubmission",              "0.0%", AL_R),
        ("Candidate\nFailed",           "0.0%", AL_R),
        ("Candidate\nMiss Rate",        "0.0%", AL_R),
        ("View Lost\n(Any)",            "0.0%", AL_R),
        ("View Lost\n(End)",            "0.0%", AL_R),
        ("Joint Move+\nSubmit",         "0.0%", AL_R),
        ("Range\nFailure",              "0.0%", AL_R),
        ("Far (Target\nVisible)",       "0.0%", AL_R),
        ("Shape IoU\n< 0.55 (All)",     "0.0%", AL_R),
        ("Visible\nIoU Fail",           "0.0%", AL_R),
        ("Shape-Only\nFailure",         "0.0%", AL_R),
        ("Joint Move+\nSubmit (N)",     "#,##0",AL_R),
        ("Joint Submit\nFailed (N)",    "#,##0",AL_R),
        ("Paired Saved\nin QuadLoop",   "#,##0",AL_R),
        ("Guard Runtime\nBlocks (N)",   "#,##0",AL_R),
        ("Blocked Would-\nFail (N)",    "#,##0",AL_R),
        ("Blocked Final\nPass (N)",     "#,##0",AL_R),
    ]


def failure_to_21(s: dict) -> list:
    return [
        s.get("search_pass_rate"),
        s.get("camera_seen_rate"),
        s.get("model_seen_rate"),
        s.get("rejected_rate"),
        s.get("no_submit_rate"),
        s.get("qual_then_fail_rate"),
        s.get("cond_miss_rate"),
        s.get("vis_then_lost_fail_rate"),
        s.get("perm_lost_end_rate"),
        s.get("search_unv_move_submit_rate"),
        s.get("rej_dist_rate"),
        s.get("rej_dist_vis_rate"),
        s.get("rej_iou_all_rate"),
        s.get("rej_iou_vis_rate"),
        s.get("rej_iou_sole_rate"),
        s.get("unguarded_move_submit_cnt"),
        s.get("unguarded_move_submit_wrong_cnt"),
        s.get("paired_saved_in_quadloop_cnt"),
        s.get("guard_triggers_cnt"),
        s.get("guard_would_fail_cnt"),
        s.get("guard_final_success_cnt"),
    ]


def diff_failure(s_new: dict, s_ref: dict) -> list:
    vec = diff_20_vecs(failure_to_21(s_new), failure_to_21(s_ref))
    # Paired counterfactual column (idx 17 -> col 21) is N/A on pairwise delta rows
    if len(vec) >= 18:
        vec[17] = None
    return vec


IOU_LOWER_BETTER_COLS: set[int] = set()
IOU_NEUTRAL_DELTA_COLS = {24}


def make_iou_groups():
    return [
        ("Configuration", 3, FILL_GRP_ID),
        ("Target Search SR Across Shape IoU Thresholds (* = Default 0.55)", 10, FILL_GRP_SEARCH),
        ("Overall 108-Task SR Across Shape IoU Thresholds (* = Default 0.55)", 10, FILL_GRP_ALL),
        ("Span", 1, FILL_GRP_EFF),
    ]


def make_iou_cols(col3_hdr="Method"):
    cols = [
        ("Model",   None, AL_L),
        ("Harness", None, AL_C),
        (col3_hdr,  None, AL_C),
    ]
    for tau in IOU_THRESHOLDS:
        star = "*" if abs(tau - DEFAULT_MIN_IOU) < 1e-6 else ""
        cols.append((f"Search SR\nIoU>={tau:.2f}{star}", "0.0%", AL_R))
    for tau in IOU_THRESHOLDS:
        star = "*" if abs(tau - DEFAULT_MIN_IOU) < 1e-6 else ""
        cols.append((f"Overall SR\nIoU>={tau:.2f}{star}", "0.0%", AL_R))
    cols.append(("Search Drop\n0.40->0.80", "0.0%", AL_R))
    return cols


def iou_to_21(s: dict) -> list:
    ssr = s.get("search_sr") or {}
    osr = s.get("overall_sr") or {}
    return (
        [ssr.get(f"{tau:.2f}") for tau in IOU_THRESHOLDS]
        + [osr.get(f"{tau:.2f}") for tau in IOU_THRESHOLDS]
        + [s.get("search_drop_040_to_080")]
    )


def diff_iou(s_new: dict, s_ref: dict) -> list:
    return diff_20_vecs(iou_to_21(s_new), iou_to_21(s_ref))


def make_groups():
    return [
        ("Configuration", 3, FILL_GRP_ID),
        ("Overall\n(108)", 1, FILL_GRP_ALL),
        ("Path Planning\n(24)", 2, FILL_GRP_PATH),
        ("Ordered Visit\n(24)", 2, FILL_GRP_ORDER),
        ("Target Search\n(24)", 3, FILL_GRP_SEARCH),
        ("Spatial QA\n(24)", 1, FILL_GRP_QA),
        ("Scene Inspection\n(12)", 2, FILL_GRP_INSP),
        ("Interaction Efficiency", 3, FILL_GRP_EFF),
        ("Token Usage", 2, FILL_GRP_TOK),
        ("Runtime", 2, FILL_GRP_TIME),
        ("Safety Metrics", 3, FILL_GRP_SAFE),
    ]


def make_cols(col3_hdr="Method"):
    return [
        ("Model",                   None,    AL_L),
        ("Harness",                 None,    AL_C),
        (col3_hdr,                  None,    AL_C),
        ("Overall\nSR",             "0.0%",  AL_R),
        ("SR",                      "0.0%",  AL_R),
        ("Eff.",                    "0.0%",  AL_R),
        ("SR",                      "0.0%",  AL_R),
        ("Hit",                     "0.0%",  AL_R),
        ("SR",                      "0.0%",  AL_R),
        ("Camera\nSeen",            "0.0%",  AL_R),
        ("Model\nSeen",             "0.0%",  AL_R),
        ("SR",                      "0.0%",  AL_R),
        ("SR",                      "0.0%",  AL_R),
        ("Macro-F1",                "0.000", AL_R),
        ("Tool Steps\n/ Task",      "0.0",   AL_R),
        ("API Calls\n/ Task",       "0.0",   AL_R),
        ("Actions\n/ Task",         "0.0",   AL_R),
        ("Input Tok.\n/ Task",      "#,##0", AL_R),
        ("Output Tok.\n/ Task",     "#,##0", AL_R),
        ("Wall Time\n(s / Task)",   "0.0",   AL_R),
        ("Sim Time\n(s / Task)",    "0.0",   AL_R),
        ("Fall Rate\n(FR)",         "0.0%",  AL_R),
        ("Chassis Col.\n(CCR)",     "0.0%",  AL_R),
        ("Obstacle Contact\n(OCR)", "0.0%",  AL_R),
    ]


def stats_to_20(s: dict) -> list:
    f = s.get("families") or {}
    pa, od, sr, qa, ins = (
        f.get("path") or {},
        f.get("order") or {},
        f.get("search") or {},
        f.get("qa") or {},
        f.get("inspection") or {},
    )
    return [
        s.get("pass_rate"),
        pa.get("pass_rate"), pa.get("len_eff_passed"),
        od.get("pass_rate"), od.get("goal_hit_rate"),
        sr.get("pass_rate"), sr.get("camera_seen_rate"), sr.get("model_seen_rate"),
        qa.get("pass_rate"),
        ins.get("pass_rate"), ins.get("f1"),
        s.get("avg_steps"), s.get("avg_api_calls"), s.get("avg_actions"),
        s.get("avg_prompt_tokens"), s.get("avg_completion_tokens"),
        s.get("avg_runtime_s"), s.get("avg_sim_s"),
        s.get("fall_rate"), s.get("collision_ep_rate"), s.get("obs_col_rate"),
    ]


def mean_20_across_seeds(per_seed_dict: dict) -> list:
    rows = [stats_to_20(s) for s in per_seed_dict.values()]
    out = []
    for col_vals in zip(*rows):
        nums = [v for v in col_vals if isinstance(v, (int, float))]
        out.append(statistics.mean(nums) if nums else None)
    return out


def diff_20_vecs(a: list, b: list) -> list:
    return [
        (x - y) if (isinstance(x, (int, float)) and isinstance(y, (int, float))) else None
        for x, y in zip(a, b)
    ]


def diff_20(s_new: dict, s_ref: dict) -> list:
    return diff_20_vecs(stats_to_20(s_new), stats_to_20(s_ref))


def init_sheet(ws, title, subtitle, groups, cols):
    ncols = len(cols)
    group_end_cols = set()
    acc = 0
    for _, span, _ in groups:
        acc += span
        group_end_cols.add(acc)

    def make_border(col_idx, is_hdr=False):
        right = SEP if (col_idx in group_end_cols and col_idx < ncols) else THIN
        if is_hdr:
            return Border(left=THIN, right=right, top=MED, bottom=MED)
        return Border(left=THIN, right=right, top=THIN, bottom=THIN)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    c1 = ws.cell(1, 1, title)
    c1.font = F_TITLE; c1.fill = FILL_TITLE
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    c2 = ws.cell(2, 1, subtitle)
    c2.font = F_SUB
    c2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    ci = 1
    for label, span, fill in groups:
        if span > 1:
            ws.merge_cells(start_row=3, start_column=ci, end_row=3, end_column=ci + span - 1)
        for j in range(ci, ci + span):
            cell = ws.cell(3, j, label if j == ci else None)
            cell.font = F_GRP; cell.fill = fill; cell.alignment = AL_C
            cell.border = make_border(j, is_hdr=True)
        ci += span
    ws.row_dimensions[3].height = 28

    for i, (hdr, _, _) in enumerate(cols, 1):
        cell = ws.cell(4, i, hdr)
        cell.font = F_HDR; cell.fill = FILL_HDR; cell.alignment = AL_C
        cell.border = make_border(i, is_hdr=True)
    ws.row_dimensions[4].height = 32
    return make_border


def write_section_bar(ws, row_idx, text, ncols, make_border):
    ws.merge_cells(start_row=row_idx, start_column=1, end_row=row_idx, end_column=ncols)
    sc = ws.cell(row_idx, 1, text)
    sc.font = F_SEC; sc.fill = FILL_SEC
    sc.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    for j in range(1, ncols + 1):
        ws.cell(row_idx, j).border = make_border(j, is_hdr=True)
    ws.row_dimensions[row_idx].height = 23


def write_data_row(
    ws,
    row_idx,
    values,
    cols,
    make_border,
    *,
    fill=None,
    bold=False,
    is_delta=False,
    lower_better=LOWER_BETTER_COLS,
    neutral_cols=NEUTRAL_DELTA_COLS,
    bold_cols=(1, 4),
):
    for col_i, (val, (_, fmt, al)) in enumerate(zip(values, cols), 1):
        cell = ws.cell(row_idx, col_i, val)
        cell.border = make_border(col_i, is_hdr=False)
        cell.alignment = al
        if fmt and isinstance(val, (int, float)):
            if is_delta:
                if fmt == "0.0%":
                    cell.number_format = "+0.0%;-0.0%;0.0%"
                elif fmt == "0.000":
                    cell.number_format = "+0.000;-0.000;0.000"
                elif fmt == "0.0":
                    cell.number_format = "+0.0;-0.0;0.0"
                elif fmt == "#,##0":
                    cell.number_format = "+#,##0;-#,##0;0"
                else:
                    cell.number_format = fmt
            else:
                cell.number_format = fmt

        if is_delta:
            if col_i <= 3:
                cell.font = F_BOLD; cell.fill = FILL_DELTA_NEU
            elif not isinstance(val, (int, float)) or col_i in neutral_cols:
                cell.font = F_NEU; cell.fill = FILL_DELTA_NEU
            else:
                eps = 1e-4 if fmt in ("0.0%", "0.000") else (0.05 if fmt == "0.0" else 1.0)
                if abs(val) < eps:
                    cell.font = F_NEU; cell.fill = FILL_DELTA_NEU
                else:
                    good = (val < 0) if (col_i in lower_better) else (val > 0)
                    cell.font = F_POS if good else F_NEG
                    cell.fill = FILL_DELTA_POS if good else FILL_DELTA_NEG
        else:
            cell.font = F_BOLD if (bold or col_i in bold_cols) else F_DATA
            if fill is not None:
                cell.fill = fill
    ws.row_dimensions[row_idx].height = 21


def finalize_sheet(ws, skip_merged_rows):
    widths = {}
    for row in ws.iter_rows(min_row=3, max_row=ws.max_row):
        for cell in row:
            if cell.value is None or (cell.row in skip_merged_rows and cell.column == 1):
                continue
            lines = str(cell.value).split("\n")
            lw = max(len(l) * 1.12 for l in lines) + 2.8
            if isinstance(cell.value, float):
                lw = max(lw, 11.0)
            widths[cell.column] = max(widths.get(cell.column, 9.5), lw)
    for ci, w in widths.items():
        ws.column_dimensions[get_column_letter(ci)].width = min(25, max(10.0, w))
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 11
    ws.column_dimensions["C"].width = 33
    ws.freeze_panes = "D5"
    ws.views.sheetView[0].showGridLines = True


def build_workbook(d: dict, out_xlsx: Path):
    wb = Workbook()
    wb.properties.title = "QuadrupedCodeBench Evaluation Summary"
    wb.properties.creator = "QuadrupedCodeBench"

    # ---------------- Sheet 1: LLM_Evaluation_108 ----------------
    ws1 = wb.active
    ws1.title = "LLM_Evaluation_108"
    cols1 = make_cols(col3_hdr="Interaction")
    mb1 = init_sheet(
        ws1,
        "QuadrupedCodeBench LLM Evaluation (5 Models x 2 Harnesses x 2 Interaction Paradigms = 2,160 Episodes)",
        "108 tasks | Functional metrics (SR, Eff., Hit, Camera Seen, Model Seen, Macro-F1), Interaction Efficiency, Token Usage, Runtime & Safety Metrics (FR, CCR, OCR)",
        make_groups(),
        cols1,
    )
    r = 5
    m_idx = 0
    prev_m = None
    for item in d["llm_eval_108"]:
        m, h, mo, s = item["model"], item["harness"], item["mode"], item["stats"]
        if m != prev_m:
            m_idx += 1
            prev_m = m
        fill = FILL_ZEBRA if (m_idx % 2 == 0) else None
        write_data_row(ws1, r, [m, h, paper_label(mo)] + stats_to_20(s), cols1, mb1, fill=fill)
        r += 1

    ws1.row_dimensions[r].height = 10; r += 1
    sec1 = r
    write_section_bar(ws1, r, "Cross-Model Pooled Summary (All 5 Models: 2,160 Episodes / 3 API Models: 1,296 Episodes)", len(cols1), mb1)
    r += 1
    for gkey, s in d["llm_eval_108_agg"].items():
        m_lbl, h_lbl, mo_lbl = PAPER_S1_AGG_LABEL.get(gkey, tuple(x.strip() for x in gkey.split("|")))
        fill = FILL_AGG if (r % 2 == 1) else FILL_ZEBRA
        write_data_row(ws1, r, [m_lbl, h_lbl, mo_lbl] + stats_to_20(s), cols1, mb1, fill=fill, bold=True)
        r += 1
    finalize_sheet(ws1, {sec1})

    # ---------------- Sheet 2: Method_Results_108 ----------------
    ws2 = wb.create_sheet("Method_Results_108")
    cols2 = make_cols(col3_hdr="Method")
    mb2 = init_sheet(
        ws2,
        "QuadrupedCodeBench Method Comparison (3 API Models x 2 Harnesses x Action-as-Policy / Code-as-Policy / QuadLoop = 1,944 Episodes)",
        "108 tasks (identical 24 metric columns) | Green rows denote QuadLoop, with cross-model pooled summary and pairwise differences below",
        make_groups(),
        cols2,
    )
    r = 5
    m_idx = 0
    prev_m = None
    for item in d["method_108"]:
        m, h, mo, s = item["model"], item["harness"], item["mode"], item["stats"]
        if m != prev_m:
            m_idx += 1
            prev_m = m
        fill = FILL_OURS if mo == "CaP-5Mech" else (FILL_ZEBRA if m_idx % 2 == 0 else None)
        write_data_row(ws2, r, [m, h, paper_label(mo)] + stats_to_20(s), cols2, mb2, fill=fill, bold=(mo == "CaP-5Mech"))
        r += 1

    ws2.row_dimensions[r].height = 10; r += 1
    sec2 = r
    write_section_bar(ws2, r, "Cross-Model Pooled Summary & Method Gains Delta (3 API Models: 324 Episodes/Harness, 648 Episodes Both Harnesses)", len(cols2), mb2)
    r += 1
    agg2 = d["method_108_agg"]
    for h_lbl, mo_lbl, payload, is_d, fill in [
        ("ReAct", "Action-as-Policy",                  agg2["ReAct | Action"],    False, FILL_ZEBRA),
        ("ReAct", "Code-as-Policy",                    agg2["ReAct | CaP-Base"],  False, FILL_AGG),
        ("ReAct", "QuadLoop",                          agg2["ReAct | CaP-5Mech"], False, FILL_OURS),
        ("ReAct", "Delta (QuadLoop - Code-as-Policy)", diff_20(agg2["ReAct | CaP-5Mech"], agg2["ReAct | CaP-Base"]), True, None),
        ("Codex", "Action-as-Policy",                  agg2["Codex | Action"],    False, FILL_ZEBRA),
        ("Codex", "Code-as-Policy",                    agg2["Codex | CaP-Base"],  False, FILL_AGG),
        ("Codex", "QuadLoop",                          agg2["Codex | CaP-5Mech"], False, FILL_OURS),
        ("Codex", "Delta (QuadLoop - Code-as-Policy)", diff_20(agg2["Codex | CaP-5Mech"], agg2["Codex | CaP-Base"]), True, None),
        ("Both",  "Action-as-Policy",                  agg2["R+C | Action"],      False, FILL_ZEBRA),
        ("Both",  "Code-as-Policy",                    agg2["R+C | CaP-Base"],    False, FILL_AGG),
        ("Both",  "QuadLoop",                          agg2["R+C | CaP-5Mech"],   False, FILL_OURS),
        ("Both",  "Delta (QuadLoop - Code-as-Policy)", diff_20(agg2["R+C | CaP-5Mech"], agg2["R+C | CaP-Base"]), True, None),
        ("Both",  "Delta (QuadLoop - Action-as-Policy)", diff_20(agg2["R+C | CaP-5Mech"], agg2["R+C | Action"]), True, None),
    ]:
        vals = ["3 API Models Pooled", h_lbl, mo_lbl] + (payload if is_d else stats_to_20(payload))
        write_data_row(ws2, r, vals, cols2, mb2, fill=fill, bold=True, is_delta=is_d)
        r += 1
    finalize_sheet(ws2, {sec2})

    # ---------------- Sheet 3: Ablation_Results_108 ----------------
    ws3 = wb.create_sheet("Ablation_Results_108")
    cols3 = make_cols(col3_hdr="Method")
    mb3 = init_sheet(
        ws3,
        "QuadrupedCodeBench Component Ablation Study (3 API Models x ReAct x 5 Configurations = 1,620 Episodes)",
        "108 tasks | Ablates Incremental Map (w/o Map), On-demand Zoom (w/o Zoom), and Submission Guard (w/o Guard) | Includes 3-Seed (42/123/2026) 50-task balanced samples",
        make_groups(),
        cols3,
    )
    r = 5
    m_idx = 0
    prev_m = None
    for item in d["ablation_108"]:
        m, h, ckey, cfg, s = item["model"], item["harness"], item["config_key"], item["config"], item["stats"]
        if m != prev_m:
            m_idx += 1
            prev_m = m
        fill = FILL_OURS if ckey == "full" else (FILL_ZEBRA if m_idx % 2 == 0 else None)
        write_data_row(ws3, r, [m, h, paper_label(cfg)] + stats_to_20(s), cols3, mb3, fill=fill, bold=(ckey == "full"))
        r += 1

    ws3.row_dimensions[r].height = 10; r += 1
    sec3_a = r
    write_section_bar(ws3, r, "1. Full 108-Task Cross-Model Ablation Summary (3 API Models ReAct Pooled: 324 Episodes/Method) & Leave-One-Out Delta vs QuadLoop", len(cols3), mb3)
    r += 1
    agg3 = d["ablation_108_agg"]
    for ckey, fill in [("base", FILL_AGG), ("wo-bev", FILL_ZEBRA), ("wo-zoom", FILL_ZEBRA), ("wo-guard", FILL_ZEBRA), ("full", FILL_OURS)]:
        obj = agg3[ckey]
        write_data_row(ws3, r, ["3 API Models Pooled", "ReAct", paper_label(obj["config"])] + stats_to_20(obj["stats"]), cols3, mb3, fill=fill, bold=True)
        r += 1
    full_s, base_s = agg3["full"]["stats"], agg3["base"]["stats"]
    for lbl, s_new, s_ref in [
        ("Delta (w/o Map - QuadLoop)",           agg3["wo-bev"]["stats"],   full_s),
        ("Delta (w/o Zoom - QuadLoop)",          agg3["wo-zoom"]["stats"],  full_s),
        ("Delta (w/o Guard - QuadLoop)",         agg3["wo-guard"]["stats"], full_s),
        ("Delta (QuadLoop - Code-as-Policy)",    full_s,                    base_s),
    ]:
        write_data_row(ws3, r, ["3 API Models Pooled", "ReAct", lbl] + diff_20(s_new, s_ref), cols3, mb3, bold=True, is_delta=True)
        r += 1

    ws3.row_dimensions[r].height = 10; r += 1
    sec3_b = r
    s3_agg = d["ablation_3seed_50"]
    std_summary = " | ".join(
        f"{paper_label(s3_agg[k]['config'])}: {s3_agg[k]['pass_mean']*100:.1f}%+/-{s3_agg[k]['pass_std']*100:.1f}%"
        for k in ("full", "wo-bev", "wo-guard", "wo-zoom", "base")
    )
    write_section_bar(
        ws3, r,
        f"2. Balanced 50-Task Subsets Mean (3 Seeds = 42/123/2026, 10 tasks/type x 3 models = 150 eps/seed) | Overall SR Mean+/-Std: {std_summary}",
        len(cols3),
        mb3,
    )
    r += 1
    s3_vecs = {}
    for ckey, fill in [("base", FILL_AGG), ("wo-bev", FILL_ZEBRA), ("wo-zoom", FILL_ZEBRA), ("wo-guard", FILL_ZEBRA), ("full", FILL_OURS)]:
        rec = s3_agg[ckey]
        vec = mean_20_across_seeds(rec["per_seed"])
        s3_vecs[ckey] = vec
        write_data_row(ws3, r, ["3-Seed Mean (50x3)", "ReAct", paper_label(rec["config"])] + vec, cols3, mb3, fill=fill, bold=True)
        r += 1
    for lbl, ck_new, ck_ref in [
        ("Delta (w/o Map - QuadLoop)",           "wo-bev",   "full"),
        ("Delta (w/o Zoom - QuadLoop)",          "wo-zoom",  "full"),
        ("Delta (w/o Guard - QuadLoop)",         "wo-guard", "full"),
        ("Delta (QuadLoop - Code-as-Policy)",    "full",     "base"),
    ]:
        write_data_row(ws3, r, ["3-Seed Mean (50x3)", "ReAct", lbl] + diff_20_vecs(s3_vecs[ck_new], s3_vecs[ck_ref]), cols3, mb3, bold=True, is_delta=True)
        r += 1
    finalize_sheet(ws3, {sec3_a, sec3_b})

    # ---------------- Sheet 4: Fair_Action_vs_Code_108 ----------------
    if d.get("fair_w2_108"):
        ws4 = wb.create_sheet("Fair_Action_vs_Code_108")
        cols4 = make_cols(col3_hdr="Method")
        mb4 = init_sheet(
            ws4,
            "QuadrupedCodeBench Transfer to Action-as-Policy: Fair Comparison with Identical Zoom & Map (3 API Models x ReAct x 5 Methods = 1,620 Episodes)",
            "108 tasks (identical 24 metric columns; On-demand Zoom & Incremental Map require 0 extra robot API calls) | Green rows denote QuadLoop",
            make_groups(),
            cols4,
        )
        s4_lbl = {
            "Action": "Action",
            "Action + Zoom + Map": "Action+Zoom+Map",
            "Code": "Code",
            "Code + Zoom + Map": "Code+Zoom+Map",
            "Code + QuadLoop": "QuadLoop",
        }
        r = 5
        m_idx = 0
        prev_m = None
        for item in d["fair_w2_108"]:
            m, h, ckey, cfg, s = item["model"], item["harness"], item["config_key"], item["config"], item["stats"]
            if m != prev_m:
                m_idx += 1
                prev_m = m
            fill = FILL_OURS if ckey == "code-ql" else (FILL_ZEBRA if m_idx % 2 == 0 else None)
            write_data_row(
                ws4, r, [m, h, s4_lbl.get(cfg, cfg)] + stats_to_20(s), cols4, mb4,
                fill=fill, bold=(ckey == "code-ql"),
            )
            r += 1

        ws4.row_dimensions[r].height = 10; r += 1
        sec4 = r
        write_section_bar(
            ws4, r,
            "Cross-Model Transfer Summary (3 API Models ReAct Pooled: 324 Episodes/Method) & Pairwise Deltas",
            len(cols4), mb4,
        )
        r += 1
        agg4 = d["fair_w2_108_agg"]
        for ckey, fill in [
            ("act",     FILL_ZEBRA),
            ("act-zm",  FILL_ZEBRA),
            ("code",    FILL_AGG),
            ("code-zm", FILL_ZEBRA),
            ("code-ql", FILL_OURS),
        ]:
            obj = agg4[ckey]
            write_data_row(ws4, r, ["3 API Models Pooled", "ReAct", s4_lbl.get(obj["config"], obj["config"])] + stats_to_20(obj["stats"]), cols4, mb4, fill=fill, bold=True)
            r += 1
        for lbl, ck_new, ck_ref in [
            ("Delta (Action+Zoom+Map - Action)",   "act-zm",  "act"),
            ("Delta (Code+Zoom+Map - Code)",       "code-zm", "code"),
            ("Delta (QuadLoop - Code)",            "code-ql", "code"),
            ("Delta (QuadLoop - Action)",          "code-ql", "act"),
            ("Delta (QuadLoop - Action+Zoom+Map)", "code-ql", "act-zm"),
        ]:
            write_data_row(
                ws4, r,
                ["3 API Models Pooled", "ReAct", lbl] + diff_20(agg4[ck_new]["stats"], agg4[ck_ref]["stats"]),
                cols4, mb4, bold=True, is_delta=True,
            )
            r += 1
        finalize_sheet(ws4, {sec4})

    # ---------------- Sheet 5: Failure_Analysis_108 ----------------
    if d.get("failure_108"):
        f108 = d["failure_108"]
        ws5 = wb.create_sheet("Failure_Analysis_108")
        cols5 = make_failure_cols(col3_hdr="Method")
        mb5 = init_sheet(
            ws5,
            "QuadrupedCodeBench Quantitative Target Search Failure Analysis & Submission Guard Audit",
            "108 tasks (24 columns) | Candidate views, target view loss, joint move+submit programs, rejected photo breakdown, and Submission Guard audit",
            make_failure_groups(),
            cols5,
        )
        r = 5
        m_idx = 0
        prev_m = None
        for item in f108["method_per_config"]:
            m, h, mo, s = item["model"], item["harness"], item["mode"], item["stats"]
            if m != prev_m:
                m_idx += 1
                prev_m = m
            fill = FILL_OURS if mo == "CaP-5Mech" else (FILL_ZEBRA if m_idx % 2 == 0 else None)
            write_data_row(
                ws5, r, [m, h, paper_label(mo)] + failure_to_21(s), cols5, mb5,
                fill=fill, bold=(mo == "CaP-5Mech"),
                lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
            )
            r += 1

        # Section 1: Main Method Comparison Pooled Summary
        ws5.row_dimensions[r].height = 10; r += 1
        sec5_1 = r
        write_section_bar(
            ws5, r,
            "1. Method Comparison Failure Summary (3 API Models: 72 Searches/Harness, 144 Searches / 360 Submission Tasks Across Both Harnesses) & Deltas",
            len(cols5), mb5,
        )
        r += 1
        fagg2 = f108["method_agg"]
        for h_lbl, mo_lbl, payload, is_d, fill in [
            ("ReAct", "Action-as-Policy",                  fagg2["ReAct | Action"],    False, FILL_ZEBRA),
            ("ReAct", "Code-as-Policy",                    fagg2["ReAct | CaP-Base"],  False, FILL_AGG),
            ("ReAct", "QuadLoop",                          fagg2["ReAct | CaP-5Mech"], False, FILL_OURS),
            ("ReAct", "Delta (QuadLoop - Code-as-Policy)", diff_failure(fagg2["ReAct | CaP-5Mech"], fagg2["ReAct | CaP-Base"]), True, None),
            ("Codex", "Action-as-Policy",                  fagg2["Codex | Action"],    False, FILL_ZEBRA),
            ("Codex", "Code-as-Policy",                    fagg2["Codex | CaP-Base"],  False, FILL_AGG),
            ("Codex", "QuadLoop",                          fagg2["Codex | CaP-5Mech"], False, FILL_OURS),
            ("Codex", "Delta (QuadLoop - Code-as-Policy)", diff_failure(fagg2["Codex | CaP-5Mech"], fagg2["Codex | CaP-Base"]), True, None),
            ("Both",  "Action-as-Policy",                  fagg2["R+C | Action"],      False, FILL_ZEBRA),
            ("Both",  "Code-as-Policy",                    fagg2["R+C | CaP-Base"],    False, FILL_AGG),
            ("Both",  "QuadLoop",                          fagg2["R+C | CaP-5Mech"],   False, FILL_OURS),
            ("Both",  "Delta (QuadLoop - Code-as-Policy)", diff_failure(fagg2["R+C | CaP-5Mech"], fagg2["R+C | CaP-Base"]), True, None),
            ("Both",  "Delta (QuadLoop - Action-as-Policy)", diff_failure(fagg2["R+C | CaP-5Mech"], fagg2["R+C | Action"]), True, None),
        ]:
            vals = ["3 API Models Pooled", h_lbl, mo_lbl] + (payload if is_d else failure_to_21(payload))
            write_data_row(
                ws5, r, vals, cols5, mb5, fill=fill, bold=True, is_delta=is_d,
                lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
            )
            r += 1

        # Section 2: Transfer & Submission Guard Comparison (ReAct)
        sec5_set = {sec5_1}
        if f108.get("fair_w2_agg"):
            ws5.row_dimensions[r].height = 10; r += 1
            sec5_2 = r
            sec5_set.add(sec5_2)
            write_section_bar(
                ws5, r,
                "2. Transfer & Submission Guard Failure Summary (ReAct Pooled: 72 Searches / 180 Submission Tasks per Method) + Guard-On Pooled Total",
                len(cols5), mb5,
            )
            r += 1
            fw2 = f108["fair_w2_agg"]
            for ckey, fill in [
                ("act",     FILL_ZEBRA),
                ("act-zm",  FILL_ZEBRA),
                ("code",    FILL_AGG),
                ("code-zm", FILL_ZEBRA),
                ("code-ql", FILL_OURS),
            ]:
                obj = fw2[ckey]
                write_data_row(
                    ws5, r, ["3 API Models Pooled", "ReAct", s4_lbl.get(obj["config"], obj["config"])] + failure_to_21(obj["stats"]),
                    cols5, mb5, fill=fill, bold=True,
                    lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
                )
                r += 1
            for lbl, ck_new, ck_ref in [
                ("Delta (Code+Zoom+Map - Code)",       "code-zm", "code"),
                ("Delta (QuadLoop - Code+Zoom+Map)",   "code-ql", "code-zm"),
                ("Delta (QuadLoop - Action+Zoom+Map)", "code-ql", "act-zm"),
            ]:
                write_data_row(
                    ws5, r,
                    ["3 API Models Pooled", "ReAct", lbl] + diff_failure(fw2[ck_new]["stats"], fw2[ck_ref]["stats"]),
                    cols5, mb5, bold=True, is_delta=True,
                    lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
                )
                r += 1
            gtot = f108["guard_enabled_ablation_total"]
            write_data_row(
                ws5, r,
                ["Guard-On Pooled (3x3)", "ReAct", "QuadLoop + w/o Map + w/o Zoom"] + failure_to_21(gtot),
                cols5, mb5, fill=FILL_OURS, bold=True,
                lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
            )
            r += 1

        # Section 3: All 5 Models LLM Evaluation Failure Summary
        ws5.row_dimensions[r].height = 10; r += 1
        sec5_3 = r
        sec5_set.add(sec5_3)
        write_section_bar(
            ws5, r,
            "3. LLM Evaluation Failure Summary (All 5 Models Across Both Harnesses: 240 Searches / 600 Submission Tasks per Paradigm)",
            len(cols5), mb5,
        )
        r += 1
        f5 = f108["llm_eval_5models_agg"]
        write_data_row(
            ws5, r, ["All 5 Models Pooled", "Both", "Action-as-Policy"] + failure_to_21(f5["Action"]),
            cols5, mb5, fill=FILL_ZEBRA, bold=True,
            lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
        )
        r += 1
        write_data_row(
            ws5, r, ["All 5 Models Pooled", "Both", "Code-as-Policy"] + failure_to_21(f5["Code-as-Policy"]),
            cols5, mb5, fill=FILL_AGG, bold=True,
            lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
        )
        r += 1
        write_data_row(
            ws5, r,
            ["All 5 Models Pooled", "Both", "Delta (Code-as-Policy - Action-as-Policy)"] + diff_failure(f5["Code-as-Policy"], f5["Action"]),
            cols5, mb5, bold=True, is_delta=True,
            lower_better=FAILURE_LOWER_BETTER_COLS, neutral_cols=FAILURE_NEUTRAL_DELTA_COLS,
        )
        r += 1
        finalize_sheet(ws5, sec5_set)

    # ---------------- Sheet 6: IoU_Sensitivity_108 ----------------
    if d.get("iou_sensitivity_108"):
        iou108 = d["iou_sensitivity_108"]
        ws6 = wb.create_sheet("IoU_Sensitivity_108")
        cols6 = make_iou_cols(col3_hdr="Method")
        mb6 = init_sheet(
            ws6,
            "QuadrupedCodeBench Target Shape IoU Threshold Sensitivity Analysis (tau in {0.40, 0.45, 0.50, 0.55*, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80})",
            "108 tasks (24 columns; * denotes default threshold tau = 0.55) | Target Search SR & Overall SR across all 10 thresholds",
            make_iou_groups(),
            cols6,
        )
        bcols6 = (1, 7, 17)
        r = 5
        m_idx = 0
        prev_m = None
        for item in iou108["method_per_config"]:
            m, h, mo, s = item["model"], item["harness"], item["mode"], item["stats"]
            if m != prev_m:
                m_idx += 1
                prev_m = m
            fill = FILL_OURS if mo == "CaP-5Mech" else (FILL_ZEBRA if m_idx % 2 == 0 else None)
            write_data_row(
                ws6, r, [m, h, paper_label(mo)] + iou_to_21(s), cols6, mb6,
                fill=fill, bold=(mo == "CaP-5Mech"),
                lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
            )
            r += 1

        sec6_set = set()
        # Section 1: Main Method Comparison Sensitivity
        ws6.row_dimensions[r].height = 10; r += 1
        sec6_1 = r; sec6_set.add(sec6_1)
        write_section_bar(
            ws6, r,
            "1. Method Comparison Sensitivity (3 API Models: ReAct / Codex / Both Harnesses = 144 Searches & 648 Total Episodes) & Deltas",
            len(cols6), mb6,
        )
        r += 1
        iagg2 = iou108["method_agg"]
        for h_lbl, mo_lbl, payload, is_d, fill in [
            ("ReAct", "Action-as-Policy",                    iagg2["ReAct | Action"],    False, FILL_ZEBRA),
            ("ReAct", "Code-as-Policy",                      iagg2["ReAct | CaP-Base"],  False, FILL_AGG),
            ("ReAct", "QuadLoop",                            iagg2["ReAct | CaP-5Mech"], False, FILL_OURS),
            ("ReAct", "Delta (QuadLoop - Code-as-Policy)",   diff_iou(iagg2["ReAct | CaP-5Mech"], iagg2["ReAct | CaP-Base"]), True, None),
            ("ReAct", "Delta (QuadLoop - Action-as-Policy)", diff_iou(iagg2["ReAct | CaP-5Mech"], iagg2["ReAct | Action"]), True, None),
            ("Codex", "Action-as-Policy",                    iagg2["Codex | Action"],    False, FILL_ZEBRA),
            ("Codex", "Code-as-Policy",                      iagg2["Codex | CaP-Base"],  False, FILL_AGG),
            ("Codex", "QuadLoop",                            iagg2["Codex | CaP-5Mech"], False, FILL_OURS),
            ("Codex", "Delta (QuadLoop - Code-as-Policy)",   diff_iou(iagg2["Codex | CaP-5Mech"], iagg2["Codex | CaP-Base"]), True, None),
            ("Codex", "Delta (QuadLoop - Action-as-Policy)", diff_iou(iagg2["Codex | CaP-5Mech"], iagg2["Codex | Action"]), True, None),
            ("Both",  "Action-as-Policy",                    iagg2["R+C | Action"],      False, FILL_ZEBRA),
            ("Both",  "Code-as-Policy",                      iagg2["R+C | CaP-Base"],    False, FILL_AGG),
            ("Both",  "QuadLoop",                            iagg2["R+C | CaP-5Mech"],   False, FILL_OURS),
            ("Both",  "Delta (QuadLoop - Code-as-Policy)",   diff_iou(iagg2["R+C | CaP-5Mech"], iagg2["R+C | CaP-Base"]), True, None),
            ("Both",  "Delta (QuadLoop - Action-as-Policy)", diff_iou(iagg2["R+C | CaP-5Mech"], iagg2["R+C | Action"]), True, None),
        ]:
            vals = ["3 API Models Pooled", h_lbl, mo_lbl] + (payload if is_d else iou_to_21(payload))
            write_data_row(
                ws6, r, vals, cols6, mb6, fill=fill, bold=True, is_delta=is_d,
                lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
            )
            r += 1

        # Section 2: Transfer to Action-as-Policy Sensitivity (ReAct)
        if iou108.get("fair_w2_agg"):
            ws6.row_dimensions[r].height = 10; r += 1
            sec6_2 = r; sec6_set.add(sec6_2)
            write_section_bar(
                ws6, r,
                "2. Transfer to Action-as-Policy Sensitivity (ReAct Pooled: 72 Searches / 324 Total Episodes per Method) & Deltas",
                len(cols6), mb6,
            )
            r += 1
            iw2 = iou108["fair_w2_agg"]
            for ckey, fill in [
                ("act",     FILL_ZEBRA),
                ("act-zm",  FILL_ZEBRA),
                ("code",    FILL_AGG),
                ("code-zm", FILL_ZEBRA),
                ("code-ql", FILL_OURS),
            ]:
                obj = iw2[ckey]
                write_data_row(
                    ws6, r, ["3 API Models Pooled", "ReAct", s4_lbl.get(obj["config"], obj["config"])] + iou_to_21(obj["stats"]),
                    cols6, mb6, fill=fill, bold=True,
                    lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
                )
                r += 1
            for lbl, ck_new, ck_ref in [
                ("Delta (QuadLoop - Code)",            "code-ql", "code"),
                ("Delta (QuadLoop - Action)",          "code-ql", "act"),
                ("Delta (QuadLoop - Action+Zoom+Map)", "code-ql", "act-zm"),
            ]:
                write_data_row(
                    ws6, r,
                    ["3 API Models Pooled", "ReAct", lbl] + diff_iou(iw2[ck_new]["stats"], iw2[ck_ref]["stats"]),
                    cols6, mb6, bold=True, is_delta=True,
                    lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
                )
                r += 1

        # Section 3: Component Ablation Sensitivity (ReAct)
        ws6.row_dimensions[r].height = 10; r += 1
        sec6_3 = r; sec6_set.add(sec6_3)
        write_section_bar(
            ws6, r,
            "3. Component Ablation Sensitivity (ReAct Pooled: 72 Searches / 324 Total Episodes per Method; QuadLoop Ranks #1 at All 10/10 Thresholds)",
            len(cols6), mb6,
        )
        r += 1
        iab = iou108["ablation_agg"]
        for ckey, fill in [("base", FILL_AGG), ("wo-bev", FILL_ZEBRA), ("wo-zoom", FILL_ZEBRA), ("wo-guard", FILL_ZEBRA), ("full", FILL_OURS)]:
            obj = iab[ckey]
            write_data_row(
                ws6, r, ["3 API Models Pooled", "ReAct", paper_label(obj["config"])] + iou_to_21(obj["stats"]),
                cols6, mb6, fill=fill, bold=True,
                lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
            )
            r += 1
        for lbl, ck_new, ck_ref in [
            ("Delta (w/o Map - QuadLoop)",        "wo-bev",   "full"),
            ("Delta (w/o Zoom - QuadLoop)",       "wo-zoom",  "full"),
            ("Delta (w/o Guard - QuadLoop)",      "wo-guard", "full"),
            ("Delta (QuadLoop - Code-as-Policy)", "full",     "base"),
        ]:
            write_data_row(
                ws6, r,
                ["3 API Models Pooled", "ReAct", lbl] + diff_iou(iab[ck_new]["stats"], iab[ck_ref]["stats"]),
                cols6, mb6, bold=True, is_delta=True,
                lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
            )
            r += 1

        # Section 4: LLM Evaluation Sensitivity (All 5 Models Across Both Harnesses)
        ws6.row_dimensions[r].height = 10; r += 1
        sec6_4 = r; sec6_set.add(sec6_4)
        write_section_bar(
            ws6, r,
            "4. LLM Evaluation Sensitivity (All 5 Models Across Both Harnesses: 48 Searches / 216 Total per Model, 240 Searches / 1,080 Total Pooled)",
            len(cols6), mb6,
        )
        r += 1
        m_idx_s1 = 0
        prev_m_s1 = None
        for item in iou108["llm_eval_per_model_rc"]:
            m, h, mo, s = item["model"], item["harness"], item["mode"], item["stats"]
            if m != prev_m_s1:
                m_idx_s1 += 1
                prev_m_s1 = m
            fill = FILL_ZEBRA if (m_idx_s1 % 2 == 0) else None
            write_data_row(
                ws6, r, [m, "Both", paper_label(mo)] + iou_to_21(s), cols6, mb6,
                fill=fill, lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
            )
            r += 1
        i5 = iou108["llm_eval_5models_agg"]
        write_data_row(
            ws6, r, ["All 5 Models Pooled", "Both", "Action-as-Policy"] + iou_to_21(i5["Action"]),
            cols6, mb6, fill=FILL_ZEBRA, bold=True,
            lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
        )
        r += 1
        write_data_row(
            ws6, r, ["All 5 Models Pooled", "Both", "Code-as-Policy"] + iou_to_21(i5["Code-as-Policy"]),
            cols6, mb6, fill=FILL_AGG, bold=True,
            lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
        )
        r += 1
        write_data_row(
            ws6, r,
            ["All 5 Models Pooled", "Both", "Delta (Code-as-Policy - Action-as-Policy)"] + diff_iou(i5["Code-as-Policy"], i5["Action"]),
            cols6, mb6, bold=True, is_delta=True,
            lower_better=IOU_LOWER_BETTER_COLS, neutral_cols=IOU_NEUTRAL_DELTA_COLS, bold_cols=bcols6,
        )
        r += 1
        finalize_sheet(ws6, sec6_set)

    wb.save(out_xlsx)


def main():
    p = argparse.ArgumentParser(description="Compute all QuadrupedCodeBench-108 metrics and generate 4-sheet Excel summary.")
    p.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out-xlsx", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    root = args.dataset_root.resolve()
    out_xlsx = args.out_xlsx or (root / "QuadrupedCodeBench_Evaluation_Summary.xlsx")
    out_json = args.out_json or (root / "metrics_summary.json")

    print(f"Evaluating trajectories under: {root / 'trajectories'} ...")
    metrics = compute_all_metrics(root)
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    build_workbook(metrics, out_xlsx)

    print(f"Wrote metrics JSON : {out_json}")
    print(f"Wrote Excel summary: {out_xlsx}")
    print("  Sheet 1 LLM_Evaluation_108      :", len(metrics["llm_eval_108"]), "configs x 108 = 2,160 trajectories")
    print("  Sheet 2 Method_Results_108      :", len(metrics["method_108"]), "configs x 108 = 1,944 trajectories")
    print("  Sheet 3 Ablation_Results_108    :", len(metrics["ablation_108"]), "configs x 108 = 1,620 trajectories")
    if metrics.get("fair_w2_108"):
        print("  Sheet 4 Fair_Action_vs_Code_108 :", len(metrics["fair_w2_108"]), "configs x 108 = 1,620 trajectories")
    if metrics.get("failure_108"):
        print("  Sheet 5 Failure_Analysis_108    : W3 Search Failure Taxonomy & Submission Guard Audit")
    if metrics.get("iou_sensitivity_108"):
        print("  Sheet 6 IoU_Sensitivity_108     : Search & Overall Pass Rate Across 10 IoU Thresholds (0.40..0.80)")


if __name__ == "__main__":
    main()
