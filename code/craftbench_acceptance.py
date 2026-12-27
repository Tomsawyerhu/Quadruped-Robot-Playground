"""Private QuadrupedCodeBench scoring, shared by live episodes and offline trajectory tests."""

from __future__ import annotations

from itertools import permutations
from math import cos, hypot, isfinite, radians
import json
import re
import unicodedata

from craftbench_path_metrics import compare_paths
from craftbench_open_answers import OPEN_PROTOCOL, LEGACY_PROTOCOL

VERSION = 2
TILT_DEG = 80
TILT_SECONDS = 0.20
BUDGET = 100
ORDER_RADIUS = 0.40
GOAL_RADIUS = 0.45
SEARCH_RADIUS = 2.0
MASK_SENSOR = "instance_id_segmentation_fast"
INSPECTION_MIN_PIXELS = 64
INSPECTION_REPORT = "inspection-v2"
LEGACY_INSPECTION_REPORT = "inspection-v1"


def normalize_answer(answer):
    text = unicodedata.normalize("NFKC", answer).casefold().strip()
    text = re.sub(
        r"^(?:the\s+answer\s+is|answer\s*:|the\s+(?:icon|symbol|pattern)\s+(?:on\s+the\s+sign\s+)?is|i\s+(?:found|see)\s+|it\s+is\s+)"
        r"(?:a\s+|an\s+|the\s+)?",
        "",
        text,
    )
    text = re.sub(r"^(?:a|an|the)\s+", "", text)
    return "".join(c for c in text if c.isalnum())


def zone(label, point, radius):
    return {"label": label, "xy_m": list(point[:2]), "radius_m": radius}


def make_rule(
    family,
    *,
    zones=(),
    answers=(),
    references=None,
    target_prim=None,
    qualified=False,
    anomalies=(),
    route_zones=(),
):
    rule = {
        "version": VERSION,
        "family": family,
        "qualified": qualified,
        "zones": list(zones),
        "decision_cap": BUDGET,
        "early_failure": "fallen",
        "tilt_degrees": TILT_DEG,
        "tilt_duration_s": TILT_SECONDS,
    }
    if family == "qa":
        rule.update(
            accepted_answers=list(dict.fromkeys(answers)),
            description="Passes if the submitted answer matches the ground-truth answer or an accepted synonym; reaching a specific location or taking a photo is not required.",
        )
    elif family == "order":
        rule.update(
            description="Enter the three target circles in order without stopping. Passing a later waypoint early does not advance progress, and you may revisit it in order."
        )
    elif family == "search":
        rule.update(
            target_prim=target_prim,
            initial_target_pixels=0,
            min_visible_pixels=1,
            description="Target is not visible in the initial frame. Enter the target circle around the object while viewing it in the first-person frame to pass.",
        )
    elif family in ("path", "navigation"):
        rule.update(
            references=references,
            description="Enter the destination circle to pass. Records length, path efficiency, SPL, and trajectory deviation against reference paths without restricting detour choice.",
        )
    elif family == "inspection":
        rule.update(
            zones=[],
            route_zones=list(route_zones or zones),
            anomalies=list(anomalies),
            references=references,
            report_schema=INSPECTION_REPORT,
            single_submission=True,
            description="Report the object and abnormal state for every anomaly. Suggested patrol waypoints and visit order are not scored.",
        )
    validate_rule(rule)
    return rule


def validate_rule(rule):
    family, zones = rule["family"], rule["zones"]
    if type(rule.get("single_submission", False)) is not bool:
        raise ValueError("single_submission must be a boolean")
    if rule.get("single_submission") and not (
        family in {"qa", "inspection"} or (family == "search" and "front_match" in rule)
    ):
        raise ValueError("Single submission requires an answer or photo task")
    if (
        rule["version"] != VERSION
        or family not in {"search", "order", "path", "navigation", "qa", "inspection"}
        or rule["early_failure"] != "fallen"
        or rule["tilt_degrees"] != TILT_DEG
        or rule["tilt_duration_s"] != TILT_SECONDS
        or rule["decision_cap"] != BUDGET
        or type(rule["qualified"]) is not bool
        or len(zones) != {"order": 3, "qa": 0, "inspection": 0}.get(family, 1)
    ):
        raise ValueError("Invalid benchmark acceptance rule")
    for z in zones:
        if not (
            len(z["xy_m"]) == 2
            and all(isfinite(x) for x in z["xy_m"])
            and isfinite(z["radius_m"])
            and z["radius_m"] > 0
        ):
            raise ValueError("Invalid scoring zone")
    if family == "qa":
        if "open_grading" in rule and rule["open_grading"] is not None:
            g = rule["open_grading"]
            if g.get("kind") == "spatial":
                from craftbench_spatial_answers import check_spatial_answer, spatial_reference_answer

                groups = g.get("answer_groups")
                if (
                    not isinstance(groups, list)
                    or not groups
                    or not all(isinstance(group, list) and group for group in groups)
                    or not check_spatial_answer(groups, spatial_reference_answer(groups))
                ):
                    raise ValueError("Invalid spatial answer groups")
                color = g.get("color_ground_truth")
                if color is not None and (
                    not isinstance(color, dict)
                    or len(groups) != 2
                    or not rule.get("single_submission")
                    or not re.fullmatch(r"/CraftBenchExtended/[A-Za-z_]\w*", color.get("prim", ""))
                    or not all(
                        color.get(field)
                        for field in ("donor", "materials", "source_assets", "surface", "source_note")
                    )
                ):
                    raise ValueError("Spatial color answers need native material provenance")
            elif g.get("kind") == "patterns" and len(g.get("symbols", ())) == 4:
                from craftbench_open_answers import check_answer

                if not check_answer(g, ", ".join(f"{c} {s}" for c, s in g["symbols"])):
                    raise ValueError("Invalid sequence of colored shapes")
            elif not (
                g.get("kind") == "semantic"
                and g.get("accepted_answers")
                and re.fullmatch(r"[0-9]{5}", g.get("code", ""))
            ):
                raise ValueError("Invalid open question grading rule")
        elif not rule.get("accepted_answers") or not all(map(normalize_answer, rule["accepted_answers"])):
            raise ValueError("QA needs nonempty accepted answers")
    if family == "search":
        if not re.fullmatch(r"(?:/[A-Za-z_]\w*)+", rule["target_prim"]) or rule["initial_target_pixels"] != 0:
            raise ValueError("Search needs a specific, initially hidden target")
        if "tag_prim" in rule:
            if not isinstance(rule["tag_prim"], str) or not re.fullmatch(r"(?:/[A-Za-z_]\w*)+", rule["tag_prim"]):
                raise ValueError("Invalid search tag_prim")
            min_tag = rule.get("min_tag_pixels", 12)
            if type(min_tag) is not int or min_tag < 1:
                raise ValueError("Invalid search min_tag_pixels")
        if "front_match" in rule:
            from craftbench_front import validate_reference

            validate_reference(rule["front_match"], rule["target_prim"])
            if "min_visible_pixels" in rule:
                raise ValueError("Conflicting photo and automatic scoring rules")
        elif rule["min_visible_pixels"] != 1:
            raise ValueError("Invalid legacy search pixel test")
    if family in ("navigation", "path"):
        refs = rule["references"]
        if not refs or (family == "path" and len(refs) < 2):
            raise ValueError("Missing path reference branches")
        for points in refs.values():
            if len(points) < 2 or distance_to(zones[0], *points[-1][:2]) > zones[0]["radius_m"]:
                raise ValueError("Reference must reach its target zone")
    if family == "inspection":
        route = rule.get("route_zones")
        anomalies = rule.get("anomalies")
        schema = rule.get("report_schema")
        if (
            schema not in {INSPECTION_REPORT, LEGACY_INSPECTION_REPORT}
            or rule.get("single_submission") is not True
            or not isinstance(route, list)
            or len(route) < 2
            or not isinstance(anomalies, list)
            or len(anomalies) < 2
            or (schema == INSPECTION_REPORT and not 3 <= len(anomalies) <= 5)
            or not rule.get("references")
        ):
            raise ValueError("Invalid inspection submission protocol or reference layout")
        for item in route:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("label"), str)
                or len(item.get("xy_m", ())) != 2
                or not all(isfinite(v) for v in item["xy_m"])
                or not isfinite(item.get("radius_m", 0))
                or item["radius_m"] <= 0
            ):
                raise ValueError("Invalid inspection route zone")
        ids = set()
        for item in anomalies:
            if (
                not isinstance(item, dict)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.get("id", ""))
                or item["id"].casefold() in ids
                or not isinstance(item.get("prim"), str)
                or not item["prim"].startswith("/")
                or not isinstance(item.get("category"), str)
                or not normalize_answer(item["category"])
                or len(item.get("xy_m", ())) != 2
                or not all(isfinite(v) for v in item["xy_m"])
                or not isfinite(item.get("radius_m", 0))
                or item["radius_m"] <= 0
            ):
                raise ValueError("Invalid inspection anomaly")
            aliases = item.get("aliases", [])
            min_pixels = item.get("min_visible_pixels", INSPECTION_MIN_PIXELS)
            if (
                not isinstance(aliases, list)
                or not all(isinstance(alias, str) and normalize_answer(alias) for alias in aliases)
                or type(min_pixels) is not int
                or min_pixels < 1
            ):
                raise ValueError("Invalid inspection visibility or category aliases")
            if schema == INSPECTION_REPORT:
                for field in ("object", "state"):
                    value, field_aliases = item.get(field), item.get(f"{field}_aliases", [])
                    if (
                        not isinstance(value, str)
                        or not normalize_answer(value)
                        or not isinstance(field_aliases, list)
                        or not all(isinstance(alias, str) and normalize_answer(alias) for alias in field_aliases)
                    ):
                        raise ValueError(f"Invalid inspection {field} or aliases")
            ids.add(item["id"].casefold())
        for points in rule["references"].values():
            if len(points) < 2:
                raise ValueError("Inspection reference needs at least two points")


def distance_to(z, x, y):
    return hypot(x - z["xy_m"][0], y - z["xy_m"][1])


def order_credit(visits, zones):
    """Score the accepted prefix, including progress before a fall or timeout."""
    if not zones or len(visits) > len(zones) or any(
        hit["label"] != target["label"] for hit, target in zip(visits, zones)
    ):
        raise ValueError("Expected an ordered prefix of the target zones")
    return {
        "order_points": len(visits),
        "order_max_points": len(zones),
        "score": len(visits) / len(zones),
    }


def instance_mask(camera, target):
    """Read the private, occlusion-aware instance buffer paired with this exact RGB frame."""
    import numpy as np

    info = camera.info[0][MASK_SENSOR] or {}
    labels = info.get("idToLabels") or {}
    if not labels or not any(str(v).startswith("/") for v in labels.values()):
        raise RuntimeError("Missing instance ID labels for first-person render")
    ids = [int(i) for i, label in labels.items() if label == target or str(label).startswith(target + "/")]
    mask = camera.output[MASK_SENSOR][0].cpu().numpy()
    if mask.shape[:2] != camera.output["rgb"].shape[1:3] or mask.size != mask.shape[0] * mask.shape[1]:
        raise RuntimeError("Expected one instance ID per RGB pixel")
    if not mask.any():
        raise RuntimeError("Empty instance render")
    return np.isin(mask.reshape(mask.shape[:2]).astype(np.uint32, copy=False), ids)


def instance_pixels(camera, target):
    return int(instance_mask(camera, target).sum())


class Judge:
    """One-way progress state. Physical contact and speed never gate success."""

    def __init__(self, rule, *, qa_protocol=OPEN_PROTOCOL):
        validate_rule(rule)
        if qa_protocol not in (OPEN_PROTOCOL, LEGACY_PROTOCOL):
            raise ValueError("Unknown open-answer protocol")
        self.qa_protocol = qa_protocol
        self.rule = rule
        self.family = rule["family"]
        self.legacy_inspection = rule.get("report_schema") == LEGACY_INSPECTION_REPORT
        self.zones = rule["route_zones"] if self.legacy_inspection else rule["zones"]
        self.answers = []
        self.submissions = []
        self.views = []
        self.anomaly_visibility = []
        self.inspection_reports = []
        self.visits = []
        self.tilt_s = 0.0
        self.failure = None
        self.passed = False

    @property
    def finished(self):
        return self.passed or self.failure is not None

    @property
    def current_zone(self):
        if self.zones:
            return self.zones[min(len(self.visits), len(self.zones) - 1)]
        return None

    def tick(self, t, x, y, gravity_z, dt):
        if self.finished:
            return
        self.tilt_s = self.tilt_s + dt if gravity_z >= -cos(radians(TILT_DEG)) else 0.0
        if self.tilt_s + 1e-9 >= TILT_SECONDS:
            self.failure = "fallen"
        elif self.family in ("order", "path", "navigation", "inspection") and len(self.visits) < len(self.zones):
            z = self.current_zone
            if distance_to(z, x, y) <= z["radius_m"] + 1e-9:
                self.visits.append({"time_s": t, "label": z["label"], "xy_m": [x, y]})
                if not self.legacy_inspection:
                    self.passed = len(self.visits) == len(self.zones)

    def view(self, t, x, y, pixels, anomaly_pixels=None):
        if self.legacy_inspection and not self.finished:
            anomaly_pixels = dict(anomaly_pixels or {})
            row = {
                "time_s": t,
                "xy_m": [x, y],
                "route_points": len(self.visits),
                "anomaly_pixels": anomaly_pixels,
            }
            row["visible"] = {
                item["id"]: anomaly_pixels.get(item["id"], 0) >= item.get("min_visible_pixels", INSPECTION_MIN_PIXELS)
                and distance_to(item, x, y) <= item["radius_m"] + 1e-9
                for item in self.rule["anomalies"]
            }
            self.anomaly_visibility.append(row)
            return
        if self.family != "search" or self.finished:
            return
        z = self.current_zone
        distance = distance_to(z, x, y)
        initial = not self.views
        record = {
            "time_s": t,
            "target_pixels": pixels,
            "distance_m": distance,
            "initial": initial,
            "in_range": distance <= z["radius_m"] + 1e-9,
        }
        self.views.append(record)
        if initial:
            if pixels != self.rule["initial_target_pixels"]:
                raise ValueError("Invalid search layout: target is visible in the initial image")
        elif "front_match" in self.rule:
            # Only an explicit submit_target_image can pass this protocol.
            record["xy_m"] = [x, y]
        elif pixels >= self.rule["min_visible_pixels"] and record["in_range"]:
            self.visits.append({"time_s": t, "label": z["label"], "xy_m": [x, y]})
            self.passed = True

    def submit_photo(self, frame_id, camera, sample):
        if self.finished or self.family != "search" or "front_match" not in self.rule or not self.views:
            raise ValueError("Not accepting search photos")
        from craftbench_front import DEFAULT_MIN_TAG_PIXELS, compare

        view = self.views[-1]
        if (
            type(frame_id) is not int
            or frame_id < 0
            or camera != f"agent_step_{frame_id+1:02d}.jpg"
            or sample[0]["pixels"] != view["target_pixels"]
            or any(
                s["frame_id"] == frame_id or s["jpeg_sha256"] == sample[0]["jpeg_sha256"]
                for s in self.submissions
            )
        ):
            raise ValueError("Invalid or duplicated submission")
        min_tag = self.rule.get("min_tag_pixels", DEFAULT_MIN_TAG_PIXELS) if self.rule.get("tag_prim") else None
        result = compare(self.rule["front_match"], *sample, min_tag_pixels=min_tag)
        self.passed = bool(not view["initial"] and view["in_range"] and result["image_ok"])
        result.update(
            frame_id=frame_id,
            camera=camera,
            time_s=view["time_s"],
            distance_m=view["distance_m"],
            in_range=view["in_range"],
            passed=self.passed,
        )
        self.submissions.append(result)
        if self.passed:
            self.visits.append(dict(time_s=view["time_s"], label=self.current_zone["label"], xy_m=view["xy_m"]))
        elif self.rule.get("single_submission"):
            self.failure = "photo_rejected"
        return result

    def answer(self, frame_id, answer):
        if self.family not in ("qa", "inspection") or self.finished:
            raise ValueError("This episode is not accepting answers")
        if self.family == "inspection":
            observations = self._inspection_observations(answer)
            partial = None if self.legacy_inspection else self._inspection_partial_score(answer)
            self.passed = observations is not None
            if self.legacy_inspection:
                route_complete = len(self.visits) == len(self.zones)
                self.passed = self.passed and route_complete
            row = {
                "frame_id": frame_id,
                "answer": answer,
                "answer_correct": observations is not None,
                "passed": self.passed,
                "observations": observations,
            }
            if partial is not None:
                row["partial_score"] = partial
            if self.legacy_inspection:
                row["route_complete"] = route_complete
            self.answers.append(row)
            self.inspection_reports.append(row)
            if not self.passed:
                self.failure = "wrong_answer"
            return row
        if "open_grading" in self.rule and self.rule["open_grading"] is not None:
            from craftbench_open_answers import check_answer

            self.passed = check_answer(self.rule["open_grading"], answer, protocol=self.qa_protocol)
        else:
            accepted = {normalize_answer(a) for a in self.rule["accepted_answers"]}
            ok = normalize_answer(answer) in accepted
            if not ok and isinstance(answer, str) and not re.search(
                r"[/|?]|(?<![a-z0-9])(?:or|unsure|uncertain|maybe|perhaps)(?![a-z0-9])",
                answer.casefold(),
            ):
                base_ans = re.sub(r"\([^()]*\)", "", answer).strip()
                if base_ans and normalize_answer(base_ans) in accepted:
                    ok = True
            self.passed = ok
        row = {"frame_id": frame_id, "answer": answer, "answer_correct": self.passed, "passed": self.passed}
        self.answers.append(row)
        if not self.passed and self.rule.get("single_submission"):
            self.failure = "wrong_answer"
        return row

    def _inspection_observations(self, answer):
        if not isinstance(answer, str):
            return None
        try:
            payload = json.loads(answer)
        except (ValueError, RecursionError):
            return None
        if not isinstance(payload, dict):
            return None
        if not self.legacy_inspection:
            return self._match_inspection_pairs(payload.get("anomalies"))
        if set(payload) != {"reports"}:
            return None
        reports = payload["reports"]
        truth = {item["id"].casefold(): item for item in self.rule["anomalies"]}
        if not isinstance(reports, list) or len(reports) != len(truth):
            return None
        seen = {station for row in self.anomaly_visibility for station, visible in row["visible"].items() if visible}
        used = set()
        observations = []
        for report in reports:
            if not isinstance(report, list) or len(report) != 2 or not all(isinstance(value, str) for value in report):
                return None
            station, category = report
            station = unicodedata.normalize("NFKC", station).strip().casefold()
            expected = truth.get(station)
            if expected is None or station in used or expected["id"] not in seen:
                return None
            accepted = [expected["category"], *expected.get("aliases", [])]
            if normalize_answer(category) not in map(normalize_answer, accepted):
                return None
            used.add(station)
            observations.append({"id": expected["id"], "category": expected["category"]})
        return observations

    @staticmethod
    def _inspection_field_matches(raw_value, item, field):
        from craftbench_open_answers import _text

        norm = normalize_answer(raw_value)
        if not norm:
            return False
        aliases = [item[field], *item.get(f"{field}_aliases", [])]
        alias_norms = [normalize_answer(alias) for alias in aliases if normalize_answer(alias)]
        if norm in alias_norms:
            return True
        text = _text(raw_value)
        if re.search(
            r"(?<![a-z0-9])(?:not\s+(?:fallen|overturned|tipped|leaking|smoking|burning|blocking|damaged|broken)|"
            r"no\s+(?:smoke|fire|leak|anomaly|damage)|normal(?:ly\s+parked)?|upright|unsure|uncertain|unknown)(?![a-z0-9])",
            text,
        ):
            return False
        stripped = re.sub(r"\([^()]*\)", "", text).strip()
        if field == "object":
            cleaned_en = re.sub(
                r"^(?:(?:(?:pile|heap|stack)\s+of|a|an|the|dark|light|bright|red|blue|green|yellow|black|white|"
                r"gr[ae]y|brown|orange|pink|purple|silver|wooden|metal|plastic|small|large|fallen|overturned|"
                r"tipped|roadside|street|wheeled|public|standing|upright)\s+)+",
                "",
                stripped,
                flags=re.IGNORECASE,
            )
            cands = {normalize_answer(stripped), normalize_answer(cleaned_en)}
            for c in list(cands):
                if c.endswith("s") and len(c) >= 4:
                    cands.add(c[:-1])
            return any(c in alias_norms for c in cands if c)
        # State field: allow descriptive phrasing containing a canonical alias (e.g. "fallen on the sidewalk", "emitting thick black smoke").
        for alias in aliases:
            an = normalize_answer(alias)
            if not an:
                continue
            if len(an) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(_text(alias))}(?![a-z0-9])", text):
                return True
        if any(s in alias_norms for s in ("smoking", "smokeiscomingout", "emittingsmoke")):
            if re.search(r"(?<![a-z0-9])(?:smoking|emitting\s+(?:\w+\s+)*smoke|smoke\s+(?:coming|rising|billowing))(?![a-z0-9])", text):
                return True
        if any(
            tag in alias_norms
            for tag in ("fallen", "fallentotheground", "fallenonitsside", "rolledoveronitsside", "fallenover", "brokenandfallenover")
        ):
            if re.search(
                r"(?<![a-z0-9])(?:fallen|overturned|tipped\s+over|lying\s+on\s+(?:the\s+|its\s+)?(?:ground|side|road|sidewalk|walkway)|collapsed)(?![a-z0-9])",
                text,
            ):
                return True
        return False

    def _parse_inspection_pairs(self, reports):
        if not isinstance(reports, list):
            return None
        pairs = []
        for report in reports:
            if isinstance(report, dict):
                report = [report.get("object"), report.get("state")]
            if not (
                isinstance(report, list)
                and len(report) == 2
                and all(isinstance(value, str) and normalize_answer(value) for value in report)
            ):
                return None
            pairs.append((report[0], report[1]))
        return pairs

    def _compatible_inspection_indices(self, pairs):
        truth = self.rule["anomalies"]
        return [
            {
                index
                for index, item in enumerate(truth)
                if self._inspection_field_matches(obj, item, "object")
                and self._inspection_field_matches(state, item, "state")
            }
            for obj, state in pairs
        ]

    def _inspection_partial_score(self, answer):
        truth = self.rule["anomalies"]
        zero = {
            "matched": 0,
            "truth_total": len(truth),
            "reported_total": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched_ids": [],
        }
        if not isinstance(answer, str):
            return zero
        try:
            payload = json.loads(answer)
        except (ValueError, RecursionError):
            return zero
        if not isinstance(payload, dict):
            return zero
        pairs = self._parse_inspection_pairs(payload.get("anomalies"))
        if pairs is None:
            return zero
        compatible = [c for c in self._compatible_inspection_indices(pairs) if c][:16]
        best = []

        def dfs(i, used, chosen):
            nonlocal best
            if len(chosen) + (len(compatible) - i) <= len(best):
                return
            if i == len(compatible):
                if len(chosen) > len(best):
                    best = list(chosen)
                return
            for idx in compatible[i]:
                if idx not in used:
                    used.add(idx)
                    chosen.append(idx)
                    dfs(i + 1, used, chosen)
                    chosen.pop()
                    used.remove(idx)
            dfs(i + 1, used, chosen)

        dfs(0, set(), [])
        matched = len(best)
        prec = matched / len(pairs) if pairs else 0.0
        rec = matched / len(truth) if truth else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "matched": matched,
            "truth_total": len(truth),
            "reported_total": len(pairs),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "matched_ids": [truth[idx]["id"] for idx in sorted(best)],
        }

    def _match_inspection_pairs(self, reports):
        truth = self.rule["anomalies"]
        pairs = self._parse_inspection_pairs(reports)
        if pairs is None or len(pairs) != len(truth):
            return None
        compatible = self._compatible_inspection_indices(pairs)
        for order in permutations(range(len(truth))):
            if all(index in matches for index, matches in zip(order, compatible)):
                return [{field: truth[index][field] for field in ("id", "object", "state")} for index in order]
        return None

    def reject_invalid_submission(self, record):
        """Account for a single attempt rejected by the frame or argument checks."""
        if self.finished or not self.rule.get("single_submission") or record.get("invalid") is not True:
            raise ValueError("This task cannot consume an invalid submission")
        if self.family in ("qa", "inspection"):
            self.answers.append({**record, "passed": False, "answer_correct": False})
            if self.family == "inspection":
                self.inspection_reports.append(self.answers[-1])
            self.failure = "wrong_answer"
        else:
            self.submissions.append({**record, "passed": False})
            self.failure = "photo_rejected"

    def report(self, xy):
        out = {"version": VERSION, "family": self.family, "visits": self.visits}
        if self.rule.get("single_submission"):
            out["single_submission"] = True
        if self.family == "order":
            out.update(order_credit(self.visits, self.zones))
        elif self.family in ("path", "navigation"):
            out["path_comparison"] = compare_paths(xy, self.rule["references"], self.passed)
        elif self.family == "qa":
            out["answers"] = self.answers
            out["first_answer_correct"] = self.answers[0]["answer_correct"] if self.answers else None
            if "open_grading" in self.rule and self.rule["open_grading"] is not None:
                out["qa_protocol"] = self.qa_protocol
        elif self.family == "search":
            out["frames"] = self.views
            if "front_match" in self.rule:
                from craftbench_front import PROTOCOL

                out.update(
                    search_protocol=PROTOCOL,
                    submissions=self.submissions,
                    first_submission_passed=(self.submissions[0]["passed"] if self.submissions else None),
                )
        elif self.family == "inspection":
            out["inspection_reports"] = self.inspection_reports
            if self.legacy_inspection:
                out.update(
                    route_points=len(self.visits),
                    route_total=len(self.zones),
                    anomaly_visibility=self.anomaly_visibility,
                )
            else:
                last_partial = self.inspection_reports[-1].get("partial_score") if self.inspection_reports else None
                if last_partial is None:
                    truth_n = len(self.rule["anomalies"])
                    last_partial = {
                        "matched": 0,
                        "truth_total": truth_n,
                        "reported_total": 0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "matched_ids": [],
                    }
                out["inspection_score"] = last_partial
        return out
