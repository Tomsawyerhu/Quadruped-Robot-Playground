"""Derive spatial answers from placed assets and accept their text descriptions."""

from __future__ import annotations

import json
from math import dist, hypot, isfinite
import re


def _answer_key(value):
    if not isinstance(value, str):
        return ""
    from craftbench_open_answers import _text

    value = _text(value)
    value = re.sub(r"^(?:the\s+answer\s+is|answer\s*:)\s*", "", value)
    value = re.sub(r"^(?:a|an|the)\s+", "", value)
    return "".join(char for char in value if char.isalnum())


def spatial_answer_groups(relations, assets, observations, reference_points=None):
    """Require unique answers with enough geometric separation to distinguish them."""
    placed = {asset["name"]: asset["ground_xyz_m"][:2] for asset in assets}
    reference_points = reference_points or {}
    if (
        len(placed) != len(assets)
        or not 1 <= len(relations) <= 3
        or placed.keys() & reference_points.keys()
        or not all(
            len(point) == 2 and all(isfinite(value) for value in point)
            for point in reference_points.values()
        )
    ):
        raise ValueError("Expected distinct spatial landmarks and valid reference points")
    coordinates = {**placed, **reference_points}
    required = set()
    groups = []
    for relation in relations:
        kind = relation["kind"]
        anchors, candidates = relation["anchors"], relation["candidates"]
        operands = [*anchors, *candidates]
        if (
            (len(candidates) != 1 if kind == "side_of" else len(candidates) < 2)
            or len(operands) != len(set(operands))
            or not set(anchors) <= coordinates.keys()
            or not set(candidates) <= placed.keys()
        ):
            raise ValueError("Spatial questions need distinct anchors and placed candidates")
        values = _relation_values(kind, anchors, candidates, coordinates)
        margin = 0.35
        if kind == "side_of":
            (side,) = values.values()
            answers = ["left" if side > 0 else "right"] if abs(side) >= margin else []
        elif kind in {"nearest", "farthest", "first", "last"}:
            ordered = sorted(values, key=values.get, reverse=kind in {"farthest", "last"})
            answers = ordered[:1] if abs(values[ordered[0]] - values[ordered[1]]) >= margin else []
        else:
            answers = [candidate for candidate, separation in values.items() if separation >= margin]
            if any(abs(separation) < margin for separation in values.values()):
                answers = []
        if answers != [relation["answer"]]:
            raise ValueError(f"Spatial relation {kind} has no unique, separated answer: {values}")
        aliases = relation["aliases"]
        if not aliases or not all(_answer_key(alias) for alias in aliases):
            raise ValueError("Spatial answer aliases must name the selected object")
        groups.append(list(dict.fromkeys(aliases)))
        required.update(f"/CraftBenchExtended/{name}" for name in operands if name in placed)
    views = {view["waypoint_index"] for view in observations if view["prim"] in required}
    if len(views) < 2 or not required <= {view["prim"] for view in observations}:
        raise ValueError("Capture the spatial anchors and candidates from separate route viewpoints")
    return groups


def spatial_color_grading(relations, assets, observations, color, reference_points=None, *, prompt=""):
    if len(relations) != 1 or relations[0]["kind"] == "side_of":
        raise ValueError("An object-and-color question needs one spatially selected object")
    groups = spatial_answer_groups(relations, assets, observations, reference_points)
    target = next(asset for asset in assets if asset["name"] == relations[0]["answer"])
    names = [color["name"], *color.get("aliases", ())]
    source_note = color.get("source_note")
    if (
        not all(_answer_key(name) for name in names)
        or not isinstance(source_note, str)
        or not source_note.strip()
        or not target.get("materials")
        or not target.get("source_assets")
    ):
        raise ValueError("The color needs a source material or texture on the selected native asset")
    if any(_answer_key(alias) in _answer_key(prompt) for alias in groups[0]):
        raise ValueError("Do not name the selected object in the question")
    groups.append(list(dict.fromkeys(names)))
    return {
        "kind": "spatial",
        "answer_groups": groups,
        "color_ground_truth": {
            "prim": f"/CraftBenchExtended/{target['name']}",
            "donor": target["donor"],
            "materials": target["materials"],
            "source_assets": target["source_assets"],
            "surface": color.get("surface", "main body"),
            "source_note": source_note,
        },
    }


def _relation_values(kind, anchors, candidates, coordinates):
    if kind in {"nearest", "farthest"}:
        if len(anchors) != 1:
            raise ValueError("Distance comparisons need one spatial anchor")
        return {name: dist(coordinates[name], coordinates[anchors[0]]) for name in candidates}
    if kind not in {"first", "last", "left", "right", "between", "side_of"} or len(anchors) != 2:
        raise ValueError("Directional comparisons need two ordered spatial anchors")
    (x, y), (end_x, end_y) = (coordinates[name] for name in anchors)
    length = hypot(end_x - x, end_y - y)
    if length < 1:
        raise ValueError("Spatial axis anchors must be separated by at least one metre")
    dx, dy = (end_x - x) / length, (end_y - y) / length
    values = {}
    for name in candidates:
        cx, cy = coordinates[name][0] - x, coordinates[name][1] - y
        along = dx * cx + dy * cy
        if kind in {"left", "right", "side_of"}:
            side = dx * cy - dy * cx
            values[name] = -side if kind == "right" else side
        elif kind == "between":
            values[name] = min(along, length - along)
        else:
            if not 0 < along < length:
                raise ValueError("Travel-order candidates must be between the axis anchors")
            values[name] = along
    return values


def spatial_reference_answer(groups):
    names = [group[0] for group in groups]
    return names[0] if len(names) == 1 else json.dumps(names, ensure_ascii=False, separators=(",", ":"))


def _strip_parens(value: str) -> str:
    return re.sub(r"\([^()]*\)", "", value).strip()


def _color_key(value):
    if not isinstance(value, str):
        return ""
    from craftbench_open_answers import _text

    cleaned = _strip_parens(_text(value))
    # Reject explicit slash/pipe hedging between two different colors (e.g. "black/white").
    if re.search(r"[/|]", cleaned):
        return ""
    cleaned = re.sub(
        r"^(?:(?:main|overall|primary|body|outer|frame|lid|cover|pole|shell)\s+)*(?:color|colour)?\s*(?:is|:)\s*",
        "",
        cleaned,
    )
    return _answer_key(cleaned)


_OBJECT_PREFIX_EN = re.compile(
    r"^(?:(?:a|an|the|dark|light|bright|red|blue|green|yellow|black|white|gr[ae]y|brown|orange|pink|purple|silver|"
    r"wooden|metal|plastic|small|large|public|standing|upright|folding|wheeled|ring|ring-shaped|roadside|street|outdoor)\s+)+",
    re.IGNORECASE,
)


def _match_spatial_slot(value, aliases, *, is_color=False):
    if not isinstance(value, str) or not value.strip():
        return False
    if _answer_key(value) in aliases:
        return True
    from craftbench_open_answers import _REJECT, _text

    text = _text(value)
    if not text or _REJECT.search(text):
        return False
    if is_color:
        ck = _color_key(value)
        return bool(ck and ck in aliases)
    head = _strip_parens(text).strip("\"' ")
    if not head or re.search(r"[/|]", head):
        return False
    if _answer_key(head) in aliases:
        return True
    cleaned_en = _OBJECT_PREFIX_EN.sub("", head).strip()
    if cleaned_en and _answer_key(cleaned_en) in aliases:
        return True
    # Allow compound recycling trash bin descriptions when recycling/trash bin aliases exist.
    for base in (head, cleaned_en):
        if base and base.endswith(("trash bin", "garbage bin", "waste bin")):
            for pref in ("paper recycling ", "recyclable ", "recycling "):
                if base.startswith(pref):
                    tail = base[len(pref) :]
                    if _answer_key(tail) in aliases and any(
                        a in aliases for a in ("recyclingbin", "paperrecyclingbin", "recyclingbox")
                    ):
                        return True
    return False


def check_spatial_answer(groups, answer, *, object_and_color=False):
    if (
        not isinstance(groups, list)
        or not 1 <= len(groups) <= 3
        or not isinstance(answer, str)
        or not all(
            isinstance(group, list) and group and all(_answer_key(alias) for alias in group)
            for group in groups
        )
    ):
        return False
    accepted = [{_answer_key(alias) for alias in group} for group in groups]
    if len(groups) == 1:
        names = [answer]
    else:
        try:
            names = json.loads(answer)
        except (ValueError, RecursionError):
            names = re.split(r"\s*[,;]\s*", answer.strip()) if object_and_color else None
    if isinstance(names, list) and len(names) == len(groups):
        if object_and_color and len(groups) == 2:
            return (
                _match_spatial_slot(names[0], accepted[0], is_color=False)
                and _match_spatial_slot(names[1], accepted[1], is_color=True)
            )
        return all(
            _match_spatial_slot(name, aliases, is_color=False)
            for name, aliases in zip(names, accepted)
        )
    if object_and_color and len(groups) == 2:
        key = _answer_key(_strip_parens(answer))
        return any(
            key in {color + obj, obj + color, obj + "is" + color, obj + "coloris" + color, obj + "maincoloris" + color}
            for obj in accepted[0]
            for color in accepted[1]
        )
    return False
