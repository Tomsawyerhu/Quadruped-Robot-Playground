"""Offline open-answer judge for QuadrupedCodeBench. No services or model calls are involved."""
from __future__ import annotations

import re
import unicodedata

OPEN_PROTOCOL = "open-v2"
LEGACY_PROTOCOL = "open-v1"


def _text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _word(expr: str) -> str:
    """Match whole ASCII words or multi-word phrases."""
    return rf"(?<![a-z0-9])(?:{expr})(?![a-z0-9])"


_REJECT = re.compile(
    r"[?]|[a-z]+n['\u2019]t\b|"
    + _word(
        r"not|no|never|none|neither|nor|without|cannot|wrong|incorrect|false|except|"
        r"either|or|maybe|perhaps|possibly|instead of|rather than|unsure|unknown|uncertain"
    )
)

# Each token has one canonical English key. Unknown extra symbols and colors count
# against the submission, even when all four reference pairs are present.
_COLORS = {
    "red": _word("red|crimson|scarlet"),
    "blue": _word("blue"),
    "green": _word("green"),
    "yellow": _word("yellow"),
    "purple": _word("purple|violet|magenta"),
}
_SHAPES = {
    "circle": _word("circle|round|disc|disk|dot|circular"),
    "triangle": _word(r"(?:equilateral )?triangle|triangular"),
    # In these sign tasks a square may also be described as a rectangle.
    "square": _word(r"square|rectangle|rectangular"),
    "star": _word(r"(?:five[ -]pointed |5[ -]pointed )?star(?:[ -]shaped)?"),
    "cross": _word(r"(?:cross|plus)(?:[ -]shaped| sign)?"),
    "diamond": _word(r"(?:diamond|rhombus)(?:[ -]shaped)?"),
}
_EXTRA = _word("white|black|grey|gray|orange|pink|brown|oval|hexagon|pentagon|heart|arrow")
_TOKENS = {**_COLORS, **_SHAPES, "other": _EXTRA}
_SYMBOL = re.compile("|".join(f"(?P<t{i}>{expr})" for i, expr in enumerate(_TOKENS.values())))
_LINK = re.compile(
    r"[\s\-:()\[\]\"']*(?:(?:solid|filled|hollow|is|in|a|an|colored|coloured|colour|color|shaped)\s*)*"
)


def _canon_token(raw: str, table: dict[str, str]) -> str | None:
    norm = _text(raw)
    for key, expr in table.items():
        if re.fullmatch(expr, norm):
            return key
    return None


def _patterns(symbols, text: str) -> bool:
    if not isinstance(symbols, (list, tuple)) or len(symbols) != 4:
        return False
    if not all(
        isinstance(s, (list, tuple)) and len(s) == 2 and all(isinstance(v, str) for v in s)
        for s in symbols
    ):
        return False
    # Describing the blue pickup sign itself should not inject a fifth color.
    text = re.sub(_word(r"blue pickup sign|blue notice board"), "", text)
    tokens = list(_SYMBOL.finditer(text))
    if len(tokens) != 8:
        return False
    keys = tuple(_TOKENS)
    for i, (color, shape) in enumerate(symbols):
        a, b = tokens[2 * i : 2 * i + 2]
        if not _LINK.fullmatch(text[a.end() : b.start()]):
            return False
        pair = (keys[a.lastindex - 1], keys[b.lastindex - 1])
        exp_color = _canon_token(color, _COLORS)
        exp_shape = _canon_token(shape, _SHAPES)
        if exp_color is None or exp_shape is None:
            return False
        expected = (exp_color, exp_shape)
        if pair != expected and pair[::-1] != expected:
            return False
    return True


def _semantic_key(raw_id) -> str | None:
    if not isinstance(raw_id, str):
        return None
    m = re.fullmatch(r"(?:qa-(\d{2})|(\d{2})-qa)", raw_id.strip().casefold())
    if not m:
        return None
    num = m.group(1) or m.group(2)
    return f"QA-{num}"


# Task-specific affirmative cues and mutually exclusive alternatives.
_SEMANTIC = {
    "QA-01": (
        _word(r"bottles?|bottle[ -]shaped"),
        _word(r"box|boxes|carton|cardboard"),
    ),
    "QA-02": (
        _word(r"right(?:[ -]hand)?"),
        _word(r"left"),
    ),
    "QA-05": (
        _word(r"right(?:[ -]hand)?"),
        _word(r"left"),
    ),
    "QA-06": (
        _word(r"(?:entrance|gate|entry|door|letter|arrow points to)\s*(?:is\s+)?a|a\s*(?:entrance|gate|entry)"),
        _word(r"[b-z]"),
    ),
    "QA-07": (
        _word(r"ice[ -]?cream"),
        _word(r"(?:snack|food|hot[ -]?dog|burger|pizza|popcorn) (?:stand|stall|kiosk|truck|cart)"),
    ),
    "QA-08": (
        _word(r"away from|facing away|opposite side|far side|back side|other side"),
        _word(r"towards?|facing (?:the )?(?:bike|bicycle) rack|near side|closest"),
    ),
    "QA-09": (
        _word(r"excavator|digger"),
        _word(r"fork[ -]?lift|lift truck"),
    ),
    "QA-10": (
        _word(r"rear|back|backside|tail"),
        _word(r"front|hood"),
    ),
    "QA-11": (
        _word(r"(?:bike|bicycle)[ -]?(?:parking )?(?:rack|stand)s?"),
        _word(r"playground|play area"),
    ),
    "QA-12": (
        _word(r"blue"),
        _word(r"yellow[ -]?(?:ring|circle|hoop)(?:ed)?"),
    ),
}


def _semantic(grading: dict, text: str, *, reviewed: bool) -> bool:
    key = _semantic_key(grading.get("id"))
    aliases = grading.get("accepted_answers")
    if key is None or key not in _SEMANTIC or not isinstance(aliases, (tuple, list)) or not aliases:
        return False
    # The caller verifies and removes the 5-digit code itself. Discard orphaned field labels.
    text = re.sub(
        _word(r"(?:(?:verification|id|sign|tag|five[ -]digit|5[ -]digit) )?(?:number|code|id)(?: is)?"),
        " ",
        text,
    )
    text = text.strip(" \t\r\n:;,.!|/\"'()[]*#-")
    if key == "QA-02":
        # Remove only a contrasting reference to the door handle's own side.
        text = re.sub(
            _word(r"(?:yellow )?(?:door )?handle (?:is )?on the (?:left|right)(?: side)?"),
            "",
            text,
        )
    good, bad = _SEMANTIC[key]
    if reviewed:
        if key == "QA-08":
            text = re.sub(
                _word(r"when facing the cabinet(?: door)?|(?:bike|bicycle) rack (?:is )?(?:located )?on the left(?: side)?"),
                "",
                text,
            )
            good += "|" + _word(r"right(?:[ -]hand)?")
            bad += "|" + _word(r"left")
        elif key == "QA-09":
            aliases = ("wheel loader", "front-end loader", "loader")
            good = _word(r"(?:wheel |front[ -]end )?loader")
            bad = _word(r"excavator|digger|fork[ -]?lift|roller|bulldozer|backhoe")
        elif key == "QA-12":
            bad += "|" + _word(r"(?:red|purple|green|black|white)[ -]?(?:ring|circle|hoop)(?:ed)?")
    if re.search(bad, text) or re.search(r"[/|]|" + _word(r"both|all of the above"), text):
        return False
    stripped = re.sub(r"^(?:the\s+)?(?:answer(?:\s+is)?|option|choice)\s*:\s*|^the\s+answer\s+is\s+", "", text)
    stripped = stripped.strip(" \t\n,.!\"'()[]")
    if any(isinstance(value, str) and stripped == _text(value) for value in aliases):
        return True
    return bool(re.search(good, text))


# Tasks where the visual object name is ambiguous; grade by verified 5-digit code only.
_CODE_ONLY_IDS = frozenset({"QA-09"})


def check_answer(grading: dict, answer: str, *, allow_rectangle: bool = True, protocol: str = OPEN_PROTOCOL) -> bool:
    """Return whether a single submitted answer satisfies its private grading spec."""
    if protocol not in (OPEN_PROTOCOL, LEGACY_PROTOCOL):
        raise ValueError("Unknown open-answer protocol")
    reviewed = protocol == OPEN_PROTOCOL
    if not isinstance(grading, dict) or not isinstance(answer, str) or not 0 < len(answer) <= 4096:
        return False
    if grading.get("kind") == "spatial":
        from craftbench_spatial_answers import check_spatial_answer
        return check_spatial_answer(
            grading.get("answer_groups"),
            answer,
            object_and_color=bool(grading.get("color_ground_truth")),
        )
    text = _text(answer)
    if not text or _REJECT.search(text):
        return False
    if grading.get("kind") == "patterns":
        if reviewed:
            for name, expr in _SHAPES.items():
                if name == "square" and not allow_rectangle and re.search(_word("rectangle|rectangular"), text):
                    return False
                text = re.sub(rf"({expr})\s*\(\s*(?:{expr})\s*\)", r"\1", text)
        if not allow_rectangle and re.search(_word("rectangle|rectangular"), text):
            return False
        return _patterns(grading.get("symbols"), text)
    if grading.get("kind") == "semantic":
        if "code" in grading:
            expected = grading["code"]
            if reviewed:
                text = re.sub(r"(?<!\d)([0-9]{5})\s*\(\s*\1\s*\)", r"\1", text)
                if any(ch.isdecimal() and not ch.isascii() for ch in text):
                    return False
            numbers = list(re.finditer(r"[0-9]+", text))
            if (
                not isinstance(expected, str)
                or not re.fullmatch(r"[0-9]{5}", expected)
                or len(numbers) != 1
                or numbers[0].group() != expected
            ):
                return False
            if _semantic_key(grading.get("id")) in _CODE_ONLY_IDS:
                return True
            pos = numbers[0]
            text = (text[: pos.start()] + " " + text[pos.end() :]).strip()
        return _semantic(grading, text, reviewed=reviewed)
    return False
