"""Versioned, model-facing controls shared by both segment runners and audit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

CURRENT_PROMPT = "explicit-v3"
MAX_FUNCTION_BYTES = 16384
MAX_DISPLAY_SIDE = 512
MAX_ZOOM_SIDE = 512
ZOOM_GRID_STEP = 0.1
MIN_ZOOM_SPAN = 0.06
MAX_ZOOM_SPAN = 0.65
MAX_FPV_VIEWS_CHOICES = (1, 2, 3, 4)
DEFAULT_MAX_FPV_VIEWS = 1


@dataclass(frozen=True)
class Options:
    display: bool = False
    reuse_functions: bool = False
    closed_loop_prompt: bool = False
    submit_guard: bool = False
    bev_map: bool = False
    hires_zoom: bool = False
    api_turn_budget: bool = False
    max_fpv_views: int | None = DEFAULT_MAX_FPV_VIEWS

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "max_fpv_views":
                if value is not None and (type(value) is not int or value not in MAX_FPV_VIEWS_CHOICES):
                    raise ValueError(
                        f"max_fpv_views must be one of {MAX_FPV_VIEWS_CHOICES} (or None for legacy runs)"
                    )
            elif type(value) is not bool:
                raise ValueError(f"Segment option {name} must be a boolean")

    @classmethod
    def legacy(cls):
        return cls(max_fpv_views=None)

    @classmethod
    def read(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a dictionary of segment options")
        allowed = set(cls.__annotations__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError("Unknown segment options: " + ", ".join(sorted(unknown)))
        defaults = cls.legacy().record()
        defaults.update(data)
        return cls(**defaults)

    def record(self):
        return asdict(self)


def text_source(source):
    """Decode one complete tool argument object. Never search inside mixed text."""
    def single(items):
        if len(items) != 1 or items[0][0] != "code":
            raise ValueError("Not a single code argument")
        return dict(items)

    if not source.lstrip().startswith("{"):
        return source
    try:
        wrapper = json.loads(source, object_pairs_hook=single)
    except (ValueError, RecursionError):
        return source  # The isolated worker reports syntax and format errors.
    code = wrapper.get("code")
    if not isinstance(code, str) or not code.strip():
        return source
    return code
