"""Command shared by the SDK2 adapter and physical executor."""
from dataclasses import dataclass

@dataclass(frozen=True)
class VelocityAction:
    vx: float
    vy: float
    yaw_rate: float
    duration_s: float
    done: bool
