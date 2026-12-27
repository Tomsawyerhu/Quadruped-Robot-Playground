"""Compare CraftBench paths in the world XY plane without Isaac dependencies."""

from __future__ import annotations

from math import hypot, isfinite, sqrt


def _polyline(points):
    """Return horizontal length and strictly increasing arc-length fractions."""
    knots = []
    length = 0.
    for point in points:
        if (not isinstance(point, (tuple, list)) or len(point) not in (2, 3)
                or any(type(x) not in (int, float) or not isfinite(x) for x in point[:2])):
            raise ValueError(f"Expected finite world XY coordinates, got {point!r}")
        x, y = float(point[0]), float(point[1])
        if knots:
            _, px, py = knots[-1]
            length += hypot(x - px, y - py)
            if not isfinite(length):
                raise ValueError("Non-finite path length")
            if length == knots[-1][0]:
                continue
        knots.append((length, x, y))
    if not knots:
        raise ValueError("A path needs at least one sample")
    if not length:
        return 0., [knots[0], (1., x, y)]
    return length, [(s / length, x, y) for s, x, y in knots]


def _at(knots, i, t):
    t1, x1, y1 = knots[i]
    if t == t1:
        return x1, y1
    t0, x0, y0 = knots[i - 1]
    u = (t - t0) / (t1 - t0)
    return x0 + u * (x1 - x0), y0 + u * (y1 - y0)


def _deviations(actual, reference):
    """Integrate squared distance exactly across the merged polyline knots."""
    i = j = 1
    dx = actual[0][1] - reference[0][1]
    dy = actual[0][2] - reference[0][2]
    maximum = hypot(dx, dy)
    previous = integral = 0.
    while i < len(actual) and j < len(reference):
        t = min(actual[i][0], reference[j][0])
        ax, ay = _at(actual, i, t)
        bx, by = _at(reference, j, t)
        nx, ny = ax - bx, ay - by
        # The error vector interpolates linearly. Its norm peaks at an endpoint.
        integral += (t - previous) * (dx * dx + dx * nx + nx * nx + dy * dy + dy * ny + ny * ny) / 3.
        maximum = max(maximum, hypot(nx, ny))
        previous, dx, dy = t, nx, ny
        if actual[i][0] == t:
            i += 1
        if reference[j][0] == t:
            j += 1
    if not isfinite(integral):
        raise ValueError("Non-finite path deviation")
    return sqrt(integral), maximum


def compare_paths(actual_xy, references, reached):
    """Score a recorded XY or XYZ path against named references in metres.

    Compare positions at equal fractions of total travelled distance. This
    includes endpoint error on incomplete runs and ignores pauses and speed.
    The closest branch minimizes RMS deviation. SPL uses the shortest supplied
    reference, regardless of the closest branch. The length factor alone has
    no completion credit. Neither metric modifies the supplied arrival verdict.
    """
    if type(reached) is not bool or not references:
        raise ValueError("Expected a boolean arrival verdict and at least one reference")
    length, actual = _polyline(actual_xy)
    scores = {}
    for name, points in references.items():
        ref_length, reference = _polyline(points)
        if not isinstance(name, str) or not name.strip() or not ref_length:
            raise ValueError("Each reference needs a name and nonzero horizontal length")
        rms, maximum = _deviations(actual, reference)
        scores[name] = {"length_m": ref_length, "rms_deviation_m": rms, "max_deviation_m": maximum}
    shortest = min(scores, key=lambda name: (scores[name]["length_m"], name))
    closest = min(scores, key=lambda name: (scores[name]["rms_deviation_m"], name))
    minimum = scores[shortest]["length_m"]
    efficiency = minimum / max(minimum, length)
    return {
        "reached": reached,
        "actual_length_m": length,
        "references": scores,
        "shortest_reference": shortest,
        "shortest_length_m": minimum,
        "closest_reference": closest,
        "length_efficiency": efficiency,
        "spl": efficiency if reached else 0.,
    }
