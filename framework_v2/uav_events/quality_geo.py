"""Pointwise alternatives for calibrated AGI-Coop replay, in local map metres.

The same camera ray was intersected with two parallel road planes at h=0
and h=0.75 m along the dataset's map Z. For this geometry, the intersection
is affine in h. No per-vehicle annotations or future observations are needed.
The displacement cap is an empirical safeguard, not a confidence bound.
"""
from __future__ import annotations

from math import hypot, isfinite

MODES = ("road", "raised", "class_height", "one_metre", "capped")
UPPER_M = 0.75
MAX_SHIFT_M = 0.40


def _pair(x, y):
    if x is None and y is None:
        return None
    if not all(type(c) in (int, float) and isfinite(c) for c in (x, y)):
        raise ValueError("Expected two finite local coordinates or a missing pair")
    return x, y


def project_point(point: dict, mode: str = "raised") -> tuple[float, float] | None:
    """Return an XY estimate, preserving missing poses and the original record.

    'raised' uses a fixed 0.75 m offset. 'class_height' tests a taller centre
    for bus and truck predictions and may jump when labels change. 'capped'
    requests 1 m but bounds horizontal displacement from the original observation
    at 0.40 m, irrespective of predicted class. Without an upper ray use the
    measured road point. Coordinates apply only to the supplied parallel planes.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown geolocation profile: {mode}")
    base = _pair(point.get("x"), point.get("y"))
    if base is None or mode == "road":
        return base
    raw = point.get("upper")
    if raw is None:
        return base
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("Invalid upper projection")
    upper = _pair(*raw)
    if upper is None:
        return base
    if mode == "raised":
        return upper
    if mode == "class_height":
        if point.get("cls") not in ("bus", "truck"):
            return upper
        scale = 1.5 / UPPER_M
    else:
        scale = 1.0 / UPPER_M
    x, y = base
    dx, dy = upper[0] - x, upper[1] - y
    if mode == "capped":
        distance = hypot(dx, dy)
        if distance * scale > MAX_SHIFT_M:
            scale = MAX_SHIFT_M / distance
    return _pair(x + scale * dx, y + scale * dy)
