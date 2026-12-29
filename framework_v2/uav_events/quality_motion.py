"""Offline, local-metre track filters for AGI-Coop (10 frames per second).

One call is one recording. Never merge IDs, synthesize a missing position or
look across a gap. Consumers should keep the original observations available.
"""
from __future__ import annotations

from collections import defaultdict
from math import dist, isfinite


LOOKAHEAD_FRAMES = {"raw": 0, "ema": 0, "mean5": 2, "robust": 4}
# 50 m/s at 10 Hz. A step this large is a possible ID break at the junction.
MAX_STEP_M = 5.0


def _median(a, b, c):
    return max(min(a, b), min(max(a, b), c))


def _estimate(points, i, radius):
    """Estimate the intercept of a locally linear path from symmetric chords.

    An isolated bad centre cannot dominate two neighbouring chords. Reject
    outliers relative to their consensus and downweight distant chords on
    curved paths. No phase shift for steady linear motion.
    """
    centre = points[i]
    if radius == 0:
        return centre
    midpoints = []
    for k in range(1, radius + 1):
        x1, y1 = points[i-k]
        x2, y2 = points[i+k]
        midpoints.append(((x1+x2)*0.5, (y1+y2)*0.5))
    if radius == 1:
        # One chord cannot identify which of three observations is the outlier.
        # Limit its influence rather than assuming the centre must be wrong.
        w = 2 / (1 + (dist(centre, midpoints[0])/0.20)**2)
        return ((centre[0]+w*midpoints[0][0])/(1+w),
                (centre[1]+w*midpoints[0][1])/(1+w))
    a, b = midpoints[:2]
    pivot = (_median(centre[0], a[0], b[0]), _median(centre[1], a[1], b[1]))
    # Soft weights with 0.20 m scale. Far from the consensus, influence
    # decays instead of pulling the whole neighbourhood towards a spike.
    x = y = total = 0.0
    for j, point in enumerate([centre, *midpoints]):
        w = (1 if j == 0 else 2) / (1 + (dist(point, pivot)/0.20)**2)
        x += point[0]*w
        y += point[1]*w
        total += w
    return x/total, y/total


def _filter(segment, method):
    if method == "raw":
        return segment
    if method == "ema":
        previous = segment[0]
        out = []
        for x, y in segment:
            previous = ((x + previous[0])*0.5, (y + previous[1])*0.5)
            out.append(previous)
        return out
    if method == "mean5":
        out = []
        for i in range(len(segment)):
            radius = min(2, i, len(segment)-1-i)
            window = segment[i-radius:i+radius+1]
            out.append(tuple(sum(axis)/len(window) for axis in zip(*window)))
        return out
    return [_estimate(segment, i, min(4, i, len(segment)-1-i)) for i in range(len(segment))]


def smooth_track(rows, method="robust"):
    """Filter ordered (frame, x_m, y_m) triples for one track. Missing pairs yield None."""
    if method not in LOOKAHEAD_FRAMES:
        raise ValueError("Unknown motion filter")
    out, segment = [], []
    previous_frame = -1
    for frame, x, y in rows:
        if type(frame) is not int or frame <= previous_frame:
            raise ValueError("Need strictly increasing non-negative frame numbers")
        missing = x is None and y is None
        if not missing and not all(type(a) in (int, float) and isfinite(a) for a in (x, y)):
            raise ValueError("Need finite metre coordinates or a missing pair")
        if segment and (missing or frame != previous_frame + 1 or dist(segment[-1], (x, y)) > MAX_STEP_M):
            out.extend(_filter(segment, method))
            segment = []
        if missing:
            out.append(None)
        else:
            segment.append((x, y))
        previous_frame = frame
    if segment:
        out.extend(_filter(segment, method))
    return out


def smooth_tracks(rows, method="robust"):
    """One recording of (frame, track ID, x_m, y_m) rows, keyed by (frame, ID)."""
    if method not in LOOKAHEAD_FRAMES:
        raise ValueError("Unknown motion filter")
    tracks = defaultdict(list)
    for frame, tid, x, y in rows:
        if type(tid) is not int or tid < 0:
            raise ValueError("Need a non-negative track ID")
        tracks[tid].append((frame, x, y))
    result = {}
    for tid, track in tracks.items():
        for row, point in zip(track, smooth_track(track, method), strict=True):
            result[row[0], tid] = point
    return result
