"""Prediction-only, offline review flags. The input must be one complete clip.

A flag is a suggestion for inspection. It never alters detections, tracker IDs,
coordinates or the source records. Even a geometrically overlapping prediction
may be a different vehicle. Tracks receive support from the entire clip; this
module must not be used for causal inference.
"""
from __future__ import annotations

from math import isfinite

METHODS = ("temporal", "confidence_nms", "support_nms", "balanced", "cautious")
IOU = .50


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _conflicts(boxes, iou):
    """Sweep by left edge to avoid testing every pair in a crowded frame."""
    active = []
    adjacent = {}
    for x1, y1, x2, y2, tid in sorted(boxes):
        area = (x2 - x1) * (y2 - y1)
        active = [b for b in active if b[2] > x1]
        for _, top, right, bottom, other, size in active:
            height = min(y2, bottom) - max(y1, top)
            if height <= 0:
                continue
            intersection = (min(x2, right) - x1) * height
            if intersection >= iou * (size + area - intersection):
                adjacent.setdefault(tid, []).append(other)
                adjacent.setdefault(other, []).append(tid)
        active.append((x1, y1, x2, y2, tid, area))
    return adjacent


def track_flags(frames, method="balanced"):
    """Return {(frame_id, track_id): 'duplicate' or 'unconfirmed'}.

    Only uses id, bbox, confidence. Untracked observations are left untouched,
    since they have no stable key. No map location or category exclusions.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown review method: {method}")
    groups = []
    counts, confidence = {}, {}
    previous = -1
    for row in frames:
        fid = row["id"]
        if type(fid) is not int or fid <= previous:
            raise ValueError("Expected increasing nonnegative frame IDs")
        previous = fid
        boxes, scores = [], {}
        for p in row["tracks"]:
            tid = p["id"]
            if tid is None:
                continue
            if type(tid) is not int or tid < 0 or tid in scores:
                raise ValueError("Expected unique nonnegative track IDs in each frame")
            score = p["confidence"]
            if not _number(score) or not 0 <= score <= 1:
                raise ValueError("Expected finite confidence from zero to one")
            box = p["bbox"]
            if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(map(_number, box)) \
                    or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Expected a finite positive-area xyxy box")
            boxes.append((*box, tid))
            scores[tid] = score
            counts[tid] = counts.get(tid, 0) + 1
            confidence[tid] = confidence.get(tid, 0.) + score
        groups.append((fid, boxes, scores))

    flags = {}
    for fid, boxes, scores in groups:
        if method in ("temporal", "balanced", "cautious"):
            for tid in scores:
                if counts[tid] <= 2 and confidence[tid] < .5 * counts[tid]:
                    flags[fid, tid] = "unconfirmed"
        if method == "temporal":
            continue
        graph = _conflicts(boxes, .7 if method == "confidence_nms" else IOU)
        if method == "confidence_nms":
            order = sorted(graph, key=lambda t: (-scores[t], t))
        else:
            order = sorted(graph, key=lambda t: (-counts[t], -confidence[t], t))
        for tid in order:
            if (fid, tid) in flags:
                continue
            for other in graph[tid]:
                # A tie in support is ambiguous even with a confidence margin.
                if method == "balanced" and counts[tid] < 2 * counts[other]:
                    continue
                if method == "cautious" and counts[tid] < 5 * counts[other]:
                    continue
                flags.setdefault((fid, other), "duplicate")
    return flags
