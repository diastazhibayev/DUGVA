"""Offline review of persistent boundary tracks, independent of scoring data."""
from __future__ import annotations

from math import isfinite


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def edge_flags(frames, width=3840, height=2160) -> set[tuple[int, int]]:
    """Mark all observations of each qualifying track in one complete clip.

    Box coordinates and image dimensions must use the same pixel scale.
    Among at least ten observations, the light-vehicle and boundary fractions
    must each reach 80%. This warning can include genuine vehicles.
    """
    if not all(_number(d) and d > 0 for d in (width, height)):
        raise ValueError("Expected finite positive image dimensions")
    observations, light, boundary = {}, {}, {}
    previous = -1
    for frame in frames:
        fid = frame["id"]
        if type(fid) is not int or fid <= previous:
            raise ValueError("Expected increasing nonnegative frame IDs")
        previous = fid
        for p in frame["tracks"]:
            tid = p["id"]
            if tid is None:
                continue
            if type(tid) is not int or tid < 0:
                raise ValueError("Expected nonnegative integer track IDs")
            ids = observations.setdefault(tid, [])
            if ids and ids[-1] == fid:
                raise ValueError("Expected unique track IDs in each frame")
            box = p["bbox"]
            if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(map(_number, box)) \
                    or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Expected a finite positive-area xyxy box")
            x1, y1, x2, y2 = box
            ids.append(fid)
            light[tid] = light.get(tid, 0) + (p["cls"] in ("car", "van"))
            boundary[tid] = boundary.get(tid, 0) + (min(x1, y1, width-x2, height-y2) <= 1)

    return {(fid, tid) for tid, ids in observations.items()
            if len(ids) >= 10 and 5 * min(light[tid], boundary[tid]) >= 4 * len(ids)
            for fid in ids}
