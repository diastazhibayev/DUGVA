"""Additional prediction-only layers on validated 10 Hz AGI review data."""
from math import hypot

from .quality_geo import project_point
from .quality_edge import edge_flags
from .quality_motion import smooth_tracks, LOOKAHEAD_FRAMES
from .quality_tracks import track_flags

LIMIT_XY_M = .25


def limited_shift(p):
    """Cap the horizontal correction along the ray before temporal filtering."""
    if not p["upper"]:
        return None
    x, y = p["x"], p["y"]
    dx, dy = p["upper"][0]-x, p["upper"][1]-y
    length = hypot(dx, dy)
    fraction = min(length, LIMIT_XY_M)/length if length else 1.
    return x+dx*fraction, y+dy*fraction


def clean_frames(frames):
    """Only pass whitelisted model outputs, never scoring fields or area membership."""
    for row in frames:
        points = []
        for t in row["targets"]:
            upper = t.get("alternative")
            points.append(dict(id=t["tracking_id"], bbox=[t["bbox"][k] for k in ("x1","y1","x2","y2")],
                               cls=t["class"], confidence=t["confidence"],
                               x=t["local_x_m"], y=t["local_y_m"],
                               upper=[upper["local_x_m"], upper["local_y_m"]] if upper else None))
        yield dict(id=row["frame_id"], tracks=points)


def enhance(frames, geometry="raised", motion="robust", mask="balanced"):
    """Annotate review copies in place. A null pose or missing upper plane breaks the series."""
    clean = list(clean_frames(frames))
    flags = track_flags(clean, mask)
    edges = edge_flags(clean)
    data, limited = [], []
    for row in clean:
        for p in row["tracks"]:
            if p["id"] is not None:
                point = project_point(p, geometry) if geometry == "road" or p["upper"] else None
                data.append((row["id"], p["id"], *(point or (None, None))))
                limited.append((row["id"], p["id"], *(limited_shift(p) or (None, None))))
    filtered = smooth_tracks(data, motion)
    capped = smooth_tracks(limited, motion)
    changed = 0
    for row in frames:
        for t in row["targets"]:
            key = row["frame_id"], t["tracking_id"]
            t.pop("review_flag", None)
            t.pop("edge_clipped", None)
            t.pop("refined", None)
            t.pop("limited", None)
            capped_point = capped.get(key)
            if capped_point is not None:
                t["limited"] = dict(local_x_m=capped_point[0], local_y_m=capped_point[1])
            if key in edges:
                t["edge_clipped"] = True
            if key in flags:
                t["review_flag"] = flags[key]
            point = filtered.get(key)
            if point is not None:
                t["refined"] = dict(local_x_m=point[0], local_y_m=point[1])
                changed += 1
    return dict(geometry=geometry, motion=motion, mask=mask, flagged=len(flags),
                edge_clipped=len(edges), refined=changed, limited_xy_m=LIMIT_XY_M,
                lookahead_frames=LOOKAHEAD_FRAMES[motion], offline=True)
