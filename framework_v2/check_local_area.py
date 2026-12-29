"""Geometry check on Blender 707 using synthetic survey pixels and real saved tracks.

The six virtual marks come from simulator camera truth, not feature detection.
The rows model ideal registration, quantization, and a stale-calibration failure.
This is not a field test or an estimate of optical marker-tracking accuracy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from uav_events.blender_inputs import PROFILE, VARIANTS, catalog, lines, read, require_hash
from uav_events.local_area import LocalArea

CORNERS = [[-14, -5], [14, -5], [14, 5], [-14, 5]]
CHECKS = [[-7, 3], [7, -3]]
TOLERANCE_M = .2


def pixels(frame, k):
    # Forward/left/up axes. Landmarks lie on z=0 m in the simulation.
    camera = np.array(frame["camera_enu_m"])
    rotation = np.array(frame["camera_flu_to_enu"])
    ground = np.column_stack((CORNERS + CHECKS, np.zeros(6)))
    flu = (ground - camera) @ rotation
    if (flu[:, 0] <= 0).any():
        raise ValueError("Landmark behind camera")
    return k[:2, 2] - np.diag(k)[:2]*flu[:, 1:]/flu[:, :1]


def measure(clip, scenario):
    report = clip.report()
    require_hash(PROFILE, report["archive_sha256"])
    frames = read(PROFILE)["frames"]
    camera = report["camera"]
    k = np.array(camera["K"])
    setup = dict(version=1, rectified=True, anchors=CORNERS, checks=CHECKS,
                 tolerance_m=TOLERANCE_M, frames=[])
    marks = [pixels(frame, k) for frame in frames]
    for fid, points in enumerate(marks):
        if scenario == "pixel_rounding":
            points = np.rint(points)
        elif scenario == "stale_anchors":
            points = np.vstack((marks[0][:4], points[4:]))
        setup["frames"].append(dict(frame_id=fid, anchors=points[:4].tolist(), checks=points[4:].tolist()))
    mapper = LocalArea(setup, camera["width"], camera["height"], len(frames))
    if scenario == "ideal" and len(mapper.solutions) != len(frames):
        raise ValueError("Perfect survey failed")
    ids = report["stages"]["canonical_ids"]
    errors = []
    for fid, (frame, row) in enumerate(zip(frames, lines(clip.metrics/"targets.jsonl"), strict=True)):
        if row["frame_id"] != fid:
            raise ValueError("Source frame mismatch")
        ts = row["timestamp"]
        pose, status = mapper.pose(fid, ts)
        # No target locations or identities from ground truth enter the projection.
        boxes = [dict(bbox=t["bbox"], tracking_id=t["tracking_id"]) for t in row["targets"]]
        forecasts = mapper(fid, ts, pose, boxes)
        if status["status"] != "local":
            if any(p["local_x_m"] is not None for p in forecasts):
                raise ValueError("Rejected frame has a position")
            continue
        for name, tid in ids.items():
            forecast, = [t for t in forecasts if t["tracking_id"] == tid]
            xy = forecast["local_x_m"], forecast["local_y_m"]
            if None not in xy:
                errors.append(math.dist(xy, frame["targets"][name]["ground_en_m"]))
    opportunities = len(frames) * len(ids)
    rmse = float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    if scenario == "ideal":
        reference = read(HERE/"results/blender_707_projection.json")[clip.key]["tracker_reference"]
        if len(errors) != opportunities or abs(rmse-reference["rmse_m"]) > 1e-8:
            raise ValueError("Ideal homography disagrees with the calibrated reference-camera ray")
    return dict(frames=len(frames), accepted_frames=len(mapper.solutions),
                opportunities=opportunities, available_positions=len(errors),
                rmse_m_on_available=round(rmse, 8) if errors else None,
                within_half_m=sum(e <= .5 for e in errors),
                within_two_m=sum(e <= 2 for e in errors))


def main():
    clips = catalog()
    results = dict(scope="Simulation only. Survey pixels generated from camera truth. No image tracking.",
                   corners_m=CORNERS, checks_m=CHECKS, check_limit_m=TOLERANCE_M)
    for variant in VARIANTS:
        results[variant] = {s: measure(clips[variant], s)
                            for s in ["ideal", "pixel_rounding", "stale_anchors"]}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
