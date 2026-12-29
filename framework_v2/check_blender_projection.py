"""Reproduce Proposal Table 2 independently of the flight viewer, using NumPy."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uav_events.blender_inputs import PROFILE, VARIANTS, catalog, lines, read, require_hash


def rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [[c, -s], [s, c]]


def body_to_ned(pose):
    roll, pitch, yaw = (np.eye(3) for _ in range(3))
    roll[1:, 1:] = rotation(pose["roll"])
    pitch[::2, ::2] = rotation(-pose["pitch"])
    yaw[:2, :2] = rotation(pose["yaw"])
    return yaw @ pitch @ roll


def metres_per_degree(latitude):
    """WGS84 local longitude and latitude scale, in east/north order."""
    phi = math.radians(latitude)
    e2 = 6.69437999014e-3
    k = 6378137 * math.pi / 180
    d = math.sqrt(1 - e2 * math.sin(phi)**2)
    return np.array([k * math.cos(phi) / d, k * (1 - e2) / d**3])


def overlaps(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, hi - lo))
    union = np.prod(np.subtract(a[2:], a[:2])) + np.prod(np.subtract(b[2:], b[:2])) - intersection
    return union > 0 and intersection >= 0.25 * union


def check(clip):
    report = clip.report()
    truth = clip.source / "truth.jsonl"
    require_hash(truth, report["truth_sha256"])
    require_hash(PROFILE, report["archive_sha256"])
    archive = read(PROFILE)
    origin = archive["calibration"]["origin"]
    scale = metres_per_degree(origin["latitude"])
    intrinsics = np.array(report["camera"]["K"])
    focal = np.diag(intrinsics)[:2]
    centre = intrinsics[:2, 2]
    ids = report["stages"]["canonical_ids"]
    saved = {(i, name): [e, n] for i, name, e, n in report["errors"]}
    if len(saved) != report["usable"] or len(saved) != len(ids) * clip.count:
        raise ValueError("The comparison requires complete vehicle and frame pairs")
    vectors = defaultdict(list)
    rows = lines(clip.metrics / "targets.jsonl")
    for i, (frame, row, label) in enumerate(zip(archive["frames"], rows, lines(truth), strict=True)):
        if not all(rec["frame_id"] == i for rec in (frame, row, label)):
            raise ValueError(f"Frame mismatch at {i}")
        camera = np.array(frame["camera_enu_m"])
        attitude = np.array(frame["camera_flu_to_enu"])
        pose = row["uav"]
        estimated = body_to_ned(pose)
        base = np.array([pose["longitude"] - origin["longitude"],
                         pose["latitude"] - origin["latitude"]]) * scale
        ratio = scale / metres_per_degree(pose["latitude"])
        for name, tid in ids.items():
            point = np.array(frame["targets"][name]["ground_en_m"])
            local = attitude.T @ (np.r_[point, 0.] - camera)
            box = label["boxes"][name]
            raw, = [d for d in row["detector_boxes"] if d["category"] == "car" and overlaps(d["bbox"], box)]
            track, = [t for t in row["targets"] if t["tracking_id"] == tid and t["class"] == "car"]
            tracked = [track["bbox"][k] for k in ("x1", "y1", "x2", "y2")]
            if not overlaps(tracked, box) or track["confidence"] != raw["confidence"]:
                raise ValueError(f"Ambiguous observation for {name} at {i}")
            pixels = {"reference": -local[1:] / local[0]}
            for source, rect in (("detector", raw["bbox"]), ("tracker", tracked)):
                pixels[source] = (np.mean(np.reshape(rect, (2, 2)), axis=0) - centre) / focal
            for source, uv in pixels.items():
                # Both rays use the same image point. The recorded camera axes
                # are forward/left/up, while PX4 uses forward/right/down.
                ray = attitude @ np.r_[1., -uv]
                ned = estimated @ np.array([-uv[1], uv[0], 1.])
                reference = camera[:2] - camera[2] * ray[:2] / ray[2] - point
                px4 = base + pose["altitude"] * ned[1::-1] / ned[2] * ratio - point
                if source == "tracker":
                    np.testing.assert_allclose(px4, saved.pop((i, name)), atol=1e-7, rtol=0)
                vectors[source + "_reference"].append(reference)
                vectors[source + "_px4"].append(px4)
    if saved:
        raise ValueError("Unverified observations remain")
    result = {}
    for name, values in vectors.items():
        distance = np.linalg.norm(values, axis=1)
        result[name] = dict(count=len(values), rmse_m=float(np.sqrt(np.mean(distance**2))),
                            mean_en_m=np.mean(values, axis=0).tolist(),
                            within_half_m=int(np.sum(distance <= .5)), within_m=int(np.sum(distance <= 1)))
    return result


if __name__ == "__main__":
    clips = catalog()
    print(json.dumps({key: check(clips[key]) for key in VARIANTS}, indent=2, allow_nan=False))
