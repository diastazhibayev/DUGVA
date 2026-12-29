"""Check all AGI-Coop demo camera poses and reference joins without reading JPEGs.

Run from the repository root with the project's OpenCV and PyYAML environment:
    python scripts/agi_check_geometry.py
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agi_geometry import AGICamera


# Inclusive frame keys from the release README. The escort UAV is absent in clip 1.
CLIPS = ((32, 123), (3404, 3568), (5419, 5581), (6616, 6747))
MAX_GROUND_M = 1e-4
MAX_ROUNDTRIP_PX = 1e-3


def check(condition, message):
    if not condition:
        raise ValueError(message)


def keys(clips):
    return {f"{k:06d}" for a, b in clips for k in range(a, b + 1)}


def stats(values, limit):
    a = np.asarray(values)
    maximum = float(a.max())
    check(np.isfinite(a).all() and maximum <= limit, f"Maximum error {maximum} exceeds {limit}")
    return dict(n=len(a), max=maximum, median=float(np.median(a)), tolerance=limit)


def check_camera(cam, agent, label_keys):
    expected = keys(CLIPS if agent == 3 else CLIPS[1:])
    check(cam.agent == agent and set(cam.frames) == expected, f"Camera {agent} frame IDs")
    check(expected <= label_keys, f"Missing annotation keys for camera {agent}")
    check((cam.width, cam.height) == (3840, 2160), f"Camera {agent} image size")
    # Four corners, four edge midpoints and principal point, in native coordinates.
    grid = [(x, y) for x in (0., 1919.5, 3839.) for y in (0., 1079.5, 2159.)]
    distances, roundtrip = [], []
    classes, per_clip = Counter(), Counter()
    for key in sorted(expected):
        camera = cam.frames[key]
        ext = np.asarray(camera["extrinsic"])
        rvec = cv2.Rodrigues(ext[:3, :3])[0]
        check(cam.pose_xy(key) == cam.pose_xy(int(key)), f"Frame key conversion {key}")
        xy0 = np.array([cam.project(key, *p) for p in grid])
        hom = np.array([cam.project_homography(key, *p) for p in grid])
        distances.extend(np.linalg.norm(xy0 - hom, axis=1))
        for height in (0., .75):
            xy = xy0 if not height else np.array([cam.project(key, *p, height) for p in grid])
            z = cam.z0 + cam.gx * xy[:, 0] + cam.gy * xy[:, 1] + height
            uv, _ = cv2.projectPoints(np.column_stack((xy, z)), rvec, ext[:3, 3],
                                      cam.k, cam.distortion)
            roundtrip.extend(np.linalg.norm(uv.reshape(-1, 2) - grid, axis=1))

        visible = cam.references(key, full_only=False)
        selected = cam.references(int(key))
        check(len({p["id"] for p in visible}) == len(visible), f"Duplicate vehicle ID {key}")
        check(selected == [p for p in visible if p["full"] and p["in_area"]], f"Filter {key}")
        for p in visible:
            x1, y1, x2, y2 = p["bbox"]
            check(0 <= x1 < x2 <= cam.width and 0 <= y1 < y2 <= cam.height,
                  f"Invalid rectangle {key} {p['id']}")
            check(p["cls"] in ("Car", "Truck"), f"Unexpected class {key} {p['cls']}")
        classes.update(p["cls"] for p in selected)
        clip = next(i for i, (a, b) in enumerate(CLIPS, 1) if a <= int(key) <= b)
        per_clip[clip] += len(selected)
    return dict(frame_count=len(expected), matched_frame_keys=True,
                full_in_area_references_by_class=dict(classes),
                full_in_area_references_by_clip=dict(per_clip),
                ground_vs_undistorted_homography_m=stats(distances, MAX_GROUND_M),
                roundtrip_at_0_and_0_75_m_px=stats(roundtrip, MAX_ROUNDTRIP_PX))


def validate(root):
    label_keys = {p.stem for p in (root / "0").glob("*.yaml")}
    check(label_keys == keys(CLIPS), "Expected all 552 Ford annotation files")
    cameras = {}
    for agent in (3, 4):
        cam = AGICamera(root / f"camera_{agent}.json")
        cameras[str(agent)] = check_camera(cam, agent, label_keys)
    files = ["camera_3.json", "camera_4.json", "annotation_area.json"]
    return {
        "dataset": "AGI-Coop demo 04062026_2",
        "source": "https://doi.org/10.4231/FDXD-GR37",
        "frame_rate_hz": 10,
        "inclusive_clips": CLIPS,
        "annotation_frames": len(label_keys),
        "camera_images": sum(c["frame_count"] for c in cameras.values()),
        "checks": cameras,
        "scope": ("Numerical consistency in the supplied calibration and camera/label frame IDs. "
                  "No JPEGs, detections or geographic position errors were tested here. "
                  "The camera model, road plane and homography share calibration data."),
        "sha256": {p: sha256((root / p).read_bytes()).hexdigest() for p in files},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "pyyaml": yaml.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets/agi_coop/AGI_Coop_Demo/04062026_2")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/agi_coop/geometry_check.json")
    args = parser.parse_args()
    result = validate(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["checks"], indent=2))


if __name__ == "__main__":
    main()
