"""Metric camera replay for archived flight 707. No Blender dependency."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dataset_generator.alignment import interpolate
from uav_monitoring.synchronization import quaternion_matrix

DATA = ROOT / "datasets/transfer_707/06/attempt_001"
REFERENCE = ROOT / "docs/results/study_707.json"
CARS = ("car_01", "car_02")
# Blender camera basis in Gazebo sensor coordinates. Right, up, backwards.
BLENDER_TO_FLU = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_json(path):
    return path.read_text(encoding="utf-8")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def intrinsic(cal, width, height):
    """Raster edge coordinates, origin at top left, square pixels."""
    K = np.asarray(cal["K"], dtype=float)
    if (width <= 0 or height <= 0 or width * cal["height"] != height * cal["width"]
            or cal["distortion_model"] != "none" or K.shape != (3, 3)):
        raise ValueError("Replay requires the recorded pinhole aspect ratio")
    f = cal["width"] / (2 * np.tan(np.deg2rad(cal["hfov_deg"]) / 2))
    if not np.allclose(K, [[f, 0, cal["width"]/2], [0, f, cal["height"]/2], [0, 0, 1]],
                       atol=1e-9, rtol=0):
        raise ValueError("Expected the centred pinhole used in flight 707")
    return np.diag([width/cal["width"], height/cal["height"], 1.]) @ K


def project(world, position, rotation, K):
    local = (np.asarray(world) - position) @ rotation
    if not np.all(np.isfinite(local)) or np.any(local[..., 0] <= 0):
        raise ValueError("Invalid vertex or object behind camera")
    return K[:2, 2] - K.diagonal()[:2] * local[..., 1:] / local[..., :1]


def bounds(pixels, width, height):
    points = np.asarray(pixels)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid projection")
    lo, hi = np.maximum(points.min(0), 0), np.minimum(points.max(0), [width, height])
    if np.any(hi <= lo):
        raise ValueError("Vehicle outside the captured frame")
    return [*lo.tolist(), *hi.tolist()]


def old_geometry(folder=DATA):
    dae = ElementTree.parse(folder / "assets/car.dae")
    def array(tag, dim):
        a = dae.find(f".//{{*}}source[@id='{tag}']/{{*}}float_array")
        return np.fromstring(a.text, sep=" ").reshape(-1, dim)
    idx = np.fromstring(dae.find(".//{*}triangles/{*}p").text, dtype=int, sep=" ").reshape(-1, 3, 3)
    if not np.all(idx[:, :, 0] == idx[:, :, 2]):
        raise ValueError("Expected indexed positions and UVs from 707")
    return array("positions", 3), array("uv", 2), idx[:, :, 0]


def poses_707(folder=DATA):
    """Reconstruct actual camera and actor poses at exposure, independently of PX4."""
    ref = json.loads(read_json(REFERENCE))
    for rel in ("frame_index.csv", "ground_truth.jsonl", "assets/car.dae", "calibration.json",
                "manifest.json", "telemetry_raw.jsonl"):
        if digest(folder / rel) != ref["source_sha256"][str(DATA.relative_to(ROOT).as_posix()) + "/" + rel]:
            raise ValueError(f"Source file differs from the 707 experiment: {rel}")
    cal = json.loads(read_json(folder / "calibration.json"))
    src = json.loads(read_json(folder / "manifest.json"))
    if src["status"] != "complete" or not json.loads(read_json(folder / "validation_report.json"))["valid"]:
        raise ValueError("Invalid capture")
    rows = list(csv.DictReader(read_json(folder / "frame_index.csv").splitlines()))
    streams = {}
    for line in read_json(folder / "ground_truth.jsonl").splitlines():
        sample = json.loads(line)
        for body in sample["poses"]:
            name = body["name"]
            if name.startswith("camera/") or name in CARS:
                series = streams.setdefault(name, {"position": [], "quaternion": []})
                for key in series:
                    series[key].append((sample["timestamp"], body[key]))
    camera, = [name for name in streams if name.startswith("camera/")]
    poses = []
    gap = src["max_gap_s"]
    old = old_geometry(folder)[0]
    for i, (row, ref_frame) in enumerate(zip(rows, ref["frames"], strict=True)):
        t = float(row["capture_sim_s"])
        if int(row["frame_id"]) != i or t != ref_frame["capture_sim_s"] or ref_frame["frame_id"] != i:
            raise ValueError("Frame index or time mismatch")
        def pose(name):
            p = interpolate(streams[name]["position"], t, gap)[0]
            q = interpolate(streams[name]["quaternion"], t, gap, True)[0]
            return p, quaternion_matrix(q)
        position, R = pose(camera)
        if (not np.allclose(position, ref_frame["camera_enu_m"], atol=1e-9, rtol=0)
                or not np.allclose(R, ref_frame["camera_flu_to_enu"], atol=1e-10, rtol=0)):
            raise ValueError(f"Camera mismatch at frame {i}")
        cars = {}
        for name in CARS:
            p, r = pose(name)
            archive = ref_frame["targets"][name]
            box = bounds(project(old @ r.T + p, position, R, np.asarray(cal["K"])), 640, 360)
            if (not np.allclose(box, archive["box"], atol=1e-6, rtol=0)
                    or not np.allclose(p, [*archive["ground_en_m"], 0], atol=1e-9, rtol=0)):
                raise ValueError(f"World alignment mismatch for {name}, frame {i}")
            distance = (np.linalg.norm(p-poses[-1]["cars"][name][0]) + poses[-1]["cars"][name][2]
                        if poses else 0.)
            cars[name] = (p, r, float(distance))
        poses.append(dict(frame_id=i, capture_sim_s=t, camera=position, R=R, cars=cars))
    if len(rows) != 300 or not np.allclose(np.diff([p["capture_sim_s"] for p in poses]), .1, rtol=0, atol=1e-8):
        raise ValueError("The 707 reference requires 300 exposures at 10 Hz")
    return cal, poses
