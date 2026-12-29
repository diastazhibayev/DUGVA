"""Measure the pole fix on archived PX4 camera poses and tracked pixels only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dataset_generator.geolocation_experiment import estimated_pose
from dataset_generator.prepare_framework import camera_sample
from scripts.historical_geometry import PATCH, ROOT, historical_bytes
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import matrix_euler
from uav_monitoring.telemetry import TelemetrySeries


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flights():
    reports = Path("docs/results")
    row = read(reports/"study_707.json")
    folder = Path("runs/study_707/transfer_707_06_attempt_001")
    targets = folder/"ground/targets.jsonl"
    yield ("transfer_707", "707", Path("datasets/transfer_707/06/attempt_001"),
           targets, row["telemetry_sha256"], row["source_sha256"][targets.as_posix()])
    for campaign, prefix in (("coverage_95", "coverage95"), ("profile_d_coverage", "profile_d")):
        for split in ("fit", "test"):
            report = read(reports/f"{prefix}_{split}.json")
            for path, versions in PATCH.items():
                if report["version"]["code"][Path(path).name] != versions["historical"]:
                    raise ValueError(f"Unexpected historical revision in {prefix}_{split}")
            for row in report["flights"]:
                key = str(row["seed"])
                yield (campaign, key, Path("datasets")/campaign/key/"02"/row["attempt"],
                       Path("runs")/campaign/key/"targets.jsonl", row["telemetry"], row["targets_sha256"])
    climb = read(reports/"climb_study.json")
    for path, versions in PATCH.items():
        if climb["plan"]["inputs_sha256_lf"][path] != versions["historical"]:
            raise ValueError(f"Unexpected historical revision in climb_study: {path}")
    for key, row in climb["flights"].items():
        scenario, attempt = row["scenario"], row["attempt"]
        folder = Path("runs/climb_study")/key/f"{key}_{scenario}_{attempt}"
        yield ("climb_study", key, Path("datasets/climb_study")/key/scenario/attempt,
               folder/"ground/targets.jsonl", row["telemetry_sha256"], row["predictions_sha256"])


def separation_deg(first, second):
    # ||R1-R2||_F = 2 sqrt(2) sin(theta/2), stable near zero.
    def rotation(pose):
        return FlatGroundGeolocator._body_to_ned(pose.roll, pose.pitch, pose.yaw)
    sine = np.linalg.norm(rotation(first)-rotation(second))/math.sqrt(8)
    return math.degrees(2*math.asin(min(float(sine), 1.)))


def inspect(campaign, key, dataset, targets, telemetry_hash, targets_hash):
    folder = targets.parents[1] if targets.parent.name == "ground" else targets.parent
    prepared = folder/"prepared"
    csv_path = prepared/"telemetry.csv"
    if sha(csv_path) != telemetry_hash or sha(targets) != targets_hash:
        raise ValueError(f"Archive differs from published report for {key}")
    cal = read(dataset/"calibration.json")
    camera, data = CameraModel.from_json(folder/"camera.json", cal["width"], cal["height"])
    if data["K"] != cal["K"]:
        raise ValueError(f"Camera differs for {key}")
    locator = FlatGroundGeolocator(camera)
    series = TelemetrySeries.from_csv(csv_path, strict=True)
    aligned = dataset/"telemetry_aligned.csv"
    with aligned.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = map(json.loads, (prepared/"frame_mapping.jsonl").read_bytes().splitlines())
    records = map(json.loads, targets.read_bytes().splitlines())
    expected = 300 if campaign == "transfer_707" else 120
    if len(rows) != expected or len(series) != expected:
        raise ValueError(f"Incomplete capture for {key}")
    peak_pitch = peak_rotation = peak_shift = 0.
    changed_angles = pixels = changed_ne = changed_wgs84 = 0
    for i, (row, frame, record) in enumerate(zip(rows, mapping, records, strict=True)):
        pts = frame["video_timestamp_s"]
        if (row["valid"] != "True" or row["pose_time_source"] != "ODOMETRY.timestamp_sample"
                or (int(row["frame_id"]), frame["frame_id"], record["frame_id"]) != (i, i, i)
                or float(row["timestamp"]) != frame["capture_sim_s"] or record["timestamp"] != pts):
            raise ValueError(f"Frame alignment differs at {key}/{i}")
        old = series.interpolate(pts, max_gap_s=0)
        numeric = {k: float(row[k]) for k in ("north_m", "east_m", "down_m", "qw", "qx", "qy", "qz")}
        new = camera_sample(pts, *estimated_pose(numeric, cal), cal["origin"])
        if record["uav"] != old.as_dict() or any(getattr(old, k) != getattr(new, k)
                                                for k in ("latitude", "longitude", "altitude")):
            raise ValueError(f"Archived pose or camera position differs at {key}/{i}")
        changed_angles += old != new
        peak_pitch = max(peak_pitch, abs(old.pitch))
        peak_rotation = max(peak_rotation, separation_deg(old, new))
        for target in record["targets"]:
            pixel = target["geolocation_pixel"]
            u, v = pixel["u"], pixel["v"]
            before = locator.locate(u, v, old)
            if (target["frame_id"] != i or target["timestamp"] != pts or pixel["anchor"] != "center"
                    or any(target[k] != getattr(before, k) for k in ("north_m", "east_m", "latitude", "longitude"))):
                raise ValueError(f"Archived projection differs at {key}/{i}")
            after = locator.locate(u, v, new)
            shift = math.hypot(after.north_m-before.north_m, after.east_m-before.east_m)
            pixels += 1
            changed_ne += shift != 0.
            changed_wgs84 += (after.latitude, after.longitude) != (before.latitude, before.longitude)
            peak_shift = max(peak_shift, shift)
    return dict(attempt=dataset.name, aligned_sha256=sha(aligned), telemetry_sha256=telemetry_hash,
                targets_sha256=targets_hash, frames=expected, changed_angles=changed_angles,
                pixels=pixels, changed_ne=changed_ne, changed_wgs84=changed_wgs84,
                max_abs_pitch_deg=peak_pitch, max_rotation_deg=peak_rotation, max_shift_m=peak_shift)


def summary(rows):
    counts = ("frames", "changed_angles", "pixels", "changed_ne", "changed_wgs84")
    maxima = ("max_abs_pitch_deg", "max_rotation_deg", "max_shift_m")
    return dict(flights=len(rows), **{k: sum(r[k] for r in rows) for k in counts},
                **{k: max(r[k] for r in rows) for k in maxima})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    revisions = {}
    for function in (matrix_euler, camera_sample):
        path = Path(function.__code__.co_filename).resolve().relative_to(ROOT).as_posix()
        versions = PATCH[path]
        # historical_bytes checks both hashes after LF normalization.
        historical_bytes(path)
        revisions[path] = {k: versions[k] for k in ("historical", "current")}
    groups = {}
    for job in flights():
        campaign, key = job[:2]
        group = groups.setdefault(campaign, {})
        if key in group:
            raise ValueError(f"Duplicate flight {key}")
        group[key] = inspect(*job)
    sizes = {"transfer_707": 1, "coverage_95": 39, "profile_d_coverage": 39, "climb_study": 32}
    if {k: len(v) for k, v in groups.items()} != sizes:
        raise ValueError("Incomplete campaign")
    totals = {k: summary(group.values()) for k, group in groups.items()}
    totals["all"] = summary([r for group in groups.values() for r in group.values()])
    report = dict(domain="simulation", post_hoc=True, geometry_sha256=revisions,
                  summary=totals, flights=groups)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
