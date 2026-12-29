"""Reproduce the TU Berlin marker case study, keeping prediction separate from RTK scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/public_geolocation/tu_berlin/marker_localization_3D"
OUT = ROOT / "docs/results/public_geolocation/berlin"
W, H = 4096, 2160
FPS = 60000 / 1001
N_FRAMES = 8235
FOCAL_PX = W * 8.8 / 13.2
FRAMES = range(0, N_FRAMES, 100)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def refine(frame, marker, x, y):
    """Local colour mask inside a visual annotation. No access to drone pose or truth."""
    x0, y0 = max(x - 70, 0), max(y - 70, 0)
    b, g, r = frame[y0:y+70, x0:x+70].astype(np.int16).transpose(2, 0, 1)
    mask = {
        3: (b > 207) & (g > 204) & (b > r + 15),
        4: (r > 212) & (g > 140) & (r > b + 64),
        5: (r > 213) & (b > 148) & (r > g + 24),
        6: (g > 216) & (b > 166) & (g > r + 9),
        7: (r > 222) & (g > 220) & (b > 123),
    }[marker]
    iy, ix = np.nonzero(mask)
    if len(ix) < 1000:
        raise ValueError(f"Check visual annotation for marker {marker} at {(x, y)}")
    # Robust midpoint of the two extremities of the square, ignoring stray pixels.
    def center(a):
        return float(np.mean(np.quantile(a, [0.03, 0.97])))

    return round(x0 + center(ix), 2), round(y0 + center(iy), 2), len(ix)


def annotate(video, seeds, output):
    """Optional slow re-extraction of the sub-centres directly from the original video."""
    import cv2

    rows = defaultdict(list)
    for row in read_csv(seeds):
        rows[int(row["frame"])].append(row)
    if set(rows) != set(FRAMES):
        raise ValueError("Expected one visual review every 100 frames")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 1e-6:
        raise ValueError("Video missing or unexpected frame rate")
    observations = []
    try:
        for k in range(N_FRAMES):
            if not cap.grab():
                raise RuntimeError(f"Truncated video at {k}")
            if k not in rows:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame.shape != (H, W, 3):
                raise RuntimeError(f"Invalid frame {k}")
            if abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - k / FPS) > 0.001:
                raise ValueError(f"Unexpected video timestamp at {k}")
            for row in rows[k]:
                if row["status"] != "visible":
                    continue
                i, x, y = (int(row[f]) for f in ("marker_id", "seed_x", "seed_y"))
                u, v, area = refine(frame, i, x, y)
                observations.append(dict(frame=k, marker_id=i, u_px=u, v_px=v, mask_px=area))
        if cap.grab():
            raise ValueError("Video longer than expected")
    finally:
        cap.release()
    write_csv(output, observations)


def flight_log(path):
    rows = [r for r in read_csv(path) if r["MOV_Name"] == "pose_evaluation"]
    if len(rows) != 1381:
        raise ValueError("Unexpected number of log samples")
    times = [int(r["time(millisecond)"]) for r in rows]
    if min(np.diff(times)) <= 0 or max(np.diff(times)) > 250:
        raise ValueError("Invalid or too sparse telemetry")
    if any(float(r["gimbalRollRaw"]) != 0 for r in rows):
        raise ValueError("Adapter assumes zero roll for this nadir sequence")
    # At zero gimbal roll, a tilt from -90 to -89.9 deg is a positive 0.1 deg
    # pitch in the virtual forward-right-down frame used by the nadir camera.
    return TelemetrySeries(
        TelemetrySample(
            (t - times[0]) / 1000,
            float(r["latitude"]), float(r["longitude"]), float(r["altitude(m)"]),
            0.0, 90 + float(r["gimbalPitchRaw"]) / 10, float(r["gimbalYawRaw"]) / 10,
        )
        for r, t in zip(rows, times)
    )


def project(series, observations, offset_s, focal_scale):
    """Source image and telemetry only. Marker identity is copied, never used as input."""
    f = FOCAL_PX * focal_scale
    geo = FlatGroundGeolocator(CameraModel(W, H, f, f, W / 2, H / 2))
    for obs in observations:
        k = int(obs["frame"])
        u, v = float(obs["u_px"]), float(obs["v_px"])
        if k not in FRAMES or not (0 <= u < W and 0 <= v < H):
            raise ValueError("Invalid image observation")
        t = k / FPS + offset_s
        if t > series.last_timestamp:
            continue  # Explicitly recorded in the sensitivity report.
        pose = series.interpolate(t, max_gap_s=0.25)
        result = geo.locate(u, v, pose)
        yield dict(
            frame=k, marker_id=int(obs["marker_id"]), u_px=u, v_px=v,
            offset_s=offset_s, focal_scale=focal_scale, relative_log_s=t,
            drone_lat=pose.latitude, drone_lon=pose.longitude, altitude_m=pose.altitude,
            pitch_from_nadir_deg=pose.pitch, yaw_deg=pose.yaw,
            estimated_lat=result.latitude, estimated_lon=result.longitude,
        )


def predict(data, out):
    # Do not load reference.csv or rtk_measures in this stage.
    series = flight_log(data / "DJI_flight_log.csv")
    observations = read_csv(out / "annotations.csv")
    seeds = read_csv(out / "seeds.csv")
    keys = [(o["frame"], o["marker_id"]) for o in observations]
    if len(keys) != len(set(keys)) or keys != [
        (r["frame"], r["marker_id"]) for r in seeds if r["status"] == "visible"
    ]:
        raise ValueError("Missing, duplicate or unexpected annotations")
    direct = list(project(series, observations, 0.0, 1.0))
    if len(direct) != len(observations):
        raise ValueError("Incomplete primary prediction set")
    write_csv(out / "predictions.csv", direct)
    variants = [(0.3, 1.0), (0.6, 1.0), (0.9, 1.0), (0.0, 0.9), (0.0, 1.1)]
    write_csv(out / "sensitivity_predictions.csv", [
        p for dt, scale in variants for p in project(series, observations, dt, scale)
    ])
    files = [
        data / "DJI_flight_log.csv", out / "protocol_ru.md", out / "seeds.csv",
        out / "annotations.csv", out / "predictions.csv", out / "sensitivity_predictions.csv",
    ]
    manifest = {p.name: sha256(p) for p in files}
    (out / "prediction_hashes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def delta_ne(lat, lon, ref_lat, ref_lon):
    """North/east displacement on the reference tangent plane via WGS84 ECEF, height 0."""
    def ecef(phi, lam):
        e2 = 6.6943799901413165e-3
        n = 6378137.0 / math.sqrt(1.0 - e2 * math.sin(phi)**2)
        return np.array([n * math.cos(phi) * math.cos(lam),
                         n * math.cos(phi) * math.sin(lam),
                         n * (1 - e2) * math.sin(phi)])

    a, b, p, q = map(math.radians, (lat, lon, ref_lat, ref_lon))
    x, y, z = ecef(a, b) - ecef(p, q)
    return np.array([z * math.cos(p) - math.sin(p) * (x * math.cos(q) + y * math.sin(q)),
                     y * math.cos(q) - x * math.sin(q)])


def with_errors(predictions, refs):
    for r in predictions:
        k, i = int(r["frame"]), int(r["marker_id"])
        n, e = delta_ne(float(r["estimated_lat"]), float(r["estimated_lon"]), *refs[i])
        drone = delta_ne(float(r["drone_lat"]), float(r["drone_lon"]), *refs[i])
        yield dict(frame=k, marker_id=i, offset_s=float(r["offset_s"]),
                   focal_scale=float(r["focal_scale"]), north_error_m=n, east_error_m=e,
                   distance_m=math.hypot(n, e), drone_only_m=math.hypot(*drone))


def split(rows):
    calibration = [r for r in rows if r["frame"] < 2400 and r["marker_id"] in (3, 4)]
    test = [r for r in rows if r["frame"] >= 2400 and r["marker_id"] in (5, 6, 7)]
    return calibration, test


def fit_bias(calibration):
    if any(r["frame"] >= 2400 or r["marker_id"] not in (3, 4) for r in calibration):
        raise ValueError("Non-calibration row in fit")
    means = []
    for i in [3, 4]:
        group = [[r["north_error_m"], r["east_error_m"]] for r in calibration if r["marker_id"] == i]
        if not group:
            raise ValueError("Both calibration markers required")
        means.append(np.mean(group, axis=0))
    return np.mean(means, axis=0)


def describe(rows, field="distance_m"):
    x = np.array([r[field] for r in rows], dtype=float)
    means = {}
    for i in sorted({r["marker_id"] for r in rows}):
        values = [r[field] for r in rows if r["marker_id"] == i]
        means[str(i)] = dict(n=len(values), mean_m=float(np.mean(values)))
    return dict(
        n=len(x), frames=len({r["frame"] for r in rows}),
        marker_macro_mean_m=float(np.mean([m["mean_m"] for m in means.values()])),
        mean_m=float(x.mean()), rmse_m=float(np.sqrt(np.mean(x*x))),
        median_m=float(np.median(x)), p95_m=float(np.percentile(x, 95)),
        within_2m=int(np.sum(x <= 2)), fraction_within_2m=float(np.mean(x <= 2)),
        per_marker=means,
    )


def exploratory_speed(path, rows, out):
    """Post-hoc description by horizontal log speed, without refitting predictions."""
    log = [r for r in read_csv(path) if r["MOV_Name"] == "pose_evaluation"]
    seconds = np.array([int(r["time(millisecond)"]) for r in log])
    seconds = (seconds - seconds[0]) / 1000
    velocities = [
        [float(r[f"velocity{axis}(mps)"]) for r in log] for axis in ("X", "Y")
    ]
    by_speed = defaultdict(list)
    observations = []
    for r in rows:
        t = r["frame"] / FPS
        speed = math.hypot(*(np.interp(t, seconds, v) for v in velocities))
        group = "at_most_0.5_mps" if speed <= 0.5 else "over_0.5_mps"
        by_speed[group].append(r)
        observations.append(dict(**r, horizontal_speed_mps=speed, speed_group=group))
    write_csv(out / "exploratory_speed.csv", observations)
    return {key: describe(records) for key, records in by_speed.items()}


def score(data, out):
    lock = json.loads((out / "prediction_hashes.json").read_text(encoding="utf-8"))
    for name, expected in lock.items():
        if sha256((data if name == "DJI_flight_log.csv" else out) / name) != expected:
            raise ValueError(f"Input changed after prediction: {name}")
    preds = read_csv(out / "predictions.csv")
    variants = read_csv(out / "sensitivity_predictions.csv")
    refs = {int(r["marker_id"]): (float(r["latitude_deg"]), float(r["longitude_deg"]))
            for r in read_csv(data / "reference.csv")}
    if set(refs) != set(range(3, 8)):
        raise ValueError("Unexpected marker IDs")
    base = list(with_errors(preds, refs))
    other = list(with_errors(variants, refs))
    write_csv(out / "errors.csv", base)
    write_csv(out / "sensitivity_errors.csv", other)
    calibration, test = split(base)
    n, e = fit_bias(calibration)
    corrected = [dict(**r, corrected_north_m=r["north_error_m"] - n,
                      corrected_east_m=r["east_error_m"] - e,
                      corrected_m=math.hypot(r["north_error_m"] - n, r["east_error_m"] - e))
                 for r in test]
    write_csv(out / "held_out.csv", corrected)
    variants_by_key = defaultdict(list)
    for r in other:
        variants_by_key[r["offset_s"], r["focal_scale"]].append(r)
    sensitivity = []
    for (dt, scale), rows in variants_by_key.items():
        keys = {(r["frame"], r["marker_id"]) for r in rows}
        common = [r for r in base if (r["frame"], r["marker_id"]) in keys]
        sensitivity.append(dict(
            offset_s=dt, focal_scale=scale, omitted=len(base)-len(rows),
            variant=describe(rows), matched_primary=describe(common),
        ))
    summary = dict(
        video_frames=N_FRAMES, sampled_frames=len(FRAMES), primary=describe(base),
        baseline_drone_gps=describe(base, "drone_only_m"),
        calibration_n=len(calibration), bias_north_m=float(n), bias_east_m=float(e),
        held_out_raw=describe(test), held_out_corrected=describe(corrected, "corrected_m"),
        sensitivity=sensitivity, reference_sha256=sha256(data / "reference.csv"),
        exploratory_post_hoc_speed=exploratory_speed(data / "DJI_flight_log.csv", base, out),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key]["marker_macro_mean_m"] for key in
                      ["primary", "baseline_drone_gps", "held_out_raw", "held_out_corrected"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["annotate", "predict", "score", "replay"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.step == "annotate":
        annotate(args.data / "pose_evaluation.mp4", args.out / "seeds.csv", args.out / "annotations.csv")
    if args.step in {"predict", "replay"}:
        predict(args.data, args.out)
    if args.step in {"score", "replay"}:
        score(args.data, args.out)


if __name__ == "__main__":
    main()
