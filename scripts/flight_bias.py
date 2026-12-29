"""Frozen, causal predictors and scoring of horizontal residuals in Gazebo only."""
import argparse
from collections import deque
import hashlib
import json
from math import ceil, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import yaml

from scripts.paired_flights import DEFAULT, plan

FEATURES = ["velocity_e_m_s", "velocity_n_m_s", "altitude_m", "roll_deg", "pitch_deg",
            "sin_yaw", "cos_yaw", "east_m", "north_m", "bbox_height_px"]
METHODS = ("raw", "constant", "lag", "ridge")
NOMINAL = 5.991464547107979
L2 = 0.1


def read(path):
    return json.loads(path.read_text())


def feature_stream(records):
    """Only current tracked outputs and a backward position difference. No truth inputs."""
    history = deque()
    for frame in records:
        pose = frame.get("uav")
        if not pose:
            history.clear()
            continue
        t = frame["timestamp"]
        if history and t <= history[-1][0]:
            raise ValueError("Non-increasing time")
        while history and t - history[0][0] > 0.40001:
            history.popleft()
        ve = vn = 0.
        if history:
            t0, lat0, lon0 = history[0]
            scale = 6378137. / (t - t0)
            delta_lon = pose["longitude"] - lon0
            if abs(delta_lon) > 180:
                delta_lon += -360 if delta_lon > 0 else 360
            ve = scale * radians(delta_lon) * cos(radians(lat0))
            vn = scale * radians(pose["latitude"] - lat0)
        history.append((t, pose["latitude"], pose["longitude"]))
        yaw = radians(pose["yaw"])
        for target in frame["targets"]:
            tid = target.get("tracking_id")
            if tid is None or target.get("east_m") is None:
                continue
            box = target["bbox"]
            features = [ve, vn, pose["altitude"], pose["roll"], pose["pitch"], sin(yaw),
                        cos(yaw), target["east_m"], target["north_m"], box["y2"] - box["y1"]]
            yield (frame["frame_id"], tid), features


def load_flight(folder):
    # Extract features first. Truth is used only for evaluation and fitting on development flights.
    with (folder / "targets.jsonl").open() as stream:
        features = dict(feature_stream(json.loads(line) for line in stream))
    score = read(folder / "evaluation_raw.json")
    stages = score["stage_metrics"]
    ids = stages["canonical_ids"]
    x, y, d = [], [], []
    for frame in score["samples"]:
        for name, row in frame["targets"].items():
            tid = row.get("tracking_id")
            residual = row.get("detector_pixel_px4_pose_en_m")
            if tid is None or ids.get(name) != tid or not row.get("raw_match") or residual is None:
                continue
            x.append(features[frame["frame_id"], tid])
            y.append(residual)
            d.append(row["mahalanobis_sq"])
    if len(y) != stages["stages"]["end_to_end"]["count"]:
        raise ValueError(f"Inconsistent denominator in {folder}")
    arrays = [np.asarray(a, dtype=float) for a in (x, y, d)]
    if not y:
        return np.empty((0, len(FEATURES))), np.empty((0, 2)), np.empty(0), stages["expected"]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Nonfinite data in {folder}")
    if not np.isclose(np.mean(np.sum(arrays[1]**2, axis=1)), stages["end_to_end_rmse_m"]**2):
        raise ValueError(f"Residual mismatch in {folder}")
    return (*arrays, stages["expected"])


def fit(flights):
    if not flights or any(not len(f[1]) for f in flights):
        raise ValueError("Every development flight must yield identified positions")
    x = np.vstack([f[0] for f in flights])
    y = np.vstack([f[1] for f in flights])
    w = np.concatenate([np.full(len(f[0]), 1 / (len(flights) * len(f[0]))) for f in flights])
    mean_x, mean_y = w @ x, w @ y
    scale = np.sqrt(w @ ((x - mean_x)**2))
    scale[scale < 1e-8] = 1.
    z = (x - mean_x) / scale
    coef = np.linalg.solve((z.T * w) @ z + L2 * np.eye(z.shape[1]), (z.T * w) @ (y - mean_y))
    v = x[:, :2]
    vv = w @ np.sum(v * v, axis=1)
    if vv < 1e-8:
        raise ValueError("No velocity variation for effective lag")
    return dict(mean_x=mean_x.tolist(), scale=scale.tolist(), mean_en_m=mean_y.tolist(),
                lag_s=float(w @ np.sum(v * y, axis=1) / vv), ridge=coef.tolist(),
                features=FEATURES, penalty=L2)


def predict(model, x):
    mean = np.array(model["mean_en_m"])
    z = (x - model["mean_x"]) / model["scale"]
    return dict(raw=np.zeros((len(x), 2)), constant=np.tile(mean, (len(x), 1)),
                lag=x[:, :2] * model["lag_s"], ridge=mean + z @ model["ridge"])


def metrics(errors, total):
    if not len(errors):
        return dict(mean_en_m=None, rmse_m=None, centered_rms_m=None, p95_m=None,
                    bias_mse_share=None, within_05_m=0, within_1_m=0, expected=total)
    radius = np.linalg.norm(errors, axis=1)
    mean = errors.mean(axis=0)
    mse = float(np.mean(radius**2))
    bias_sq = float(mean @ mean)
    return dict(mean_en_m=mean.tolist(), rmse_m=sqrt(mse), centered_rms_m=sqrt(max(0., mse - bias_sq)),
                p95_m=float(np.quantile(radius, .95)), bias_mse_share=bias_sq/mse if mse else None,
                within_05_m=int(sum(radius <= .5)), within_1_m=int(sum(radius <= 1)), expected=total)


def rank_threshold(scores, level):
    if not scores or not 0 < level < 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration")
    k = ceil((len(scores) + 1) * level)
    return dict(rank=k, flights=len(scores),
                threshold_sq=float(sorted(scores)[k-1]) if k <= len(scores) else None)


def calibrate(distances):
    missing = [name for name, values in distances.items() if not len(values)]
    if not distances or missing:
        return {str(q): dict(rank=None, flights=len(distances), threshold_sq=None,
                             missing=missing, status="incomplete") for q in (.8, .95)}
    maxima = [float(np.max(values)) for values in distances.values()]
    return {str(q): rank_threshold(maxima, q) for q in (.8, .95)}


def load_reports(paths):
    data = {}
    settings = None
    for path in paths:
        report = read(path / "report.json")
        current = {k: report[k] for k in ("vision", "weights_sha256", "uncertainty_sigmas")}
        if not report["complete"] or settings is not None and settings != current:
            raise ValueError(f"Study settings mismatch {path}")
        settings = current
        for row in report["datasets"]:
            name = row["label"]
            if name in data:
                raise ValueError("Duplicate flight")
            data[name] = load_flight(path / name / "ground")
    return data, settings


def fit_development(protocol, development_root=Path("runs")):
    spec = yaml.safe_load(protocol.read_text())
    flights, settings = load_reports([development_root / f"study_{seed}" for seed in spec["development"]])
    return dict(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                settings=settings, model=fit(list(flights.values())),
                development={k: metrics(f[1], f[3]) for k, f in flights.items()})


def provenance(root, seen):
    prepared = read(root / "prepared" / "prepared.json")
    if not prepared["valid"]:
        raise ValueError(f"Invalid prepared input {root}")
    result = {}
    for key in ("decoded_pixels_sha256", "telemetry_sha256"):
        digest = prepared[key]
        if len(digest) != 64 or digest in seen:
            raise ValueError(f"Missing or repeated {key} in {root}")
        seen.add(digest)
        result[key] = digest
    return result


def trajectory(positions, scenario):
    data = np.asarray(positions)
    delta = data[-1] - data[0]
    if scenario["id"] == "02" and scenario["speed_m_s"] * delta[0] <= 0:
        raise ValueError("Measured camera direction contradicts the planned pass")
    return dict(delta_e_m=float(delta[0]), delta_n_m=float(delta[1]),
                min_z_m=float(data[:, 2].min()), max_z_m=float(data[:, 2].max()))


def diagnosis(dataset, root, *, score_path=None):
    """Post hoc EN decomposition on identical successful pairs. Never used by fit or predict."""
    from dataset_generator.alignment import interpolate
    from dataset_generator.geolocation_experiment import estimated_pose
    from dataset_generator.validation import read_jsonl
    cal = read(dataset / "calibration.json")
    manifest = read(dataset / "manifest.json")
    cameras, objects = [], {}
    for record in read_jsonl(dataset / "ground_truth.jsonl"):
        camera, = [p for p in record["poses"] if p["name"].startswith("camera/")]
        cameras.append((record["timestamp"], camera["position"]))
        for p in record["poses"]:
            if p["name"].startswith("car_"):
                objects.setdefault(p["name"], []).append((record["timestamp"], p["position"]))
    aligned = read_jsonl(dataset / "synchronized_frames.jsonl")
    score = read(score_path if score_path is not None else root / "ground" / "evaluation_raw.json")
    canonical = score["stage_metrics"]["canonical_ids"]
    components, positions = [], []
    for frame, pose in zip(score["samples"], aligned, strict=True):
        if frame["frame_id"] != pose["frame_id"] or not pose["valid"]:
            raise ValueError("Unaligned pose")
        origin, _ = interpolate(cameras, pose["timestamp"], manifest["max_gap_s"])
        positions.append(origin)
        displacement = estimated_pose(pose, cal)[0] - origin
        camera_xy = displacement[:2]
        for name, row in frame["targets"].items():
            tid = row.get("tracking_id")
            if tid is None or canonical.get(name) != tid or not row.get("raw_match"):
                continue
            if "detector_pixel_px4_pose_en_m" not in row:
                continue
            oracle = np.array(row["oracle_pixel_px4_pose_en_m"])
            actual = np.array(row["detector_pixel_px4_pose_en_m"])
            position, _ = interpolate(objects[name], pose["timestamp"], manifest["max_gap_s"])
            # Hold the reference ray fixed while changing the camera height over ground z=0.
            height = (position[:2] - origin[:2]) * displacement[2] / origin[2]
            components.append([camera_xy, height, oracle - camera_xy - height, actual - oracle])
    arr = np.array(components)
    if len(arr) != score["stage_metrics"]["stages"]["end_to_end"]["count"]:
        raise ValueError("Inconsistent decomposition population")
    route = trajectory(positions, manifest["scenario"])
    if not len(arr):
        return route, {}
    return route, {name: dict(mean_en_m=v.mean(axis=0).tolist(),
                       rms_m=float(np.sqrt(np.mean(np.sum(v**2, axis=1)))))
            for name, v in zip(("camera_xy", "height", "attitude_at_px4_height", "pixel_at_px4_pose"),
                               arr.transpose(1, 0, 2), strict=True)}


def check_gate(rows, method):
    by_group = {}
    empty = []
    for group in ("pairs", "transfer"):
        subset = [row["metrics"] for name, row in rows.items() if name.startswith(group + "_")]
        if not subset or any(r["raw"]["rmse_m"] is None for r in subset):
            empty.append(group)
            by_group[group] = {"raw": None, method: None}
            continue
        by_group[group] = {m: sqrt(sum(r[m]["rmse_m"]**2 for r in subset)/len(subset))
                           for m in ("raw", method)}
    improved = not empty and all(values[method] < values["raw"] for values in by_group.values())
    failures = [k for k, row in rows.items() if k.startswith("transfer_")
                and row["metrics"]["raw"]["rmse_m"] is not None
                and row["metrics"][method]["rmse_m"] > 1.1 * row["metrics"]["raw"]["rmse_m"]]
    return dict(equal_flight_rmse_m=by_group, transfer_over_10pct=failures, undefined_groups=empty,
                passed=improved and not failures)


def verify_development(frozen, replay):
    """Reject a changed development set before reading any evaluation flight."""
    for key in ("settings", "protocol_sha256"):
        if frozen[key] != replay[key]:
            raise ValueError(f"Development {key} changed")
    if frozen["development"].keys() != replay["development"].keys():
        raise ValueError("Development flight labels changed")
    for label in ("model", *frozen["development"]):
        a, b = ((r["model"] if label == "model" else r["development"][label])
                for r in (frozen, replay))
        if a.keys() != b.keys():
            raise ValueError(f"Changed fields in {label}")
        for key, value in b.items():
            if key == "features" or value is None:
                matches = a[key] == value
            else:
                matches = (a[key] is not None and np.shape(a[key]) == np.shape(value)
                           and np.allclose(a[key], value, atol=1e-10, rtol=1e-10))
            if not matches:
                raise ValueError(f"Development replay differs in {label}.{key}")


def evaluate(frozen, protocol, root, development_root=Path("runs")):
    if frozen["protocol_sha256"] != hashlib.sha256(protocol.read_bytes()).hexdigest():
        raise ValueError("Protocol changed after fitting")
    verify_development(frozen, fit_development(protocol, development_root))
    new, sources, components, seen, stages, routes = {}, {}, {}, set(), {}, {}
    for seed in yaml.safe_load(protocol.read_text())["development"]:
        directory = development_root / f"study_{seed}"
        for item in read(directory / "report.json")["datasets"]:
            sources[item["label"]] = provenance(directory / item["label"], seen)
    for name, suite in plan(protocol):
        path = root / name
        report = read(path / "report.json")
        row, = report["datasets"]
        if (row["capture"]["seed"] != suite["seed"]
                or row["capture"]["scenario"] != suite["scenarios"][0]
                or row["capture"]["profile"] != suite["profiles"]["low"]
                or row["capture"]["frame_count"] != suite["duration_s"] * suite["profiles"]["low"]["fps"]):
            raise ValueError(f"Unexpected flight in {path}")
        flights, settings = load_reports([path])
        if settings != frozen["settings"]:
            raise ValueError("Different detector or projection profile")
        new[name], = flights.values()
        directory = path / row["label"]
        stages[name] = row["variants"]["ground"]["stages"]
        sources[name] = provenance(directory, seen)
        routes[name], components[name] = diagnosis(Path(row["dataset"]), directory)
        if not components[name]:
            continue
        mean = np.sum([v["mean_en_m"] for v in components[name].values()], axis=0)
        if not np.allclose(mean, new[name][1].mean(axis=0), atol=1e-10):
            raise ValueError("Residual components do not add up")
    thresholds = calibrate({name: f[2] for name, f in new.items() if name.startswith("calibration_")})
    limits = {"gaussian95": NOMINAL, "flight80": thresholds["0.8"]["threshold_sq"]}
    rows = {}
    for name, (x, y, d, expected) in new.items():
        corrections = predict(frozen["model"], x)
        coverage = {k: dict(covered=int(sum(d <= t)), all_located_inside=bool(max(d) <= t) if len(d) else None)
                    for k, t in limits.items() if t is not None}
        rows[name] = dict(expected=expected, located=len(y), max_d2=float(max(d)) if len(d) else None,
                          stages=stages[name], coverage=coverage,
                          metrics={k: metrics(y - v, expected) for k, v in corrections.items()})
    signs = {}
    for seed in yaml.safe_load(protocol.read_text())["pairs"]:
        east, west = [(rows[f"pairs_{seed}_{direction}"]["metrics"]["raw"]["mean_en_m"] or [None])[0]
                      for direction in ("east", "west")]
        signs[seed] = dict(east_pass_m=east, west_pass_m=west, reversed=None not in (east, west) and east*west < 0)
    return dict(flights=rows, sign_pairs=signs, reversals=sum(r["reversed"] for r in signs.values()),
                sources=sources, components=components, routes=routes,
                calibration=thresholds, cutoffs_sq=limits,
                gates={m: check_gate(rows, m) for m in METHODS[1:]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=DEFAULT)
    p.add_argument("--root", type=Path, default=Path("runs/paired"))
    p.add_argument("--development-root", type=Path, default=Path("runs"),
                   help="Parent of the original study_404, study_505, study_606 and study_707 runs")
    p.add_argument("--frozen", type=Path, default=Path("docs/results/bias_fit.json"))
    p.add_argument("--output", type=Path, default=Path("docs/results/bias_test.json"))
    p.add_argument("--fit", action="store_true", help="Fit using historical development data only")
    args = p.parse_args()
    if args.fit:
        data = fit_development(args.protocol, args.development_root)
        output = args.frozen
    else:
        data = evaluate(read(args.frozen), args.protocol, args.root, args.development_root)
        data["fit_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
        output = args.output
    with output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
