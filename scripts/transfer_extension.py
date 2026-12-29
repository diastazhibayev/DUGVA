"""Replay the original frozen bias predictors on all maneuver flights, without fitting."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from dataset_generator.alignment import interpolate
from dataset_generator.stages import stage_metrics
from scripts.coverage_campaign import digest, load
from scripts.flight_bias import FEATURES, METHODS, feature_stream, metrics, predict, provenance

FIT = Path("docs/results/bias_fit.json")
PRIOR = Path("docs/results/bias_test.json")
OUTPUT = Path("docs/results/transfer_extension.json")


def change(value, raw):
    return 100 * (value / raw - 1) if raw and value is not None else None


def evaluate_flight(targets_path, score_path, model, cars):
    # Predict for every tracked position before consulting the reference matches.
    records = [json.loads(line) for line in targets_path.read_text().splitlines()]
    if [row["frame_id"] for row in records] != list(range(120)):
        raise ValueError("Missing or reordered predictions")
    features = list(feature_stream(records))
    index = {key: i for i, (key, _) in enumerate(features)}
    x = np.asarray([f for _, f in features]).reshape(-1, len(FEATURES))
    if len(index) != len(features) or not np.isfinite(x).all():
        raise ValueError("Duplicate tracked position or invalid features")
    corrections = predict(model, x)

    score = load(score_path)
    stages = stage_metrics(score["samples"])
    if (stages != score["stage_metrics"] or score["unavailable_telemetry_frames"]
            or len(score["samples"]) != 120 or stages["expected"] != 120 * len(cars)):
        raise ValueError("Inconsistent score population")
    points, selected = [], []
    for i, frame in enumerate(score["samples"]):
        if frame["frame_id"] != i or set(frame["targets"]) != set(cars):
            raise ValueError("Unexpected reference labels")
        for car, item in frame["targets"].items():
            tid = item.get("tracking_id")
            error = item.get("detector_pixel_px4_pose_en_m")
            if (tid is None or tid != stages["canonical_ids"].get(car)
                    or not item.get("raw_match") or error is None):
                continue
            e, n = error
            if not math.isclose(math.hypot(e, n), item["detector_pixel_px4_pose_error_m"], abs_tol=1e-10):
                raise ValueError("Residual disagrees with reference score")
            j = index[i, tid]
            selected.append(j)
            points.append([i, car, tid, e, n, *features[j][1]])
    counts = {k: v["count"] for k, v in stages["stages"].items()}
    if counts["end_to_end"] != len(points) or len(set(selected)) != len(points):
        raise ValueError("Wrong end-to-end population")
    errors = np.asarray([p[3:5] for p in points]).reshape(-1, 2)
    expected = stages["expected"]
    result = {k: metrics(errors - values[selected], expected) for k, values in corrections.items()}
    for values in result.values():
        values["change_pct"] = change(values["rmse_m"], result["raw"]["rmse_m"])
    return dict(expected=expected, located=len(points), missing=expected-len(points),
                counts=counts, canonical_ids=stages["canonical_ids"], metrics=result, points=points)


def motion(positions, seconds):
    xy = positions[:, :2]
    e, n = xy[-1] - xy[0]
    path = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    chord = math.hypot(e, n)
    # Distance to the straight line through the endpoints, in the horizontal plane.
    bend = float(np.abs((xy - xy[0]) @ [-n, e]).max() / chord) if chord else None
    return dict(delta_e_m=float(e), delta_n_m=float(n), horizontal_path_m=path,
                avg_speed_m_s=path/seconds, max_cross_track_m=bend,
                min_z_m=float(positions[:, 2].min()), max_z_m=float(positions[:, 2].max()))


def measure_routes(dataset, cars):
    frames = [json.loads(line) for line in (dataset/"synchronized_frames.jsonl").read_text().splitlines()]
    times = [r["timestamp"] for r in frames]
    if (len(times) != 120 or not np.allclose(np.diff(times), .1, rtol=0, atol=1e-8)
            or any(r["frame_id"] != i or not r["valid"] for i, r in enumerate(frames))):
        raise ValueError("Invalid capture timing")
    streams = {name: [] for name in ("camera", *cars)}
    with (dataset/"ground_truth.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            for pose in row["poses"]:
                name = "camera" if pose["name"].startswith("camera/") else pose["name"]
                if name in streams:
                    streams[name].append((row["timestamp"], pose["position"]))
    gap = load(dataset/"manifest.json")["max_gap_s"]
    return {name: motion(np.array([interpolate(samples, t, gap)[0] for t in times]), times[-1]-times[0])
            for name, samples in streams.items()}


def summarize(rows):
    empty = [seed for seed, r in rows.items() if not r["located"]]
    results = {}
    for method in METHODS:
        values = [row["metrics"][method] for row in rows.values()]
        rmse = None if empty else math.sqrt(fmean(v["rmse_m"]**2 for v in values))
        results[method] = dict(equal_flight_rmse_m=rmse,
                               within_05_m=sum(v["within_05_m"] for v in values),
                               within_1_m=sum(v["within_1_m"] for v in values))
    for method, result in results.items():
        result["change_pct"] = change(result["equal_flight_rmse_m"], results["raw"]["equal_flight_rmse_m"])
        result["over_10pct"] = [seed for seed, row in rows.items() if row["located"] and
                                row["metrics"][method]["rmse_m"] > 1.1 * row["metrics"]["raw"]["rmse_m"]]
    return dict(seeds=list(rows), empty=empty, metrics=results,
                **{key: sum(row[key] for row in rows.values()) for key in ("expected", "located", "missing")})


def gate(passes, others):
    decisions = {}
    for method in METHODS[1:]:
        decisions[method] = all(
            not group["empty"] and not group["metrics"][method]["over_10pct"]
            and group["metrics"][method]["equal_flight_rmse_m"] < group["metrics"]["raw"]["equal_flight_rmse_m"]
            for group in (passes, others))
    return decisions


def aggregate(rows):
    conditions = {c: summarize({s: r for s, r in rows.items() if r["condition"] == c})
                  for c in sorted({r["condition"] for r in rows.values()})}
    main = {s: r for s, r in rows.items() if r["role"] != "stress"}
    passes = summarize({s: r for s, r in main.items() if r["scenario"]["id"] == "02"})
    others = summarize({s: r for s, r in main.items() if r["scenario"]["id"] != "02"})
    extended = summarize({s: r for s, r in rows.items() if r["scenario"]["id"] != "02"})
    if (len(conditions) != 11 or any(len(c["seeds"]) != 4 for c in conditions.values())
            or len(passes["seeds"]) != 12 or len(others["seeds"]) != 28 or len(extended["seeds"]) != 32):
        raise ValueError("Incomplete maneuver design")
    return dict(conditions=conditions, passes=passes, other_main=others, other_with_stress=extended,
                main=summarize(main), passed=gate(passes, others), passed_with_stress=gate(passes, extended))


def analyze(root, work):
    from scripts.maneuver_campaign import CONFIG, study, validate_scored

    plan = load(root/"plan.json")
    prior, frozen = load(PRIOR), load(FIT)
    if (plan != study() or digest(root/"plan.json") != digest(work/"plan.json")
            or digest(FIT) != prior["fit_sha256"] or frozen["model"]["features"] != FEATURES
            or frozen["settings"] != dict(weights_sha256=plan["weights"], vision=plan["vision"],
                                          uncertainty_sigmas=plan["sigmas"])):
        raise ValueError("Protocol, detector or frozen model mismatch")
    seen = {v for pair in prior["sources"].values() for v in pair.values()}
    rows = {}
    for name, suite in plan["jobs"].items():
        dataset = validate_scored(plan, root, work, name)
        scene, = suite["scenarios"]
        if str(suite["seed"]) != name:
            raise ValueError("Unexpected seed")
        cars = ["car_01", "car_02"] if scene["id"] == "06" else ["car_01"]
        folder = work/name
        source = provenance(folder, seen)
        row = evaluate_flight(folder/"targets.jsonl", folder/"score.json", frozen["model"], cars)
        rows[name] = dict(**plan["labels"][name], scenario=scene, attempt=dataset.name, **source,
                          targets_sha256=digest(folder/"targets.jsonl"), score_sha256=digest(folder/"score.json"),
                          routes=measure_routes(dataset, cars), **row)
        print(f"Checked {len(rows)}/{len(plan['jobs'])} flights", flush=True)
    return dict(domain="simulation", plan_sha256=digest(root/"plan.json"), fit_sha256=digest(FIT),
                protocol_sha256=digest(CONFIG),
                columns=["frame_id", "car", "tracking_id", "raw_e_m", "raw_n_m", *FEATURES],
                **aggregate(rows), flights=rows)


def main():
    from scripts.maneuver_campaign import ROOT, WORK

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = analyze(args.root, args.work)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
