"""Replay immutable predictions to fill missing tracking and EN diagnostics in published flights."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from dataset_generator.framework_benchmark import score
from scripts.coverage_campaign import digest, load
from scripts.evaluate_tracking import iou, metrics as tracking_metrics
from scripts.flight_bias import metrics as error_metrics
from scripts.flight_coverage import canonical_hash, verify_source

REPORTS = Path("docs/results")


def replay(dataset, work, profile, identity, fingerprints, *, include_oracle=False):
    prep = load(work/"prepared/prepared.json")
    meta = load(dataset/"manifest.json")
    if (not prep["valid"] or prep["frames"] != 120 or meta["frame_count"] != 120
            or meta["status"] != "complete" or meta["seed"] != identity["seed"]
            or meta["scenario"]["id"] != identity["scenario"]
            or any(prep[k] != v for k, v in fingerprints.items())
            or digest(work/"prepared/telemetry.csv") != prep["telemetry_sha256"]
            or digest(work/"prepared/video.avi") != prep["video_sha256"]):
        raise ValueError(f"Inconsistent prepared inputs for {dataset}")
    verify_source(dataset, work, prep)
    predictions = work/profile/"targets.jsonl"
    observations = []
    raw = score(dataset, work/"prepared", predictions, tracking_inputs=observations)
    stages = raw["stage_metrics"]
    if raw["unavailable_telemetry_frames"] or len(observations) != 120:
        raise ValueError(f"Incomplete scoring for {dataset}")
    tracking = tracking_metrics({i: gt for i, (gt, _) in enumerate(observations, 1)}, {},
                                [pred for _, pred in observations])
    if tracking["gt_boxes"] != stages["expected"]:
        raise ValueError("Expected every ground-truth car to be visible")
    overlap = [[list(gt), list(pred), [[float(iou(a, b)) for b in pred.values()] for a in gt.values()]]
               for gt, pred in observations]
    errors = []
    for frame in raw["samples"]:
        for name, row in frame["targets"].items():
            tid = row.get("tracking_id")
            en = row.get("detector_pixel_px4_pose_en_m")
            if tid is not None and stages["canonical_ids"].get(name) == tid and row["raw_match"] and en is not None:
                errors.append([frame["frame_id"], name, *en])
    geo = error_metrics(np.asarray([r[2:] for r in errors]), stages["expected"])
    if (len(errors) != stages["stages"]["end_to_end"]["count"]
            or (not errors and stages["end_to_end_rmse_m"] is not None)
            or (errors and not math.isclose(geo["rmse_m"], stages["end_to_end_rmse_m"], abs_tol=1e-10))):
        raise ValueError("Different end-to-end population")
    if include_oracle:
        oracle = [[frame["frame_id"], name, *row["oracle_pixel_px4_pose_en_m"]]
                  for frame in raw["samples"] for name, row in frame["targets"].items()]
        if len(oracle) != stages["expected"]:
            raise ValueError("Incomplete reference-pixel comparison")
        identity = dict(identity, oracle=oracle)
    return dict(**identity, **fingerprints, predictions_sha256=digest(predictions),
                tracking=tracking, overlap=overlap, errors=errors, geo=geo)


def analyze(development, paired, scale_root, scale_work, reports):
    sources = {name: load(reports/f"{name}.json") for name in ("bias_fit", "bias_test", "altitude_scale")}
    fit, test, scale = (sources[k] for k in ("bias_fit", "bias_test", "altitude_scale"))
    results = {}
    for key in [None, *test["flights"]]:
        folder = development if key is None else paired/key
        run = load(folder/"report.json")
        if (not run["complete"] or run["domain"] != "simulation"
                or any(run[k] != v for k, v in fit["settings"].items())
                or len(run["datasets"]) != (2 if key is None else 1)):
            raise ValueError(f"Unexpected run {folder}")
        for entry in run["datasets"]:
            info = entry["capture"]
            name = key or entry["label"]
            if name in results:
                raise ValueError(f"Repeated flight {name}")
            reference = (fit["development"][name] if key is None else test["flights"][name]["metrics"]["raw"])
            identity = dict(seed=info["seed"], scenario=info["scenario"]["id"], imgsz=960)
            row = replay(Path(entry["dataset"]), folder/entry["label"], "ground", identity, test["sources"][name])
            if (row["tracking"] != entry["variants"]["ground"]["tracking"] or row["geo"] != reference):
                raise ValueError(f"Published metrics differ on {name}")
            results[name] = row
            print("verified", name, flush=True)
    if scale["weights_sha256"] != fit["settings"]["weights_sha256"]:
        raise ValueError("Different detector checkpoint")
    for seed in ("8401", "8402"):
        base = scale_root/seed
        suite = load(base/"suite_manifest.json")
        if suite["status"] != "complete":
            raise ValueError(f"Incomplete altitude recording {seed}")
        data = scale["flights"][seed]
        hashes = dict(decoded_pixels_sha256=data["pixels_sha256"], telemetry_sha256=data["telemetry_sha256"])
        for size in (960, 1280):
            mode = f"{size}_strict"
            reference = data["results"][mode]
            identity = dict(seed=int(seed), scenario="04", imgsz=size)
            row = replay(base/suite["attempts"]["04"], scale_work/seed, mode, identity, hashes)
            if (row["tracking"] != reference["tracking"] or len(row["errors"]) != reference["end_to_end"]
                    or row["predictions_sha256"] != reference["predictions_sha256"]
                    or not math.isclose(row["geo"]["rmse_m"], reference["end_to_end_rmse_m"], abs_tol=1e-10)):
                raise ValueError(f"Altitude metrics differ on {seed} {mode}")
            results[f"{seed}_{mode}"] = row
            print("verified", seed, mode, flush=True)
    return dict(domain="simulation", trackeval=version("trackeval"), weights_sha256=scale["weights_sha256"],
                source_json_sha256={k: canonical_hash(v) for k, v in sources.items()},
                fields=dict(overlap=["visible_car_names", "tracked_car_ids", "iou_matrix"],
                            errors=["frame", "car", "east_m", "north_m"]), runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("runs/study_404"))
    parser.add_argument("--paired", type=Path, default=Path("runs/paired"))
    parser.add_argument("--scale-root", type=Path, default=Path("datasets/altitude_scale"))
    parser.add_argument("--scale-work", type=Path, default=Path("runs/altitude_scale"))
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output destination")
    result = analyze(args.development, args.paired, args.scale_root, args.scale_work, args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
