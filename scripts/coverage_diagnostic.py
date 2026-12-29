"""Post hoc error decomposition on a completed coverage study. No threshold fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

from scripts.coverage_campaign import ROOT, WORK, digest, load
from scripts.flight_bias import diagnosis, metrics
from scripts.flight_coverage import FIT, TEST, disjoint, usable_points, verify_source

OUTPUT = Path("docs/results/coverage95_diagnostic.json")


def inspect_flight(row, root, work):
    seed = str(row["seed"])
    dataset = root / seed / "02" / row["attempt"]
    folder = work / seed
    score_path = folder / "score.json"
    prep = load(folder/"prepared/prepared.json")
    if (digest(score_path) != row["score_sha256"]
            or digest(folder/"targets.jsonl") != row["targets_sha256"]
            or digest(folder/"prepared/telemetry.csv") != row["telemetry"]
            or prep["decoded_pixels_sha256"] != row["pixels"]
            or load(dataset/"manifest.json")["seed"] != row["seed"]):
        raise ValueError(f"Changed input or prediction for {seed}")
    verify_source(dataset, folder, prep)
    score = load(score_path)
    points = usable_points(score)
    if not points or points != row["points"] or max(p[1] for p in points) != row["maximum"]:
        raise ValueError(f"Scoring population differs for {seed}")
    errors = np.asarray([score["samples"][i]["targets"]["car_01"]["detector_pixel_px4_pose_en_m"]
                         for i, _, _ in points])
    _, components = diagnosis(dataset, folder, score_path=score_path)
    means = {name: c["mean_en_m"] for name, c in components.items()}
    if not np.allclose(np.sum(list(means.values()), axis=0), errors.mean(axis=0), rtol=0, atol=1e-10):
        raise ValueError(f"Residual components differ for {seed}")
    return dict(seed=row["seed"], usable=len(points), components_en_m=means,
                **metrics(errors, row["expected"]))


def summarize(rows):
    if not rows:
        return None
    def mean_en(vectors):
        return np.mean(vectors, axis=0).tolist()
    mse = math.fsum(r["rmse_m"]**2 for r in rows) / len(rows)
    bias_mse = math.fsum(sum(a*a for a in r["mean_en_m"]) for r in rows) / len(rows)
    return dict(flights=len(rows), usable=sum(r["usable"] for r in rows),
                mean_en_m=mean_en([r["mean_en_m"] for r in rows]),
                components_en_m={k: mean_en([r["components_en_m"][k] for r in rows])
                                 for k in rows[0]["components_en_m"]},
                rmse_m=math.sqrt(mse), flight_bias_rms_m=math.sqrt(bias_mse),
                centered_rms_m=math.sqrt(max(0., mse-bias_mse)),
                flight_bias_mse_share=bias_mse/mse if mse else None)


def analyze(fit_path, test_path, root, work):
    fit, test = load(fit_path), load(test_path)
    if (digest(fit_path) != test["fit_sha256"] or fit["version"] != test["version"]
            or digest(root/"plan.json") != fit["version"]["plan"]
            or fit["threshold"]["q"] != test["calibrated"]["q"]):
        raise ValueError("Incompatible published reports")
    cutoff = fit["threshold"]["q"]
    rows = fit["flights"] + test["flights"]
    disjoint(rows)
    calibration = {row["seed"] for row in fit["flights"]}
    groups = dict(calibration=[], test_covered=[], test_missed=[])
    with ThreadPoolExecutor(max_workers=4) as pool:
        details = list(pool.map(lambda r: inspect_flight(r, root, work), rows))
    for row, detail in zip(rows, details, strict=True):
        group = ("calibration" if row["seed"] in calibration else
                 "test_covered" if row["maximum"] <= cutoff else "test_missed")
        detail["group"] = group
        groups[group].append(detail)
    if len(groups["test_covered"]) != test["calibrated"]["covered_whole"]:
        raise ValueError("Coverage classification differs")
    return dict(post_hoc=True, weighting="equal per flight within group",
                fit_sha256=digest(fit_path), test_sha256=digest(test_path),
                groups={name: summarize(group) for name, group in groups.items()}, flights=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in (("fit", FIT), ("test", TEST), ("root", ROOT), ("work", WORK), ("output", OUTPUT)):
        parser.add_argument("--" + key, type=Path, default=default)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    result = analyze(args.fit, args.test, args.root, args.work)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["groups"]))
    print(next((r for r in result["flights"] if r["seed"] == 9122), None))


if __name__ == "__main__":
    main()
