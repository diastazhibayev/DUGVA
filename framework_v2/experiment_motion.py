"""Evaluate alternative track smoothers on the same pre-matched observations.

Run python framework_v2/experiment_motion.py --split development to inspect the
development clips only. Use --split both --output <path> for the full report.
The projected track stream is filtered first, outside evaluation and without
reference IDs, map positions or a spatial crop. No new boxes are matched.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from math import dist, hypot, sqrt
from pathlib import Path

import numpy as np

from uav_events.quality_motion import LOOKAHEAD_FRAMES, MAX_STEP_M, smooth_tracks

ROOT = Path(__file__).resolve().parents[1] / "runs" / "agi_coop"
SPLITS = {"development": ("cam3_1", "cam3_2", "cam4_2"),
          "check": ("cam3_3", "cam3_4", "cam4_3", "cam4_4")}


def projections(frames, layer):
    for frame in frames:
        for track in frame["tracks"]:
            if track["id"] is None:
                continue
            xy = (track.get("x"), track.get("y")) if layer == "road" else track.get("upper")
            yield frame["id"], track["id"], *(xy or (None, None))


def read_references(path, clips):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["clip"] in clips:
                grouped[row["clip"]].append(row)
    return grouped


def measurements(rows, forecasts, layer, sources):
    """Joined rows for scoring only. Never infer motion from reference assignments."""
    for row in rows:
        if sources[int(row["frame"])] != row["source_id"]:
            raise ValueError("Reference and prediction frame keys disagree")
        moving = bool(row["speed_mps"]) and float(row["speed_mps"]) >= 2
        if not row["track_id"]:
            yield moving, None, False, None
            continue
        fid, tid = int(row["frame"]), int(row["track_id"])
        ref = float(row["ref_x"]), float(row["ref_y"])
        residuals = {}
        for method, pairs in forecasts.items():
            point = pairs.get((fid, tid))
            if point is None:
                raise ValueError("Fixed-pair evaluation requires every matched projection")
            x, y = point
            residuals[method] = (x-ref[0], y-ref[1])
        error = float(row["error_m" if layer == "road" else "error_h075_m"])
        if abs(hypot(*residuals["raw"])-error) > 1e-7:
            raise ValueError("Projected point does not match the saved observation")
        matched = row["detected"] == "1" and row["consistent"] == "True"
        if layer == "road" and int(row["strict"]) != int(matched and error <= 2):
            raise ValueError("Strict baseline mismatch")
        yield moving, (row["clip"], row["ref_id"], tid, fid), matched, residuals


def score(records, method, moving_only=False):
    # A step compares the displacement vectors over the same 100 ms interval.
    # Requiring both keys avoids counting a new track as a large location jump.
    residuals, errors, steps = {}, [], []
    eligible = hits_half = hits_one = hits_two = 0
    for moving, key, matched, values in records:
        if moving_only and not moving:
            continue
        eligible += 1
        if key is None:
            continue
        if key in residuals:
            raise ValueError("Duplicate matched pair")
        residuals[key] = values[method]
        error = hypot(*values[method])
        errors.append(error)
        if matched:
            hits_half += error <= .5
            hits_one += error <= 1
            hits_two += error <= 2
    for (clip, ref, track, fid), current in residuals.items():
        previous = residuals.get((clip, ref, track, fid-1))
        if previous is not None:
            steps.append(dist(current, previous))
    if not errors or not steps:
        raise ValueError("Expected matched vehicle observations and consecutive pairs")
    return {"eligible": eligible, "pairs": len(errors), "steps": len(steps),
            "mae_m": round(sum(errors)/len(errors), 6),
            "rmse_m": round(sqrt(sum(e*e for e in errors)/len(errors)), 6),
            "p95_m": round(float(np.quantile(errors, .95)), 6),
            "strict_half_m": hits_half, "strict_1m": hits_one, "strict_2m": hits_two,
            "step_p95_m": round(float(np.quantile(steps, .95)), 6),
            "step_rmse_m": round(sqrt(sum(e*e for e in steps)/len(steps)), 6),
            "step_gt_0_5m": sum(s > .5 for s in steps)}


def evaluate(split):
    report = {
        "protocol": {
            "clips": SPLITS if split == "both" else {split: SPLITS[split]},
            "rate_hz": 10, "lookahead_frames": LOOKAHEAD_FRAMES,
            "methods": {"ema": "Causal exponential smoothing with alpha 0.5.",
                        "mean5": "Centred moving average with symmetric truncation.",
                        "robust": "Symmetric chord midpoints, coordinatewise centre from the "
                                  "raw observation and two nearest chords, soft weights "
                                  "1 / (1 + (distance / 0.20 m)^2), two samples per chord."},
            "selection": "Prefer lower RMSE and 95th percentile displacement error on "
                         "development clips for both all and moving pairs. Freeze robust before later clips.",
            "reset": f"Missing position, frame gap, track boundary or step > {MAX_STEP_M} m. "
                     "A reset does not remove the point or exclude that step from scoring.",
            "layers": {"road": "0 m", "raised": "+0.75 m on the supplied plane"},
            "moving": "Reference speed >= 2 m/s. Used only for reporting.",
            "step": "Norm of the difference between predicted and reference displacements "
                    "in 0.1 s for identical clip, reference ID and track ID in consecutive frames.",
            "step_gt_0_5m": "Diagnostic displacement error > 0.5 m, equivalent to a velocity "
                            "error > 5 m/s at 10 Hz. Not a tracking standard.",
            "strict": "Both raw and tracked match with the assigned ID and distance within "
                      "threshold. Denominator includes missed eligible observations.",
            "scope": "Single site. Earlier work has examined all clips. Temporal check, not "
                     "an independent site. Supplied calibration used vehicle annotations.",
        },
        "sha256": {}, "results": {}
    }
    for size in (960, 1280):
        path = ROOT/f"observations_{size}.csv"
        report["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name, clips in report["protocol"]["clips"].items():
            refs = read_references(path, clips)
            for layer in ("road", "raised"):
                groups = defaultdict(list)
                for clip in clips:
                    file = ROOT/f"projected_{size}"/f"{clip}.json"
                    contents = file.read_bytes()
                    report["sha256"][file.relative_to(ROOT).as_posix()] = hashlib.sha256(contents).hexdigest()
                    frames = json.loads(contents)["frames"]
                    rows = list(projections(frames, layer))
                    predictions = {m: smooth_tracks(rows, m) for m in LOOKAHEAD_FRAMES}
                    sources = {frame["id"]: frame["source_id"] for frame in frames}
                    matched = list(measurements(refs[clip], predictions, layer, sources))
                    groups[clip].extend(matched)
                    groups[clip[:4]].extend(matched)
                for group, records in groups.items():
                    key = f"{name}/{size}/{layer}/{group}"
                    report["results"][key] = {
                        subset: {method: score(records, method, moving) for method in LOOKAHEAD_FRAMES}
                        for subset, moving in (("all", False), ("moving", True))}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "both"), default="development")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = evaluate(args.split)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Profile                         RMSE (all/moving)     Step p95 (all/moving)   success <=1m   success <=2m")
    for key, scores in data["results"].items():
        if "_" in key:
            continue
        print(key)
        for method in LOOKAHEAD_FRAMES:
            a, b = scores["all"][method], scores["moving"][method]
            print(f"  {method:10} {a['rmse_m']:22.4f} {b['rmse_m']:.4f} {a['step_p95_m']:16.4f} "
                  f"{b['step_p95_m']:.4f} {a['strict_1m']:13d} {a['strict_2m']:13d}")
