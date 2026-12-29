"""Compare fixed geolocation profiles without changing the archived matching.

Run from the repository root:
python -B framework_v2/experiment_geo.py --output framework_v2/results/quality_geo.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from uav_events.quality_geo import MAX_SHIFT_M, MODES, UPPER_M, project_point

ROOT = Path(__file__).resolve().parents[1] / "runs" / "agi_coop"
DEV = ("cam3_1", "cam3_2", "cam4_2")
CHECK = ("cam3_3", "cam3_4", "cam4_3", "cam4_4")


def predictions(folder, hashes):
    """Build all alternatives before opening the reference file."""
    by_key = {}
    for clip in (*DEV, *CHECK):
        file = folder / (clip + ".json")
        payload = file.read_bytes()
        hashes[folder.name + "/" + file.name] = hashlib.sha256(payload).hexdigest()
        for index, frame in enumerate(json.loads(payload)["frames"]):
            if frame["id"] != index:
                raise ValueError("Input frames must be ordered")
            for point in frame["tracks"]:
                if point["id"] is None:
                    continue
                key = clip, frame["source_id"], str(point["id"])
                if key in by_key:
                    raise ValueError(f"Repeated tracker key {key}")
                # Explicit input boundary. No use of in_area, ref_id, 3D sizes or motion labels.
                clean = {k: point.get(k) for k in ("x", "y", "upper", "cls")}
                by_key[key] = tuple(project_point(clean, mode) for mode in MODES)
    return by_key


def score_file(file, by_key, hashes):
    hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    rows = {}
    used = set()
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["clip"], r["source_id"], r["ref_id"]
            if key in rows or key[0] not in (*DEV, *CHECK):
                raise ValueError(f"Unexpected reference key {key}")
            errors = [math.inf] * len(MODES)
            matched = bool(r["track_id"])
            if matched:
                tid = *key[:2], r["track_id"]
                if tid in used:
                    raise ValueError(f"Repeated match {tid}")
                used.add(tid)
                ref = float(r["ref_x"]), float(r["ref_y"])
                errors = [math.dist(p, ref) for p in by_key[tid]]
                for k, field in enumerate(("error_m", "error_h075_m")):
                    if not math.isclose(errors[k], float(r[field]), abs_tol=1e-8, rel_tol=0):
                        raise ValueError(f"Inconsistent archived projection in {key}")
            valid = matched and r["detected"] == "1" and r["consistent"] == "True"
            if int(valid and errors[0] <= 2) != int(r["strict"]):
                raise ValueError(f"Inconsistent success in {key}")
            rows[key] = valid, errors
    return rows


def summary(samples):
    """Distances on all tracker matches, success on all reference opportunities."""
    entries = list(samples)
    if not entries:
        return {"eligible": 0, "matched": 0}
    valid, errors = zip(*entries)
    valid = np.asarray(valid, dtype=bool)
    e = np.asarray(errors, dtype=float)
    matched = np.isfinite(e[:, 0])
    if not np.all(np.isfinite(e) == matched[:, None]):
        raise ValueError("Comparison would discard matched points")
    result = dict(eligible=len(valid), matched=int(matched.sum()), identity_and_detection=int(valid.sum()))
    if not matched.any():
        return result
    base = e[matched, 0]
    for k, mode in enumerate(MODES):
        d = e[matched, k]
        result[mode] = dict(
            mean_m=float(d.mean()), rmse_m=math.sqrt(float((d*d).mean())),
            p95_m=float(np.quantile(d, .95)), max_m=float(d.max()),
            better=int((d < base).sum()), worse=int((d > base).sum()),
            strict_05m=int((valid & (e[:, k] <= .5)).sum()),
            strict_1m=int((valid & (e[:, k] <= 1)).sum()),
            strict_2m=int((valid & (e[:, k] <= 2)).sum()))
    return result


def experiment(root=ROOT):
    hashes = {}
    rows = {}
    for size in (960, 1280):
        inputs = predictions(root / f"projected_{size}", hashes)
        rows[size] = score_file(root / f"observations_{size}.csv", inputs, hashes)
    if rows[960].keys() != rows[1280].keys():
        raise ValueError("Resolution changes must preserve eligible opportunities")
    dev_ids = {rid for clip, _, rid in rows[960] if clip in DEV}
    out = {
        "protocol": {
            "development": DEV, "check": CHECK, "upper_m": UPPER_M, "max_shift_m": MAX_SHIFT_M,
            "selected_before_check": "capped",
            "post_check_review_choice": "raised",
            "selection": "Exploratory development intervals at both sizes. Nominal 1 m and 0.40 m cap selected on development data. No per-point fitting.",
            "limitations": [
                "The original experiment already used these recordings. This split checks reuse across intervals, not generalisation to a new site.",
                "Camera calibration and road fit used annotated vehicles. Excluding IDs seen in development does not remove this dependence.",
                "Archive matches, including the original annotated-area policy, are frozen. Only the projected coordinates change.",
                "Strict counts include detector match and assigned identity. Missing tracker observations never count as successes.",
                "The two cameras share traffic. The images are reused across sizes. Repeated observations of each vehicle are dependent.",
            ]},
        "sha256": hashes, "runs": {}, "paired_sizes": {}}
    for camera in ("cam3", "cam4"):
        ids = {rid for clip, _, rid in rows[960] if clip in CHECK and clip.startswith(camera)}
        out["paired_sizes"][camera] = dict(identities_on_check=len(ids),
                                           also_seen_in_development=len(ids & dev_ids))
        for size, data in rows.items():
            sub = {k: v for k, v in data.items() if k[0].startswith(camera)}
            evaluation = {k: v for k, v in sub.items() if k[0] in CHECK}
            out["runs"][f"{size}_{camera}"] = dict(
                development=summary(v for k, v in sub.items() if k[0] in DEV),
                check=summary(evaluation.values()),
                unseen_id_check=summary(v for k, v in evaluation.items() if k[2] not in dev_ids),
                by_clip={c: summary(v for k, v in sub.items() if k[0] == c)
                         for c in (*DEV, *CHECK) if c.startswith(camera)})
            both = (k for k in evaluation if rows[960][k][0] and rows[1280][k][0])
            out["paired_sizes"][camera][str(size)] = summary(evaluation[k] for k in both)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(args.root), allow_nan=False, indent=2)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
