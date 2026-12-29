"""Apply AGI review filters unchanged to recorded 10 Hz Blender predictions.

Run python -B framework_v2/experiment_transfer.py --output framework_v2/results/quality_transfer.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import dist, hypot, sqrt
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uav_events.blender import _ground
from uav_events.blender_inputs import catalog, lines, require_hash
from uav_events.engine import map_point
from uav_events.quality_motion import smooth_tracks
from uav_events.quality_tracks import track_flags


def predict(rows, origin):
    # Input is limited to predicted image boxes, local IDs, confidence and
    # geolocated points. Neither the scene objects nor assignments enter here.
    frames, coords, labels = [], {}, {}
    for i, row in enumerate(rows):
        if row["frame_id"] != i or abs(row["timestamp"] - i/10) > 1e-8:
            raise ValueError("Unexpected timing")
        boxes = []
        for t in row["targets"]:
            tid = t["tracking_id"]
            if tid is None or (i, tid) in coords:
                raise ValueError("Expected unique, non-null simulation IDs")
            point = {k: t[k] for k in ("latitude", "longitude")}
            map_point(point, (origin["latitude"], origin["longitude"]))
            coords[i, tid] = point["map_east_m"], point["map_north_m"]
            labels[i, tid] = t["class"]
            boxes.append(dict(id=tid, confidence=t["confidence"],
                              bbox=[t["bbox"][k] for k in ("x1", "y1", "x2", "y2")]))
        frames.append(dict(id=i, tracks=boxes))
    smooth = smooth_tracks([(i, t, *xy) for (i, t), xy in coords.items()], "robust")
    return coords, smooth, track_flags(frames, "balanced"), labels


def score(clip):
    report = clip.report()  # validates per-clip source hashes
    origin, ground = _ground(clip, report)
    raw, smooth, flags, labels = predict(lines(clip.metrics / "targets.jsonl"), origin)
    require_hash(clip.source / "truth.jsonl", report["truth_sha256"])
    canonical = report["stages"]["canonical_ids"]
    truth = {}
    for fid, frame in enumerate(ground):
        if frame["frame_id"] != fid:
            raise ValueError("Inconsistent simulator clock")
        for car in canonical:
            truth[fid, car] = (frame["cars"][car][0][:2] if clip.first
                               else frame["targets"][car]["ground_en_m"])
    errors = {}
    for fid, car, east, north in report["errors"]:
        key = fid, canonical[car]
        ref = truth[fid, car]
        if key in errors or labels[key] != "car":
            raise ValueError("Incorrect saved assignment")
        errors[key] = tuple((p[0]-ref[0], p[1]-ref[1]) for p in (raw[key], smooth[key]))
        if dist(errors[key][0], (east, north)) > 1e-7:
            raise ValueError("Original residual does not agree with simulation truth")
    if len(errors) != report["usable"] or len(truth) != report["stages"]["expected"]:
        raise ValueError("Changed coverage")
    other = raw.keys() - errors.keys()
    extra_ids = {k[1] for k in other} - {k[1] for k in errors}
    return dict(errors=errors, flags=flags, labels=labels, other=other,
                expected=len(truth), extra_ids=extra_ids, sha256=clip.report_hash)


def metrics(clips):
    rows = list(clips)
    sizes = Counter()
    for row in rows:
        flags, other, errors = row["flags"], row["other"], row["errors"]
        sizes.update(dict(opportunities=row["expected"], accepted=len(errors),
                          accepted_flagged=len(errors.keys() & flags.keys()),
                          other=len(other), other_flagged=len(other & flags.keys()),
                          nonmatching_ids=len(row["extra_ids"]),
                          nonmatching_ids_fully_flagged=sum(
                              all(k in flags for k in other if k[1] == tid) for tid in row["extra_ids"]),
                          van=sum(t == "van" for t in row["labels"].values()),
                          van_flagged=sum(row["labels"][k] == "van" for k in flags)))
    result = dict(sizes)
    for idx, name in enumerate(("raw", "robust")):
        distances, steps = [], []
        for row in rows:
            for (fid, tid), pair in row["errors"].items():
                distances.append(hypot(*pair[idx]))
                prior = row["errors"].get((fid-1, tid))
                if prior is not None:
                    steps.append(dist(pair[idx], prior[idx]))
        result[name] = dict(rmse_m=sqrt(sum(x*x for x in distances)/len(distances)),
                            p95_m=float(np.quantile(distances, .95)),
                            within_half_m=sum(x <= .5 for x in distances),
                            within_1m=sum(x <= 1 for x in distances),
                            steps=len(steps), step_p95_m=float(np.quantile(steps, .95)),
                            steps_above_half_m=sum(x > .5 for x in steps))
    return result


def evaluate():
    samples = {k: score(v) for k, v in catalog().items()}
    if len(samples) != 24:
        raise ValueError("Unexpected replay catalog")
    low = samples["new_360"]
    van_ids = Counter(k[1] for k, label in low["labels"].items() if label == "van")
    return dict(
        protocol=dict(filters="Frozen robust and balanced. No parameter tuning on Blender.",
                      geometry="Original PX4 road projection in local east/north, no height adjustment.",
                      scope="Offline replay. Two renders of flight 707 and 22 clips from ten flights.",
                      errors="Frozen published matches. Consecutive step residuals use the same ID.",
                      flags="Balanced annotation only. Other = outputs outside saved usable pairs. "
                            "At 65 m some are real cars with a van label. Never equate all with false detections.",
                      van_360="All reference cars matched on every frame. No real van in the scene."),
        report_sha256={k: v["sha256"] for k, v in samples.items()},
        vans_360={str(tid): dict(observations=n, flagged=sum(k[1]==tid and low["labels"][k]=="van"
                                                           for k in low["flags"])) for tid,n in van_ids.items()},
        clips={k: metrics([v]) for k, v in samples.items()},
        sweep=metrics(v for k, v in samples.items() if not k.startswith("new_")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(evaluate(), allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf8")
    else:
        print(text)
