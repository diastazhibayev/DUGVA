"""Explore oversized or persistently clipped light-vehicle tracks in offline replay.

Run from the project root:
python -B framework_v2/experiment_persistent.py --output framework_v2/results/quality_persistent.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uav_events.blender_inputs import catalog, lines, require_hash
from uav_events.review_replay import Camera, DEFAULT_CAMERAS

ROOT = Path(__file__).resolve().parents[1] / "runs" / "agi_coop"
METHODS = ("edge", "size", "both")


def features(rows, image_size, rays):
    """Approximate angular size from opposite corner unit vectors at centre range."""
    width, height = image_size
    features = defaultdict(list)
    for fid, frame in enumerate(rows):
        if not frame:
            continue
        corners = []
        for _, _, (a, b, c, d), _ in frame:
            corners.extend(((a, b), (c, d), (a, d), (c, b)))
        vectors = rays(np.asarray(corners, dtype=float))
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        for i, (tid, label, (x1, y1, x2, y2), distance) in enumerate(frame):
            if tid is None:
                continue
            a, b, c, d = vectors[4*i:4*i+4]
            span = (math.dist(a, b) + math.dist(c, d)) * .5 * distance
            edge = min(x1, y1, width-x2, height-y2) <= 1.
            features[tid].append((fid, label in ("car", "van"), edge, span))
    return features


def flags(tracks):
    # Clip-local, offline. No lookups by ID, reference membership or image location.
    out = {k: set() for k in METHODS}
    for tid, samples in tracks.items():
        if len(samples) < 10 or sum(p[1] for p in samples) < .8 * len(samples):
            continue
        edge = sum(p[2] for p in samples) >= .8 * len(samples)
        size = median(p[3] for p in samples) > 10.
        for k, yes in zip(METHODS, (edge, size, edge and size), strict=True):
            if yes:
                out[k].add(tid)
    return out


def summary(tracks, marked, accepted, unmatched, all_keys):
    if accepted & unmatched or not (accepted | unmatched) <= all_keys:
        raise ValueError("Unexpected matched or unmatched keys")
    result = dict(tracks=len(tracks), observations=len(all_keys),
                  matched=len(accepted), unmatched=len(unmatched),
                  unscored=len(all_keys - accepted - unmatched))
    for k, ids in marked.items():
        keys = {x for x in all_keys if x[1] in ids}
        result[k] = dict(tracks=len(ids), observations=len(keys),
                         matched=len(keys & accepted), unmatched=len(keys & unmatched),
                         unscored=len(keys - accepted - unmatched),
                         tracks_with_match=len({tid for fid, tid in keys & accepted}))
    return result


def simulation(clip):
    report = clip.report()
    camera = report["camera"]
    intrinsic = np.array(camera["K"])
    def rays(uv):
        return np.column_stack(((uv-intrinsic[:2, 2])/np.diag(intrinsic)[:2], np.ones(len(uv))))
    rows = [[(p["tracking_id"], p["class"], [p["bbox"][k] for k in ("x1", "y1", "x2", "y2")],
              p["slant_range_m"]) for p in f["targets"]] for f in lines(clip.metrics / "targets.jsonl")]
    tracks = features(rows, (camera["width"], camera["height"]), rays)
    marked = flags(tracks)
    all_keys = {(fid, tid) for tid, values in tracks.items() for fid, *_ in values}
    canonical = report["stages"]["canonical_ids"]
    accepted = {(fid, canonical[name]) for fid, name, _, _ in report["errors"]}
    result = summary(tracks, marked, accepted, all_keys - accepted, all_keys)
    result["report_sha256"] = clip.report_hash
    result["candidate_tracks"] = [
        dict(track_id=tid, observations=len(samples),
             edge_fraction=sum(p[2] for p in samples)/len(samples),
             median_span_m=median(p[3] for p in samples),
             van_labels=sum(label == "van" for row in rows for idx, label, *_ in row if idx == tid))
        for tid, samples in tracks.items() if any(tid in ids for ids in marked.values())]
    return result


def junction(file):
    doc = json.loads(file.read_bytes())
    agent = int(file.stem[3])
    path = DEFAULT_CAMERAS / f"camera_{agent}.json"
    require_hash(path, doc["camera_sha256"])
    camera = Camera(json.loads(path.read_bytes()), agent)
    rows, all_keys = [], set()
    for fid, f in enumerate(doc["frames"]):
        if f["id"] != fid:
            raise ValueError("Unordered frames")
        centre = camera.frames[f["source_id"]]["position"]
        row = []
        for p in f["tracks"]:
            x, y = p["x"], p["y"]
            if p["id"] is None:
                continue
            if x is None or y is None or (fid, p["id"]) in all_keys:
                raise ValueError("Expected one valid projection per ID and frame")
            z = camera.z0 + camera.gx * x + camera.gy * y
            row.append((p["id"], p["cls"], p["bbox"], math.dist(centre, (x, y, z))))
            all_keys.add((fid, p["id"]))
        rows.append(row)
    tracks = features(rows, (3840, 2160), camera._rays)
    marked = flags(tracks)
    # Read evaluation only after generating the flags. An unscored boundary
    # object can be a real vehicle, even when no annotation is available.
    accepted, unmatched = set(), set()
    size = file.parent.name.split("_")[-1]
    evaluated = ROOT / f"evaluated_{size}" / file.name
    for frame, other in zip(doc["frames"], json.loads(evaluated.read_bytes())["frames"], strict=True):
        if any(frame[k] != other[k] for k in ("id", "source_id")):
            raise ValueError("Mismatched evaluation")
        for p in other["points"]:
            if p["id"] is not None:
                bucket = accepted if p["ref_id"] is not None else unmatched
                bucket.add((frame["id"], p["id"]))
    result = summary(tracks, marked, accepted, unmatched, all_keys)
    result["sha256"] = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                        for p in (file, evaluated)}
    return result


def total(items):
    keys = ("tracks", "observations", "matched", "unmatched", "unscored")
    return {**{k: sum(row[k] for row in items) for k in keys},
            **{m: {k: sum(row[m][k] for row in items) for k in (*keys, "tracks_with_match")}
               for m in METHODS}}


def experiment():
    sim = {k: simulation(c) for k, c in catalog().items()}
    agi = {p.stem: junction(p) for p in sorted((ROOT / "projected_960").glob("cam*.json"))}
    hi = {p.stem: junction(p) for p in sorted((ROOT / "projected_1280").glob("cam*.json"))}
    if len(sim) != 24 or len(agi) != 7 or hi.keys() != agi.keys():
        raise ValueError("Incomplete catalog")
    return dict(protocol=dict(
        design="Exploratory after examining the 360p failure. All thresholds fixed before AGI-Coop scoring.",
        tracks="At least 10 observations, >=80% of them car or van. Entire clip required.",
        size="Median of range times mean unit-ray chord across both box diagonals > 10 m. "
             "Apparent extent, not true vehicle length. No class-specific reference sizes.",
        edge="At least 80% of boxes within one pixel of any image boundary.",
        both="Both conditions required. Diagnostics only. No actual deletions.",
        assessment="AGI-Coop uses saved image matches, with unscored predictions kept separate. "
                   "Blender uses saved strict position pairs. Nonaccepted outputs include wrong labels. "
                   "Flight 707 has complete matching for both true vehicles. "
                   "Supplied camera calibration is shared with AGI-Coop annotation geometry."),
        clips=sim, sweep=total([v for k,v in sim.items() if not k.startswith("new_")]),
        agi=agi, hover=total([v for k,v in agi.items() if k.startswith("cam3")]),
        escort=total([v for k,v in agi.items() if k.startswith("cam4")]),
        agi_1280=hi, hover_1280=total([v for k,v in hi.items() if k.startswith("cam3")]),
        escort_1280=total([v for k,v in hi.items() if k.startswith("cam4")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    output = parser.parse_args().output
    text = json.dumps(experiment(), indent=2, allow_nan=False)
    if output:
        output.write_text(text + "\n", encoding="utf8")
    else:
        print(text)
