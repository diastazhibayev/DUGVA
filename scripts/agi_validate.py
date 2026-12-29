"""Audit AGI-Coop saved predictions, projections and scores, without running YOLO.

    python scripts/agi_validate.py --partial  # existing evaluated clips
    python scripts/agi_validate.py            # require all clips and exports
    python scripts/agi_validate.py --nms      # separate class-agnostic NMS test

This check shares no code with the runner, projection or scoring scripts. It
reads source labels, verifies the saved box projections against the supplied
homography and replays the scoring protocol with fresh IoU matrices. The
same fitted calibration and labels cannot establish absolute GPS accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import HOTA
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/agi_coop/AGI_Coop_Demo/04062026_2"
OUT = ROOT / "runs/agi_coop"
MODEL = ROOT / "runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt"
PROFILE = ROOT / "src/uav_monitoring/configs/botsort_motion.yaml"
CLIPS = {"cam3_1": (32, 123), "cam3_2": (3404, 3568), "cam3_3": (5419, 5581),
         "cam3_4": (6616, 6747), "cam4_2": (3404, 3568), "cam4_3": (5419, 5581),
         "cam4_4": (6616, 6747)}
SIZES = (960, 1280)
CORNERS = np.asarray(list(product((-1, 1), repeat=3)))
LIMITS = [3840, 2160, 3840, 2160]


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=None)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(condition, context):
    if not condition:
        raise ValueError(f"Validation failed at {context}")


def subset(actual, expected, where):
    for key, value in expected.items():
        got = actual[key]
        if isinstance(value, float):
            check(math.isclose(got, value, abs_tol=1e-9), (where, key, got, value))
        elif isinstance(value, dict):
            subset(got, value, (where, key))
        else:
            check(got == value, (where, key, got, value))


def inside(rect, x, y):
    return rect["x_min"] <= x <= rect["x_max"] and rect["y_min"] <= y <= rect["y_max"]


@lru_cache(maxsize=552)
def cuboids(fid):
    vehicles = yaml.load((DATA / "0" / (fid + ".yaml")).read_bytes(),
                         Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["vehicles"]
    xyz = np.array([v["location"] for v in vehicles.values()])
    angles = np.radians([v["angle"][1] for v in vehicles.values()])[:, None]
    extents = np.array([v["extent"] for v in vehicles.values()])
    dx, dy, dz = np.moveaxis(extents[:, None, :] * CORNERS, -1, 0)
    offsets = np.stack([dx*np.cos(angles) - dy*np.sin(angles),
                        dx*np.sin(angles) + dy*np.cos(angles), dz], axis=2)
    return vehicles, (xyz[:, None, :] + offsets).reshape(-1, 3)


def verify_labels(fid, camera, rect, refs):
    vehicles, xyz = cuboids(fid)
    pose = np.asarray(camera["frames"][fid]["extrinsic"])
    pixels, _ = cv2.projectPoints(xyz, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3],
                                  np.array(camera["intrinsic"]), np.array(camera["distortion"]))
    pixels = pixels.reshape(-1, 8, 2)
    boxes = np.hstack([pixels.min(axis=1), pixels.max(axis=1)])
    border, eligible = [], {}
    for (key, v), box in zip(vehicles.items(), boxes, strict=True):
        clipped = np.clip(box, 0, LIMITS)
        if np.any(clipped[2:] <= clipped[:2]):
            continue
        x, y, z = v["location"]
        if not np.array_equal(box, clipped):
            border.append(clipped)
        elif inside(rect, x, y):
            eligible[str(key)] = (dict(x=x, y=y, z=z, cls=v["obj_type"], in_area=True, full=True), box)
    check([r["id"] for r in refs] == list(eligible), (fid, "reference keys"))
    for ref in refs:
        values, box = eligible[ref["id"]]
        subset(ref, values, fid)
        check(np.max(abs(box - ref["bbox"])) < 1e-3, (fid, "projected cuboid", ref["id"]))
    return np.asarray(border).reshape(-1, 4)


def overlap(a, b, fraction=False):
    shape = np.maximum(0., np.minimum(a[:, None, 2:], b[:, 2:]) -
                       np.maximum(a[:, None, :2], b[:, :2]))
    intersection = shape.prod(axis=-1)
    area = (a[:, 2:] - a[:, :2]).prod(axis=-1)[:, None]
    if not fraction:
        area = area + (b[:, 2:] - b[:, :2]).prod(axis=-1) - intersection
    return intersection / area


def verify_estimates(fid, camera, rect, raw, projected, refs, border, kind):
    src, values = raw[kind], projected[kind]
    boxes = np.asarray([p["bbox"] for p in src], dtype=float).reshape(-1, 4)
    check(len(src) == len(values) and np.all(boxes[:, 2:] > boxes[:, :2]), (fid, kind))
    if not src:
        return [], np.empty((len(refs), 0))
    uv = (boxes[:, :2] + boxes[:, 2:]) / 2
    k = np.asarray(camera["intrinsic"])
    undistorted = cv2.undistortPoints(uv, k, np.array(camera["distortion"]), P=k)
    meta, plane = camera["frames"][fid], camera["ground_plane"]
    ground = cv2.perspectiveTransform(undistorted, np.array(meta["homography_ground"]))[:, 0]
    x, y, z = meta["position"]
    agl = z - plane["z0"] - x*plane["gx"] - y*plane["gy"]
    upper = ground + ([x, y] - ground) * (.75 / agl)
    for i, (p, q) in enumerate(zip(src, values, strict=True)):
        check(p.get("category", p.get("cls")) in ("car", "van", "bus", "truck")
              and .30 <= p["confidence"] <= 1, (fid, kind, i, "vision"))
        subset(q, {**p, "in_area": inside(rect, q["x"], q["y"])}, (fid, kind, i))
        check(math.dist(ground[i], (q["x"], q["y"])) < 1e-4, (fid, kind, i, "road"))
        if kind == "tracks":
            check(math.dist(upper[i], q["upper"]) < 1e-4, (fid, i, "0.75 m"))
    scores = overlap(boxes, np.asarray([r["bbox"] for r in refs]).reshape(-1, 4))
    ignored = np.any(overlap(boxes, border, fraction=True) >= .5, axis=1)
    keep = (~ignored | (scores >= .5).any(axis=1)) & [p["in_area"] for p in values]
    return [values[i] for i in np.flatnonzero(keep)], scores[keep].T


def tracks_metrics(sequence):
    # A clip-level ID assignment independently checks TrackEval Identity.
    targets, tracks, similarities = zip(*sequence, strict=True)

    def encode(series):
        lookup = {}
        indices = [np.array([lookup.setdefault(x, len(lookup)) for x in ids], dtype=int)
                   for ids in series]
        return len(lookup), sum(map(len, series)), indices

    n, total, gt = encode(targets)
    m, count, pred = encode(tracks)
    candidates = np.zeros((n, m), dtype=int)
    for a, b, scores in zip(gt, pred, similarities, strict=True):
        candidates[np.ix_(a, b)] += scores >= .5
    correct = candidates[linear_sum_assignment(candidates, maximize=True)].sum()
    hota = HOTA().eval_sequence(dict(gt_ids=gt, tracker_ids=pred, similarity_scores=similarities,
                                    num_gt_ids=n, num_tracker_ids=m, num_gt_dets=total,
                                    num_tracker_dets=count, num_timesteps=len(sequence)))
    return dict(IDF1=float(2 * correct / (total + count)), gt_ids=n, gt_boxes=total,
                frames=len(sequence), **{k: float(hota[k].mean()) for k in ("HOTA", "DetA", "AssA")})


def motion(frames):
    history = defaultdict(list)
    for index, frame in enumerate(frames):
        for r in frame["ref_boxes"]:
            history[r["id"]].append((index, r))
    for observations in history.values():
        for i, (t, ref) in enumerate(observations):
            left = right = i
            for j in range(1, 6):
                if i >= j and observations[i - j][0] == t - j:
                    left = i - j
                if i + j < len(observations) and observations[i + j][0] == t + j:
                    right = i + j
            speed = None
            if right - left >= 5:
                a, b = observations[left][1], observations[right][1]
                speed = 10*math.hypot(b["x"]-a["x"], b["y"]-a["y"])/(right-left)
            subset(ref, dict(speed_mps=speed, moving=speed is not None and speed >= 2), (t, ref["id"]))


def stats(errors):
    if not errors:
        return dict(n_pairs=0, mean_m=None, rmse_m=None, median_m=None, p95_m=None, within_2m=0)
    return dict(n_pairs=len(errors), mean_m=math.fsum(errors)/len(errors),
                rmse_m=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                median_m=float(np.quantile(errors, .5)), p95_m=float(np.quantile(errors, .95)),
                within_2m=sum(e <= 2 for e in errors))


def totals(counts, points):
    moving = [p for p in points if p["moving"]]
    valid = [p for p in points if p["valid"]]
    return dict(**{k: counts[k] for k in ("n_frames", "n_ref", "n_pred", "n_det", "tp_det")},
                n_valid=len(valid), n_strict=sum(p["strict"] for p in points),
                **stats([p["error"] for p in points]),
                moving=dict(n_ref=counts["moving"], n_strict=sum(p["strict"] for p in moving),
                            **stats([p["error"] for p in moving])),
                h075=stats([p["error_h075"] for p in points]),
                h075_better=sum(p["error_h075"] < p["error"] for p in points),
                valid=stats([p["error"] for p in valid]))


def check_clip(name, size, camera, rect, folder, nms):
    where = (name, size)
    cam = name[3]
    vision_path = folder / f"vision_{size}/{name}.json"
    projected_path = folder / f"projected_{size}/{name}.json"
    vision, projected = read(vision_path), read(projected_path)
    clip = read(folder / f"evaluated_{size}/{name}.json")
    seal = dict(vision=digest(vision_path), projection=digest(projected_path))
    subset(vision, dict(clip=name, config=dict(imgsz=size, confidence=.30, iou=.70,
           classes=[3, 4, 5, 8], seed=42, fps=10, weights_sha256=digest(MODEL),
           tracker_sha256=digest(PROFILE))), where)
    check(vision["config"].get("agnostic_nms", False) is nms, (where, "NMS mode"))
    subset(projected, dict(vision_sha256=seal["vision"],
           camera_sha256=digest(DATA / f"camera_{cam}.json")), where)
    subset(clip, dict(id=name, fps=10, width=3840, height=2160), where)
    start, end = CLIPS[name]
    counts, links = Counter(), Counter()
    previous, last, pairs, sequence = {}, {}, {}, []
    missed_since, longest_gap, longest = {}, None, 0
    motion(clip["frames"])
    stream = zip(range(start, end+1), vision["frames"], projected["frames"], clip["frames"], strict=True)
    for index, (source, raw, estimates, frame) in enumerate(stream):
        fid = f"{source:06}"
        here = (name, size, fid)
        for record in (raw, estimates, frame):
            subset(record, dict(id=index, source_id=fid), here)
        check(digest(DATA / cam / (fid + ".jpg")) == raw["sha256"], (here, "source image"))
        image = ROOT / frame["image"]
        check(image in {base / "frames" / name / f"{index}.jpg" for base in (OUT, folder)}
              and image.stat().st_size > 0, (here, "preview"))
        refs = frame["ref_boxes"]
        border = verify_labels(fid, camera, rect, refs)
        det, d = verify_estimates(fid, camera, rect, raw, estimates, refs, border, "detector")
        tracks, t = verify_estimates(fid, camera, rect, raw, estimates, refs, border, "tracks")
        targets, ids = [r["id"] for r in refs], [p["id"] for p in tracks]
        check(len(set(ids)) == len(ids) and ids == [q["id"] for q in frame["points"]], (here, "IDs"))
        sequence.append((targets, ids, t))
        detected = {}
        for j in np.argsort([-o["confidence"] for o in det], kind="stable"):
            if not targets:
                break
            i = len(targets) - 1 - np.argmax(d[::-1, j])
            if d[i, j] >= .5:
                detected[targets[i]] = det[j]
                d[i] = 0.
        subset(frame, dict(n_detector=len(det), tp_detector=len(detected)), here)
        for r in refs:
            check(r["detected"] == (r["id"] in detected), (here, "detection", r["id"]))
        counts.update(n_frames=1, n_ref=len(refs), n_pred=len(ids), n_det=len(det),
                      tp_det=len(detected), moving=sum(r["moving"] for r in refs),
                      no_speed=sum(r["speed_mps"] is None for r in refs))
        keep = np.equal.outer([previous.get(k, -1) for k in targets], ids)
        weights = np.where(t >= .5, t + (1 + min(t.shape))*keep, 0)
        row, col = linear_sum_assignment(weights, maximize=True)
        matched = {j: i for i, j in zip(row, col, strict=True) if t[i, j] >= .5}
        assigned = {i: tracks[j] for j, i in matched.items()}
        signatures = [(e["category"], e["confidence"]) for e in raw["detector"]]
        current = {}
        for j, q in enumerate(frame["points"]):
            p = tracks[j]
            subset(q, {k: p[k] for k in ("bbox", "id", "x", "y", "cls", "confidence")}, here)
            if j not in matched:
                subset(q, dict(ref_id=None, error=None, strict=False), here)
                if not refs or not t[:, j].any():
                    counts["extra_no_overlap"] += 1
                else:
                    i = np.argmax(t[:, j])
                    if t[i, j] >= .5 and i in assigned:
                        counts["extra_duplicate"] += 1
                        counts["extra_duplicate_different_class"] += p["cls"] != assigned[i]["cls"]
                continue
            i = matched[j]
            ref, key, ident = refs[i], targets[i], ids[j]
            loc = (ref["x"], ref["y"])
            subset(q, dict(ref_id=key, ref_x=loc[0], ref_y=loc[1], iou=float(t[i, j]),
                           moving=ref["moving"], raw_match=key in detected,
                           error=math.dist(loc, (p["x"], p["y"])),
                           error_h075=math.dist(loc, p["upper"])), here)
            counts["IDSW"] += key in last and last[key] != ident
            counts["Frag"] += key in last and key not in previous
            current[key] = ident
            links[key, ident] += 1
            pairs[fid, key] = q
            # Class + confidence is a proxy, not a detector-to-track provenance ID.
            if q["strict"]:
                signature = p["cls"], p["confidence"]
                winner = detected[key]
                if signatures.count(signature) != 1:
                    counts["strict_ambiguous"] += 1
                elif signature != (winner["category"], winner["confidence"]):
                    counts["strict_other_detection"] += 1
                    source_box = estimates["detector"][signatures.index(signature)]
                    source_iou = overlap(np.array([source_box["bbox"]]), np.array([ref["bbox"]]))[0, 0]
                    if not source_box["in_area"] or source_iou < .5:
                        counts["strict_source_below_iou_or_outside"] += 1
        missed_since = {key: missed_since.get(key, index) for key in targets if key not in current}
        for key, first in missed_since.items():
            if index - first + 1 > longest:
                longest = index - first + 1
                longest_gap = dict(target_id=key, first=first+1, last=index+1)
        previous = current
        last.update(current)
    rows, cols = [sorted({pair[i] for pair in links}) for i in range(2)]
    table = np.array([[links[r, c] for c in cols] for r in rows], dtype=int).reshape(len(rows), len(cols))
    idx = linear_sum_assignment(table, maximize=True)
    mapping = {rows[i]: cols[j] for i, j in zip(*idx, strict=True) if table[i, j]}
    for (fid, key), q in pairs.items():
        consistent = mapping.get(key) == q["id"]
        valid = consistent and q["raw_match"]
        subset(q, dict(consistent=consistent, valid=valid, strict=valid and q["error"] <= 2), (name, fid, key))
    summary = totals(counts, list(pairs.values()))
    tracking = tracks_metrics(sequence)
    tracking.update(CLR_TP=len(pairs), CLR_FP=counts["n_pred"]-len(pairs),
                    CLR_FN=counts["n_ref"]-len(pairs), IDSW=counts["IDSW"], Frag=counts["Frag"],
                    longest_miss_frames=longest, longest_gap=longest_gap)
    subset(clip, dict(summary=summary, tracking=tracking), where)
    diagnostics = {k: counts[k] for k in (
        "no_speed", "strict_ambiguous", "strict_other_detection", "strict_source_below_iou_or_outside",
        "extra_no_overlap", "extra_duplicate", "extra_duplicate_different_class")}
    print(name, size, "PASS", summary["n_ref"], "references,", summary["n_strict"], "strict,", diagnostics,
          flush=True)
    return dict(config=vision["config"], counts=counts, pairs=pairs, summary=summary, tracking=tracking,
                seal=seal, diagnostics=diagnostics)


def check_exports(size, runs, folder):
    report = read(folder / f"summary_{size}.json")
    clips = read(folder / ("viewer.json" if size == 960 else f"viewer_{size}.json"))["clips"]
    check(len(clips) == len(runs) and {c["id"] for c in clips} == set(runs), (size, "viewer clips"))
    check(set(report["clips"]) == set(runs), (size, "summary clips"))
    with (folder / f"observations_{size}.csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        for clip in clips:
            name = clip["id"]
            run = runs[name]
            check(clip == read(folder / f"evaluated_{size}/{name}.json"), (size, name, "viewer"))
            check(run["config"] == report["settings"] and run["seal"] == report["sha256"][name],
                  (size, name, "config"))
            subset(report["clips"][name], dict(**run["summary"], tracking=run["tracking"]), (size, name))
            for frame in clip["frames"]:
                for ref in frame["ref_boxes"]:
                    fid, key = frame["source_id"], ref["id"]
                    q = run["pairs"].get((fid, key), {})
                    subset(next(rows), dict(clip=name, source_id=fid, frame=str(frame["id"]), ref_id=key,
                           ref_class=ref["cls"], ref_x=str(ref["x"]), ref_y=str(ref["y"]),
                           speed_mps="" if ref["speed_mps"] is None else str(ref["speed_mps"]),
                           detected=str(int(ref["detected"])), track_id=str(q.get("id", "")),
                           track_class=q.get("cls", ""), x=str(q.get("x", "")), y=str(q.get("y", "")),
                           iou=str(q.get("iou", "")), consistent=str(q.get("consistent", "")),
                           error_m=str(q.get("error", "")), error_h075_m=str(q.get("error_h075", "")),
                           strict=str(int(q.get("strict", False)))), (name, fid, key, "CSV"))
        check(next(rows, None) is None, (size, "extra CSV rows"))
    for label, prefix in (("hover", "cam3"), ("escort", "cam4")):
        group = [r for k, r in runs.items() if k.startswith(prefix)]
        totals_ = totals(sum((r["counts"] for r in group), Counter()),
                         [p for r in group for p in r["pairs"].values()])
        for k in ("IDF1", "HOTA", "DetA", "AssA", "IDSW", "Frag"):
            total = sum(r["tracking"][k] for r in group)
            totals_[k] = total if k in ("IDSW", "Frag") else total / len(group)
        subset(report["cameras"][label], totals_, (size, label))
    distances = []
    for k3 in (k for k in runs if k.startswith("cam3") and k.replace("cam3", "cam4") in runs):
        a, b = runs[k3]["pairs"], runs[k3.replace("cam3", "cam4")]["pairs"]
        distances.extend(math.dist((a[k]["x"], a[k]["y"]), (b[k]["x"], b[k]["y"])) for k in a.keys() & b.keys())
    subset(report["cross_view"], stats(distances), (size, "cross-view"))


def validate(partial, nms=False, nms_size=960):
    folder = OUT / f"nms_{nms_size}" if nms else OUT
    cameras = {n: read(DATA / f"camera_{n}.json") for n in "34"}
    rect = read(DATA / "annotation_area.json")["rectangle"]
    results = {}
    for size in ((nms_size,) if nms else SIZES):
        runs = {}
        for name in CLIPS:
            if partial and not (folder / f"evaluated_{size}/{name}.json").exists():
                continue
            runs[name] = check_clip(name, size, cameras[name[3]], rect, folder, nms)
        results[size] = runs
        if runs:
            check(all(r["config"] == next(iter(runs.values()))["config"] for r in runs.values()),
                  (size, "settings changed between clips"))
        if not partial:
            check_exports(size, runs, folder)
    check(any(results.values()), "no evaluated clips")
    if not partial and not nms:
        comparison = read(OUT / "matched_both.json")
        for prefix in ("cam3", "cam4"):
            common = [(name, key) for name in CLIPS if name.startswith(prefix)
                      for key in results[960][name]["pairs"].keys() & results[1280][name]["pairs"].keys()]
            for size in SIZES:
                errors = [results[size][n]["pairs"][k]["error"] for n, k in common]
                subset(comparison[prefix][str(size)], stats(errors), (prefix, size, "common pairs"))
    return dict(mode="partial" if partial else "full", exports_checked=not partial, agnostic_nms=nms,
                runs={s: {n: {k: r[k] for k in ("config", "summary", "tracking", "diagnostics", "seal")}
                          for n, r in runs.items()} for s, runs in results.items()},
                notes=("strict_other_detection counts strict successes whose unique track class and "
                       "confidence signature differs from that of the detector matched to the same "
                       "reference. strict_source_below_iou_or_outside counts mismatches where "
                       "the inferred source itself has IoU < 0.5 or falls outside the area. "
                       "strict_ambiguous counts signatures with zero or multiple matches. "
                       "extra_duplicate counts unmatched track boxes whose highest-IoU reference "
                       "is already matched at this frame and overlaps them by at least 0.5. "
                       "extra_duplicate_different_class counts these when the assigned track "
                       "has a different predicted class. extra_no_overlap counts unmatched "
                       "track boxes with no overlap with any eligible reference. "
                       "These are diagnostics only. HOTA uses TrackEval on reconstructed IoU inputs."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Validate completed clips only and skip exports")
    parser.add_argument("--nms", action="store_true", help="Check an isolated agnostic NMS run")
    parser.add_argument("--nms-size", type=int, choices=SIZES, help="Size to check with --nms (default 960)")
    parser.add_argument("--report", type=Path, help="Write an audit report on success")
    args = parser.parse_args()
    if args.nms_size and not args.nms:
        parser.error("--nms-size requires --nms")
    result = validate(args.partial, args.nms, args.nms_size or 960)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['mode']} audit passed, exports checked: {result['exports_checked']}")
