"""Diagnose the effect of shortening the 0.75 m plane correction in AGI replay."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import median

import experiment_quality as scoring
from uav_events.quality_motion import smooth_tracks


SCALE_M = .25
PROFILES = ("road_robust", "hard", "soft")
DEVELOPMENT = ("cam3_1", "cam3_2", "cam4_2")
LATER = ("cam3_3", "cam3_4", "cam4_3", "cam4_4")


def enrich(clip):
    rows = {k: [] for k in PROFILES}
    targets, offsets = {}, []
    for frame in clip.frames:
        for target in frame["targets"]:
            key = frame["frame_id"], target["tracking_id"]
            if key[1] is None:
                continue
            targets[key] = target
            if "alternative" not in target:
                for series in rows.values():
                    series.append((*key, None, None))
                continue
            x, y = target["local_x_m"], target["local_y_m"]
            upper = target["alternative"]
            dx, dy = upper["local_x_m"] - x, upper["local_y_m"] - y
            d = math.hypot(dx, dy)
            offsets.append(d)
            rows["road_robust"].append((*key, x, y))
            for mode, length in (("hard", min(d, SCALE_M)), ("soft", SCALE_M * math.tanh(d/SCALE_M))):
                ratio = length/d if d else 1.
                rows[mode].append((*key, x + ratio*dx, y + ratio*dy))
    for mode, series in rows.items():
        for key, point in smooth_tracks(series, "robust").items():
            if mode == "hard" and point is not None:
                limited = targets[key]["limited"]
                if math.dist(point, (limited["local_x_m"], limited["local_y_m"])) > 1e-10:
                    raise ValueError("Review shift differs from the independent capped-offset calculation")
            if point is not None:
                targets[key][mode] = dict(local_x_m=point[0], local_y_m=point[1])
    return median(offsets)


def score(groups):
    result = scoring.summarize(groups)
    for subset in ("all", "moving"):
        valid = [p for g in groups for p in g.matches if p.valid and (subset == "all" or p.moving)]
        for mode in ("raw", "refined", *PROFILES):
            stats = result[mode][subset]
            stats["valid"] = len(valid)
            stats["valid_rmse_m"] = scoring.rmse([p.errors[mode][0] for p in valid])
            for reference in ("raw", "refined"):
                if mode == reference:
                    continue
                stats[f"vs_{reference}_1m"] = dict(
                    gained=sum(p.errors[mode][0] <= 1 < p.errors[reference][0] for p in valid),
                    lost=sum(p.errors[reference][0] <= 1 < p.errors[mode][0] for p in valid))
    return result


def main():
    hashes = {}

    def load(path):
        data = path.read_bytes()
        hashes[path.relative_to(scoring.DEFAULT_RUN).as_posix()] = sha256(data).hexdigest()
        return json.loads(data)

    out = dict(scale_m=SCALE_M, development_medians_m={}, input_sha256=hashes, results={}, notes=[
        "Exploratory response to previously seen 1 m regression. No untouched test set.",
        "Scale frozen from median predicted shifts per 1280 shared development clip, no annotations.",
        "d is the horizontal distance between the road and +0.75 m estimates for one camera ray.",
        "Hard uses min(d,scale), soft uses scale*tanh(d/scale) before unchanged robust smoothing.",
        "road_robust isolates smoothing. refined applies smoothing after the original +0.75 m shift.",
        "Same tracker matches for each profile within each run, including flagged predictions.",
        "Valid requires raw detector match and consistent track assignment, no distance cutoff.",
        "Pass counts require valid plus threshold. Visible additionally omits flagged boxes.",
        "Moving requires reference speed >=2 m/s, both endpoints for steps. 10 Hz, 4-frame lookahead.",
        "Sizes and views overlap, one junction, supplied annotation-dependent calibration."])
    original = scoring.LAYER_KEYS
    scoring.LAYER_KEYS = dict(original, **{k:k for k in PROFILES})
    try:
        for size, shared in ((1280, True), (1280, False), (960, True), (960, False)):
            root = scoring.DEFAULT_RUN / f"nms_{size}" if shared else scoring.DEFAULT_RUN
            tag = str(size) + ("_shared_nms" if shared else "")
            groups = defaultdict(list)
            for name in DEVELOPMENT + LATER:
                frames = load(root/f"projected_{size}/{name}.json")["frames"]
                clip = scoring.ReviewRecording(root.resolve(), name, size, frames, quality=True)
                shift = enrich(clip)
                if size == 1280 and shared and name in DEVELOPMENT:
                    out["development_medians_m"][name] = shift
                record = scoring.compare(clip, load(root/f"evaluated_{size}/{name}.json"))
                split = "development" if name in DEVELOPMENT else "later"
                for key in (split, split+"_"+name[:4], name):
                    groups[key].append(record)
            out["results"][tag] = {k:score(g) for k,g in groups.items()}
            for split in ("development", "later", "later_cam3", "later_cam4"):
                row = out["results"][tag][split]
                print(tag, split, "moving 1m",
                      {k:row[k]["moving"]["pass_1m"] for k in scoring.LAYER_KEYS}, flush=True)
    finally:
        scoring.LAYER_KEYS = original
    path = scoring.HERE / "results" / "quality_offset.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
