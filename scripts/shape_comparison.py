"""Compare a fixed-radius circle with an ellipse on the same eligible positions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

REPORTS = Path("docs/results")
FIELDS = ["frame", "target", "distance_m", "mahalanobis_sq", "pi_sqrt_det_covariance_m2"]
NOMINAL = 5.991464547107979


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def points(score, expected):
    from dataset_generator.stages import stage_metrics
    samples = score["samples"]
    stages = stage_metrics(samples)
    if (stages != score["stage_metrics"] or len(samples) != 120 or stages["expected"] != expected
            or score["unavailable_telemetry_frames"] != 0):
        raise ValueError("Unexpected population")
    result = []
    names = {"car_01", "car_02"} if expected == 240 else {"car_01"}
    for i, frame in enumerate(samples):
        if frame["frame_id"] != i or set(frame["targets"]) != names:
            raise ValueError("Wrong frame index or vehicle population")
        for name, item in sorted(frame["targets"].items()):
            tid = item.get("tracking_id")
            distance = item.get("detector_pixel_px4_pose_error_m")
            if (tid is None or tid != stages["canonical_ids"].get(name)
                    or not item["raw_match"] or distance is None):
                continue
            d2, factor = item["mahalanobis_sq"], item["ellipse_area_factor_m2"]
            if (not all(math.isfinite(v) and v >= 0 for v in (d2, distance, factor)) or not factor
                    or not math.isclose(math.hypot(*item["detector_pixel_px4_pose_en_m"]),
                                        distance, abs_tol=1e-10)):
                raise ValueError("Invalid error or uncertainty estimate")
            result.append([i, name, distance, d2, factor])
    if len(result) != stages["stages"]["end_to_end"]["count"]:
        raise ValueError("Eligibility differs from the stage analysis")
    return result


def cutoffs(rows):
    from scripts.flight_coverage import order_statistic
    def freeze(field):
        return order_statistic([max((p[field] for p in r["points"]), default=None) for r in rows], .95)
    return dict(radius_m=freeze(2), d2=freeze(3))


def summary(rows, thresholds):
    expected = sum(r["expected"] for r in rows)
    total = sum(len(r["points"]) for r in rows)
    empty = sum(not r["points"] for r in rows)
    def shape(q, field):
        if q is None:
            return None
        if not math.isfinite(q) or q < 0:
            raise ValueError("Invalid threshold")
        flights = []
        for r in rows:
            pts = r["points"]
            hits = sum(p[field] <= q for p in pts)
            area = math.pi*q*q if field == 2 else q*fmean(p[4] for p in pts) if pts else None
            flights.append(dict(seed=r["seed"], usable=len(pts), hits=hits,
                                whole=hits == len(pts) if pts else None, area_m2=area if pts else None))
        hits = sum(f["hits"] for f in flights)
        active = [f for f in flights if f["usable"]]
        whole = sum(f["whole"] for f in active)
        return dict(whole=whole, hits=hits, hits_per_opportunity=hits/expected,
                    hits_per_usable=hits/total if total else None,
                    area_per_flight_m2=fmean(f["area_m2"] for f in active) if active else None,
                    area_pooled_m2=math.fsum(f["area_m2"]*f["usable"] for f in active)/total if total else None,
                    flights=flights)
    circle = shape(thresholds["radius_m"]["q"], 2)
    ellipse = shape(thresholds["d2"]["q"], 3)
    paired = None
    if circle and ellipse and total:
        pairs = [(c["whole"], e["whole"]) for c,e in zip(circle["flights"], ellipse["flights"], strict=True)
                 if c["usable"]]
        area_change = ellipse["area_per_flight_m2"] - circle["area_per_flight_m2"]
        paired = dict(circle_only=pairs.count((True, False)), ellipse_only=pairs.count((False, True)),
                      both=pairs.count((True, True)), neither=pairs.count((False, False)),
                      delta_area_per_flight_m2=area_change, delta_hits=ellipse["hits"]-circle["hits"],
                      observed_advantage=ellipse["whole"] >= circle["whole"] and area_change < 0)
    return dict(planned=len(rows), empty=empty, expected=expected, usable=total, availability=total/expected,
                circle=circle, ellipse=ellipse, nominal=shape(NOMINAL, 3), paired=paired)


def history():
    """Append distances to the two published splits without changing either split."""
    out = {}
    for label, folder in (("coverage95","coverage_95"), ("profile_d","profile_d_coverage")):
        partitions = {}
        files = {}
        for part in ("fit", "test"):
            path = REPORTS/f"{label}_{part}.json"
            files[part] = sha(path)
            original = read(path)
            rows = []
            for row in original["flights"]:
                score_path = Path("runs")/folder/str(row["seed"])/"score.json"
                if sha(score_path) != row["score_sha256"]:
                    raise ValueError("Score differs from published input")
                pts = points(read(score_path), 120)
                if [[p[0], *p[3:]] for p in pts] != row["points"]:
                    raise ValueError("Eligibility differs from the published report")
                rows.append(dict(seed=row["seed"], expected=120, points=pts))
            partitions[part] = rows
        bounds = cutoffs(partitions["fit"])
        if bounds["d2"] != read(REPORTS/f"{label}_fit.json")["threshold"]:
            raise ValueError("Historical threshold mismatch")
        distances = {r["seed"]:[p[2] for p in r["points"]] for rows in partitions.values() for r in rows}
        out[label] = dict(sources=files, distance_m_in_published_order=distances,
                          thresholds=bounds, test=summary(partitions["test"], bounds))
    return dict(role="retrospective", studies=out)


def collect(plan, root, work, role):
    from scripts.maneuver_campaign import validate_scored
    from scripts.flight_coverage import canonical_hash, previous_attempts, verify_source
    from dataset_generator.framework_benchmark import score
    rows = []
    for name, job in plan["jobs"].items():
        label = plan["labels"][name]
        if label["role"] != role:
            continue
        dataset = validate_scored(plan, root, work, name)
        path = work/name
        verify_source(dataset, path, read(path/"prepared/prepared.json"))
        raw = read(path/"score.json")
        if canonical_hash(score(dataset, path/"prepared", path/"targets.jsonl")) != canonical_hash(raw):
            raise ValueError(f"Scoring replay differs at {name}")
        expected = 240 if job["scenarios"][0]["id"] == "06" else 120
        report = read(path/"report.json")
        rows.append(dict(seed=int(name), **label, expected=expected, attempt=dataset.name,
                         previous_attempts=previous_attempts(dataset, plan["protocol"]["max_attempts"], 120),
                         pixels=report["pixels"], telemetry=report["telemetry"], ulog=report["ulog"],
                         targets_sha256=report["targets"], score_sha256=report["score"],
                         counts={k:v["count"] for k,v in raw["stage_metrics"]["stages"].items()},
                         points=points(raw, expected)))
        print(role, len(rows), name, flush=True)
    if len(rows) != {"test":20, "calibration":20, "stress":4}[role]:
        raise ValueError("Incomplete split")
    return rows


def split_summary(rows, thresholds):
    return dict(overall=summary(rows, thresholds),
                conditions={key:summary([r for r in rows if r["condition"] == key], thresholds)
                            for key in sorted({r["condition"] for r in rows})})


def prospective(args):
    from scripts.maneuver_campaign import study, checksum
    from scripts.maneuver_score import version
    from scripts.flight_coverage import disjoint, canonical_hash
    plan = study()
    if read(args.root/"plan.json") != plan:
        raise ValueError("Capture plan differs")
    stamp = dict(**version(args.root), analysis=checksum(Path(__file__)),
                 ranking=checksum(Path("scripts/flight_coverage.py")))
    cal = collect(plan, args.root, args.work, "calibration")
    disjoint(cal)
    bounds = cutoffs(cal)
    fit = dict(version=stamp, design=plan, role="calibration", fields=FIELDS, flights=cal, thresholds=bounds)
    if args.action == "fit":
        print(bounds)
        return fit
    if canonical_hash(fit) != canonical_hash(read(args.frozen)):
        raise ValueError("Calibration differs from the frozen fit")
    test = collect(plan, args.root, args.work, "test")
    stress = collect(plan, args.root, args.work, "stress")
    disjoint(cal + test + stress)
    return dict(version=stamp, fit_sha256=sha(args.frozen), role="evaluation", fields=FIELDS,
                flights=test + stress, test=split_summary(test, bounds), stress=split_summary(stress, bounds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["history", "fit", "test"])
    p.add_argument("--frozen", type=Path, default=REPORTS/"shapes_fit.json")
    p.add_argument("--output", type=Path)
    p.add_argument("--root", type=Path, default=Path("datasets/maneuvers"))
    p.add_argument("--work", type=Path, default=Path("runs/maneuvers"))
    args = p.parse_args()
    if args.action == "fit" and args.output:
        p.error("Choose --frozen for calibration")
    path = args.frozen if args.action == "fit" else args.output or REPORTS/f"shapes_{args.action}.json"
    if path.exists():
        p.error("Choose a fresh destination")
    data = history() if args.action == "history" else prospective(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, allow_nan=False, separators=(",",":"))
        out.write("\n")
    print(path, sha(path))


if __name__ == "__main__":
    main()
