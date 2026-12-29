"""Calibrate only on the frozen split and check simultaneous coverage on different flights."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from scripts.coverage_campaign import ROOT, WORK, digest, load, study_plan
from scripts.score_coverage import check_report, fingerprints, ready
from dataset_generator.stages import stage_metrics

FIT = Path("docs/results/coverage95_fit.json")
TEST = Path("docs/results/coverage95_test.json")
FIELDS = ["frame", "mahalanobis_sq", "pi_sqrt_det_covariance_m2"]


def order_statistic(values, level):
    if not values or not 0 < level < 1:
        raise ValueError("Invalid rank inputs")
    rank = math.ceil((len(values)+1)*Fraction(str(level)))
    if any(s is None for s in values):
        return dict(rank=rank, q=None, status="empty_calibration_flight")
    if any(not math.isfinite(s) or s < 0 for s in values):
        raise ValueError("Invalid nonconformity score")
    if rank > len(values):
        return dict(rank=rank, q=None, status="insufficient_flights")
    return dict(rank=rank, q=sorted(values)[rank-1], status="finite")


def usable_points(score):
    samples = score["samples"]
    stages = stage_metrics(samples)
    if (stages != score["stage_metrics"] or len(samples) != 120 or stages["expected"] != 120
            or score["unavailable_telemetry_frames"] != 0):
        raise ValueError("Incomplete or inconsistent scoring")
    points = []
    for i, frame in enumerate(samples):
        if frame["frame_id"] != i or set(frame["targets"]) != {"car_01"}:
            raise ValueError("The campaign requires exactly one target in each frame")
        item = frame["targets"]["car_01"]
        tid = item.get("tracking_id")
        if (tid is None or tid != stages["canonical_ids"].get("car_01") or not item.get("raw_match")
                or item.get("detector_pixel_px4_pose_error_m") is None):
            continue
        d, factor = item["mahalanobis_sq"], item["ellipse_area_factor_m2"]
        if not math.isfinite(d) or d < 0 or not math.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid ellipse or squared distance")
        points.append([i, d, factor])
    if len(points) != stages["stages"]["end_to_end"]["count"]:
        raise ValueError("Scoring populations differ")
    return points


def verify_source(dataset, directory, prep):
    """A repeated seed in a different capture directory must never inherit a stale score."""
    if Path(prep["source_dataset"]).resolve() != dataset.resolve():
        raise ValueError("Prepared inputs belong to a different capture")
    cal = load(dataset/"calibration.json")
    if load(directory/"camera.json") != {k: cal[k] for k in ("width", "height", "K")}:
        raise ValueError("Camera calibration differs from the capture")
    import cv2
    pixels = hashlib.sha256()
    with (dataset/"frame_index.csv").open(newline="") as f:
        frames = list(csv.DictReader(f))
    if len(frames) != prep["frames"]:
        raise ValueError("Frame count differs from the capture")
    for frame in frames:
        image = cv2.imread(str(dataset/frame["filename"]))
        if image is None:
            raise ValueError("Unreadable source frame")
        pixels.update(image.tobytes())
    if pixels.hexdigest() != prep["decoded_pixels_sha256"]:
        raise ValueError("Source pixels differ from the scored frames")


def previous_attempts(dataset, maximum_attempts, required_frames):
    """Keep evidence for technical retries and refuse replacement of a usable flight."""
    attempts = sorted(dataset.parent.glob("attempt_*"))
    if (not attempts or attempts[-1] != dataset or len(attempts) > maximum_attempts
            or [a.name for a in attempts] != [f"attempt_{n:03d}" for n in range(1, len(attempts)+1)]):
        raise ValueError("Unexpected attempt history")
    rejected = []
    for path in attempts[:-1]:
        meta = load(path/"manifest.json")
        if meta["status"] == "complete" and meta["frame_count"] == required_frames:
            raise ValueError("An eligible capture was replaced")
        rejected.append(dict(attempt=path.name, status=meta["status"], frames=meta["frame_count"],
                             manifest_sha256=digest(path/"manifest.json")))
    return rejected


def collect(plan, root, work, role):
    version = dict(plan=digest(root/"plan.json"), code=fingerprints())
    rows = []
    for job in plan["jobs"]:
        # Skip the other role before touching any capture or inference files.
        if job["role"] != role:
            continue
        seed = job["seed"]
        dataset = ready(root, str(seed), dict(plan["suite"], seed=seed))
        if dataset is None:
            raise ValueError(f"Unvalidated recording {seed}")
        directory = work/str(seed)
        prior = previous_attempts(dataset, plan["spec"]["maximum_attempts"], 120)
        report = check_report(directory, version, seed, dataset)
        prep = load(directory/"prepared/prepared.json")
        if (not prep["valid"] or prep["frames"] != 120 or prep["decoded_pixels_sha256"] != report["pixels"]
                or prep["telemetry_sha256"] != report["telemetry"]
                or digest(directory/"prepared/telemetry.csv") != report["telemetry"]
                or digest(directory/"prepared/video.avi") != prep["video_sha256"]):
            raise ValueError(f"Input integrity check failed for {seed}")
        verify_source(dataset, directory, prep)
        from dataset_generator.framework_benchmark import score as replay_score
        score = load(directory/"score.json")
        replay = replay_score(dataset, directory/"prepared", directory/"targets.jsonl")
        if canonical_hash(replay) != canonical_hash(score):
            raise ValueError(f"Ground truth replay differs for {seed}")
        points = usable_points(score)
        counts = {k:v["count"] for k,v in score["stage_metrics"]["stages"].items()}
        rows.append(dict(seed=seed, attempt=report["attempt"], previous_attempts=prior, pixels=report["pixels"],
                         telemetry=report["telemetry"], targets_sha256=report["targets"],
                         score_sha256=report["score"], counts=counts, expected=120, points=points,
                         maximum=max((r[1] for r in points), default=None)))
    return rows


def disjoint(rows):
    for key in ("seed", "pixels", "telemetry"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key} in campaign")


def fit(plan, rows):
    expected = [r["seed"] for r in plan["jobs"] if r["role"] == "calibration"]
    if [row["seed"] for row in rows] != expected or len(rows) != plan["spec"]["calibration_count"]:
        raise ValueError("Wrong calibration membership")
    disjoint(rows)
    return order_statistic([row["maximum"] for row in rows], plan["spec"]["cutoff"])


def binomial_limits(hits, count):
    """Clopper-Pearson limits, assuming iid flight outcomes for a fixed threshold."""
    if not count:
        return None
    from scipy.stats import beta
    def lower(alpha):
        return 0. if hits == 0 else float(beta.ppf(alpha, hits, count-hits+1))
    upper = 1. if hits == count else float(beta.ppf(.975, hits+1, count-hits))
    return dict(two_sided_95=[lower(.025), upper], one_sided_lower_95=lower(.05))


def summarize(rows, q):
    if q is None:
        return None
    if not math.isfinite(q) or q < 0:
        raise ValueError("Nonfinite or negative cutoff")
    expected = sum(r["expected"] for r in rows)
    if expected == 0:
        raise ValueError("No scheduled observations")
    total = hits = whole = nonempty = 0
    area_factors, per_flight = [], []
    for r in rows:
        values = r["points"]
        inside = sum(d <= q for _,d,_ in values)
        area_factors.extend(a for _,_,a in values)
        total += len(values)
        hits += inside
        whole += int(bool(values) and inside == len(values))
        nonempty += bool(values)
        per_flight.append(dict(seed=r["seed"], covered=inside, usable=len(values),
                               covered_whole=(inside == len(values)) if values else None))
    return dict(q=q, expected=expected, usable=total, covered=hits, covered_whole=whole,
                nonempty=nonempty, empty=len(rows)-nonempty,
                mean_area_m2=q*math.fsum(area_factors)/total if total else None,
                pointwise=hits/total if total else None, availability=total/expected,
                covered_per_opportunity=hits/expected, simultaneous=whole/nonempty if nonempty else None,
                iid_interval=binomial_limits(whole,nonempty), per_flight=per_flight)


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--frozen", type=Path, default=FIT)
    p.add_argument("--output", type=Path, default=TEST)
    args = p.parse_args()
    path = args.frozen if args.fit else args.output
    if path.exists():
        p.error("Choose a fresh destination")
    plan = study_plan()
    if load(args.root/"plan.json") != plan:
        raise ValueError("Capture plan mismatch")
    version = dict(plan=digest(args.root/"plan.json"), code=fingerprints(),
                   analysis=digest(Path(__file__)))
    if args.fit:
        calibration = collect(plan, args.root, args.work, "calibration")
        report = dict(version=version, design=plan, role="calibration", fields=FIELDS,
                      flights=calibration, threshold=fit(plan, calibration))
        print(report["threshold"])
    else:
        frozen = load(args.frozen)
        if (frozen["version"] != version or frozen["design"] != plan or frozen["role"] != "calibration"
                or frozen["threshold"] != fit(plan, frozen["flights"])):
            raise ValueError("Frozen fit differs from the protocol")
        calibration = collect(plan, args.root, args.work, "calibration")
        if canonical_hash(calibration) != canonical_hash(frozen["flights"]):
            raise ValueError("Calibration inputs no longer match the frozen report")
        test = collect(plan, args.root, args.work, "test")
        disjoint(calibration+test)
        if len(test) != plan["spec"]["test_count"]:
            raise ValueError("Unexpected test population")
        q, nominal = frozen["threshold"]["q"], plan["spec"]["reference_d2"]
        report = dict(version=version, role="test", fields=FIELDS, flights=test,
                      fit_sha256=digest(args.frozen), baseline=summarize(test, nominal),
                      calibrated=summarize(test, q), area_ratio=q/nominal if q is not None else None,
                      axis_ratio=math.sqrt(q/nominal) if q is not None else None)
        for key in ("baseline","calibrated"):
            if report[key]:
                print(key,{k:v for k,v in report[key].items() if k != "per_flight"})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    main()
