"""Score blind captures, freeze the new flight-level cutoff and evaluate its transfer."""
import argparse
import json
import math
from pathlib import Path
import time

from scripts.flight_coverage import FIELDS, collect, disjoint, fit, summarize
from scripts.profile_d_campaign import ROOT, WORK, digest, inspect_attempt, load, ready, study
from scripts.score_coverage import check_report, fingerprints, score_one

FIT = Path("docs/results/profile_d_fit.json")
TEST = Path("docs/results/profile_d_test.json")


def score_all(plan, root, work, model, timeout):
    import cv2
    import torch
    from ultralytics.utils import torch_utils
    if digest(model) != plan["spec"]["weights_sha256"]:
        raise ValueError("Checkpoint mismatch")
    version = dict(plan=digest(root/"plan.json"), code=fingerprints())
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    for n, job in enumerate(plan["jobs"], 1):
        seed = job["seed"]
        suite = dict(plan["suite"], seed=seed)
        deadline = time.monotonic() + timeout
        while (dataset := ready(root, str(seed), suite)) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Capture {seed} not ready")
            time.sleep(4)
        inspect_attempt(dataset, suite)
        target = work/str(seed)
        if not target.exists():
            staging = work/"attempts"/str(seed)
            staging.mkdir(parents=True, exist_ok=True)
            temp = staging/f"run_{len(list(staging.iterdir()))+1}"
            if (study() != plan or digest(model) != plan["spec"]["weights_sha256"]
                    or fingerprints() != version["code"]):
                raise ValueError("Inference settings changed")
            score_one(dataset, temp, model, plan, version)
            check_report(temp, version, seed, dataset)
            temp.rename(target)
        check_report(target, version, seed, dataset)
        print(f"Processed {n}/39, seed {seed}", flush=True)


def rows(plan, root, work, role):
    result = collect(plan, root, work, role)
    expected = [job["seed"] for job in plan["jobs"] if job["role"] == role]
    if len(expected) != plan["spec"][role+"_count"] or [r["seed"] for r in result] != expected:
        raise ValueError("Wrong flight membership")
    for row in result:
        suite = dict(plan["suite"], seed=row["seed"])
        dataset = ready(root, str(row["seed"]), suite)
        row["simulation"] = inspect_attempt(dataset, suite)
    return result


def analyze(plan, root, work, frozen, fitting):
    version = dict(plan=digest(root/"plan.json"), code=fingerprints(), analysis=digest(Path(__file__)))
    calibration = rows(plan, root, work, "calibration")
    cutoff = fit(plan, calibration)
    reference = dict(version=version, design=plan, role="calibration", fields=FIELDS,
                     flights=calibration, threshold=cutoff)
    if fitting:
        return reference
    if load(frozen) != reference:
        raise ValueError("The frozen fit differs from calibration replay")
    held_out = rows(plan, root, work, "test")
    disjoint(calibration + held_out)
    q, nominal = cutoff["q"], plan["spec"]["reference_d2"]
    return dict(version=version, role="test", fields=FIELDS, flights=held_out,
                fit_sha256=digest(frozen), baseline=summarize(held_out, nominal),
                previous=summarize(held_out, plan["previous_q"]), calibrated=summarize(held_out, q),
                area_ratio=q/nominal if q is not None else None,
                axis_ratio=math.sqrt(q/nominal) if q is not None else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["score", "fit", "test"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--model", type=Path)
    p.add_argument("--timeout", type=int, default=0)
    p.add_argument("--frozen", type=Path, default=FIT)
    p.add_argument("--output", type=Path, default=TEST)
    args = p.parse_args()
    plan = study()
    if load(args.root/"plan.json") != plan:
        raise ValueError("Capture plan changed")
    if args.mode == "score":
        if not args.model:
            p.error("Scoring requires --model")
        score_all(plan, args.root, args.work, args.model, args.timeout)
        return
    fitting = args.mode == "fit"
    path = args.frozen if fitting else args.output
    if path.exists():
        p.error("Choose a new destination")
    report = analyze(plan, args.root, args.work, args.frozen, fitting)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print(path, digest(path))
    if fitting:
        print(report["threshold"])
    else:
        for key in ("baseline", "previous", "calibrated"):
            if report[key]:
                print(key, {k:v for k,v in report[key].items() if k != "per_flight"})


if __name__ == "__main__":
    main()
