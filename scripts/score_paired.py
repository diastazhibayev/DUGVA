"""Evaluate only validated attempts, once per flight. Optionally wait for the capture worker."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.paired_flights import DEFAULT, plan


def verified_report(output, attempt, model_hash, sigmas):
    report = json.loads((output / "report.json").read_text())
    expected = dict(imgsz=960, tracker="botsort_motion.yaml", confidence=.30, nms_iou=.70,
                    classes=[3, 4, 5, 8])
    if (not report["complete"] or len(report["datasets"]) != 1
            or Path(report["datasets"][0]["dataset"]).resolve() != attempt.resolve()
            or report["weights_sha256"] != model_hash or report["vision"] != expected
            or report["uncertainty_sigmas"] != sigmas or report["domain"] != "simulation"):
        raise ValueError(f"Saved run differs from requested settings in {output}")
    return report


def ready(root, name, suite):
    manifest = root / name / "suite_manifest.json"
    if not manifest.is_file():
        return None
    try:
        record = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return None  # The capture process can be rewriting its status.
    if record["status"] != "complete":
        return None
    scene, = suite["scenarios"]
    attempt = manifest.parent / record["attempts"][scene["id"]]
    meta = json.loads((attempt / "manifest.json").read_text())
    if (meta["status"] != "complete" or meta["scenario"] != scene or meta["seed"] != suite["seed"]
            or meta["profile"] != suite["profiles"]["low"] or meta["duration_requested_s"] != suite["duration_s"]):
        raise ValueError(f"Unexpected capture {attempt}")
    return attempt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=DEFAULT)
    p.add_argument("--root", type=Path, default=Path("datasets/paired"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/paired"))
    p.add_argument("--wait-seconds", type=int, default=0, help="Maximum wait per unfinished capture")
    args = p.parse_args()
    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    sigmas = json.loads(Path("configs/uncertainty_example.json").read_text())
    jobs = list(plan(args.protocol))
    if json.loads((args.root / "plan.json").read_text()) != [list(job) for job in jobs]:
        raise ValueError("Capture plan differs from the scoring protocol")
    for name, suite in jobs:
        deadline = time.monotonic() + args.wait_seconds
        while (attempt := ready(args.root, name, suite)) is None:
            if time.monotonic() > deadline:
                raise SystemExit(f"{name} is not complete")
            time.sleep(5)
        output = args.output / name
        if (output / "report.json").is_file():
            verified_report(output, attempt, model_hash, sigmas)
            print("Reusing", name, flush=True)
            continue
        # Publish a run only on successful completion. Interrupted attempts remain inspectable.
        if output.exists():
            raise FileExistsError(f"Existing partial run in {output}. Choose a fresh --output.")
        attempts = args.output / "_attempts" / name
        attempts.mkdir(exist_ok=True, parents=True)
        staging = attempts / f"run_{len(list(attempts.iterdir())) + 1:03d}"
        subprocess.run([sys.executable, "-B", "-m", "scripts.run_scientific_simulation",
                        "--study", "--dataset", str(attempt), "--model", str(args.model),
                        "--imgsz", "960", "--tracker", "botsort_motion.yaml", "--uncertainty",
                        "configs/uncertainty_example.json", "--output", str(staging)], check=True)
        verified_report(staging, attempt, model_hash, sigmas)
        staging.rename(output)


if __name__ == "__main__":
    main()
