"""Predeclare and acquire a randomized 19+20 flight campaign on one fixed route."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.paired_flights import lock, plugin_cache

SPEC = Path("configs/flight_coverage.yaml")
ROOT = Path("datasets/coverage_95")
WORK = Path("runs/coverage_95")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study_plan():
    spec = yaml.safe_load(read(SPEC))
    base = yaml.safe_load(read(spec["base"]))
    scene, = [r for r in base["scenarios"] if r["id"] == spec["route"]]
    if (spec["calibration_count"], spec["test_count"], spec["seed_count"]) != (19, 20, 39):
        raise ValueError("Unrecognized study sizes")
    seeds = list(range(spec["seed_start"], spec["seed_start"] + spec["seed_count"]))
    def order(label):
        def key(seed):
            return hashlib.sha256(f'{spec["randomization"]}/{label}/{seed}'.encode()).digest()
        return sorted(seeds, key=key)
    calibration = set(order("split")[:spec["calibration_count"]])
    jobs = [dict(seed=seed, role="calibration" if seed in calibration else "test")
            for seed in order("capture")]
    settings = dict(base, scenarios=[scene], archive_px4_etc=True)
    settings.pop("seed")
    return dict(spec=spec, suite=settings, jobs=jobs, sigmas=load(spec["uncertainty"]),
                hashes={str(p):digest(p) for p in (SPEC, spec["base"], spec["uncertainty"],
                                                "src/uav_monitoring/configs/botsort_motion.yaml")})


def fixed_length_complete(run_dir, scenario, expected_frames):
    manifest = run_dir / "suite_manifest.json"
    if not manifest.exists():
        return False
    saved = load(manifest)
    if saved["status"] != "complete":
        return False
    attempt = run_dir / saved["attempts"][scenario]
    meta = load(attempt / "manifest.json")
    return meta["status"] == "complete" and meta["frame_count"] == expected_frames


def capture(root):
    from dataset_generator.runner import run
    plan = study_plan()
    root.mkdir(parents=True, exist_ok=True)
    lock(root / "plan.json", json.dumps(plan, indent=2))
    cache = plugin_cache(root.parent / "paired")
    errors = []
    for i, job in enumerate(plan["jobs"], 1):
        seed = job["seed"]
        run_dir = root / str(seed)
        suite = dict(plan["suite"], seed=seed)
        yaml_path = root / f"{seed}.yaml"
        lock(yaml_path, yaml.safe_dump(suite))
        args = SimpleNamespace(suite=yaml_path, seed=None, profile="low", resume=True,
                               scenario=plan["spec"]["route"], smoke=False, px4_root=None,
                               wall_timeout=None, output=run_dir)
        print(f"Flight {i:02}/39 seed {seed}", flush=True)
        frames = suite["duration_s"] * suite["profiles"][args.profile]["fps"]
        while True:
            prior = list((run_dir / args.scenario).glob("attempt_*"))
            if fixed_length_complete(run_dir, args.scenario, frames):
                break
            if len(prior) >= plan["spec"]["maximum_attempts"]:
                errors.append(seed)
                break
            run(args, plugin_build_dir=cache, required_frames=frames)
    if errors:
        raise SystemExit(f"Missing valid capture(s): {errors}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    capture(p.parse_args().root)
