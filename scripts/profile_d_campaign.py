"""Record a new fixed-route split after the two simulator settings have changed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.climb_campaign import check_delay, snapshot
from scripts.coverage_campaign import digest, fixed_length_complete, load, study_plan
from scripts.paired_flights import lock, plugin_cache
from scripts.score_paired import ready

PROTOCOL = Path("configs/profile_d_coverage.yaml")
ROOT = Path("datasets/profile_d_coverage")
WORK = Path("runs/profile_d_coverage")


def study():
    update = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    previous = study_plan()
    setup = snapshot()
    profile = setup["protocol"]["arms"][update["arm"]]
    if profile != [5, 0]:
        raise ValueError("Expected the vertical departure with zero simulation GPS delay")
    spec = dict(previous["spec"], seed_start=update["seed_start"],
                randomization=update["randomization"], comparison=update["comparison"])
    seeds = range(spec["seed_start"], spec["seed_start"] + spec["seed_count"])
    old = {job["seed"] for job in previous["jobs"]}
    old.update(job["seed"] for job in setup["jobs"].values())
    if old.intersection(seeds):
        raise ValueError("Flight seed already seen in the earlier campaigns")

    def order(label):
        return sorted(seeds, key=lambda seed: hashlib.sha256(
            f'{spec["randomization"]}/{label}/{seed}'.encode()).digest())

    calibration = set(order("split")[:spec["calibration_count"]])
    jobs = [dict(seed=s, role="calibration" if s in calibration else "test") for s in order("capture")]
    scene, = previous["suite"]["scenarios"]
    suite = dict(previous["suite"], sitl_gps_delay_ms=profile[1],
                 scenarios=[dict(scene, vertical_until_m=profile[0])])
    if dict(suite, seed=9201) != setup["jobs"]["9201_east_vertical_zero"]:
        raise ValueError("Flight geometry differs from arm D")
    hashes = dict(previous["hashes"])
    for path in (PROTOCOL, Path(__file__).relative_to(Path.cwd()), Path(update["previous_fit"]),
                 Path("scripts/flight_coverage.py"), Path("scripts/score_coverage.py"),
                 Path("scripts/climb_campaign.py")):
        hashes[path.as_posix()] = digest(path)
    return dict(spec=spec, suite=suite, jobs=jobs, sigmas=previous["sigmas"], hashes=hashes,
                settings=update, inputs_sha256_lf=setup["inputs_sha256_lf"],
                previous_q=load(update["previous_fit"])["threshold"]["q"])


def inspect_attempt(attempt, suite):
    log = check_delay(attempt, suite["sitl_gps_delay_ms"])
    release = load(attempt/"manifest.json")["lateral_release"]
    height = -release["ned_m"][2]
    if not math.isfinite(height) or height < suite["scenarios"][0]["vertical_until_m"]:
        raise ValueError("Premature lateral release")
    return dict(release_m=height, gps_delay_ms=suite["sitl_gps_delay_ms"], ulog_sha256=digest(log))


def capture(root):
    from dataset_generator.runner import run
    plan = study()
    root.mkdir(parents=True, exist_ok=True)
    lock(root/"plan.json", json.dumps(plan, indent=2))
    cache = plugin_cache(root.parent/"paired")
    sid = plan["spec"]["route"]
    failed = []
    for i, job in enumerate(plan["jobs"], 1):
        name = str(job["seed"])
        suite = dict(plan["suite"], seed=job["seed"])
        source = root/(name+".yaml")
        lock(source, yaml.safe_dump(suite))
        args = SimpleNamespace(suite=source, seed=None, profile="low", resume=True, scenario=sid,
                               smoke=False, px4_root=None, wall_timeout=None, output=root/name)
        print(f"Flight {i}/39 seed {name}", flush=True)
        while not fixed_length_complete(args.output, sid, 120):
            if len(list((args.output/sid).glob("attempt_*"))) >= plan["spec"]["maximum_attempts"]:
                failed.append(name)
                break
            if study() != plan:
                raise ValueError("Capture inputs have changed")
            run(args, plugin_build_dir=cache, required_frames=120)
        if name not in failed:
            inspect_attempt(ready(root, name, suite), suite)
    if failed:
        raise RuntimeError(f"Missing captures: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    capture(parser.parse_args().root)
