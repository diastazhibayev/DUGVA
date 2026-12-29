"""Freeze an 11-condition simulator study and acquire each planned flight once."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.climb_campaign import check_delay
from scripts.coverage_campaign import digest, fixed_length_complete, load
from scripts.paired_flights import lock, plugin_cache
from scripts.score_paired import ready

CONFIG = Path("configs/maneuver_study.yaml")
ROOT = Path("datasets/maneuvers")
WORK = Path("runs/maneuvers")


def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def study():
    protocol = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    base, scenes, profile = [yaml.safe_load(Path(protocol[k]).read_text(encoding="utf-8"))
                             for k in ("base", "scenes", "profile")]
    lookup = {s["id"]:s for s in scenes["scenarios"]}
    if (protocol["repeats"], protocol["calibration_per_condition"], len(protocol["conditions"])) != (4,2,11):
        raise ValueError("Unexpected split design")
    paths = [CONFIG, Path("scripts/maneuver_campaign.py"), Path("scripts/score_coverage.py"),
             Path("scripts/score_paired.py"), Path("scripts/coverage_campaign.py"),
             Path("scripts/climb_campaign.py"), Path("scripts/paired_flights.py"), Path("scripts/flight_bias.py"),
             Path(profile["uncertainty"]), Path("src/uav_monitoring/configs/botsort_motion.yaml")]
    paths.extend(Path(protocol[k]) for k in ("base", "scenes", "profile", "predictors"))
    for parent in ("src/uav_monitoring", "src/dataset_generator", "simulation/dataset"):
        paths.extend(p for p in Path(parent).iterdir() if p.is_file() and p.suffix in (".py",".cc",".txt"))
    def shuffle(label, seeds):
        return sorted(seeds, key=lambda seed:hashlib.sha256(
            f'{protocol["salt"]}/{label}/{seed}'.encode()).digest())
    jobs, labels = {}, {}
    for i, (condition, sid, altitude, tilt, speed) in enumerate(protocol["conditions"]):
        scene = dict(lookup[sid], altitude_m=altitude, camera_tilt_deg=tilt)
        if speed is not None:
            scene["speed_m_s"] = speed
        first = protocol["first_seed"]+4*i
        for j,seed in enumerate(shuffle("split", range(first,first+4))):
            role = "calibration" if j<2 else "test"
            if condition == protocol["stress"]:
                role = "stress"
            jobs[str(seed)] = dict(base, seed=seed, scenarios=[scene], archive_px4_etc=True,
                                   sitl_gps_delay_ms=protocol["gps_delay_ms"])
            labels[str(seed)] = dict(condition=condition, role=role)
    if len({v["condition"] for v in labels.values()}) != 11 or sum(
            v["role"]=="stress" for v in labels.values())!=4:
        raise ValueError("Invalid stratum labels")
    order = shuffle("capture",jobs)
    return dict(protocol=protocol, jobs={s:jobs[s] for s in order}, labels=labels,
                inputs_sha256_lf={p.as_posix():checksum(p) for p in sorted(paths)},
                weights=profile["weights_sha256"], vision=profile["vision"],
                uncertainty=profile["uncertainty"], sigmas=load(profile["uncertainty"]))


def capture(root):
    from dataset_generator.runner import run
    from dataset_generator.scene import preflight
    plan = study()
    for suite in plan["jobs"].values():
        preflight(suite["scenarios"][0],suite["profiles"]["low"],suite["hfov_deg"],suite["duration_s"])
    root.mkdir(exist_ok=True,parents=True)
    lock(root/"plan.json",json.dumps(plan,indent=2))
    cache = plugin_cache(root.parent/"paired")
    failed = []
    for i,(name,suite) in enumerate(plan["jobs"].items(),1):
        sid = suite["scenarios"][0]["id"]
        source = root/(name+".yaml")
        lock(source,yaml.safe_dump(suite))
        args = SimpleNamespace(suite=source,seed=None,profile="low",resume=True,scenario=sid,
                               smoke=False,px4_root=None,wall_timeout=None,output=root/name)
        print(f"Flight {i}/{len(plan['jobs'])}: {name}",flush=True)
        while not fixed_length_complete(args.output,sid,120):
            if len(list((args.output/sid).glob("attempt_*")))>=plan["protocol"]["max_attempts"]:
                failed.append(name)
                break
            if study()!=plan:
                raise ValueError("Frozen inputs changed")
            run(args,plugin_build_dir=cache,required_frames=120)
        if name not in failed:
            check_delay(ready(root,name,suite),suite["sitl_gps_delay_ms"])
    if failed:
        raise RuntimeError(f"Missing valid captures: {failed}")


def validate_scored(plan,root,work,name):
    from scripts.maneuver_score import validate
    return validate(plan,root,work,name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    capture(parser.parse_args().root)
