"""Counterbalanced departure intervention, confined to local Gazebo/PX4 recordings."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

import yaml

from scripts.coverage_campaign import digest, fixed_length_complete, load
from scripts.paired_flights import lock, plugin_cache
from scripts.score_paired import ready, verified_report

SPEC = Path("configs/climb_study.yaml")
ROOT = Path("datasets/climb_study")
WORK = Path("runs/climb_study")


def snapshot():
    spec = yaml.safe_load(SPEC.read_text())
    base = yaml.safe_load(Path(spec["base"]).read_text())
    scenes = {s["id"]: s for s in yaml.safe_load(Path(spec["scenes"]).read_text())["scenarios"]}
    profile = yaml.safe_load(Path(spec["profile"]).read_text())
    paths = [SPEC, Path(spec["base"]), Path(spec["scenes"]), Path(spec["profile"]),
             Path(profile["uncertainty"]), Path("src/uav_monitoring/configs/botsort_motion.yaml"),
             Path("scripts/climb_campaign.py"), Path("scripts/run_scientific_simulation.py"),
             Path("scripts/score_paired.py"), Path("scripts/paired_flights.py"),
             Path("scripts/coverage_campaign.py")]
    for parent in ["src/dataset_generator", "src/uav_monitoring", "simulation/dataset"]:
        paths.extend(p for p in Path(parent).iterdir() if p.is_file() and p.suffix in {".py",".cc",".txt"})
    inputs = {p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
              for p in sorted(paths)}
    jobs = {}
    seeds = set()
    for seed, direction, order in spec["blocks"]:
        if seed in seeds or sorted(order) != sorted(spec["arms"]):
            raise ValueError("Duplicate seed or invalid departure order")
        seeds.add(seed)
        sid = {"east":"02", "west":"02", "two_cars":"06"}[direction]
        for mode in order:
            case = dict(scenes[sid])
            if direction == "west":
                case["speed_m_s"] *= -1
            height, delay = spec["arms"][mode]
            if height:
                case["vertical_until_m"] = height
            name = f"{seed}_{direction}_{mode}"
            jobs[name] = dict(base, seed=seed, sitl_gps_delay_ms=delay, archive_px4_etc=True, scenarios=[case])
    return dict(protocol=spec, inputs_sha256_lf=inputs, jobs=jobs, vision=profile["vision"],
                weights=profile["weights_sha256"], sigmas=load(profile["uncertainty"]),
                uncertainty=profile["uncertainty"])


def check_delay(attempt, expected):
    from pyulog import ULog
    log, = list((attempt/"px4").rglob("*.ulg"))
    ulog = ULog(str(log),message_name_filter_list=["estimator_status"])
    if (load(attempt/"manifest.json").get("sitl_gps_delay_ms")!=expected
            or ulog.initial_parameters["EKF2_GPS_DELAY"]!=expected
            or any(key=="EKF2_GPS_DELAY" and value!=expected for _,key,value in ulog.changed_parameters)):
        raise ValueError(f"Unexpected GNSS delay at {attempt}")
    return log


def capture(root, plan):
    from dataset_generator.runner import run
    root.mkdir(parents=True, exist_ok=True)
    lock(root/"plan.json", json.dumps(plan, indent=2))
    cache = plugin_cache(root.parent/"paired")
    failed = []
    for i,(name,suite) in enumerate(plan["jobs"].items(),1):
        sid = suite["scenarios"][0]["id"]
        directory = root/name
        cfg = root/(name+".yaml")
        lock(cfg, yaml.safe_dump(suite))
        frames = suite["duration_s"]*suite["profiles"]["low"]["fps"]
        print(f"Block run {i}/{len(plan['jobs'])}: {name}",flush=True)
        while not fixed_length_complete(directory,sid,frames):
            if len(list((directory/sid).glob("attempt_*"))) >= plan["protocol"]["max_attempts"]:
                failed.append(name)
                break
            if snapshot()!=plan:
                raise ValueError("Frozen study inputs changed")
            args = SimpleNamespace(suite=cfg,seed=None,profile="low",resume=True,scenario=sid,
                                   smoke=False,px4_root=None,wall_timeout=None,output=directory)
            run(args,plugin_build_dir=cache,required_frames=frames)
        if name not in failed:
            check_delay(ready(root,name,suite),suite["sitl_gps_delay_ms"])
    if failed:
        raise RuntimeError(f"Missing valid captures: {failed}")


def score(root, work, model, plan, wait):
    if load(root/"plan.json")!=plan or digest(model)!=plan["weights"]:
        raise ValueError("Incorrect capture plan or checkpoint")
    work.mkdir(parents=True,exist_ok=True)
    lock(work/"plan.json",json.dumps(plan,indent=2))
    for i,(name,suite) in enumerate(plan["jobs"].items(),1):
        deadline = time.monotonic()+wait
        while (attempt:=ready(root,name,suite)) is None:
            if time.monotonic()>=deadline:
                raise RuntimeError(f"Missing capture {name}")
            time.sleep(4)
        if snapshot()!=plan or digest(model)!=plan["weights"]:
            raise ValueError("Frozen study inputs changed")
        out = work/name
        if not out.exists():
            staging = work/"attempts"/name
            staging.mkdir(parents=True,exist_ok=True)
            temp = staging/f"run_{len(list(staging.iterdir()))+1:03d}"
            v = plan["vision"]
            with (staging/(temp.name+".log")).open("x") as log:
                subprocess.run([sys.executable,"-B","-m","scripts.run_scientific_simulation",
                                "--study","--dataset",str(attempt),"--model",str(model),
                                "--imgsz",str(v["imgsz"]),"--tracker",v["tracker"],
                                "--uncertainty",plan["uncertainty"],"--output",str(temp)],
                               check=True,stdout=log,stderr=subprocess.STDOUT)
            verified_report(temp,attempt,plan["weights"],plan["sigmas"])
            temp.rename(out)
        verified_report(out,attempt,plan["weights"],plan["sigmas"])
        print(f"Scored {i}/{len(plan['jobs'])}: {name}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["capture","score"])
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--model",type=Path)
    p.add_argument("--wait",type=int,default=0,help="Wait up to N seconds per capture")
    args=p.parse_args()
    plan=snapshot()
    if args.mode=="capture":
        capture(args.root,plan)
    elif args.model is not None:
        score(args.root,args.work,args.model,plan,args.wait)
    else:
        p.error("Scoring requires --model")


if __name__=="__main__":
    main()
