"""Run one local PX4/Gazebo instance at a time and preserve every attempt."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT = Path("configs/paired_flights.yaml")


def plan(path=DEFAULT):
    spec = yaml.safe_load(path.read_text())
    base = yaml.safe_load(Path(spec["base"]).read_text())
    scenes = {row["id"]: row for row in yaml.safe_load(Path(spec["scenes"]).read_text())["scenarios"]}
    seeds = [*spec["development"], *spec["pairs"], *(seed for k in ("calibration", "transfer")
                                                        for seed, _ in spec[k])]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed reused across groups")
    for role in ("calibration", "pairs", "transfer"):
        if role == "pairs":
            jobs = [(seed, "02", direction) for j, seed in enumerate(spec[role])
                    for direction in (["east", "west"] if j % 2 == 0 else ["west", "east"])]
        else:
            jobs = [(seed, sid, "standard") for seed, sid in spec[role]]
        for seed, sid, direction in jobs:
            scene = dict(scenes[sid])
            if direction == "west":
                scene["speed_m_s"] = -scene["speed_m_s"]
            yield f"{role}_{seed}_{direction}", dict(base, seed=seed, scenarios=[scene])


def lock(path, data):
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Protocol changed at {path}, choose a new output root")
    else:
        path.write_text(data)


def plugin_cache(root):
    digest = hashlib.sha256()
    for source in sorted(Path("simulation/dataset").iterdir()):
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    return root / ("build_" + digest.hexdigest()[:16])


def main():
    from dataset_generator.runner import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT)
    parser.add_argument("--root", type=Path, default=Path("datasets/paired"))
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("negative retry count")
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    jobs = list(plan(args.protocol))
    lock(root / "plan.json", json.dumps(jobs, indent=2))
    lock(root / args.protocol.name, args.protocol.read_text())
    cache = plugin_cache(root)
    failed = []
    for name, suite in jobs:
        suite_path = root / (name + ".yaml")
        lock(suite_path, yaml.safe_dump(suite))
        args_one = SimpleNamespace(suite=suite_path, seed=None, profile="low", resume=True,
                                   scenario=None, smoke=False, px4_root=None, wall_timeout=None,
                                   output=root / name)
        for attempt in range(args.retries + 1):
            print(name, attempt + 1, flush=True)
            if run(args_one, plugin_build_dir=cache) == 0:
                break
        else:
            failed.append(name)
    if failed:
        raise SystemExit("Unfinished flights: " + ", ".join(failed))


if __name__ == "__main__":
    main()
