"""Two fresh Gazebo recordings. Change only the network input size, never refit the threshold."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import yaml

from scripts.altitude_rescue import (BASE, MODEL, MODES, RULE, UNCERTAINTY, admissible,
                                     digest, evaluate, infer, prepare, variants)
from scripts.paired_flights import lock, plan, plugin_cache

SPEC = Path("configs/altitude_scale.yaml")


def read(path):
    return json.loads(Path(path).read_text())


def validate_spec(spec, model):
    prior = read(spec["prior"])["protocol"]
    if (spec["seeds"] != [8401, 8402] or spec["scenario"] != "04"
            or spec["reference"] != BASE or spec["candidate"] != "1280_strict"
            or prior["script_sha256"] != digest(Path("scripts/altitude_rescue.py"))
            or prior["weights_sha256"] != digest(model) or prior["modes"] != MODES
            or prior["uncertainty_sha256"] != digest(UNCERTAINTY) or prior["tracker"] != variants()["gmc"]
            or prior["rule"] != RULE or spec["required_per_flight"] != {k:v for k,v in RULE.items() if k != "selection"}):
        raise ValueError("Scale replication protocol differs from the fixed design")


def compare(rows):
    trial = rows["1280_strict"]
    diff = trial["correct_id_iou50_within_1m"] - rows[BASE]["correct_id_iou50_within_1m"]
    return dict(extra_hits=diff, passed=admissible(trial) and diff >= RULE["minimum_extra_hits"])


def capture(spec, root):
    from dataset_generator.runner import run
    suite = dict(plan())["calibration_8203_standard"]
    root.mkdir(exist_ok=True, parents=True)
    lock(root/"protocol.yaml", SPEC.read_text())
    cache = plugin_cache(root.parent / "paired")
    for seed in spec["seeds"]:
        path = root / f"{seed}.yaml"
        lock(path, yaml.safe_dump(dict(suite, seed=seed)))
        args = SimpleNamespace(suite=path, seed=None, profile="low", resume=True,
                               scenario="04", smoke=False, px4_root=None, wall_timeout=None,
                               output=root / str(seed))
        if run(args, plugin_build_dir=cache) and run(args, plugin_build_dir=cache):
            raise RuntimeError(f"Capture failure for {seed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/altitude_scale"))
    p.add_argument("--work", type=Path, default=Path("runs/altitude_scale"))
    p.add_argument("--output", type=Path, default=Path("docs/results/altitude_scale.json"))
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    spec = yaml.safe_load(SPEC.read_text())
    validate_spec(spec, args.model)
    if args.capture:
        capture(spec, args.root)
        return
    if args.output.exists() or args.work.exists():
        p.error("Choose unused work and output paths")
    if (args.root / "protocol.yaml").read_text() != SPEC.read_text():
        p.error("Capture protocol mismatch")
    import torch
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    reports = {}
    known = set()
    for filename in [spec["prior"], "docs/results/altitude_rescue_8301.json"]:
        prior = read(filename)
        known.update([prior["pixels_sha256"], prior["telemetry_sha256"]])
    for seed in spec["seeds"]:
        base = args.root / str(seed)
        suite = read(base / "suite_manifest.json")
        if suite["status"] != "complete":
            raise ValueError("Capture not validated")
        dataset = base / suite["attempts"]["04"]
        meta = read(dataset / "manifest.json")
        if (meta["seed"] != seed or meta["scenario"] != read(spec["prior"])["scenario"]
                or meta["profile"] != dict(width=640,height=360,fps=10) or meta["frame_count"] != RULE["frames"]):
            raise ValueError("Unexpected capture settings")
        work = args.work / str(seed)
        work.mkdir(parents=True)
        prep = prepare(dataset, work / "prepared")
        for k in ("decoded_pixels_sha256", "telemetry_sha256"):
            if prep[k] in known:
                raise ValueError("Duplicate recording")
            known.add(prep[k])
        cal = read(dataset / "calibration.json")
        (work / "camera.json").write_text(json.dumps({k: cal[k] for k in ("width","height","K")}))
        predictions = {key: infer(work, key, args.model, prep) for key in (BASE, spec["candidate"])}
        rows = {key: dict(evaluate(dataset, work, key), **evidence) for key, evidence in predictions.items()}
        reports[seed] = dict(results=rows, pixels_sha256=prep["decoded_pixels_sha256"],
                             telemetry_sha256=prep["telemetry_sha256"], **compare(rows))
        print(seed, compare(rows), flush=True)
    with args.output.open("x") as out:
        json.dump(dict(spec=spec, spec_sha256=digest(SPEC), weights_sha256=digest(args.model),
                       flights=reports, passed=all(r["passed"] for r in reports.values())),out,indent=2,allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
