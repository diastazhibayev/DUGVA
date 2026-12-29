"""Paired correctness and timing check on the local, recorded simulation 707."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / "src"))

from uav_events.demo import ARCHIVE, ROOT, demo, evaluate_707, read, PROFILE
from uav_events.sessions import DB, digest, process
from uav_events.store import Store
from uav_monitoring.config import PipelineConfig


def run_one(out, full, parallel):
    if full:
        os.environ["YOLO_CONFIG_DIR"] = str(HOME / ".work/yolo")
        os.environ["YOLO_OFFLINE"] = "true"
        import torch
        import cv2
        import ultralytics

        torch.manual_seed(42)
        torch.set_num_threads(2)
        cv2.setRNGSeed(42)
        cv2.setNumThreads(2)
        weights = ROOT / "runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt"
        if digest(weights) != read(PROFILE)["profile"]["weights_sha256"]:
            raise ValueError("Study weights changed")
        cfg = PipelineConfig(
            video_path=ARCHIVE / "prepared/video.avi", telemetry_path=ARCHIVE / "prepared/telemetry.csv",
            camera_calibration_path=ARCHIVE / "camera.json", model=str(weights), classes=(3, 4, 5, 8),
            device="cpu", cpu_threads=2, imgsz=960, tracker="botsort_motion.yaml", strict=True,
            filter_geolocation=True, max_sync_gap_s=.100001,
            uncertainty_path=ROOT / "configs/uncertainty_example.json")
        meta = process(cfg, out, parallel=parallel)
        score = evaluate_707(out)
        versions = dict(torch=str(torch.__version__), opencv=cv2.__version__, ultralytics=ultralytics.__version__)
    else:
        meta = demo(out, parallel=parallel)
        score = read(out / "evaluation.json")
        versions = {}
    result = dict(stats=meta["stats"], score=score, versions=versions,
                  weights_sha256=meta["provenance"].get("weights_sha256"))
    if sys.platform.startswith("linux"):
        import resource
        result["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / "timing.json").write_text(json.dumps(result, indent=2), encoding="utf8")


def check(out):
    with Store(out / "serial" / DB) as a, Store(out / "parallel" / DB) as b:
        x, y = a.meta(), b.meta()
        if (x["status"] != "finished" or y["status"] != "finished" or x["run_id"] == y["run_id"]
                or x["source_id"] != y["source_id"] or x["source_id"] != read(PROFILE)["video_sha256"]
                or x["parameters"] != y["parameters"] or x["inputs"] != y["inputs"]
                or x["stats"]["prediction_sha256"] != y["stats"]["prediction_sha256"]):
            raise RuntimeError("The two runs do not agree")
        frames = boxes = observed = 0
        for fid, (left, right) in enumerate(zip(a.frames(), b.frames(), strict=True)):
            for row in (left, right):
                del row["run_id"]
            if left != right or left["frame_id"] != fid:
                raise RuntimeError(f"Mismatch in frame {fid}")
            frames += 1
            boxes += len(left["detector_boxes"])
            observed += len(left["targets"])
        if (frames != 300 or observed != 574 or a.frame(150)["targets"] or
                a.tracks() != b.tracks() or [t["tracking_id"] for t in a.tracks()] != [1, 2]):
            raise RuntimeError("Unexpected coverage or tracks")
        return dict(source_id=x["source_id"], parameters=x["parameters"], inputs=x["inputs"],
                    frames_equal=frames, raw_boxes=boxes, targets=observed,
                    frame_150_targets=0, tracks=a.tracks())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--full", action="store_true", help="Run YOLO and BoT-SORT again in both modes")
    p.add_argument("--parallel-first", action="store_true", help="Reverse the order for a second pair")
    p.add_argument("--worker", choices=("serial", "parallel"), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return run_one(args.out, args.full, args.worker == "parallel")
    args.out.mkdir(parents=True, exist_ok=False)
    order = ("parallel", "serial") if args.parallel_first else ("serial", "parallel")
    results = dict(mode="inference" if args.full else "archived_vision", system=platform.system(), order=order,
                   python=platform.python_version(), timing="Engine.run seconds, one new process per mode")
    sources = sorted((HOME / "uav_events").glob("*.py"))
    results["source_sha256"] = {f.name: digest(f) for f in sources}
    for mode in order:
        directory = args.out / mode
        cmd = [sys.executable, "-B", __file__, "--out", str(directory), "--worker", mode]
        subprocess.run(cmd + (["--full"] if args.full else []), check=True)
        results[mode] = read(directory / "timing.json")
        print(mode, results[mode]["stats"], flush=True)
    results["comparison"] = check(args.out)
    if any(digest(f) != results["source_sha256"][f.name] for f in sources):
        raise RuntimeError("Framework files changed during the comparison")
    report = args.out / "comparison.json"
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print("Verified", report)


if __name__ == "__main__":
    main()
