"""Run the frozen pipeline without inspecting the test scores or tuning thresholds."""
import argparse
from pathlib import Path
import time

from scripts.coverage_campaign import ROOT, WORK, digest, load, study_plan
from scripts.score_paired import ready
from dataset_generator.common import write_json


def fingerprints():
    paths = [Path(__file__), Path("src/dataset_generator/framework_benchmark.py"),
             Path("src/dataset_generator/stages.py"), Path("src/dataset_generator/prepare_framework.py")]
    paths.extend(sorted(Path("src/uav_monitoring").glob("*.py")))
    return {p.name: digest(p) for p in paths}


def score_one(dataset, path, model, plan, version):
    import cv2
    import torch
    from dataset_generator.prepare_framework import prepare
    from dataset_generator.framework_benchmark import score
    from uav_monitoring.config import PipelineConfig
    from uav_monitoring.pipeline import VideoPipeline

    spec = plan["spec"]
    vision = spec["vision"]
    path.mkdir(parents=True, exist_ok=False)
    prepared = path/"prepared"
    prep = prepare(dataset, prepared)
    cal = load(dataset/"calibration.json")
    write_json(path/"camera.json", {k: cal[k] for k in ("width", "height", "K")})
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    config = PipelineConfig(video_path=prepared/"video.avi", telemetry_path=prepared/"telemetry.csv",
                            camera_calibration_path=path/"camera.json", model=str(model),
                            tracker=vision["tracker"], record_detector=True, device="cpu", cpu_threads=2,
                            imgsz=vision["imgsz"], confidence=vision["confidence"], iou=vision["nms_iou"],
                            classes=tuple(vision["classes"]), geolocation_anchor="center", surface_height_m=0.,
                            filter_geolocation=True, uncertainty_path=Path(spec["uncertainty"]), strict=True,
                            output_jsonl=path/"targets.jsonl", max_sync_gap_s=prep["max_sync_gap_s"])
    result = VideoPipeline(config).run()
    result.require_complete()
    if result.frames_processed != prep["frames"] or prep["frames"] != 120:
        raise ValueError("Unexpected frame count")
    # The independent reference stream is opened only by the scorer, after targets.jsonl is closed.
    raw = score(dataset, prepared, path/"targets.jsonl")
    if raw["unavailable_telemetry_frames"] or raw["stage_metrics"]["expected"] != 120:
        raise ValueError("Unexpected reference or telemetry population")
    write_json(path/"score.json", raw)
    write_json(path/"report.json", dict(version=version, attempt=dataset.name,
               seed=load(dataset/"manifest.json")["seed"], frames=result.frames_processed,
               pixels=prep["decoded_pixels_sha256"], telemetry=prep["telemetry_sha256"],
               targets=digest(path/"targets.jsonl"), score=digest(path/"score.json")))


def check_report(folder, version, seed, dataset=None):
    report = load(folder/"report.json")
    if (report["version"] != version or report["seed"] != seed or report["frames"] != 120
            or dataset is not None and report["attempt"] != dataset.name
            or report["score"] != digest(folder/"score.json")
            or report["targets"] != digest(folder/"targets.jsonl")):
        raise ValueError(f"Changed profile or corrupted cache at {folder}")
    return report


def main():
    import cv2
    import torch
    from ultralytics.utils import torch_utils
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=0, help="Wait up to N seconds per pending capture")
    args = parser.parse_args()
    plan = study_plan()
    if plan != load(args.root/"plan.json") or digest(args.model) != plan["spec"]["weights_sha256"]:
        raise ValueError("Plan or checkpoint mismatch")
    version = dict(plan=digest(args.root/"plan.json"), code=fingerprints())
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    for i, job in enumerate(plan["jobs"], 1):
        seed = job["seed"]
        suite = dict(plan["suite"], seed=seed)
        deadline = time.monotonic() + args.timeout
        while (dataset := ready(args.root, str(seed), suite)) is None:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Capture {seed} not ready")
            time.sleep(4)
        output = args.work/str(seed)
        if not output.exists():
            staging = args.work/"attempts"/str(seed)
            staging.mkdir(parents=True, exist_ok=True)
            folder = staging/f"run_{len(list(staging.iterdir()))+1}"
            if study_plan() != plan or fingerprints() != version["code"] or digest(args.model) != plan["spec"]["weights_sha256"]:
                raise ValueError("Inference settings changed during campaign")
            score_one(dataset, folder, args.model, plan, version)
            check_report(folder, version, seed, dataset)
            folder.rename(output)
        check_report(output, version, seed, dataset)
        print(f"Processed {i}/39, seed {seed}", flush=True)


if __name__ == "__main__":
    main()
