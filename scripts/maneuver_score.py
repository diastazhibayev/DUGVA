"""Commit complete predictions atomically without reporting control outcomes."""
import argparse
import json
from pathlib import Path
import time

from dataset_generator.common import write_json
from scripts.maneuver_campaign import ROOT, WORK, check_delay, checksum, digest, load, lock, ready, study
from scripts.flight_coverage import previous_attempts, verify_source, canonical_hash
from scripts.score_coverage import check_report


def version(root):
    return dict(plan=digest(root/"plan.json"), scorer=checksum(Path(__file__)))


def evidence(dataset):
    return {name:digest(dataset/name) for name in ("manifest.json","ground_truth.jsonl",
            "calibration.json","frame_index.csv","telemetry_aligned.csv","assets/car.dae")}


def validate(plan,root,work,name):
    suite = plan["jobs"][name]
    dataset = ready(root,name,suite)
    if dataset is None or load(root/"plan.json")!=plan or load(work/"plan.json")!=plan:
        raise ValueError(f"Unvalidated capture or changed plan: {name}")
    previous_attempts(dataset,plan["protocol"]["max_attempts"],120)
    folder = work/name
    report = check_report(folder,version(root),suite["seed"],dataset)
    prep = load(folder/"prepared/prepared.json")
    log = check_delay(dataset,suite["sitl_gps_delay_ms"])
    if (not prep["valid"] or prep["frames"]!=120 or report["source"]!=evidence(dataset)
            or Path(prep["source_dataset"]).resolve()!=dataset.resolve()
            or digest(log)!=report["ulog"] or report["pixels"]!=prep["decoded_pixels_sha256"]
            or report["telemetry"]!=prep["telemetry_sha256"]
            or digest(folder/"prepared/telemetry.csv")!=report["telemetry"]
            or digest(folder/"prepared/video.avi")!=prep["video_sha256"]):
        raise ValueError(f"Stale scored inputs for {name}")
    return dataset


def process(dataset,path,plan,model,stamp):
    import cv2
    import torch
    from dataset_generator.framework_benchmark import score
    from dataset_generator.prepare_framework import prepare
    from uav_monitoring.config import PipelineConfig
    from uav_monitoring.pipeline import VideoPipeline

    meta = load(dataset/"manifest.json")
    log = check_delay(dataset,plan["protocol"]["gps_delay_ms"])
    sources = evidence(dataset)
    path.mkdir()
    prepared = path/"prepared"
    prep = prepare(dataset,prepared)
    camera = load(dataset/"calibration.json")
    write_json(path/"camera.json",{k:camera[k] for k in ("width","height","K")})
    v = plan["vision"]
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    cfg = PipelineConfig(video_path=prepared/"video.avi",telemetry_path=prepared/"telemetry.csv",
                         camera_calibration_path=path/"camera.json",model=str(model),device="cpu",
                         tracker=v["tracker"],confidence=v["confidence"],iou=v["nms_iou"],
                         classes=tuple(v["classes"]),imgsz=v["imgsz"],cpu_threads=2,strict=True,
                         geolocation_anchor="center",surface_height_m=0.,filter_geolocation=True,
                         record_detector=True,uncertainty_path=Path(plan["uncertainty"]),
                         max_sync_gap_s=prep["max_sync_gap_s"],output_jsonl=path/"targets.jsonl")
    result = VideoPipeline(cfg).run()
    result.require_complete()
    if result.frames_processed!=120 or prep["frames"]!=120:
        raise ValueError("Wrong acquisition length")
    verify_source(dataset,path,prep)
    raw = score(dataset,prepared,path/"targets.jsonl")
    expected = 240 if meta["scenario"]["id"]=="06" else 120
    if (raw["unavailable_telemetry_frames"] or raw["stage_metrics"]["expected"]!=expected
            or evidence(dataset)!=sources or digest(model)!=plan["weights"]):
        raise ValueError("Unexpected scoring population or modified inputs")
    write_json(path/"score.json",raw)
    write_json(path/"report.json",dict(version=stamp,attempt=dataset.name,seed=meta["seed"],
               frames=120,pixels=prep["decoded_pixels_sha256"],telemetry=prep["telemetry_sha256"],
               targets=digest(path/"targets.jsonl"),score=digest(path/"score.json"),
               ulog=digest(log),source=sources))


def main():
    import cv2
    import torch
    from ultralytics.utils import torch_utils
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--wait",type=int,default=0)
    args = p.parse_args()
    plan = study()
    if load(args.root/"plan.json")!=plan or digest(args.model)!=plan["weights"]:
        raise ValueError("Capture or checkpoint mismatch")
    args.work.mkdir(parents=True,exist_ok=True)
    lock(args.work/"plan.json",json.dumps(plan,indent=2))
    stamp = version(args.root)
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    for i,(name,suite) in enumerate(plan["jobs"].items(),1):
        deadline = time.monotonic()+args.wait
        while (dataset:=ready(args.root,name,suite)) is None:
            if time.monotonic()>=deadline:
                raise TimeoutError(f"Missing flight {name}")
            time.sleep(4)
        output = args.work/name
        if not output.exists():
            if study()!=plan or version(args.root)!=stamp or digest(args.model)!=plan["weights"]:
                raise ValueError("Frozen inputs changed")
            staging = args.work/"attempts"/name
            staging.mkdir(parents=True,exist_ok=True)
            temp = staging/f"run_{len(list(staging.iterdir()))+1}"
            process(dataset,temp,plan,args.model,stamp)
            check_report(temp,stamp,suite["seed"],dataset)
            temp.rename(output)
        validate(plan,args.root,args.work,name)
        print(f"Processed {i}/{len(plan['jobs'])}: {name}",flush=True)


if __name__=="__main__":
    main()
