"""Compare PyTorch CPU intra-op budgets on the same prepared simulation recording."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import cv2
import numpy as np

from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.vision import resolve_tracker_config


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def observations(path):
    """Digest all exported fields except measured frame speed."""
    digest = hashlib.sha256()
    times = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            times.append(1000 / row.pop("processing_fps"))
            digest.update(json.dumps(row, sort_keys=True, allow_nan=False).encode())
            digest.update(b"\n")
    return digest.hexdigest(), times


def aggregate(runs):
    baseline = runs[0]["observations_sha256"]
    groups = {}
    for threads in sorted({r["threads"] for r in runs}):
        selected = [r for r in runs if r["threads"] == threads]
        groups[str(threads)] = {
            "repetitions": len(selected),
            "identical_outputs_to_first_run": all(r["observations_sha256"] == baseline for r in selected),
            "median_wall_fps": statistics.median(r["wall_fps"] for r in selected),
            "median_pipeline_fps": statistics.median(r["average_processing_fps"] for r in selected),
        }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flight", type=Path, required=True, help="Folder containing prepared/ and camera.json")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--uncertainty", type=Path, default=Path("configs/uncertainty_example.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="Exercise four frames only, never report as throughput")
    args = parser.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads) or args.repeats < 1:
        parser.error("Expected positive distinct thread counts and a positive repeat count")
    import torch
    import ultralytics

    prepared = args.flight / "prepared"
    metadata = json.loads((prepared / "prepared.json").read_text())
    paths = dict(video=prepared / "video.avi", telemetry=prepared / "telemetry.csv",
                 camera=args.flight / "camera.json", weights=args.model, uncertainty=args.uncertainty,
                 tracker=Path(resolve_tracker_config("botsort_motion.yaml")))
    hashes = {key: sha256(path) for key, path in paths.items()}
    if not metadata["valid"] or any(hashes[k] != metadata[k + "_sha256"] for k in ("video", "telemetry")):
        raise ValueError("Prepared recording hash or validation failure")

    cv2.setNumThreads(2)
    args.output.mkdir(exist_ok=False, parents=True)
    runs = []
    report = dict(
        flight=args.flight.name, input_sha256=hashes, smoke_only=args.smoke,
        environment=dict(platform=platform.platform(), cpu=platform.processor(), cpu_count=os.cpu_count(),
                         opencv=cv2.__version__, torch=torch.__version__, ultralytics=ultralytics.__version__,
                         opencv_threads=cv2.getNumThreads(), interop_threads=torch.get_num_interop_threads()),
        settings=dict(device="cpu", imgsz=960, tracker="botsort_motion.yaml", classes=[3, 4, 5, 8],
                      confidence=.30, iou=.70, video_output=True, seed=42),
        protocol="Cyclic order. One untimed frame per thread count before measurements. Fresh tracker per run. "
                 "Wall includes model loading, JSONL and MP4, excludes process startup, priming and preparation. "
                 "Warm compute excludes first processed frame, decoding and output I/O.",
        runs=runs,
    )
    template = PipelineConfig(
        video_path=paths["video"], telemetry_path=paths["telemetry"], strict=True,
        camera_calibration_path=paths["camera"], uncertainty_path=paths["uncertainty"],
        model=str(args.model), classes=(3, 4, 5, 8), imgsz=960, device="cpu",
        tracker="botsort_motion.yaml", filter_geolocation=True, record_detector=True,
        max_sync_gap_s=metadata["max_sync_gap_s"],
        frame_stride=max(1, (metadata["frames"] + 3) // 4) if args.smoke else 1,
    )
    for threads in args.threads:
        torch.set_num_threads(threads)
        prime = replace(template, cpu_threads=threads, frame_stride=metadata["frames"])
        VideoPipeline(prime).run(encode_jpeg=True).require_complete()
    for repeat in range(args.repeats):
        shift = repeat % len(args.threads)
        for threads in args.threads[shift:] + args.threads[:shift]:
            directory = args.output / f"r{repeat + 1}_t{threads}"
            directory.mkdir()
            torch.manual_seed(42)
            cv2.setRNGSeed(42)
            torch.set_num_threads(threads)
            config = replace(template, cpu_threads=threads, output_jsonl=directory / "targets.jsonl",
                             output_video=directory / "annotated.mp4")
            started = time.perf_counter()
            result = VideoPipeline(config).run()
            elapsed = time.perf_counter() - started
            result.require_complete()
            if result.frames_read != metadata["frames"] or torch.get_num_threads() != threads:
                raise RuntimeError("Prepared frame count or active thread count changed")
            digest, times = observations(config.output_jsonl)
            if len(times) != result.frames_processed:
                raise RuntimeError("Missing output rows")
            runs.append(dict(
                **result.as_dict(), repeat=repeat + 1, threads=threads, wall_s=elapsed,
                wall_fps=len(times) / elapsed, observations_sha256=digest,
                warm_compute_ms_p50_p95=np.percentile(times[1:], [50, 95]).tolist() if len(times) > 1 else None,
            ))
            print(directory.name, len(times), digest, f"{len(times) / elapsed:.2f} wall FPS", flush=True)
    report["groups"] = aggregate(runs)
    with (args.output / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
