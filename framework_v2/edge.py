"""Headless local camera or paced recording using the same ordered event engine."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

HOME = Path(__file__).resolve().parent
sys.path[:0] = [str(HOME), str(HOME.parent / "src")]

from uav_events.edge import StreamWriter, CameraSource, recording, analyze
from uav_events.adapters import Vision, VideoSource
from uav_events.workspace import DEFAULT_MODEL, VEHICLES
from uav_events.sessions import digest
from uav_monitoring.config import PipelineConfig


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Recorded run without skipped frames")
    source.add_argument("--camera-index", type=int, help="Local OpenCV camera, latest frame only")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--classes", type=lambda s:tuple(map(int,s.split(","))))
    p.add_argument("--device", default="cpu")
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--limit", type=int, help="Stop after this many processed frames")
    p.add_argument("--pace", action="store_true", help="Schedule a file at its recorded timestamps")
    p.add_argument("--cold", action="store_true", help="Skip warm-up, including first-use costs in latency")
    p.add_argument("--telemetry", type=Path, help="Flight CSV on the video timeline")
    p.add_argument("--pose-snapshot", type=Path, help="Live JSON sample on the Unix host clock")
    p.add_argument("--max-age", type=float, default=.15, help="Pose age or interpolation endpoint limit (s)")
    p.add_argument("--camera", type=Path, help="Fixed camera intrinsics and mounting JSON")
    p.add_argument("--hfov", type=float)
    p.add_argument("--vfov", type=float)
    p.add_argument("--relative", action="store_true")
    p.add_argument("--preview-port", type=int, help="Optional loopback browser preview, 0 selects a port")
    p.add_argument("--out", type=Path, help="New directory for run.json and frame log")
    p.add_argument("--summary-only", action="store_true", help="Do not retain the per-frame JSONL log")
    args = p.parse_args(argv)
    if args.camera_index is not None:
        if args.camera_index < 0 or args.telemetry or args.pace:
            p.error("Use a nonnegative camera index and --pose-snapshot for live capture")
    elif args.pose_snapshot:
        p.error("Use --telemetry with video")
    pose = bool(args.telemetry or args.pose_snapshot)
    if (args.hfov is None) != (args.vfov is None) or (args.camera and args.hfov is not None):
        p.error("Choose a camera JSON or both fields of view")
    if pose != bool(args.camera or args.hfov is not None) or (args.relative and not pose):
        p.error("A pose and a fixed camera model are both required for projection")
    if args.hfov is not None and not (0 < args.hfov < 180 and 0 < args.vfov < 180):
        p.error("Camera fields of view must be between 0 and 180 degrees")
    if not math.isfinite(args.max_age) or args.max_age < 0:
        p.error("Set a finite nonnegative age")
    if args.limit is not None and args.limit < 1:
        p.error("Set a positive frame limit")
    if args.preview_port is not None and not 0 <= args.preview_port <= 65535:
        p.error("Invalid preview port")
    if not args.model.is_file():
        p.error("Supply trusted local weights with --model")
    return args


def main():
    args = parse()
    live = args.camera_index is not None
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HOME / ".work/yolo"))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    classes = args.classes
    if args.model.resolve() == DEFAULT_MODEL and classes is None:
        classes = VEHICLES
    config = PipelineConfig(video_path=args.video or Path("."), model=str(args.model),
        tracker="botsort_motion.yaml", device=args.device, imgsz=args.imgsz,
        classes=classes, strict=True, cpu_threads=args.cpu_threads if args.device=="cpu" else None,
        telemetry_path=args.telemetry, camera_calibration_path=args.camera,
        horizontal_fov_deg=args.hfov, vertical_fov_deg=args.vfov, max_sync_gap_s=args.max_age)
    config.validate(require_inputs=not live)
    import cv2
    cv2.setNumThreads(1)
    setup = time.monotonic()
    if not args.cold:
        # Use a disposable tracker. Warm-up must not consume frame 0 or seed track identities.
        import numpy as np
        import gc
        blank = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
        warm = Vision(config)
        warm(0, blank)
        del warm, blank
        gc.collect()
    vision = Vision(config)
    with ExitStack() as stack:
        output = preview = None
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            if not args.summary_only:
                output = stack.enter_context((args.out/"frames.jsonl").open("x", encoding="utf8"))
        if args.preview_port is not None:
            from uav_events.live_preview import LivePreview
            preview = stack.enter_context(LivePreview(args.preview_port))
            print(preview.url, flush=True)
        if live:
            cap = cv2.VideoCapture(args.camera_index)
            if not cap.isOpened():
                cap.release()
                raise OSError("Cannot open camera")
            name = f"camera-{args.camera_index}"
            source = CameraSource(cap, snapshot=args.pose_snapshot, relative=args.relative,
                                  max_age=args.max_age, stop=stop)
            stack.callback(source.close)
        else:
            video = VideoSource(config)
            stack.callback(video.close)
            name = digest(args.video)
            source = recording(video, paced=args.pace, stop=stop)
        settings = dict(input_kind="camera" if live else "paced" if args.pace else "recording",
                        weights_sha256=digest(args.model), imgsz=args.imgsz, classes=classes,
                        tracker=config.tracker, device=args.device, cpu_threads=config.cpu_threads,
                        max_age_s=args.max_age, setup_s=time.monotonic()-setup,
                        camera_sha256=digest(args.camera) if args.camera else None,
                        telemetry_sha256=digest(args.telemetry) if args.telemetry else None,
                        hfov=args.hfov, vfov=args.vfov, relative=args.relative,
                        pose_snapshot=bool(args.pose_snapshot), frame_limit=args.limit, warmup=not args.cold)
        writer = StreamWriter(name, output, preview)
        try:
            analyze(source, config, vision, writer, live=live, relative=args.relative,
                    limit=args.limit, stop=stop)
        except BaseException as exc:
            if writer.meta()["status"] == "processing":
                writer.meta_data.update(status="error", error=str(exc))
            raise
        finally:
            summary = json.dumps(dict(writer.meta(), settings=settings), indent=2, allow_nan=False)
            if args.out:
                (args.out/"run.json").write_text(summary+"\n",encoding="utf8")
            print(summary, flush=True)


if __name__ == "__main__":
    main()
