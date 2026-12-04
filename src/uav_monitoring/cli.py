"""Command-line interface for batch processing and the live dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import PipelineConfig
from .pipeline import VideoPipeline


def _class_ids(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "classes must be comma-separated numeric IDs, for example 0,2,7"
        ) from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one class ID is required")
    return result


def _add_vision_arguments(
    parser: argparse.ArgumentParser, *, hfov: float | None, vfov: float | None
) -> None:
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights or name")
    parser.add_argument(
        "--tracker",
        default="botsort_reid.yaml",
        help="tracker YAML (default: packaged BoT-SORT with ReID)",
    )
    parser.add_argument("--confidence", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--device", help="inference device, e.g. cpu, 0, or cuda:0")
    parser.add_argument("--image-size", type=int, help="YOLO input size in pixels; defaults to the model setting")
    parser.add_argument("--track-continuity", action="store_true",
                        help="Recover short vehicle tracks and label weak observations and predictions")
    parser.add_argument("--road-bearing", type=float, metavar="DEGREES",
                        help="Optional straight-road heading clockwise from north, with telemetry")
    parser.add_argument(
        "--classes", type=_class_ids, help="optional comma-separated class IDs"
    )
    parser.add_argument("--hfov", type=float, default=hfov, help="horizontal FOV")
    parser.add_argument("--vfov", type=float, default=vfov, help="vertical FOV")
    parser.add_argument('--camera-calibration',type=Path,help='Explicit K, distortion and optional mounting JSON')
    parser.add_argument('--surface-height',type=float,default=0.,help='Projection surface height above ground, metres')
    parser.add_argument("--terrain-grade-north", type=float, default=0.0,
                        help="terrain rise per horizontal metre to the north (0.05 for 5%%)")
    parser.add_argument("--terrain-grade-east", type=float, default=0.0,
                        help="terrain rise per horizontal metre to the east (0.05 for 5%%)")
    parser.add_argument('--filter-geolocation',action='store_true',help='Export causal filtered coordinates alongside raw coordinates')
    parser.add_argument('--reference-map',type=Path,help='Optional georeferenced RGB basemap, requires rasterio')
    parser.add_argument('--map-matcher',choices=['sift','loftr'],default='sift')
    parser.add_argument('--map-weights',type=Path,help='Local LoFTR outdoor checkpoint; no implicit downloads')
    parser.add_argument('--geolocation-anchor',choices=['center','bottom_center'],default='center')


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--output-video", type=Path)


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video", required=True, type=Path, help="input video file")
    parser.add_argument(
        "--telemetry",
        type=Path,
        help="optional real telemetry CSV; omit for detection/tracking only",
    )
    _add_vision_arguments(parser, hfov=None, vfov=None)
    parser.add_argument(
        "--max-sync-gap",
        type=float,
        default=0.5,
        help="maximum distance to each telemetry interpolation endpoint",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    _add_output_arguments(parser)


def _add_server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
    )


def _config(args: argparse.Namespace, *, realtime: bool) -> PipelineConfig:
    return PipelineConfig(
        video_path=args.video,
        telemetry_path=args.telemetry,
        model=args.model,
        tracker=args.tracker,
        confidence=args.confidence,
        iou=args.iou,
        device=args.device,
        image_size=args.image_size,
        track_continuity=args.track_continuity,
        road_bearing_deg=args.road_bearing,
        classes=args.classes,
        horizontal_fov_deg=args.hfov,
        vertical_fov_deg=args.vfov,
        max_sync_gap_s=args.max_sync_gap,
        frame_stride=args.frame_stride,
        output_jsonl=args.output_jsonl,
        output_video=args.output_video,
        show=getattr(args, "show", False),
        realtime=realtime,
        camera_calibration_path=args.camera_calibration,
        surface_height_m=args.surface_height,
        terrain_grade_north=args.terrain_grade_north,
        terrain_grade_east=args.terrain_grade_east,
        filter_geolocation=args.filter_geolocation,
        reference_map_path=args.reference_map,
        map_matcher=args.map_matcher,
        map_weights_path=args.map_weights,
        geolocation_anchor=args.geolocation_anchor,
    )


def _run(args: argparse.Namespace) -> int:
    config = _config(args, realtime=args.realtime)

    def print_targets(record: dict[str, Any], _jpeg: bytes | None) -> None:
        if args.quiet:
            return
        for target in record["targets"]:
            print(json.dumps(target, ensure_ascii=False, allow_nan=False))

    summary = VideoPipeline(config).run(on_frame=print_targets)
    print(json.dumps({"summary": summary.as_dict()}, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI/Uvicorn dependencies are missing; run `pip install -e .`."
        ) from exc

    from .api import MonitoringState, create_app
    from .runtime import make_pipeline_worker

    config = _config(args, realtime=not args.no_realtime)
    # Validate paths synchronously so a typo fails before the server starts.
    config.validate()
    state = MonitoringState()
    app = create_app(state=state, worker=make_pipeline_worker(config, state))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uav-monitor",
        description="Ground-station UAV detection, BoT-SORT, and geolocation MVP",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="process a recorded video")
    _add_pipeline_arguments(run)
    run.set_defaults(
        output_jsonl=Path("runs/targets.jsonl"),
        output_video=Path("runs/annotated.mp4"),
    )
    run.add_argument("--show", action="store_true", help="show an OpenCV window")
    run.add_argument(
        "--realtime", action="store_true", help="pace processing to source FPS"
    )
    run.add_argument("--quiet", action="store_true", help="do not print targets")
    run.set_defaults(handler=_run)

    serve = subparsers.add_parser("serve", help="run API and browser dashboard")
    _add_pipeline_arguments(serve)
    serve.set_defaults(output_jsonl=Path("runs/targets.jsonl"))
    _add_server_arguments(serve)
    serve.add_argument(
        "--no-realtime",
        action="store_true",
        help="process as quickly as possible instead of source speed",
    )
    serve.set_defaults(handler=_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
