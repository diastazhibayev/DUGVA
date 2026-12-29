"""Command-line entry point. All paths are local and outputs are create-only."""
import argparse
import json
import os
from pathlib import Path

from uav_monitoring.config import PipelineConfig
from .demo import demo
from .server import serve
from .sessions import process, replay, DB
from .store import Store

HOME = Path(__file__).resolve().parents[1]
DEMO = HOME/".work/flight_707"
TRACKERS = ("botsort_motion.yaml", "bytetrack.yaml")


def parse(args=None):
    parser = argparse.ArgumentParser(prog="run.py", description="Review recorded UAV footage locally")
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("demo","run","replay","serve","export"):
        c = cmds.add_parser(name)
        if name in ("serve","replay","export"):
            c.add_argument("session", type=Path)
        if name not in ("export","serve"):
            c.add_argument("--out", type=Path, required=name!="demo")
            c.add_argument("--serial", action="store_true")
            c.add_argument("--capacity", type=int, default=6)
        if name in ("demo","serve"):
            c.add_argument("--port", type=int, default=8765)
            c.add_argument("--open", action="store_true", help="Open the local viewer in a browser")
        if name=="demo":
            c.add_argument("--no-serve", action="store_true")
            c.add_argument("--original", action="store_true", help="Replay the archived Gazebo benchmark")
        if name in ("run","replay"):
            c.add_argument("--telemetry", dest="telemetry_path", type=Path)
            c.add_argument("--camera", dest="camera_calibration_path", type=Path)
            c.add_argument("--uncertainty", dest="uncertainty_path", type=Path)
            c.add_argument("--hfov", dest="horizontal_fov_deg", type=float)
            c.add_argument("--vfov", dest="vertical_fov_deg", type=float)
            c.add_argument("--max-gap", dest="max_sync_gap_s", type=float)
            c.add_argument("--surface-height", dest="surface_height_m", type=float)
            c.add_argument("--anchor", dest="geolocation_anchor", choices=("center","bottom_center"))
            c.add_argument("--filter", dest="filter_geolocation", action=argparse.BooleanOptionalAction)
            c.add_argument("--relative", action=argparse.BooleanOptionalAction)
            c.add_argument("--tracker", choices=TRACKERS)
        if name=="run":
            c.add_argument("--video", dest="video_path", required=True, type=Path)
            c.add_argument("--model", required=True)
            c.add_argument("--title")
            c.add_argument("--device", default="cpu")
            c.add_argument("--cpu-threads", type=int)
            c.add_argument("--classes", type=lambda s:tuple(map(int,s.split(","))))
            c.add_argument("--imgsz", type=int, default=960)
            c.add_argument("--confidence", type=float, default=.30)
            c.add_argument("--iou", type=float, default=.70)
            c.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
        if name=="replay":
            c.add_argument("--class-ids", type=json.loads, help='category to ID, e.g. {"car":3}')
        if name=="export":
            c.add_argument("--format", choices=("jsonl","csv","geojson","kml","markers"), required=True)
            c.add_argument("--out", type=Path, required=True)
    return parser.parse_args(args)


def execute(args):
    name = args.command
    if name == "serve":
        return serve(args.session, args.port, open_browser=args.open)
    if name == "export":
        with Store(args.session/DB) as store:
            value = store.export(args.format)
        with args.out.open("x",encoding="utf-8",newline="") as stream:
            stream.write(value)
        return
    options = dict(parallel=not args.serial, capacity=args.capacity)
    if name == "demo":
        if not args.original:
            from .blender import DEFAULT, prepare
            folder = args.out or DEFAULT
            sessions = prepare(folder, **options)
            if args.no_serve:
                return
            return serve(folder, args.port, open_browser=args.open,
                         clips={key: item["title"] for key, item in sessions.items()})
        args.out = args.out or DEMO
        if args.out.exists() and not args.no_serve:
            with Store(args.out/DB) as db:
                summary = db.meta()
                if summary.get("provenance",{}).get("kind") != "archived_vision":
                    raise ValueError("Not a demo session. Use serve or choose a new directory.")
                if summary["status"] != "finished" or not (args.out / "evaluation.json").is_file():
                    raise ValueError("Incomplete demo. Choose a new directory with --out.")
        else:
            summary = demo(args.out, **options)
    else:
        if name=="run" or args.tracker:
            yolo = HOME/".work/yolo"
            yolo.mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(yolo.resolve())
        params = {k:v for k,v in vars(args).items()
                  if k in PipelineConfig.__dataclass_fields__ and k!="tracker" and v is not None}
        if "camera_calibration_path" in params and {"horizontal_fov_deg","vertical_fov_deg"} & params.keys():
            raise ValueError("Choose a calibration file or a field of view")
        if ("horizontal_fov_deg" in params) != ("vertical_fov_deg" in params):
            raise ValueError("Supply both fields of view")
        if name == "run":
            cfg = PipelineConfig(**params, tracker=args.tracker or TRACKERS[0])
            summary = process(cfg,args.out,title=args.title,relative=bool(args.relative),**options)
        else:
            if "horizontal_fov_deg" in params:
                params["camera_calibration_path"] = None
            summary = replay(args.session,args.out,relative=args.relative,tracker=args.tracker,
                             class_ids=args.class_ids,changes=params,**options)
    print(json.dumps(summary["stats"],indent=2), flush=True)
    if name == "demo" and not args.no_serve:
        serve(args.out, args.port, open_browser=args.open)


def main():
    try:
        execute(parse())
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
