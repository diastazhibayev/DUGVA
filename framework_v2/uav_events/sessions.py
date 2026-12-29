"""Run creation and replay. All media and projection inputs belong to the run directory."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from uav_monitoring.config import PipelineConfig

from .adapters import Pose, Projector, VideoSource
from .engine import Engine, Incomplete, prediction_line
from .store import Store

TRACK_FIELDS = ("tracking_id", "class_id", "class", "bbox", "confidence")
INPUTS = {"telemetry_path": "telemetry.csv", "camera_calibration_path": "camera.json",
          "uncertainty_path": "noise.json"}
PARAMS = ("horizontal_fov_deg", "vertical_fov_deg", "max_sync_gap_s", "surface_height_m",
          "geolocation_anchor", "filter_geolocation", "strict", "imgsz", "confidence",
          "iou", "classes", "tracker", "device", "cpu_threads")
DB = "observations.sqlite"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def png(folder, fid):
    return Path(folder) / "frames" / f"{fid:06d}.png"


def restore(folder, meta):
    paths = {}
    for field, name in INPUTS.items():
        if name in meta["inputs"]:
            path = Path(folder)/name
            if digest(path) != meta["inputs"][name]:
                raise Incomplete(f"Changed projection input: {name}")
            paths[field] = path
    return PipelineConfig(video_path=Path(folder)/"frames", **meta["parameters"], **paths)


def _make(directory, cfg, *, width, height, fps, source_id, title, relative, provenance,
          source, vision, expected, parallel=True, capacity=6, bus=None, stop=None):
    directory = Path(directory)
    cfg.validate(require_inputs=False)
    if relative and not cfg.telemetry_path:
        raise ValueError("Relative mode requires altitude and orientation")
    if cfg.frame_stride != 1:
        raise ValueError("This event graph processes every source frame")
    if cfg.reference_map_path is not None:
        raise ValueError("External image registration is not part of this graph")
    if cfg.telemetry_path and not (cfg.camera_calibration_path or
                                   (cfg.horizontal_fov_deg and cfg.vertical_fov_deg)):
        raise ValueError("Provide camera calibration or both fields of view")
    if not cfg.telemetry_path and cfg.uncertainty_path:
        raise ValueError("Uncertainty needs telemetry")
    directory.mkdir(parents=True, exist_ok=False)
    (directory/"frames").mkdir()
    inputs = {}
    for field, name in INPUTS.items():
        src = getattr(cfg, field)
        if src is not None:
            copyfile(src, directory/name)
            inputs[name] = digest(directory/name)
    meta = dict(run_id=uuid4().hex, source_id=source_id, title=title, schema=1,
                width=width, height=height, fps=fps, expected=expected, inputs=inputs,
                parameters={k:getattr(cfg,k) for k in PARAMS}, parallel=parallel,
                provenance=provenance, mode="relative" if relative else
                "geographic" if cfg.telemetry_path else "video")
    with Store.create(directory/DB, meta) as store:
        try:
            # Use the frozen local copy so later file changes cannot alter this run.
            cfg = restore(directory, meta)
            pose = Pose(cfg, relative)
            projection = Projector(cfg, width, height, relative, pose=pose)
            engine = Engine(vision, pose, projection, parallel=parallel, capacity=capacity, bus=bus)
            return engine.run(source, store, expected=expected, strict=cfg.strict, stop=stop,
                              media_hash=lambda fid: digest(png(directory, fid)))
        except BaseException as exc:
            if store.meta()["status"] == "processing":
                store.finish("error", error=str(exc))
            raise


def process(cfg: PipelineConfig, directory, *, title=None, relative=False, vision=None, **options):
    """Process a local recording with a fresh vision adapter, or inject a custom callable."""
    cfg.validate()
    model_path = Path(cfg.model)
    provenance = {"kind": "custom" if vision is not None else "inference",
                  "video": Path(cfg.video_path).name}
    if vision is None:
        if not model_path.is_file():
            raise FileNotFoundError("Provide local model weights, no downloads are performed")
        from .adapters import Vision
        provenance["weights_sha256"] = digest(model_path)
        vision = Vision(cfg)
    import cv2
    source_id = digest(cfg.video_path)
    video = VideoSource(cfg)

    def capture():
        for fid, ts, image in video:
            # The lossless copy supports exact seeking and retracking without codec rounding.
            if not cv2.imwrite(str(png(directory, fid)), image):
                raise OSError(f"Cannot persist frame {fid}")
            yield fid, ts, image

    try:
        return _make(directory, cfg, width=video.width, height=video.height,
                     fps=video.fps, expected=video.expected, source=capture(), vision=vision,
                     source_id=source_id, title=title or Path(cfg.video_path).stem,
                     provenance=provenance, relative=relative, **options)
    finally:
        video.close()


def vision_only(row):
    return row.get("detector_boxes"), [
        {field: target[field] for field in TRACK_FIELDS} for target in row["targets"]
    ]


def replay(parent, directory, *, relative=None, tracker=None, class_ids=None, changes=None, title=None,
           **options):
    """Reproject immutable observations, optionally associate the original boxes again."""
    parent = Path(parent)
    changes = dict(changes or {})
    allowed = set(INPUTS) | {"horizontal_fov_deg", "vertical_fov_deg", "max_sync_gap_s",
                             "surface_height_m", "geolocation_anchor", "filter_geolocation"}
    if set(changes) - allowed:
        raise ValueError("A change to detection settings requires a fresh vision run")
    angles = {"horizontal_fov_deg", "vertical_fov_deg"}
    if angles.intersection(changes):
        if not angles.issubset(changes) or changes.get("camera_calibration_path") is not None:
            raise ValueError("Set both fields of view without a calibration file")
        changes["camera_calibration_path"] = None
    elif changes.get("camera_calibration_path") is not None:
        changes.update(horizontal_fov_deg=None, vertical_fov_deg=None)
    with Store(parent/DB) as old:
        meta = old.meta()
        if meta["status"] != "finished":
            raise Incomplete("Replay requires a finished parent")
        if meta.get("mode") == "local":
            raise ValueError("Use replay_local with the measured area, or replay the original video session")
        cfg = replace(restore(parent, meta), **changes)
        if relative is None:
            relative = meta["mode"] == "relative"
        kind = "reprojection"
        vision = lambda fid, row: vision_only(row)
        if tracker:
            from .adapters import Retracker
            import cv2
            cfg.tracker = tracker
            retrack = Retracker(cfg, class_ids)
            kind = "retracking"

            def vision(fid, row):
                if row.get("detector_boxes") is None:
                    raise Incomplete("No raw detections in the parent run")
                image = cv2.imread(str(png(directory, fid)))
                if image is None or image.shape[:2] != (meta["height"], meta["width"]):
                    raise Incomplete("Invalid original frame for retracking")
                return retrack(fid, image, row["detector_boxes"])

        def records():
            checksum = hashlib.sha256()
            for row in old.frames(include_evaluation=False):
                checksum.update(prediction_line(row))
                fid = row["frame_id"]
                copyfile(png(parent, fid), png(directory, fid))
                if digest(png(directory, fid)) != row.get("image_sha256"):
                    raise Incomplete(f"Source image missing or changed at {fid}")
                yield fid, row["timestamp"], row
            if checksum.hexdigest() != meta["stats"]["prediction_sha256"]:
                raise Incomplete("Parent predictions changed since processing")

        return _make(directory, cfg, width=meta["width"], height=meta["height"],
                     expected=meta["stats"]["frames"], fps=meta["fps"], source=records(),
                     vision=vision, source_id=meta["source_id"], title=title or meta["title"],
                     relative=relative, provenance={"kind": kind, "parent": meta["run_id"],
                     "parent_sha256": meta["stats"]["prediction_sha256"]}, **options)
