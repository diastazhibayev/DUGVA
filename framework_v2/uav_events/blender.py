"""Rebuild the event sessions from Blender RGB, cached vision and PX4. Score only after commit."""
from __future__ import annotations

import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from uav_monitoring.config import PipelineConfig

from .blender_inputs import CLASS_IDS, HOME, PROFILE, ROOT, Clip, catalog, lines, read, require_hash
from .engine import map_point
from .sessions import DB, _make, png, vision_only
from .store import Store

DEFAULT = HOME / ".work/blender"


def _source(clip, folder, fps):
    for i, row in enumerate(lines(clip.metrics / "targets.jsonl")):
        # Preserve the exact archived decoder time, including FFV1 rounding.
        if row["frame_id"] != i or abs(row["timestamp"] - i / fps) > 1e-8:
            raise ValueError(f"{clip.key}: unexpected frame or exposure at {i}")
        copyfile(png(clip.source, i), png(folder, i))
        detections, tracks = vision_only(row)
        for box in detections:
            box["class_id"] = CLASS_IDS[box["category"]]
        yield i, row["timestamp"], (detections, tracks)


def _ground(clip, report):
    if clip.first:
        require_hash(clip.source / "poses.jsonl", report["poses_sha256"])
        require_hash(clip.source / "input.json", report["input_sha256"])
        info = read(clip.source / "input.json")
        if (info["condition"] != report["condition"] or info["first_frame"] != clip.first or
                info["K"] != report["camera"]["K"]):
            raise ValueError(f"{clip.key}: input does not describe this camera")
        return info["origin"], lines(clip.source / "poses.jsonl")
    require_hash(PROFILE, report["archive_sha256"])
    base = read(PROFILE)
    return base["calibration"]["origin"], base["frames"]


def _compare(row, recorded):
    pose = {k: v for k, v in row["uav"].items() if k not in {"map_east_m", "map_north_m"}}
    if (vision_only(row)[1] != vision_only(recorded)[1] or row["timestamp"] != recorded["timestamp"]
            or row["frame_id"] != recorded["frame_id"] or pose != recorded["uav"]):
        raise ValueError(f"Changed observations or PX4 sample at frame {row['frame_id']}")
    for a, b in zip(row["targets"], recorded["targets"], strict=True):
        for name in ("latitude", "longitude", "north_m", "east_m"):
            tolerance = 1e-10 if name in ("latitude", "longitude") else 1e-7
            if not math.isclose(a[name], b[name], rel_tol=0, abs_tol=tolerance):
                raise ValueError(f"{name} differs at frame {row['frame_id']}")


def evaluate(clip, folder, report):
    """Use the published one-to-one acceptance mask. Recalculate distances from world positions."""
    require_hash(clip.source / "truth.jsonl", report["truth_sha256"])
    origin, ground = _ground(clip, report)
    center = origin["latitude"], origin["longitude"]
    canonical = report["stages"]["canonical_ids"]
    matches = {}
    for fid, name, east, north in report["errors"]:
        key = fid, canonical[name]
        if key in matches or key[1] is None:
            raise ValueError("Ambiguous accepted assignment")
        matches[key] = name, east, north
    accepted = []
    opportunities = 0
    with Store(folder / DB) as store:
        meta = store.meta()
        if meta["status"] != "finished" or meta["source_id"] != report["pixels_sha256"]:
            raise ValueError("Incomplete or mismatched session")
        rows = store.frames(include_evaluation=False)
        data = zip(rows, lines(clip.metrics / "targets.jsonl"), lines(clip.source / "truth.jsonl"),
                   ground, strict=True)
        for fid, (row, recorded, label, world) in enumerate(data):
            if (row["frame_id"] != fid or label["frame_id"] != fid or world["frame_id"] != fid
                    or label["rgb_sha256"] != row["image_sha256"]
                    or label["capture_sim_s"] != world["capture_sim_s"]
                    or clip.first and (label["source_frame_id"] != clip.first + fid
                                       or world["source_frame_id"] != clip.first + fid)):
                raise ValueError(f"{clip.key}: wrong exposure or PNG at {fid}")
            _compare(row, recorded)
            opportunities += len(label["boxes"])
            for i, target in enumerate(row["targets"]):
                entry = matches.pop((fid, target["tracking_id"]), None)
                if entry is None:
                    continue
                name, ref_e, ref_n = entry
                if target["class"] != "car" or name not in label["boxes"]:
                    raise ValueError("Incorrect class or ground truth")
                xy = (world["cars"][name][0][:2] if clip.first
                      else world["targets"][name]["ground_en_m"])
                # The simulation origin differs from the viewer's first camera position.
                point = {k: target[k] for k in ("latitude", "longitude")}
                map_point(point, center)
                east, north = point["map_east_m"] - xy[0], point["map_north_m"] - xy[1]
                if math.hypot(east - ref_e, north - ref_n) > 1e-7:
                    raise ValueError(f"{clip.key}: reference differs at {fid}/{name}")
                accepted.append((fid, i, dict(object=name, status="located", error_m=math.hypot(east, north),
                                              east_error_m=east, north_error_m=north)))
        if matches or len(accepted) != report["usable"] or opportunities != report["geo"]["expected"]:
            raise ValueError("Incomplete reference population")
        rmse = math.sqrt(math.fsum(a["error_m"]**2 for _, _, a in accepted) / len(accepted))
        if not math.isclose(rmse, report["geo"]["rmse_m"], abs_tol=1e-7):
            raise ValueError("Reference RMSE differs")
        store.set_evaluations(accepted)
        stats = meta["stats"]
        result = dict(clip=clip.key, title=clip.title, frames=stats["frames"],
                      first_source_frame=clip.first, resolution=[meta["width"], meta["height"]],
                      track_ids=len(store.tracks()), observations=stats["observations"],
                      matched=len(accepted), opportunities=opportunities,
                      unmatched_outputs=stats["observations"] - len(accepted), rmse_m=rmse,
                      prediction_sha256=stats["prediction_sha256"], report_sha256=clip.report_hash)
    (folder / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return result


def build(clip: Clip, root: Path, *, parallel=True, capacity=6):
    """Publish only complete, verified sessions. Leave existing user notes intact."""
    final = root / clip.key
    if final.exists():
        result = read(final / "evaluation.json")
        with Store(final / DB) as store:
            meta = store.meta()
        if (meta["status"] != "finished" or meta["provenance"].get("clip") != clip.key
                or meta["provenance"].get("report_sha256") != clip.report_hash
                or result["report_sha256"] != clip.report_hash
                or result["prediction_sha256"] != meta["stats"]["prediction_sha256"]):
            raise ValueError(f"Different or partial recording in {final}. Choose another --out.")
        return dict(result, title=clip.title)
    report = clip.report()
    require_hash(clip.source / "render_config.json", report["render_config_sha256"])
    camera, profile = report["camera"], report["profile"]
    params = profile["vision"]
    with TemporaryDirectory(dir=root, prefix="building-") as temp:
        path = Path(temp)
        camera_file = path / "intrinsics.json"
        camera_file.write_text(json.dumps(camera), encoding="utf8")
        folder = path / "session"
        cfg = PipelineConfig(clip.source / "frames", telemetry_path=clip.telemetry, strict=True,
                             camera_calibration_path=camera_file, filter_geolocation=True,
                             uncertainty_path=ROOT / "configs/uncertainty_example.json",
                             geolocation_anchor=profile["anchor"], max_sync_gap_s=1/profile["fps"] + 1e-6,
                             device="cpu", cpu_threads=2, tracker=params["tracker"], imgsz=params["imgsz"],
                             classes=tuple(params["classes"]), confidence=params["confidence"],
                             iou=params["nms_iou"])
        provenance = dict(kind="blender_vision", simulation=True, clip=clip.key, first_frame=clip.first,
                          condition=report.get("condition"), report_sha256=clip.report_hash,
                          predictions_sha256=report["predictions_sha256"], profile=profile)
        _make(folder, cfg, width=camera["width"], height=camera["height"], fps=profile["fps"],
              expected=clip.count, source_id=report["pixels_sha256"], title=clip.title, relative=False,
              provenance=provenance, source=_source(clip, folder, profile["fps"]),
              vision=lambda fid, result: result, parallel=parallel, capacity=capacity)
        result = evaluate(clip, folder, report)
        folder.rename(final)
        return result


def prepare(root, only=None, **options):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    clips = catalog()
    selected = list(only or clips)
    if len(set(selected)) != len(selected) or set(selected) - clips.keys():
        raise ValueError("Choose distinct clip identifiers from the Blender catalog")
    results = {}
    for n, key in enumerate(selected, 1):
        item = build(clips[key], root, **options)
        results[key] = item
        print(f"[{n}/{len(selected)}] {key}: {item['matched']}/{item['opportunities']}, "
              f"RMSE {item['rmse_m']:.4f} m", flush=True)
    return results
