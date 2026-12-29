"""Reproject pre-tracker YOLO and BoT-SORT boxes on the same recorded 707/06 observations."""
import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from dataset_generator.alignment import align, interpolate
from dataset_generator.evaluate import ground_intersection
from dataset_generator.framework_benchmark import score, to_enu
from dataset_generator.geolocation_experiment import associate, estimated_pose
from dataset_generator.prepare_framework import camera_sample
from dataset_generator.scene import project
from dataset_generator.validation import read_jsonl
from detection_lab.core import check_box, iou
from scripts.coverage_campaign import digest, load
from scripts.evaluate_tracking import metrics as tracking_metrics
from scripts.flight_bias import metrics as error_metrics
from scripts.flight_coverage import canonical_hash, verify_source
from scripts.summarize_scientific_study import MODES, paired
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import quaternion_matrix
from uav_monitoring.telemetry import TelemetrySeries

DATASET = Path("datasets/transfer_707/06/attempt_001")
RUN = Path("runs/study_707")
LABEL = "transfer_707_06_attempt_001"
REPORTS = Path("docs/results")
CARS = ("car_01", "car_02")
PIXELS = ("oracle", "botsort", "yolo")
POSES = ("oracle", "px4")
KEYS = [f"{pixel}_{pose}" for pixel in PIXELS for pose in POSES]


def verify_archive(work, profile, reference):
    run = load(RUN/"report.json")
    entry, = run["datasets"]
    meta = load(DATASET/"manifest.json")
    prep = load(work/"prepared/prepared.json")
    if (not run["complete"] or run["domain"] != "simulation" or entry["label"] != LABEL
            or Path(entry["dataset"]).resolve() != DATASET.resolve()
            or any(meta[k] != v for k, v in entry["capture"].items())
            or (meta["seed"], meta["scenario"]["id"], meta["status"]) != (707, "06", "complete")
            or meta["frame_count"] != 300 or not prep["valid"] or prep["frames"] != 300
            or any(run[k] != v for k, v in profile.items())
            or digest(run["model"]) != profile["weights_sha256"]
            or reference["pixels"] != prep["decoded_pixels_sha256"]
            or reference["telemetry"] != prep["telemetry_sha256"]
            or digest(work/"prepared/telemetry.csv") != prep["telemetry_sha256"]
            or digest(work/"prepared/video.avi") != prep["video_sha256"]):
        raise ValueError("Inconsistent 707/06 capture, profile or prepared inputs")
    verify_source(DATASET, work, prep)
    return meta, prep


def frames_with_poses(work, meta, cal):
    """Check frame keys and derive the virtual camera independently from the PX4 log."""
    prepared = work/"prepared"
    series = TelemetrySeries.from_csv(prepared/"telemetry.csv", strict=True)
    with (DATASET/"frame_index.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    mapping = read_jsonl(prepared/"frame_mapping.jsonl")
    records = read_jsonl(work/"ground/targets.jsonl")
    gap = meta["max_gap_s"]
    aligned = align(index, read_jsonl(DATASET/"telemetry_raw.jsonl"), gap)
    history = {}
    for row in read_jsonl(DATASET/"ground_truth.jsonl"):
        for pose in row["poses"]:
            streams = history.setdefault(pose["name"], {"position": [], "quaternion": []})
            for key, stream in streams.items():
                stream.append((row["timestamp"], pose[key]))
    camera, = (key for key in history if key.startswith("camera/"))
    if len(series) != 300 or len(index) != 300:
        raise ValueError("Expected one frame and one pose per time step")
    for i, (source, frame, row, record) in enumerate(zip(index, mapping, aligned, records, strict=True)):
        t, pts = frame["capture_sim_s"], frame["video_timestamp_s"]
        if (not row["valid"] or row["pose_time_source"] != "ODOMETRY.timestamp_sample"
                or (int(source["frame_id"]), frame["frame_id"], record["frame_id"]) != (i, i, i)
                or source["filename"] != frame["filename"] or float(source["capture_sim_s"]) != t
                or abs(t-float(index[0]["capture_sim_s"])-pts) > 1e-8
                or abs(pts-i/meta["profile"]["fps"]) > 1e-8 or record["timestamp"] != pts
                or record["synchronization"]["status"] != "interpolated"):
            raise ValueError(f"Frame or time mismatch at {i}")
        sample = series.interpolate(pts, max_gap_s=0)
        rebuilt = camera_sample(pts, *estimated_pose(row, cal), cal["origin"])
        # Equivalent Euler decompositions differ in the last bits at ordinary pitch.
        angles = ("roll", "pitch", "yaw")
        if (record["uav"] != sample.as_dict()
                or any(abs(value-record["uav"][k]) > (1e-12 if k in angles else 0)
                       for k, value in rebuilt.as_dict().items())):
            raise ValueError(f"Different PX4 camera poses at frame {i}")
        position, _ = interpolate(history[camera]["position"], t, gap)
        quaternion, _ = interpolate(history[camera]["quaternion"], t, gap, True)
        ground = {name: interpolate(history[name]["position"], t, gap)[0][:2] for name in CARS}
        yield record, t, sample, position, quaternion_matrix(quaternion), ground


def link_boxes(record, gt, tracks):
    """Require three mutually unique spatial matches. Confidence is a cross-check only."""
    raw = [r for r in record["detector_boxes"] if r["category"] == "car"]
    cars = [r for r in record["targets"] if r["class"] == "car"]
    boxes = [r["bbox"] for r in raw]
    for box in [*boxes, *tracks.values(), *gt.values()]:
        check_box(box)
    raw_gt = associate(boxes, gt)
    tracked_gt = associate(list(tracks.values()), gt)
    raw_track = associate(boxes, tracks, threshold=.5)
    if (tuple(gt) != CARS or [r["tracking_id"] for r in cars] != list(tracks)
            or not (len(raw_gt) == len(tracked_gt) == len(raw_track) == len(raw) == len(tracks))):
        raise ValueError(f"Missing or ambiguous car links at frame {record['frame_id']}")
    linked = {}
    for index, tid in raw_track.items():
        name = raw_gt[index]
        j = list(tracks).index(tid)
        car = cars[j]
        u, v = centre(tracks[tid])
        if (tracked_gt[j] != name or car["confidence"] != raw[index]["confidence"]
                or car["frame_id"] != record["frame_id"] or car["timestamp"] != record["timestamp"]
                or car["geolocation_pixel"] != dict(anchor="center", u=u, v=v)):
            raise ValueError(f"Conflicting car links at frame {record['frame_id']}")
        linked[name] = (index, tid)
    return raw, cars, linked


def centre(box):
    x1, y1, x2, y2 = box
    return [(x1+x2)/2, (y1+y2)/2]


def reproject(inputs, observations, archived, canonical, geo, cal):
    record, t, sample, camera, rotation, ground = inputs
    gt, tracks = observations
    raw, cars, links = link_boxes(record, gt, tracks)
    results = {}
    for name, en in ground.items():
        previous = archived["targets"][name]
        tid = previous.get("tracking_id")
        accepted = (tid is not None and tid == canonical.get(name) and previous["raw_match"]
                    and previous.get("detector_pixel_px4_pose_en_m") is not None)
        if accepted != (name in links):
            raise ValueError("Spatial links differ from the original end-to-end mask")
        pixel = dict(oracle=project([*en, 0.], camera, rotation, cal["K"]))
        item = dict(box=gt[name], ground_en_m=en.tolist(), status=previous["status"], accepted=accepted)
        if accepted:
            index, linked_tid = links[name]
            if tid != linked_tid:
                raise ValueError("ID differs from geometric match")
            pixel.update(yolo=centre(raw[index]["bbox"]), botsort=centre(tracks[tid]))
            item.update(yolo_index=index, track_id=tid, box_iou=iou(raw[index]["bbox"], tracks[tid]))
        errors = {}
        for key, uv in pixel.items():
            hit = ground_intersection(*uv, camera, rotation, cal["K"])
            location = geo.locate(*uv, sample)
            estimate = to_enu(location.latitude, location.longitude, cal["origin"])
            errors[key+"_oracle"] = (hit[:2]-en).tolist()
            errors[key+"_px4"] = (estimate[:2]-en).tolist()
        for key, mode in zip(KEYS[:4], MODES, strict=True):
            if errors.get(key) != previous.get(mode+"_en_m"):
                raise ValueError(f"Different reference projection at {record['frame_id']} {name} {key}")
        distance = math.hypot(*errors["botsort_px4"]) if accepted else math.inf
        item.update(errors_en_m=errors, within_05_m=distance <= .5, within_1_m=distance <= 1)
        results[name] = item
    overlap = [list(gt), list(tracks), [[iou(g, b) for b in tracks.values()] for g in gt.values()]]
    return dict(frame_id=record["frame_id"], capture_sim_s=t, px4=sample.as_dict(),
                camera_enu_m=camera.tolist(), camera_flu_to_enu=rotation.tolist(),
                yolo=[[r["confidence"], r["bbox"]] for r in raw],
                botsort=[[c["tracking_id"], c["confidence"], tracks[c["tracking_id"]]] for c in cars],
                overlap=overlap, targets=results)


def summarize(frames):
    rows = [r for f in frames for r in f["targets"].values() if r["accepted"]]
    vectors = {key: np.array([r["errors_en_m"][key] for r in rows]) for key in KEYS}
    metrics = {key: error_metrics(v, 600) for key, v in vectors.items()}
    comparisons = {}
    for pose in POSES:
        before, after = vectors["yolo_"+pose], vectors["botsort_"+pose]
        better = np.linalg.norm(after, axis=1) < np.linalg.norm(before, axis=1)
        comparisons[pose] = dict(
            delta_rmse_m=metrics["botsort_"+pose]["rmse_m"] - metrics["yolo_"+pose]["rmse_m"],
            rms_shift_m=float(np.sqrt(np.mean(np.sum((after-before)**2, axis=1)))),
            smaller_error_count=int(better.sum()))
    effects = {}
    pose = vectors["oracle_px4"]
    for source in ("yolo", "botsort"):
        increment = vectors[source+"_px4"] - pose
        effects[source] = dict(mean_increment_en_m=increment.mean(axis=0).tolist(),
                               mean_dot_m2=float(np.mean(np.sum(pose*increment, axis=1))),
                               increment_mse_m2=float(np.mean(np.sum(increment**2, axis=1))))
    return dict(common_count=len(rows), min_box_iou=min(r["box_iou"] for r in rows),
                metrics=metrics, botsort_minus_yolo=comparisons, pixel_effect=effects)


def analyze():
    work = RUN/LABEL
    published = {key: load(REPORTS/f"{key}.json") for key in ("flight_transfer", "bias_fit")}
    transfer = published["flight_transfer"]
    reference, = transfer["test"]
    profile = transfer["fit"]["profile"]
    meta, prep = verify_archive(work, profile, reference)
    observations = []
    scored = score(DATASET, work/"prepared", work/"ground/targets.jsonl", tracking_inputs=observations)
    tracking = tracking_metrics({i: gt for i, (gt, _) in enumerate(observations, 1)}, {},
                                [pred for _, pred in observations])
    if (scored != load(work/"ground/evaluation_raw.json") or scored["unavailable_telemetry_frames"]
            or paired(scored) != reference["projection"] or tracking != reference["tracking"]
            or scored["stage_metrics"] != reference["stages"]):
        raise ValueError("Archive replay differs from the published 707/06 results")
    cal = load(DATASET/"calibration.json")
    model, _ = CameraModel.from_json(work/"camera.json", cal["width"], cal["height"])
    geo = FlatGroundGeolocator(model)
    canonical = scored["stage_metrics"]["canonical_ids"]
    frames = [reproject(inputs, obs, sample, canonical, geo, cal)
              for inputs, obs, sample in zip(frames_with_poses(work, meta, cal), observations,
                                             scored["samples"], strict=True)]
    summary = summarize(frames)
    if (summary["common_count"] != 574 or summary["common_count"] != reference["n"]
            or summary["metrics"]["botsort_px4"] != published["bias_fit"]["development"][LABEL]
            or summary["pixel_effect"]["botsort"]["mean_dot_m2"] != reference["projection"]["mean_dot_m2"]):
        raise ValueError("Incorrect end-to-end population or signed errors")
    files = [RUN/"report.json", *(DATASET/k for k in (
        "frame_index.csv", "ground_truth.jsonl", "telemetry_raw.jsonl", "calibration.json",
        "manifest.json", "assets/car.dae")), *(work/k for k in (
        "prepared/frame_mapping.jsonl", "prepared/prepared.json", "camera.json",
        "ground/targets.jsonl", "ground/evaluation_raw.json"))]
    return dict(domain="simulation", seed=707, scenario="06", profile=profile, trackeval=version("trackeval"),
                calibration=cal, source_sha256={p.as_posix(): digest(p) for p in files},
                source_json_sha256={key: canonical_hash(data) for key, data in published.items()},
                **{key: prep[key] for key in ("decoded_pixels_sha256", "telemetry_sha256", "video_sha256")},
                fields=dict(yolo=["confidence", "xyxy"], botsort=["id", "confidence", "xyxy"],
                            overlap=["car_names", "track_ids", "iou_matrix"],
                            errors_en_m="pixel_pose: estimated minus reference in east,north order"),
                canonical_ids=canonical, tracking=tracking, summary=summary, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output destination")
    result = analyze()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
