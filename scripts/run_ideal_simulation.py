"""Run a deterministic camera and two-car control through the recorded-video pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from dataset_generator.framework_benchmark import range_metrics
from uav_monitoring.config import PipelineConfig
from uav_monitoring.geolocation import FlatGroundGeolocator
from uav_monitoring.models import BoundingBox, TrackedDetection
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.telemetry import TelemetrySample


FPS = 10
FRAME_COUNT = 120
WIDTH, HEIGHT = 960, 540
K = np.array([[700., 0., WIDTH / 2], [0., 700., HEIGHT / 2], [0., 0., 1.]])
GROUND_ORIGIN = (30., 70.)
# During these frames A is fully hidden. It is still moving in the first gap
# and is braking to a stop in the second. B remains visible nearby.
GAPS = ((34, 41), (74, 82))


def project(points, camera, angles):
    """Independent forward projection with OpenCV using known world points."""
    roll, pitch, yaw = map(math.radians, angles)
    rx, _ = cv2.Rodrigues(np.array([roll, 0., 0.]))
    ry, _ = cv2.Rodrigues(np.array([0., pitch, 0.]))
    rz, _ = cv2.Rodrigues(np.array([0., 0., yaw]))
    world_to_optical = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]) @ rx.T @ ry.T @ rz.T
    optical = (world_to_optical @ (np.asarray(points) - camera).T).T
    if np.any(optical[:, 2] <= 0):
        raise ValueError("Scene point is behind the camera")
    pixels, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), K, None)
    return pixels[:, 0]


def path_east(t):
    if t <= 7.3:
        return 5.0 * t
    braking = min(t - 7.3, 0.8)
    return 36.5 + 5.0 * braking - 3.125 * braking**2


def car_shape(point):
    return point + np.array([[-.85, -2.2, 0.], [.85, -2.2, 0.],
                             [.85, 2.2, 0.], [-.85, 2.2, 0.]])


def draw_scene(camera, angles, targets, hidden, t):
    frame = np.full((HEIGHT, WIDTH, 3), (51, 87, 57), dtype=np.uint8)
    road = [[-7., -18., 0.], [7., -18., 0.], [7., 60., 0.], [-7., 60., 0.]]
    cv2.fillConvexPoly(frame, np.rint(project(road, camera, angles)).astype(np.int32), (86, 88, 91))
    for east in range(-15, 58, 5):
        stripe = project([[0., east, 0.], [0., east + 2.5, 0.]], camera, angles)
        a, b = np.rint(stripe).astype(np.int32)
        cv2.line(frame, a, b, (180, 202, 209), 2, cv2.LINE_AA)
    for name, point in targets.items():
        footprint = project(car_shape(point), camera, angles)
        cv2.fillConvexPoly(frame, np.rint(footprint + [3, 3]).astype(np.int32), (37, 40, 43))
        cv2.fillConvexPoly(frame, np.rint(footprint).astype(np.int32), (58, 65, 225))
        windshield = point + np.array([[-.67, .8, 0.], [.67, .8, 0.], [.67, 1.48, 0.], [-.67, 1.48, 0.]])
        cv2.fillConvexPoly(frame, np.rint(project(windshield, camera, angles)).astype(np.int32), (60, 66, 77))
        if name in hidden:
            u, v = np.rint(project([point], camera, angles)[0]).astype(np.int32)
            # Schematic canopy covering this car during the scripted outage.
            for du, dv, radius in ((-10, 0, 18), (12, 0, 16), (1, -10, 17), (1, 7, 16)):
                cv2.circle(frame, (u + du, v + dv), radius, (40, 107, 57), -1, cv2.LINE_AA)
    cv2.putText(frame, f"3D SIMULATION  |  {t:05.2f} s", (16, 27),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 247, 244), 1, cv2.LINE_AA)
    return frame


def generate(folder):
    """Write pixels, exact camera samples and independently known world truth."""
    samples, truth = [], []
    input_paths = {name: folder / f"{name}_input.avi" for name in ("ideal", "challenge")}
    writers = {name: cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"),
                                    FPS, (WIDTH, HEIGHT)) for name, path in input_paths.items()}
    try:
        if not all(writer.isOpened() for writer in writers.values()):
            raise RuntimeError("OpenCV FFV1 encoder unavailable")
        for frame in range(FRAME_COUNT):
            t = frame / FPS
            agl = 51. + 5. * math.sin(t * .38)
            camera = np.array([10. - t, 6. + 2.4 * t, -agl])
            angles = (3. * math.sin(t * .35), -9. + 5. * math.sin(t * .52), 18. + 12. * math.sin(t * .4))
            car_a = np.array([-1.5, path_east(t), 0.])
            car_b = np.array([1.6, path_east(t) - 4.6, 0.])
            targets = {"A": car_a, "B": car_b}
            latitude, longitude = FlatGroundGeolocator._offset_wgs84(*GROUND_ORIGIN, *camera[:2])
            samples.append(TelemetrySample(t, latitude, longitude, agl, *angles))
            hidden = {"A"} if any(start <= frame < end for start, end in GAPS) else set()
            items = []
            for name, point in targets.items():
                pixel = project([point], camera, angles)[0]
                extent = np.max(np.abs(project(car_shape(point), camera, angles) - pixel), axis=0)
                x, y = pixel
                dx, dy = extent
                bbox = BoundingBox(float(x-dx), float(y-dy), float(x+dx), float(y+dy))
                if not (0 <= bbox.x1 < bbox.x2 < WIDTH and 0 <= bbox.y1 < bbox.y2 < HEIGHT):
                    raise ValueError(f"{name} is outside frame {frame}")
                items.append({
                    "name": name, "world_ned_m": point.tolist(), "exact_pixel": pixel.tolist(),
                    "bbox": bbox.as_dict(), "slant_range_m": float(np.linalg.norm(point - camera)),
                    "challenge_visible": name not in hidden,
                })
            truth.append({"frame_id": frame, "timestamp": t, "camera_ned_m": camera.tolist(), "targets": items})
            for name, writer in writers.items():
                writer.write(draw_scene(camera, angles, targets, hidden if name == "challenge" else set(), t))
    finally:
        for writer in writers.values():
            writer.release()
    return input_paths, samples, truth


class FixtureTracker:
    """Inject exact anchor pixels and scripted detector IDs without running YOLO."""

    def __init__(self, truth, challenge):
        self.frames = iter(truth)
        self.challenge = challenge

    def track(self, frame):
        row = next(self.frames)
        detections = []
        annotated = frame.copy()
        for target in row["targets"]:
            name = target["name"]
            index = row["frame_id"]
            if self.challenge and not target["challenge_visible"]:
                continue
            track_id, class_id, category = (1 if name == "A" else 2), 2, "car"
            if self.challenge and name == "A":
                track_id += sum(index >= end for _, end in GAPS) * 10
                if 58 <= index < 60:
                    class_id, category = 7, "truck"
            box = BoundingBox(**target["bbox"])
            detections.append(TrackedDetection(track_id, class_id, category, .86, box))
            x1, y1, x2, y2 = (round(v) for v in (box.x1, box.y1, box.x2, box.y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (225, 217, 50), 2)
            cv2.putText(annotated, f"id:{track_id} {category}", (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (225, 217, 50), 1, cv2.LINE_AA)
        return detections, annotated


def score(truth, records, *, challenge):
    errors, previous_ids = [], {}
    counters = {t["name"]: {"id_switches": 0, "recovered_after_gap": 0, "same_id_after_gap": 0}
                for t in truth[0]["targets"]}
    expected_visible = invisible = missed = wrong_display_class = duplicate_matches = collisions = 0
    for row, record in zip(truth, records, strict=True):
        if (record["frame_id"] != row["frame_id"] or
                not math.isclose(record["timestamp"], row["timestamp"], abs_tol=1e-6, rel_tol=0.)):
            raise ValueError("Mismatched video and simulator times")
        used_measurements = set()
        visible_ids = []
        for target in row["targets"]:
            name = target["name"]
            if challenge and not target["challenge_visible"]:
                invisible += 1
                continue
            expected_visible += 1
            u, v = target["exact_pixel"]
            # Fixture boxes have exact anchors. Match in the image alone using
            # the anchor, independently of the reported ID and 3D range.
            matches = [(i, d) for i, d in enumerate(record["targets"])
                       if math.hypot(d["geolocation_pixel"]["u"] - u,
                                     d["geolocation_pixel"]["v"] - v) < .25]
            if len(matches) != 1 or matches[0][0] in used_measurements:
                missed += 1
                duplicate_matches += int(bool(matches))
                continue
            i, detection = matches[0]
            used_measurements.add(i)
            estimate = detection.get("slant_range_m")
            if estimate is not None:
                errors.append(estimate - target["slant_range_m"])
            wrong_display_class += detection.get("stable_class", detection["class"]) != "car"
            track_id = detection["tracking_id"]
            if track_id is not None:
                visible_ids.append(track_id)
            previous = previous_ids.get(name)
            if previous is not None:
                previous_frame, previous_id = previous
                counters[name]["id_switches"] += previous_id != track_id
                if row["frame_id"] > previous_frame + 1:
                    counters[name]["recovered_after_gap"] += 1
                    counters[name]["same_id_after_gap"] += previous_id == track_id
            previous_ids[name] = row["frame_id"], track_id
        collisions += len(visible_ids) - len(set(visible_ids))

    unexpected = sum(len(row["targets"]) for row in records) - (expected_visible - missed)
    predicted = [item for row in records for item in row.get("track_predictions", [])]
    if any("slant_range_m" in item for item in predicted):
        raise ValueError("A prediction was counted as a measurement")
    return {
        "frames": len(records),
        "expected_visible": expected_visible,
        "occluded_observations": invisible,
        "missed_visible": missed,
        "unexpected_measurements": unexpected,
        "duplicate_matches": duplicate_matches,
        "same_id_on_distinct_cars": collisions,
        "wrong_display_class": wrong_display_class,
        "predicted_overlays": len(predicted),
        "tracking": counters,
        "slant_range": range_metrics(errors, expected_visible),
    }


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    input_paths, samples, truth = generate(output)
    write_json(output / "truth.json", truth)
    calibration = output / "camera.json"
    write_json(calibration, {"width": WIDTH, "height": HEIGHT, "K": K.tolist()})
    exact_pose = output / "exact_pose.csv"
    biased_pose = output / "height_plus_1m.csv"
    for path, bias in ((exact_pose, 0.), (biased_pose, 1.)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=samples[0].as_dict().keys())
            writer.writeheader()
            writer.writerows(dict(sample.as_dict(), altitude=sample.altitude + bias) for sample in samples)

    trials = {}
    for name, challenge, continuity, telemetry in (
        ("ideal", False, False, exact_pose),
        ("height_plus_1m", False, False, biased_pose),
        ("occlusion_raw", True, False, exact_pose),
        ("occlusion_continuity", True, True, exact_pose),
    ):
        recorded = []
        config = PipelineConfig(
            video_path=input_paths["challenge" if challenge else "ideal"],
            telemetry_path=telemetry, camera_calibration_path=calibration,
            output_jsonl=output / f"{name}_targets.jsonl",
            output_video=output / f"{name}.mp4" if name != "height_plus_1m" else None,
            track_continuity=continuity, road_bearing_deg=90. if continuity else None,
        )
        pipeline = VideoPipeline(config, tracker=FixtureTracker(truth, challenge))
        pipeline.run(on_frame=lambda row, _: recorded.append(row))
        trials[name] = score(truth, recorded, challenge=challenge)
    ideal = trials["ideal"]
    clean_range = ideal["slant_range"]
    corrected = trials["occlusion_continuity"]
    checks = {
        "ideal_range_full_coverage": clean_range["coverage"] == 1.,
        "ideal_max_range_error_below_1um": (clean_range["max_absolute_error_m"] is not None
                                           and clean_range["max_absolute_error_m"] < 1e-6),
        "ideal_measures_both_cars_without_id_collision": ideal["same_id_on_distinct_cars"] == 0,
        "challenge_reports_all_visible_and_no_extra_measurements": (
            corrected["missed_visible"] == corrected["unexpected_measurements"] == 0
            and corrected["slant_range"]["coverage"] == 1.
        ),
        "challenge_returns_both_times_with_same_id": (
            corrected["tracking"]["A"]["same_id_after_gap"] == len(GAPS)
            and corrected["same_id_on_distinct_cars"] == 0
        ),
        "challenge_smooths_short_class_flip": (
            trials["occlusion_raw"]["wrong_display_class"] == 2 and corrected["wrong_display_class"] == 0
        ),
    }
    write_json(output / "report.json", {
        "reference": "distance from simulated optical centre to the car's defined ground-centre",
        "detector": "scripted exact pixels, gaps, classes and initial tracker IDs; no YOLO inference",
        "visibility": "car A hidden at frame intervals [34,41) and [74,82), B always visible",
        "timestamp_hz": FPS, "trials": trials, "checks": checks,
    })
    for name, result in trials.items():
        print(name, json.dumps(result, allow_nan=False))
    if not all(checks.values()):
        raise RuntimeError(f"Simulation control failed: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
