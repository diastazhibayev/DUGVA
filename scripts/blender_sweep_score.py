"""Replay independent Blender street sequences with the frozen flight 707 profile."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

from dataset_generator.common import write_json
from dataset_generator.framework_benchmark import to_enu
from dataset_generator.geolocation_experiment import associate
from dataset_generator.stages import stage_metrics
from dataset_generator.validation import read_jsonl
from detection_lab.core import check_box, match
from scripts.blender_benchmark import CARS, MODEL, MODEL_HASH, TRACKER_HASH, digest, load
from scripts.evaluate_tracking import metrics as tracking_metrics
from scripts.flight_bias import metrics as error_metrics
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.telemetry import TelemetrySeries
from uav_monitoring.vision import UltralyticsBotSort, resolve_tracker_config


VISION = dict(imgsz=960, tracker='botsort_motion.yaml', confidence=.30,
              nms_iou=.70, classes=[3, 4, 5, 8])
PLAN = Path('configs/blender_sweep.json')
ROOT = Path('runs/blender_sweep')


def begin_sequence(tracker=None):
    """Load weights once. Reset BoT-SORT (including GMC and the ID counter) between sequences."""
    import torch
    from ultralytics.utils import torch_utils

    if digest(MODEL) != MODEL_HASH or digest(Path(resolve_tracker_config(VISION['tracker']))) != TRACKER_HASH:
        raise ValueError('Changed detector weights or BoT-SORT configuration')
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    if tracker is not None:
        botsort, = tracker._model.predictor.trackers
        botsort.reset()
        tracker.detector_boxes = None
        return tracker
    return UltralyticsBotSort(str(MODEL), device='cpu', cpu_threads=2, annotate=False,
                              record_detector=True, tracker=VISION['tracker'], imgsz=VISION['imgsz'],
                              confidence=VISION['confidence'], iou=VISION['nms_iou'], classes=VISION['classes'])


def predict_png(paths, dest, camera, samples, tracker):
    """Consume each PNG once. Hash the exact bytes and decoded BGR passed to the tracker."""
    locator = FlatGroundGeolocator(camera)
    pixels, png_hashes = hashlib.sha256(), []
    with dest.open('x', encoding='utf-8', newline='\n') as out:
        for i, (path, sample) in enumerate(zip(paths, samples, strict=True)):
            data = path.read_bytes()
            png_hashes.append(hashlib.sha256(data).hexdigest())
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
            if frame is None or frame.shape != (camera.height, camera.width, 3):
                raise ValueError(f'Unreadable image or wrong resolution at {path}')
            pixels.update(frame)
            detections, _ = tracker.track(frame)
            if tracker.detector_boxes is None:
                raise RuntimeError('Missing pre-tracking detections')
            targets = VideoPipeline._geolocate_targets(
                [d for d in detections if d.confidence >= VISION['confidence']], locator, sample,
                frame_id=i, timestamp_s=sample.timestamp, anchor='center')
            sync = dict(status='interpolated', timestamp=sample.timestamp, clock='video_relative_seconds')
            row = dict(frame_id=i, timestamp=sample.timestamp, uav=sample.as_dict(), targets=targets,
                       synchronization=sync, detector_boxes=tracker.detector_boxes)
            out.write(json.dumps(row, allow_nan=False) + '\n')
    return pixels.hexdigest(), png_hashes


def match_frame(row, boxes, ground, origin):
    """Keep IoU .50 detector scoring distinct from the conservative .25 end-to-end gate."""
    raw = [b for b in row['detector_boxes'] if b['category'] == 'car']
    hits = match([dict(score=b['confidence'], bbox=b['bbox'], class_id='car') for b in raw],
                 [dict(bbox=b, class_id='car') for b in boxes.values()], .5)
    detected = set(associate([b['bbox'] for b in raw], boxes).values())
    cars = [t for t in row['targets'] if t['class'] == 'car']
    xyxy = [[t['bbox'][k] for k in ('x1', 'y1', 'x2', 'y2')] for t in cars]
    tracks = {}
    for car, box in zip(cars, xyxy, strict=True):
        tid = car['tracking_id']
        if tid is not None:
            if tid in tracks:
                raise ValueError('Duplicate track identifier in frame')
            tracks[tid] = box
    targets = {name: dict(raw_match=name in detected) for name in boxes}
    for j, name in associate(xyxy, boxes).items():
        obj = cars[j]
        targets[name]['tracking_id'] = obj['tracking_id']
        if obj.get('latitude') is None or obj.get('longitude') is None:
            continue
        estimate = to_enu(obj['latitude'], obj['longitude'], origin)[:2]
        delta = estimate - ground[name]
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite position error')
        targets[name].update(detector_pixel_px4_pose_en_m=delta.tolist(),
                             detector_pixel_px4_pose_error_m=math.hypot(*delta))
    return len(hits), len(raw), tracks, targets


def accepted_positions(samples, stages):
    """Report signed estimate-minus-truth offsets only for mutually dominant IDs."""
    errors = []
    for frame in samples:
        for name, row in frame['targets'].items():
            tid = row.get('tracking_id')
            if (tid is not None and tid == stages['canonical_ids'].get(name) and row['raw_match']
                    and 'detector_pixel_px4_pose_en_m' in row):
                errors.append([frame['frame_id'], name, *row['detector_pixel_px4_pose_en_m']])
    if len(errors) != stages['stages']['end_to_end']['count']:
        raise ValueError('Inconsistent end-to-end denominator')
    return errors


def geo_summary(errors, total):
    vectors = np.asarray([row[2:] for row in errors], dtype=float).reshape(-1, 2)
    distances = np.linalg.norm(vectors, axis=1)
    return dict(**error_metrics(vectors, total), max_m=float(distances.max()) if len(errors) else None,
                within_2_m=int(np.count_nonzero(distances <= 2.)))


def replay_inputs(folder, condition, plan):
    """Only camera intrinsics, independent PX4 samples and PNGs enter inference."""
    meta = load(folder/'input.json')
    if (meta['condition'] != condition or meta['telemetry_sha256'] != digest(folder/'telemetry.csv')
            or any(meta[k] != plan[k] for k in ('first_frame', 'frames', 'fps'))):
        raise ValueError(f'Input or telemetry mismatch in {folder}')
    width, height = plan['width'], plan['height']
    k = np.asarray(meta['K'], dtype=float)
    if (k.shape != (3, 3) or not np.allclose(k, [[k[0, 0], 0, width/2], [0, k[0, 0], height/2],
                                                [0, 0, 1]], rtol=0, atol=1e-9)):
        raise ValueError('Expected a centred square-pixel pinhole camera')
    camera = CameraModel(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    count = plan['frames']
    paths = [folder/'frames'/f'{i:06d}.png' for i in range(count)]
    if not paths or paths != sorted((folder/'frames').glob('*.png')):
        raise ValueError(f'Expected {count} consecutive PNGs in {folder}')
    series = TelemetrySeries.from_csv(folder/'telemetry.csv', strict=True)
    if len(series) != count:
        raise ValueError('Expected a PX4 estimate for every frame')
    # The input exporter already aligns telemetry at the exact relative exposure times.
    samples = [series.interpolate(i/plan['fps'], max_gap_s=0.) for i in range(count)]
    return meta, camera, paths, samples


def check_label(i, pose, label, png_hash, names, plan):
    if (pose['frame_id'] != i or label['frame_id'] != i or pose['source_frame_id'] != i+plan['first_frame']
            or label['source_frame_id'] != pose['source_frame_id']
            or label['capture_sim_s'] != pose['capture_sim_s'] or label['rgb_sha256'] != png_hash):
        raise ValueError(f'Mismatched PNG or exposure at frame {i}')
    if (not 0 <= label['projection_max_px'] <= .005
            or any(set(obj) != set(names) for obj in (pose['cars'], label['boxes'], label['instances']))):
        raise ValueError(f'Invalid projection or actors at frame {i}')
    boxes, ground = {}, {}
    for name in names:
        box = label['boxes'][name]
        check_box(box)
        if (min(box) < 0 or box[2] > plan['width'] or box[3] > plan['height']
                or not label['instances'][name]['visible_pixels'] > 0):
            raise ValueError(f'Invisible or out-of-bounds {name} at frame {i}')
        point = np.asarray(pose['cars'][name][0], dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f'Invalid world coordinates for {name} at frame {i}')
        boxes[name], ground[name] = box, point[:2]
    return boxes, ground


def evaluate(records, poses, truth, png_hashes, samples, plan, meta):
    """Score one condition. TrackEval uses one-based indices. Residuals are zero-based."""
    names = CARS if meta['condition']['scenario'] == '06' else CARS[:1]
    gt, tracks, observations = {}, [], []
    other = Counter()
    tp = predicted = 0
    count = plan['frames']
    if len(records) != count or count <= 0:
        raise ValueError('Incomplete replay')
    rows = zip(records, poses, truth, png_hashes, samples, strict=True)
    for i, (row, pose, label, png_hash, sample) in enumerate(rows):
        if (row['frame_id'] != i or row['timestamp'] != i/plan['fps'] or row['uav'] != sample.as_dict()
                or row['timestamp'] != sample.timestamp or row['synchronization']['status'] != 'interpolated'
                or not math.isclose(pose['capture_sim_s']-poses[0]['capture_sim_s'], sample.timestamp,
                                    rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f'Wrong frame, timestamp or PX4 estimate at {i}')
        boxes, ground = check_label(i, pose, label, png_hash, names, plan)
        hits, n_raw, frame_tracks, targets = match_frame(row, boxes, ground, meta['origin'])
        other.update(b['category'] for b in row['detector_boxes'] if b['category'] != 'car')
        tp += hits
        predicted += n_raw
        gt[i+1] = boxes
        tracks.append(frame_tracks)
        observations.append(dict(frame_id=i, targets=targets))
    total = count*len(names)
    stages = stage_metrics(observations)
    errors = accepted_positions(observations, stages)
    by_car = {}
    for name in names:
        subset = [e for e in errors if e[1] == name]
        by_car[name] = dict(usable=len(subset), geo=geo_summary(subset, count))
    return dict(frames=count, opportunities=total,
                detection=dict(tp=tp, fp=predicted-tp, fn=total-tp, other_vehicle_predictions=other.total(),
                               other_by_class=dict(other), precision=tp/predicted if predicted else None,
                               recall=tp/total),
                tracking=tracking_metrics(gt, {}, tracks), stages=stages, usable=len(errors),
                geo=geo_summary(errors, total), by_car=by_car, errors=errors)


def run(folder, condition, plan, tracker=None):
    """The renderer publishes truth.jsonl atomically. Open labels only after closing predictions."""
    if (folder/'report.json').exists() or (folder/'targets.jsonl').exists():
        raise FileExistsError(f'Replay outputs already exist in {folder}')
    if not (folder/'truth.jsonl').is_file():
        raise FileNotFoundError(folder/'truth.jsonl')
    input_hash = digest(folder/'input.json')
    meta, camera, paths, samples = replay_inputs(folder, condition, plan)
    tracker = begin_sequence(tracker)
    with TemporaryDirectory(dir=folder) as tmp:
        predictions = Path(tmp)/'targets.jsonl'
        pixels, png_hashes = predict_png(paths, predictions, camera, samples, tracker)
        render = load(folder/'render_config.json')
        if (render['condition'] != condition or render['input_sha256'] != input_hash
                or input_hash != digest(folder/'input.json') or render['K'] != meta['K']
                or render['resolution'] != [camera.width, camera.height] or render['fps'] != plan['fps']
                or render['plan_sha256'] != digest(PLAN)
                or any(render[key] != meta[key] or digest(folder/file) != meta[key]
                       for key, file in [('poses_sha256', 'poses.jsonl'), ('telemetry_sha256', 'telemetry.csv')])):
            raise ValueError(f'Render and replay inputs differ in {folder}')
        scores = evaluate(read_jsonl(predictions), read_jsonl(folder/'poses.jsonl'), read_jsonl(folder/'truth.jsonl'),
                          png_hashes, samples, plan, meta)
        profile = dict(weights_sha256=MODEL_HASH, tracker_sha256=TRACKER_HASH, vision=VISION,
                       anchor='center', fps=plan['fps'], device='cpu', cpu_threads=2, cv2=cv2.__version__,
                       versions={pkg: version(pkg) for pkg in ('trackeval', 'torch', 'ultralytics', 'numpy')})
        report = dict(condition=condition, profile=profile, input_sha256=input_hash,
                      poses_sha256=meta['poses_sha256'], telemetry_sha256=meta['telemetry_sha256'],
                      camera=dict(width=camera.width, height=camera.height, K=meta['K']),
                      render_config_sha256=digest(folder/'render_config.json'), truth_sha256=digest(folder/'truth.jsonl'),
                      pixels_sha256=pixels, predictions_sha256=digest(predictions), **scores)
        write_json(Path(tmp)/'report.json', report)
        predictions.rename(folder/'targets.jsonl')
        (Path(tmp)/'report.json').rename(folder/'report.json')
    print(condition['id'], scores['detection'], 'usable', scores['usable'], 'rmse_m', scores['geo']['rmse_m'],
          flush=True)
    return tracker


def watch(root, plan):
    pending = {row['id']: row for row in plan['runs']}
    tracker = None
    while pending:
        ready = []
        for key in pending:
            truth = root/key/'truth.jsonl'
            if truth.is_file():
                ready.append((truth.stat().st_mtime_ns, key))
        if not ready:
            time.sleep(2)
        for _, key in sorted(ready):
            folder, condition = root/key, pending.pop(key)
            if (folder/'report.json').is_file():
                report = load(folder/'report.json')
                if (report['condition'] != condition or any(report[field+'_sha256'] != digest(folder/file)
                        for field, file in [('input', 'input.json'), ('truth', 'truth.jsonl'),
                                            ('render_config', 'render_config.json'), ('poses', 'poses.jsonl'),
                                            ('telemetry', 'telemetry.csv'), ('predictions', 'targets.jsonl')])):
                    raise ValueError(f'Stale report in {folder}')
                print(key, 'already scored', flush=True)
            else:
                tracker = run(folder, condition, plan, tracker)


def main():
    plan = load(PLAN)
    by_id = {row['id']: row for row in plan['runs']}
    if len(by_id) != len(plan['runs']) or not all(key.isidentifier() for key in by_id):
        raise ValueError('Invalid or duplicate condition IDs')
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--id', choices=list(by_id))
    modes.add_argument('--watch', action='store_true', help='Score each completed render and exit after all runs')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.watch:
        watch(args.root, plan)
    else:
        run(args.root/args.id, by_id[args.id], plan)


if __name__ == '__main__':
    main()
