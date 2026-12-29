"""Replay 707/06 through the real video pipeline, then score against scene-specific boxes."""
import argparse
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from dataset_generator.framework_benchmark import to_enu
from dataset_generator.geolocation_experiment import associate
from dataset_generator.stages import stage_metrics
from dataset_generator.validation import read_jsonl
from detection_lab.core import check_box, match
from scripts.evaluate_tracking import metrics as tracking_metrics
from scripts.flight_bias import metrics as error_metrics
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.vision import resolve_tracker_config


CAPTURE = Path('datasets/transfer_707/06/attempt_001')
ARCHIVE = Path('docs/results/study_707.json')
PREPARED = Path('runs/study_707/transfer_707_06_attempt_001/prepared')
MODEL = Path('runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt')
MODEL_HASH = '97d78d933f46d693f68817fca253c728444aafcec92be42c86ad703ed67d40d5'
TELEMETRY_HASH = 'c8f3211f9b5c2585845026115f8d81fce8daa27d717e3ece187b2cca52bb4d1b'
TRACKER_HASH = '4ccdc7e9e74f46bb0f629940dce2871664524f476040639ed4842675f25a6d0d'
VARIANTS = ('old_360', 'legacy_360', 'old_1080', 'new_360', 'new_1080')
CARS = ('car_01', 'car_02')
N, FPS = 300, 10


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def camera(variant):
    """Keep the original field of view and optical convention, with native pixel units."""
    cal = load(CAPTURE/'calibration.json')
    if (cal['width'], cal['height'], cal['hfov_deg']) != (640, 360, 100):
        raise ValueError('Unexpected camera for flight 707')
    scale = 3 if variant.endswith('1080') else 1
    K = np.diag([scale, scale, 1]) @ cal['K']
    return dict(width=640*scale, height=360*scale, K=K.tolist())


def lossless(folder, dest, size):
    """Refuse missing, extra, malformed or reordered frames and any FFV1 pixel loss."""
    paths = [folder/f'{i:06d}.png' for i in range(N)]
    if sorted(folder.glob('*.png')) != paths:
        raise ValueError(f'Expected {N} consecutive numbered PNGs in {folder}')
    source = hashlib.sha256()
    png_hashes = []
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'FFV1'), FPS, size)
    if not writer.isOpened():
        raise RuntimeError('Cannot encode FFV1')
    try:
        for file in paths:
            png = file.read_bytes()
            png_hashes.append(hashlib.sha256(png).hexdigest())
            img = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2][::-1] != size:
                raise ValueError(f'Unexpected resolution or unreadable PNG at {file}')
            source.update(img)
            writer.write(img)
    finally:
        writer.release()
    decoded = hashlib.sha256()
    video = cv2.VideoCapture(str(dest))
    try:
        for i in range(N):
            ok, img = video.read()
            if not ok or abs(VideoPipeline._video_timestamp(video, cv2, i, FPS)-i/FPS) > 1e-6:
                raise ValueError(f'Lossless video timing mismatch at frame {i}')
            decoded.update(img)
        if video.read()[0] or source.digest() != decoded.digest():
            raise ValueError('Lossless replay differs from source PNGs')
    finally:
        video.release()
    return source.hexdigest(), png_hashes


def infer(folder, output, variant):
    """No truth file or reference vehicle coordinates are opened during this step."""
    import torch
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    telemetry = PREPARED/'telemetry.csv'
    if digest(MODEL) != MODEL_HASH or digest(telemetry) != TELEMETRY_HASH:
        raise ValueError('Changed detector weights or PX4 camera telemetry')
    cal = camera(variant)
    write_json(output/'camera.json', cal)
    pixels, png_hashes = lossless(folder/'frames', output/'input.avi', (cal['width'], cal['height']))
    config = PipelineConfig(video_path=output/'input.avi', telemetry_path=telemetry,
                            model=str(MODEL), device='cpu', cpu_threads=2, imgsz=960,
                            classes=(3, 4, 5, 8), tracker='botsort_motion.yaml',
                            confidence=.30, iou=.70, record_detector=True, strict=True,
                            camera_calibration_path=output/'camera.json',
                            output_jsonl=output/'targets.jsonl', max_sync_gap_s=1/FPS+1e-6)
    tracker_hash = digest(Path(resolve_tracker_config(config.tracker)))
    if tracker_hash != TRACKER_HASH:
        raise ValueError('Changed BoT-SORT configuration')
    pipeline = VideoPipeline(config).run()
    pipeline.require_complete()
    if pipeline.frames_processed != N:
        raise ValueError('Incomplete video replay')
    profile = dict(weights_sha256=MODEL_HASH, telemetry_sha256=TELEMETRY_HASH,
                   tracker_sha256=tracker_hash,
                   vision=dict(imgsz=config.imgsz, tracker=config.tracker, confidence=config.confidence,
                               nms_iou=config.iou, classes=list(config.classes)),
                   anchor=config.geolocation_anchor, fps=FPS,
                   versions={pkg: version(pkg) for pkg in ('trackeval', 'torch', 'ultralytics', 'numpy')},
                   cv2=cv2.__version__)
    return dict(profile=profile, camera=cal, pixels_sha256=pixels,
                predictions_sha256=digest(output/'targets.jsonl')), png_hashes


def verify_render(folder, variant, cal, truth, png_hashes):
    """Bind the renderer's exposure labels to the exact PNG bytes consumed during inference."""
    metadata = folder/'render_config.json'
    info = load(metadata)
    if (info['scene'] != ('new' if variant.startswith('new') else 'old')
            or info['seed'] != 707 or info['source'] != 'transfer_707/06/attempt_001'
            or info['fps'] != FPS or info['resolution'] != [cal['width'], cal['height']]
            or np.shape(info['K']) != (3, 3) or not np.allclose(info['K'], cal['K'], atol=1e-8, rtol=0)):
        raise ValueError(f'Unexpected render calibration or scene for {variant}')
    if [row.get('rgb_sha256') for row in truth] != png_hashes:
        raise ValueError(f'PNG and truth hashes differ for {variant}')
    for row in truth:
        if (not 0 <= row['projection_max_px'] <= .005 or set(row['instances']) != set(CARS)
                or any(obj['visible_pixels'] <= 0 for obj in row['instances'].values())):
            raise ValueError(f'Invalid projection or invisible car at frame {row["frame_id"]}')
    return dict(truth_sha256=digest(folder/'truth.jsonl'), render_config_sha256=digest(metadata))


def check_truth(row, ref, cal):
    if (row['frame_id'] != ref['frame_id'] or not math.isclose(row['capture_sim_s'], ref['capture_sim_s'],
                                                               abs_tol=1e-8, rel_tol=0)
            or set(row['boxes']) != set(CARS)):
        raise ValueError(f'Invalid 707 truth or exposure at frame {ref["frame_id"]}')
    for box in row['boxes'].values():
        check_box(box)
        if min(box) < 0 or box[2] > cal['width'] or box[3] > cal['height']:
            raise ValueError('Boxes must be clipped to the image')
    return {name: row['boxes'][name] for name in CARS}


def evaluate(records, refs, truth, cal, origin):
    """Raw detector score at 0.50, TrackEval, and original reciprocal 0.25 end-to-end score."""
    gt, tracks, samples = {}, [], []
    tp = predicted = noncar = 0
    for i, (row, ref, label) in enumerate(zip(records, refs, truth, strict=True)):
        if (row['frame_id'] != i or ref['frame_id'] != i or row['uav'] != ref['px4']
                or row['synchronization']['status'] != 'interpolated'
                or not math.isclose(row['timestamp'], i/FPS, rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f'Wrong frame, timestamp or PX4 estimate at {i}')
        boxes = check_truth(label, ref, cal)
        gt[i+1] = boxes
        raw = [b for b in row['detector_boxes'] if b['category'] == 'car']
        noncar += len(row['detector_boxes'])-len(raw)
        predicted += len(raw)
        tp += len(match([dict(score=b['confidence'], bbox=b['bbox'], class_id='car') for b in raw],
                        [dict(bbox=b, class_id='car') for b in boxes.values()], .5))
        detected = set(associate([d['bbox'] for d in raw], boxes).values())
        cars = [r for r in row['targets'] if r['class'] == 'car']
        xyxy = [[r['bbox'][k] for k in ('x1', 'y1', 'x2', 'y2')] for r in cars]
        ids = [r['tracking_id'] for r in cars if r['tracking_id'] is not None]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate track identifier in frame')
        tracks.append({r['tracking_id']: b for r, b in zip(cars, xyxy, strict=True)
                       if r['tracking_id'] is not None})
        targets = {name: dict(raw_match=name in detected) for name in CARS}
        for j, name in associate(xyxy, boxes).items():
            obj = cars[j]
            targets[name]['tracking_id'] = obj['tracking_id']
            if obj.get('latitude') is None or obj.get('longitude') is None:
                continue
            estimate = to_enu(obj['latitude'], obj['longitude'], origin)[:2]
            delta = estimate - ref['targets'][name]['ground_en_m']
            targets[name].update(detector_pixel_px4_pose_en_m=delta.tolist(),
                                 detector_pixel_px4_pose_error_m=math.hypot(*delta))
        samples.append(dict(frame_id=i, targets=targets))
    if len(samples) != N:
        raise ValueError(f'Expected {N} frames')
    stages = stage_metrics(samples)
    errors = []
    for f in samples:
        for name, row in f['targets'].items():
            tid = row.get('tracking_id')
            if (tid is not None and tid == stages['canonical_ids'].get(name) and row['raw_match']
                    and 'detector_pixel_px4_pose_en_m' in row):
                errors.append([f['frame_id'], name, *row['detector_pixel_px4_pose_en_m']])
    total = len(samples)*len(CARS)
    if len(errors) != stages['stages']['end_to_end']['count']:
        raise ValueError('End-to-end population differs from the original rule')
    return dict(detection=dict(tp=tp, fp=predicted-tp, fn=total-tp, other_vehicle_predictions=noncar,
                               precision=tp/predicted if predicted else None, recall=tp/total),
                tracking=tracking_metrics(gt, {}, tracks), stages=stages, usable=len(errors),
                geo=error_metrics(np.asarray([r[2:] for r in errors]), total), errors=errors)


def run(root, metrics, variant):
    output = metrics/variant
    folder = CAPTURE if variant == 'old_360' else root/variant
    if variant != 'old_360' and not (folder/'truth.jsonl').is_file():
        raise FileNotFoundError(folder/'truth.jsonl')
    output.mkdir(parents=True, exist_ok=False)
    inputs, png_hashes = infer(folder, output, variant)
    archive = load(ARCHIVE)
    refs = archive['frames']
    if (load(CAPTURE/'calibration.json') != archive['calibration']
            or inputs['profile']['vision'] != archive['profile']['vision']
            or archive['profile']['weights_sha256'] != MODEL_HASH or archive['telemetry_sha256'] != TELEMETRY_HASH):
        raise ValueError('Profile differs from flight 707')
    if variant == 'old_360':
        if inputs['pixels_sha256'] != archive['decoded_pixels_sha256']:
            raise ValueError('Original Gazebo pixels have changed')
        truth = [dict(frame_id=r['frame_id'], capture_sim_s=r['capture_sim_s'],
                      boxes={k: t['box'] for k, t in r['targets'].items()}) for r in refs]
    else:
        truth = read_jsonl(folder/'truth.jsonl')
        inputs.update(verify_render(folder, variant, inputs['camera'], truth, png_hashes))
    scores = evaluate(read_jsonl(output/'targets.jsonl'), refs, truth, inputs['camera'],
                      archive['calibration']['origin'])
    data = dict(variant=variant, archive_sha256=digest(ARCHIVE), **inputs, **scores)
    write_json(output/'report.json', data)
    print(json.dumps({key: data[key] for key in ('variant', 'detection', 'tracking', 'usable', 'geo')},
                     indent=2), flush=True)


def residuals(report):
    """Index accepted positions by frame and physical object, never by predicted ID."""
    points = {}
    for frame, car, east, north in report['errors']:
        key = frame, car
        if (key in points or type(frame) is not int or not 0 <= frame < N or car not in CARS
                or not math.isfinite(east) or not math.isfinite(north)):
            raise ValueError('Invalid frame/car residual')
        points[key] = east, north
    if (len(points) != report['usable'] or len(points) != report['stages']['stages']['end_to_end']['count']
            or error_metrics(np.asarray(list(points.values())), N*len(CARS)) != report['geo']):
        raise ValueError('Position residuals and summary disagree')
    return points


def common_positions(points, variants):
    common = sorted(set.intersection(*(set(points[v]) for v in variants)))
    return dict(count=len(common), geo={
        v: error_metrics(np.asarray([points[v][key] for key in common]), len(common)) for v in variants})


def contrast(points, before, after):
    a, b = points[before].keys(), points[after].keys()
    shared = common_positions(points, (before, after))
    rmse = shared['geo']
    delta = rmse[after]['rmse_m'] - rmse[before]['rmse_m'] if shared['count'] else None
    return dict(before=before, after=after, lost=len(a-b), gained=len(b-a),
                missed_by_both=N*len(CARS)-len(a|b), common=shared, delta_common_rmse_m=delta)


def compare(root, metrics):
    """Summarize the Blender factorial experiment and the separate Gazebo control."""
    reports = {v: load(metrics/v/'report.json') for v in VARIANTS}
    profile = reports['old_360']['profile']
    archive_hash = digest(ARCHIVE)
    points, variants = {}, {}
    for v, report in reports.items():
        if (report['variant'] != v or report['profile'] != profile or report['camera'] != camera(v)
                or report['archive_sha256'] != archive_hash
                or report['predictions_sha256'] != digest(metrics/v/'targets.jsonl')
                or (v != 'old_360' and report['truth_sha256'] != digest(root/v/'truth.jsonl'))
                or ('render_config_sha256' in report
                    and report['render_config_sha256'] != digest(root/v/'render_config.json'))):
            raise ValueError(f'Incompatible or stale benchmark inputs for {v}')
        points[v] = residuals(report)
        summary = {k: value for k, value in report.items()
                   if k not in ('variant', 'archive_sha256', 'profile', 'errors')}
        summary['missing'] = N*len(CARS)-len(points[v])
        summary['within_2_m'] = sum(math.hypot(*xy) <= 2. for xy in points[v].values())
        summary['within_2_m_fraction_all'] = summary['within_2_m']/(N*len(CARS))
        summary['within_1_m_fraction_all'] = report['geo']['within_1_m']/(N*len(CARS))
        summary['report_sha256'] = digest(metrics/v/'report.json')
        variants[v] = summary
    reference = load(ARCHIVE)['frames']
    expected = {(f['frame_id'], car): row['errors_en_m']['botsort_px4']
                for f in reference for car, row in f['targets'].items() if row['accepted']}
    replay = points['old_360']
    reproduced = (replay.keys() == expected.keys() and
                  all(np.allclose(replay[k], expected[k], atol=1e-8, rtol=0) for k in expected))
    summary = dict(domain='simulation', seed=707, scenario='06', frames=N, opportunities=N*len(CARS),
                   profile=profile, archive_sha256=archive_hash, control_reproduced=reproduced,
                   method=dict(detection='car at IoU >= 0.50, confidence-ordered greedy matching',
                               tracking='TrackEval HOTA, IDF1 at IoU >= 0.50, one-based gap frames',
                               usable='unambiguous detector and output matches at IoU >= 0.25, '
                                      'reciprocal modal ID and raw position',
                               geo='horizontal error to ground centre, RMSE and P95 on usable pairs only',
                               common='same zero-based frame and physical car, usable in every named replay'),
                   variants=variants, common_blender=common_positions(points, VARIANTS[1:]),
                   common_all=common_positions(points, VARIANTS),
                   contrasts=[contrast(points, a, b) for a, b in combinations(VARIANTS, 2)])
    write_json(metrics/'comparison.json', summary)
    print(f"Control reproduced: {reproduced}. Common Blender pairs: {summary['common_blender']['count']}.")
    print(metrics/'comparison.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'compare'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--root', type=Path, default=Path('runs/blender_v2'))
    parser.add_argument('--metrics', type=Path)
    args = parser.parse_args()
    if (args.action == 'run') != bool(args.variant):
        parser.error('Pass --variant only for run')
    metrics = args.metrics or args.root/'metrics'
    if args.action == 'run':
        run(args.root, metrics, args.variant)
    else:
        compare(args.root, metrics)


if __name__ == '__main__':
    main()
