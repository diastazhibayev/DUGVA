"""Compare fixed high-altitude profiles in simulation, then replay a locked winner once."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from dataset_generator.framework_benchmark import score
from dataset_generator.prepare_framework import prepare
from dataset_generator.validation import read_jsonl
from scripts.evaluate_tracking import iou, metrics
from scripts.holdout_report import WEIGHTS
from scripts.tracking_study import digest, variants
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline

BASE = '960_strict'
MODES = {
    BASE: dict(imgsz=960, floor=.30, birth=.30),
    '960_continue': dict(imgsz=960, floor=.10, birth=.30),
    '960_low': dict(imgsz=960, floor=.10, birth=.10),
    '1280_strict': dict(imgsz=1280, floor=.30, birth=.30),
    '1280_low': dict(imgsz=1280, floor=.10, birth=.10),
    '960_low_iou': dict(imgsz=960, floor=.10, birth=.10, fuse_score=False),
    '1280_low_iou': dict(imgsz=1280, floor=.10, birth=.10, fuse_score=False),
}
RULE = dict(max_false_ids=0, max_tracked_fp=2, max_detector_fp=6, distance_m=1.,
            minimum_extra_hits=12, frames=120, selection=[
                'max correct_id_iou50_within_1m', 'max end_to_end', 'min tracked_fp',
                'min detector_fp', 'min imgsz', 'first listed'])
MODEL = Path('runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt')
UNCERTAINTY = Path('configs/uncertainty_example.json')


def admissible(row):
    return (not row['false_ids'] and row['tracked_fp'] <= RULE['max_tracked_fp']
            and row['detector_fp'] <= RULE['max_detector_fp'])


def select(rows):
    eligible = [k for k in MODES if admissible(rows[k])]
    if not eligible:
        return BASE
    return max(eligible, key=lambda k: (rows[k]['correct_id_iou50_within_1m'], rows[k]['end_to_end'],
                                        -rows[k]['tracked_fp'], -rows[k]['detector_fp'], -MODES[k]['imgsz']))


def infer(work, key, model, preparation):
    mode = MODES[key]
    folder = work / key
    folder.mkdir()
    tracker = folder / 'motion.yaml'
    profile = dict(variants()['gmc'], track_high_thresh=mode['birth'], new_track_thresh=mode['birth'],
                   fuse_score=mode.get('fuse_score', True))
    tracker.write_text(yaml.safe_dump(profile))
    config = PipelineConfig(video_path=work / 'prepared/video.avi', telemetry_path=work / 'prepared/telemetry.csv',
                            camera_calibration_path=work / 'camera.json', model=str(model), tracker=str(tracker),
                            output_jsonl=folder / 'targets.jsonl', cpu_threads=2, device='cpu', strict=True,
                            classes=(3, 4, 5, 8), iou=.70, imgsz=mode['imgsz'], confidence=mode['floor'],
                            uncertainty_path=UNCERTAINTY, filter_geolocation=True,
                            max_sync_gap_s=preparation['max_sync_gap_s'], record_detector=True)
    import torch
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    start = perf_counter()
    result = VideoPipeline(config).run()
    result.require_complete()
    if result.frames_processed != RULE['frames']:
        raise ValueError('Unexpected processed frame count')
    return dict(profile=profile, wall_s=perf_counter()-start, predictions_sha256=digest(config.output_jsonl))


def evaluate(dataset, work, key):
    file = work / key / 'targets.jsonl'
    tracks = []
    raw = score(dataset, work / 'prepared', file, tracking_inputs=tracks)
    stages = raw['stage_metrics']
    if stages['expected'] != RULE['frames'] or raw['unavailable_telemetry_frames']:
        raise ValueError('Incomplete scene or unreliable telemetry')
    truth = {i: gt for i, (gt, _) in enumerate(tracks, 1)}
    if any(set(gt) != {'car_01'} for gt in truth.values()):
        raise ValueError('Expected one visible car throughout scene 04')
    canonical = stages['canonical_ids'].get('car_01')
    observations = []
    tracking = metrics(truth, {}, [boxes for _, boxes in tracks], observation_log=observations)
    counts = Counter()
    all_ids, matched_ids = set(), set()
    records = read_jsonl(file)
    for frame, detail, (gt, predictions), matches in zip(records, raw['samples'], tracks, observations, strict=True):
        target = gt['car_01']
        detector = frame['detector_boxes']
        # All four vehicle classes are evaluated. A non-car label is a false positive here.
        raw_hit = any(b['category'] == 'car' and iou(b['bbox'], target) >= .5 for b in detector)
        counts['detector_hits'] += int(raw_hit)
        counts['detector_fp'] += len(detector) - int(raw_hit)
        tracked = [t for t in frame['targets'] if t['tracking_id'] is not None]
        all_ids.update(t['tracking_id'] for t in tracked)
        counts['tracked_fp'] += len(tracked) - int(matches['car_01'])
        counts['noncar_tracked'] += sum(t['class'] != 'car' for t in tracked)
        counts['output_without_id'] += len(frame['targets']) - len(tracked)
        for tid, box in predictions.items():
            if iou(box, target) >= .5:
                matched_ids.add(tid)
        item = detail['targets']['car_01']
        if (raw_hit and item['raw_match'] and canonical is not None and item.get('tracking_id') == canonical
                and matches['car_01']
                and canonical in predictions and iou(predictions[canonical], target) >= .5
                and item.get('detector_pixel_px4_pose_error_m', float('inf')) <= RULE['distance_m']):
            counts['correct_id_iou50_within_1m'] += 1
    if counts['tracked_fp'] != tracking['CLR_FP'] + counts['noncar_tracked']:
        raise ValueError('Tracking false positives do not reconcile')
    result = {k: counts[k] for k in ('detector_hits', 'detector_fp', 'tracked_fp', 'noncar_tracked',
                                     'output_without_id', 'correct_id_iou50_within_1m')}
    result.update(stage_counts={k: v['count'] for k, v in stages['stages'].items()},
                  canonical_id=canonical, track_ids=sorted(all_ids), false_ids=sorted(all_ids - matched_ids),
                  end_to_end=stages['stages']['end_to_end']['count'], end_to_end_rmse_m=stages['end_to_end_rmse_m'],
                  tracking=tracking, mean_warm_ms=float(np.mean([1000 / r['processing_fps'] for r in records[1:]])))
    result['admissible'] = admissible(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'work', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--locked', type=Path, help='8203 calibration report, required for seed 8301')
    args = parser.parse_args()
    if args.output.exists() or args.work.exists():
        parser.error('Use fresh paths for work and output')
    if digest(args.model) != WEIGHTS:
        parser.error('Unexpected weights')
    import torch
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    protocol = dict(modes=MODES, rule=RULE, weights_sha256=WEIGHTS, tracker=variants()['gmc'], classes=[3, 4, 5, 8],
                    nms=.70, uncertainty_sha256=digest(UNCERTAINTY), script_sha256=digest(Path(__file__)),
                    versions={p: version(p) for p in ('torch', 'ultralytics', 'trackeval')}, opencv=cv2.__version__)
    if args.locked:
        lock = json.loads(args.locked.read_text())
        if (lock['seed'] != 8203 or lock['protocol'] != protocol or lock['role'] != 'development'
                or lock['selected'] != select(lock['results'])):
            parser.error('Incompatible development report')
        selected = lock['selected']
        modes = list(dict.fromkeys([BASE, selected]))
    else:
        modes = list(MODES)
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    if (manifest['seed'] != (8301 if args.locked else 8203) or manifest['scenario']['id'] != '04'
            or manifest['scenario']['altitude_m'] != 65 or manifest['frame_count'] != RULE['frames']
            or manifest['profile'] != dict(width=640, height=360, fps=10)):
        parser.error('Expected a 65 m scene 04 with 120 frames and the designated seed')
    args.work.mkdir(parents=True)
    prep = prepare(args.dataset, args.work / 'prepared')
    cal = json.loads((args.dataset / 'calibration.json').read_text())
    (args.work / 'camera.json').write_text(json.dumps({k: cal[k] for k in ('width', 'height', 'K')}))
    evidence = {}
    for key in modes:
        print('infer', key, flush=True)
        evidence[key] = infer(args.work, key, args.model, prep)
    # Reference positions only enter evaluation after the final output is closed.
    rows = {}
    for key in modes:
        rows[key] = dict(evaluate(args.dataset, args.work, key), **evidence[key])
        print(key, rows[key]['stage_counts'], rows[key]['detector_fp'], rows[key]['tracked_fp'], flush=True)
    if not args.locked:
        selected = select(rows)
    diff = rows[selected]['correct_id_iou50_within_1m'] - rows[BASE]['correct_id_iou50_within_1m']
    report = dict(protocol=protocol, seed=manifest['seed'], role='transfer' if args.locked else 'development',
                  lock_sha256=digest(args.locked) if args.locked else None, scenario=manifest['scenario'],
                  video_sha256=prep['video_sha256'], pixels_sha256=prep['decoded_pixels_sha256'],
                  telemetry_sha256=prep['telemetry_sha256'], selected=selected, results=rows,
                  extra_hits=diff, passed=admissible(rows[selected]) and diff >= RULE['minimum_extra_hits'])
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print('selected', selected, 'extra hits', diff, 'passed', report['passed'], flush=True)


if __name__ == '__main__':
    main()
