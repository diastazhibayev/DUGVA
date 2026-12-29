"""Choose a strict BoT-SORT threshold on two development clips under one FP/frame cap."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.evaluate_tracking import annotations, decode, metrics
from scripts.holdout_report import WEIGHTS
from scripts.prepare_holdout import HELD_OUT
from scripts.tracking_study import digest, validate_cache, variants

DEV = {'uav0000305_00000_v': 184, 'uav0000339_00001_v': 275}
DEV_SHA = 'b2df117c0037790e3fa5edcb8f59b79778debc53768577d2d7ea56749a2257ea'
TEST_SHA = 'f35c299ca10acbee664a2950fd651035319a1e2d19d7fcdfb8811cac2e77ec97'
GRID = (.20, .25, .275, .30, .325, .35, .375, .40, .425, .45, .50, .60, .70)
SIZES = (640, 960)
REFERENCE = (640, .30)


def aggregate(rows):
    totals = {k: sum(row[k] for row in rows.values())
              for k in ('frames', 'gt_boxes', 'CLR_FP', 'CLR_TP', 'CLR_FN', 'IDSW', 'Frag')}
    if totals['CLR_TP'] + totals['CLR_FN'] != totals['gt_boxes']:
        raise ValueError('Inconsistent matches')
    return dict(**totals, fp_per_frame=totals['CLR_FP'] / totals['frames'],
                recall=totals['CLR_TP'] / totals['gt_boxes'],
                **{k: mean(row[k] for row in rows.values()) for k in ('IDF1', 'HOTA')})


def select(curve, cap):
    """Maximize detections subject to a hard cap, then prefer fewer FP and a higher threshold."""
    feasible = [t for t, row in curve.items() if row['fp_per_frame'] <= cap]
    if not feasible:
        raise ValueError('No feasible threshold on development')
    return max(feasible, key=lambda t: (curve[t]['CLR_TP'], -curve[t]['CLR_FP'], t))


def replay_grid(archive, paths, cache_paths, combinations):
    """Reuse image-only sparse optical flow across independent no-ReID trackers."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils.gmc import GMC
    profile = variants()['gmc']
    if profile['gmc_method'] != 'sparseOptFlow' or profile['with_reid']:
        raise ValueError('The replay requires image-only sparse flow and no ReID')
    cv2.setRNGSeed(42)
    gmc = GMC(method='sparseOptFlow')
    trackers = {(size, t): BOTSORT(SimpleNamespace(**dict(profile, device='cpu',
                                                         track_high_thresh=t, new_track_thresh=t)))
                for size, t in combinations}
    frames = {key: [] for key in trackers}
    with ExitStack() as stack:
        caches = {s: stack.enter_context(ZipFile(p)) for s, p in cache_paths.items()}
        for path in paths:
            image = decode(archive, path)
            warp = gmc.apply(image)
            for size, cache in caches.items():
                with cache.open('boxes/' + Path(path).stem) as f:
                    raw = np.load(f, allow_pickle=False)
                for (s, t), tracker in trackers.items():
                    if s != size:
                        continue
                    tracker.gmc.apply = lambda *args, matrix=warp: matrix.copy()
                    boxes = Boxes(raw[raw[:, 4] >= t], image.shape[:2])
                    tracks = tracker.update(boxes, image)
                    frame = {int(row[4]): row[:4].tolist() for row in tracks}
                    if len(frame) != len(tracks):
                        raise ValueError('Duplicate IDs')
                    frames[s, t].append(frame)
    return frames


def evaluate(archive_path, expected_hash, folders, sequences, combinations):
    if digest(archive_path) != expected_hash:
        raise ValueError('Wrong MOT archive')
    reports = {}
    for size, root in folders.items():
        report = json.loads((root / 'report.json').read_text())
        validate_cache(report, expected_hash, WEIGHTS, size)
        if (set(report['sequences']) != set(sequences) or report['profile'] != variants()['gmc']
                or report['variants']['strict'] != dict(with_reid=False, floor=.30)):
            raise ValueError('Incorrect sequences or tracker')
        reports[size] = report
    scores = {key: {} for key in combinations}
    hashes = {}
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        for name, count in sequences.items():
            paths = sorted(p for p in names if '/sequences/' + name + '/' in '/' + p and p.endswith('.jpg'))
            if [int(Path(p).stem) for p in paths] != list(range(1, count + 1)):
                raise ValueError('Sequence length mismatch')
            annotation, = [p for p in names if ('/' + p).endswith('/annotations/' + name + '.txt')]
            gt, regions = annotations(archive.read(annotation).decode('utf-8-sig'), count)
            cache_paths = {s: root / name / 'detections.zip' for s, root in folders.items()}
            hashes[name] = {s: digest(path) for s, path in cache_paths.items()}
            predictions = replay_grid(archive, paths, cache_paths, combinations)
            for (s, t), frames in predictions.items():
                row = metrics(gt, regions, frames)
                if t == .30:
                    reference = reports[s]['sequences'][name]['strict']
                    for field in ('IDF1', 'HOTA', 'CLR_TP', 'CLR_FN', 'CLR_FP', 'IDSW', 'Frag'):
                        if abs(row[field] - reference[field]) > 1e-8:
                            raise ValueError(f'Baseline mismatch on {name}, {s}, {field}')
                scores[s, t][name] = row
            print('verified', name, flush=True)
    return scores, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--dev-640', type=Path, help='Development cache at 640 (default: RUNS/weak_vehicles)')
    parser.add_argument('--dev-960', type=Path, help='Development cache at 960 (default: RUNS/weak_960)')
    parser.add_argument('--data', type=Path, default=Path('datasets'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose an unused output file')
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dev, dev_hashes = evaluate(args.data / 'mot_vehicles.zip', DEV_SHA,
                               {640: args.dev_640 or args.runs / 'weak_vehicles',
                                960: args.dev_960 or args.runs / 'weak_960'},
                               DEV, [(s, t) for s in SIZES for t in GRID])
    curves = {s: {t: aggregate(dev[s, t]) for t in GRID} for s in SIZES}
    cap = curves[REFERENCE[0]][REFERENCE[1]]['fp_per_frame']
    chosen = {s: select(curve, cap) for s, curve in curves.items()}
    print('locked on development', chosen, 'cap', cap, flush=True)
    # No holdout labels, scores or detector predictions are passed to selection.
    test, test_hashes = evaluate(args.data / 'mot_holdout.zip', TEST_SHA,
                                 {s: args.runs / f'holdout_{s}' for s in SIZES}, HELD_OUT,
                                 sorted({(s, t) for s in SIZES for t in (.30, chosen[s])}))
    selected = {}
    for s, t in chosen.items():
        rows = test[s, t]
        pooled = aggregate(rows)
        selected[s] = dict(threshold=t, per_sequence=rows, pooled=pooled,
                           within_dev_cap=pooled['fp_per_frame'] <= cap,
                           excluding_0117=aggregate({n: r for n, r in rows.items() if not n.startswith('uav0000117_')}),
                           original_030=aggregate(test[s, .30]))
        print(s, pooled, flush=True)
    report = dict(exploratory=True, weights_sha256=WEIGHTS, profile=variants()['gmc'],
                  adjusted=['floor', 'track_high_thresh', 'new_track_thresh'],
                  grid=GRID, development=DEV, evaluation=HELD_OUT,
                  dev_sha256=DEV_SHA, test_sha256=TEST_SHA,
                  dev_cache_sha256=dev_hashes, test_cache_sha256=test_hashes,
                  reference=REFERENCE, fp_per_frame_cap=cap, objective='max TP, min FP, max threshold',
                  dev_curves=curves, results=selected)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
