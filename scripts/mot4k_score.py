"""Score the fixed 0268 sample after inference. Each contiguous clip starts a new tracker."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.evaluate_detection import latency
from scripts.evaluate_tracking import annotations, decode, metrics
from scripts.mot4k_infer import (ARCHIVE, LENGTH, MODES, SEQUENCE, STARTS, WEIGHTS,
                                 paths_for, sample)
from scripts.tracking_study import digest, variants


def read_cache(folder):
    spec = json.loads((folder / 'protocol.json').read_text())
    file = folder / 'predictions.jsonl'
    expected = dict(starts=list(STARTS), length=LENGTH, sequence=SEQUENCE,
                    modes={k: list(v) for k, v in MODES.items()}, confidence=.10, nms_iou=.70,
                    tile_overlap=.20, tile_vehicle_nms=.50, max_det=300,
                    weights_sha256=WEIGHTS, archive_sha256=ARCHIVE, predictions_sha256=digest(file))
    for key, value in expected.items():
        if spec[key] != value:
            raise ValueError('Protocol mismatch: ' + key)
    rows = {}
    for line in file.read_text().splitlines():
        row = json.loads(line)
        key = row['mode'], row['frame']
        boxes = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 6)
        if (key in rows or not np.isfinite(boxes).all() or not np.isfinite(row['seconds'])
                or row['seconds'] <= 0 or np.any(boxes[:, 2:4] <= boxes[:, :2])):
            raise ValueError('Invalid prediction row')
        rows[key] = (boxes[boxes[:, 4] >= .30], row['seconds'])
    if set(rows) != {(key, t) for key in MODES for t in sample()}:
        raise ValueError('Missing or extra predictions')
    return spec, rows


def score_clip(gt, regions, frames, *, tracking):
    observations = []
    result = metrics(gt, regions, frames, observation_log=observations)
    fields = ['CLR_TP', 'CLR_FP', 'CLR_FN', 'gt_boxes']
    if tracking:
        fields += ['HOTA', 'IDF1', 'IDSW', 'Frag']
    hits = Counter(key for frame in observations for key, ok in frame.items() if ok)
    if sum(hits.values()) != result['CLR_TP']:
        raise ValueError('Observation count mismatch')
    return {k: result[k] for k in fields}, hits


def summarize(clips, hits, visible, prior_misses):
    counts = {k: sum(row[k] for row in clips.values())
              for k in ('gt_boxes', 'CLR_TP', 'CLR_FP', 'CLR_FN')}
    if counts['gt_boxes'] != sum(visible.values()) or counts['CLR_TP'] != sum(hits.values()):
        raise ValueError('Exposure mismatch')
    tp, fp = counts['CLR_TP'], counts['CLR_FP']
    missed = sorted(set(visible) - set(hits))
    group = sorted(set(visible) & prior_misses)
    out = dict(**counts, recall=tp / counts['gt_boxes'], precision=tp / (tp + fp) if tp + fp else None,
               fp_per_frame=fp / len(sample()), never_hit=missed, hits_41=hits[41],
               hits_per_id={k: hits[k] for k in sorted(visible)}, clips=clips,
               previously_missed_visible=len(group), recovered_ids=sorted(set(hits) & set(group)),
               recovered_boxes=sum(hits[k] for k in group),
               previously_missed_boxes=sum(visible[k] for k in group))
    if 'HOTA' in next(iter(clips.values())):
        out['macro'] = {k: sum(c[k] for c in clips.values()) / len(clips) for k in ('HOTA', 'IDF1')}
    return out


def score(archive, rows, prior_misses):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    paths = paths_for(archive)
    annotation, = [p for p in archive.namelist() if p.endswith('/annotations/' + SEQUENCE + '.txt')]
    truth, regions = annotations(archive.read(annotation).decode('utf-8-sig'), 978)
    visible = Counter(key for t in sample() for key in truth[t])
    results = {}
    for mode in MODES:
        det, mot, det_hits, mot_hits = {}, {}, Counter(), Counter()
        for start in STARTS:
            cv2.setRNGSeed(42)
            tracker = BOTSORT(SimpleNamespace(**dict(variants()['gmc'], device='cpu')))
            raw, tracked, gt, ignore = [], [], {}, {}
            for i, t in enumerate(range(start, start + LENGTH), 1):
                image = decode(archive, paths[t])
                gt[i], ignore[i] = truth[t], regions[t]
                boxes = rows[mode, t][0]
                # Fresh per-frame IDs prevent temporal preferences in detector matching.
                raw.append({(i, j): box[:4].tolist() for j, box in enumerate(boxes)})
                tracks = tracker.update(Boxes(boxes.copy(), image.shape[:2]), image)
                tracked.append({int(row[4]): row[:4].tolist() for row in tracks})
                if len(tracked[-1]) != len(tracks):
                    raise ValueError('Duplicate track IDs')
            det[start], dh = score_clip(gt, ignore, raw, tracking=False)
            mot[start], mh = score_clip(gt, ignore, tracked, tracking=True)
            det_hits.update(dh)
            mot_hits.update(mh)
        results[mode] = dict(detector=summarize(det, det_hits, visible, prior_misses),
                             tracker=summarize(mot, mot_hits, visible, prior_misses),
                             predict=latency([rows[mode, t][1] for t in sample()]))
        print(mode, {stage: (r['CLR_TP'], r['CLR_FP'], r['hits_41'])
                     for stage, r in results[mode].items() if stage != 'predict'}, flush=True)
    return dict(visible_per_id=dict(sorted(visible.items())), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('datasets/mot_holdout.zip'))
    parser.add_argument('--prior', type=Path, default=Path('docs/results/scale_0268.json'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose an unused output file')
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    spec, rows = read_cache(args.cache)
    prior = json.loads(args.prior.read_text())
    if (prior['sequence'] != SEQUENCE or prior['protocol']['archive_sha256'] != ARCHIVE
            or prior['protocol']['weights_sha256'] != WEIGHTS or digest(args.archive) != ARCHIVE
            or prior['protocol']['profile'] != variants()['gmc']):
        raise ValueError('Unexpected reference')
    misses = set(prior['runs']['960']['never_matched'])
    with ZipFile(args.archive) as archive:
        study = score(archive, rows, misses)
    with args.output.open('x') as out:
        json.dump(dict(protocol=spec, profile=variants()['gmc'], floor=.30, prior_sha256=digest(args.prior),
                       prior_never_matched=sorted(misses), **study), out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
