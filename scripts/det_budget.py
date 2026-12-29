"""Separate score calibration by video prefix from testing on other DET-val frames."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.compare_detection import band
from scripts.det_models import MODELS
from scripts.evaluate_detection import CLASSES, labels

BUDGETS = (1, 3, 5, 8)
REFERENCE = '960'
SEED = 18103
REPLICATES = 10000
GUARD_DRAWS = 2000
GUARD_REQUIRED = 1800


@dataclass
class Scene:
    images: int = 0
    gt: int = 0
    small: int = 0
    # (confidence, 0=false positive, 1=regular hit, 2=small hit)
    events: list = field(default_factory=list)


def prefix(name):
    value, sep, _ = name.partition('_')
    if not sep or not re.fullmatch('[0-9]{7}', value):
        raise ValueError(f'Unrecognized VisDrone filename {name}')
    return value


def fold(key):
    return int(hashlib.sha256(key.encode('ascii')).hexdigest(), 16) % 5


def calibration(key):
    return fold(key) < 2


def intersection(a, b):
    overlap = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    return np.maximum(0, overlap).prod(axis=2)


def classify(targets, regions, predictions):
    """Greedy IoU .50 matching, including evaluate_detection's last-index tie rule."""
    if not predictions:
        return
    rows = np.array(predictions, dtype=float)
    if (rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all()
            or not np.isin(rows[:, 5], list(CLASSES)).all()
            or np.any((rows[:, 4] < .001) | (rows[:, 4] > 1))):
        raise ValueError('Invalid confidence, class or box in prediction cache')
    rows = rows[np.argsort(-rows[:, 4], kind='stable')]
    area = (rows[:, 2:4] - rows[:, :2]).prod(axis=1)
    if (rows[:, 2:4] < rows[:, :2]).any():
        raise ValueError('Negative predicted width or height')
    skip = np.zeros(len(rows), dtype=bool)
    if regions:
        skip = (intersection(rows[:, :4], np.array(regions)) >= .5 * area[:, None]).any(axis=1)
    hits = {}
    for cls in CLASSES:
        ids = np.flatnonzero(rows[:, 5] == cls)
        if not len(ids) or not targets[cls]:
            continue
        boxes = np.array(targets[cls][::-1], dtype=float)
        inter = intersection(rows[ids, :4], boxes)
        union = area[ids, None] + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - inter
        overlap = inter/union
        # Processing only candidates at or above the IoU gate leaves unmatched rows unchanged.
        for ix in np.flatnonzero((overlap >= .5).any(axis=1)):
            best = overlap[ix].argmax()
            if overlap[ix, best] >= .5:
                hits[ids[ix]] = 2 if band(boxes[best]) == 'small' else 1
                overlap[:, best] = 0
    for index, row in enumerate(rows):
        if index in hits or not skip[index]:
            yield float(row[4]), hits.get(index, 0), int(row[5])


def threshold(scenes, budget):
    """The score of the final admitted group. Never break ties to improve FPPI."""
    limit = sum(s.images for s in scenes) * budget
    fp_scores = sorted((score for s in scenes for score, hit in s.events if not hit), reverse=True)
    if len(fp_scores) <= limit:
        return .001
    stop = fp_scores[limit]
    return min((score for s in scenes for score, _ in s.events if score > stop), default=None)


def guarded_threshold(scenes, budget):
    """Sensitivity study. Bound FPPI in at least 90% of grouped calibration resamples."""
    n = len(scenes)
    if not n or any(s.images < 1 for s in scenes):
        raise ValueError('Expected nonempty calibration series')
    picks = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=GUARD_DRAWS)
    limits = np.array([s.images*budget for s in scenes])
    errors = [np.sort([score for score, hit in s.events if not hit]) for s in scenes]
    candidates = np.unique([.001] + [score for s in scenes for score, _ in s.events])
    # Integer excess FP - budget * images accounts for unequal sequence lengths.
    # Increasing the cutoff cannot increase any resampled FP count.
    lo, hi = 0, len(candidates)
    while lo < hi:
        mid = (lo+hi)//2
        counts = np.array([len(e)-e.searchsorted(candidates[mid]) for e in errors])
        excess = counts - limits
        if excess.sum() <= 0 and np.count_nonzero(picks @ excess <= 0) >= GUARD_REQUIRED:
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo]) if lo < len(candidates) else None


def counts(scene, cutoff):
    accepted = Counter(hit for score, hit in scene.events if cutoff is not None and score >= cutoff)
    return [scene.images, scene.gt, scene.small, accepted[1] + accepted[2], accepted[2], accepted[0]]


def metrics(matrix, budget):
    images, gt, small, tp, small_tp, fp = map(int, matrix.sum(axis=0))
    if not images:
        raise ValueError('Empty split')
    return dict(images=images, gt=gt, small_gt=small, tp=tp, small_tp=small_tp, fp=fp, fn=gt-tp,
                recall=tp/gt if gt else None, small_recall=small_tp/small if small else None,
                precision=tp/(tp+fp) if tp+fp else None, fppi=fp/images,
                within_budget=fp <= images*budget)


def score(scenes, budget):
    """Freeze threshold before reading the control scenes for measurement."""
    cal = [s for key, s in sorted(scenes.items()) if calibration(key)]
    check = [s for key, s in sorted(scenes.items()) if not calibration(key)]
    if not cal or not check:
        raise ValueError('Need both a calibration and a control split')
    cutoff = threshold(cal, budget)
    fit = np.array([counts(s, cutoff) for s in cal])
    test = np.array([counts(s, cutoff) for s in check])
    # FROC is diagnostic only. Never reuse its thresholds for the fixed-threshold results.
    descriptive = threshold(check, budget)
    equal_budget = np.array([counts(s, descriptive) for s in check])
    row = dict(threshold=cutoff, calibration=metrics(fit, budget), control=metrics(test, budget),
               descriptive_control_froc=metrics(equal_budget, budget))
    if budget == 5:
        stricter = guarded_threshold(cal, budget)
        row['guarded'] = dict(threshold=stricter,
                              calibration=metrics(np.array([counts(s, stricter) for s in cal]), budget),
                              control=metrics(np.array([counts(s, stricter) for s in check]), budget))
    return row, test


def paired(matrix, baseline):
    if not np.array_equal(matrix[:, :3], baseline[:, :3]):
        raise ValueError('Unpaired scene denominators')
    n = len(matrix)
    samples = np.random.default_rng(SEED).integers(0, n, size=(REPLICATES, n))
    gt = matrix[:, 1][samples].sum(axis=1)
    diff = matrix[:, 3] - baseline[:, 3]
    valid = gt > 0
    if not valid.any():
        raise ValueError('No control annotations')
    delta = diff[samples].sum(axis=1)[valid]/gt[valid]
    return dict(recall_delta=float(diff.sum()/matrix[:, 1].sum()),
                percentile_95=np.quantile(delta, [.025, .975]).tolist(), valid_draws=int(valid.sum()))


def crosscheck(scenes, budget=5):
    """Post-hoc sensitivity only. Each prefix is tested once and fitted in the other four folds."""
    folds = {}
    totals, guarded = [], []
    for i in range(5):
        train = [scenes[k] for k in sorted(scenes) if fold(k) != i]
        test = [scenes[k] for k in sorted(scenes) if fold(k) == i]
        if not train or not test:
            raise ValueError('Expected all five prefix groups')
        cutoff = threshold(train, budget)
        matrix = np.array([counts(s, cutoff) for s in test])
        stricter = guarded_threshold(train, budget)
        guard_matrix = np.array([counts(s, stricter) for s in test])
        folds[i] = dict(threshold=cutoff, control=metrics(matrix, budget),
                        guarded=dict(threshold=stricter, control=metrics(guard_matrix, budget)))
        totals.append(matrix)
        guarded.append(guard_matrix)
    return dict(budget=budget, folds=folds, pooled=metrics(np.concatenate(totals), budget),
                guarded_pooled=metrics(np.concatenate(guarded), budget))


def read_truth(dataset):
    digest = hashlib.sha256()
    truth = {}
    paths = sorted((dataset/'images').glob('*.jpg'))
    if len(paths) != 548 or {p.stem for p in paths} != {p.stem for p in (dataset/'annotations').glob('*.txt')}:
        raise ValueError('Need all 548 DET-val pairs')
    for path in paths:
        ann = (dataset/'annotations'/path.with_suffix('.txt').name).read_bytes()
        digest.update(path.name.encode()+ann+path.read_bytes())
        targets, regions = {k: [] for k in CLASSES}, []
        for box, cls in map(labels, ann.decode().splitlines()):
            if cls in targets:
                targets[cls].append(box)
            elif cls is None:
                regions.append(box)
        truth[path.name] = targets, regions
    return truth, digest.hexdigest()


def replay(truth, root, report):
    scenes = {}
    digest = hashlib.sha256()
    gt, tp, fp = Counter(), Counter(), Counter()
    with (root/'predictions.jsonl').open('rb') as stream:
        for expected, (targets, regions) in truth.items():
            raw = stream.readline()
            digest.update(raw)
            name, predictions = json.loads(raw)
            if name != expected or len(predictions) > report['max_det']:
                raise ValueError(f'Misaligned or oversized predictions for {expected}')
            scene = scenes.setdefault(prefix(name), Scene())
            scene.images += 1
            for cls, boxes in targets.items():
                gt[cls] += len(boxes)
                scene.gt += len(boxes)
                scene.small += sum(band(box) == 'small' for box in boxes)
            for confidence, hit, cls in classify(targets, regions, predictions):
                scene.events.append((confidence, hit))
                if confidence >= .30:
                    (tp if hit else fp)[cls] += 1
        if stream.readline():
            raise ValueError('Trailing predictions')
    for cls, label in CLASSES.items():
        original = report['per_class'][label]
        if (tp[cls], fp[cls], gt[cls]-tp[cls]) != tuple(original[k] for k in ('tp', 'fp', 'fn')):
            raise ValueError(f'Could not reproduce counts at .30 for {label} in {root}')
    return scenes, digest.hexdigest()


def verify(name, report, baseline, digest):
    nms_free = name == '26n_free'
    if (report['images'] != 548 or report['data_sha256'] != digest
            or report['runtime'] != baseline['runtime'] or report['confidence'] != .30
            or report['ap_floor'] != .001 or report['nms_iou'] != (None if nms_free else .7)
            or report['max_det'] != 500):
        raise ValueError(f'Inconsistent inputs or runtime in {name}')
    size = int(name) if name.isdigit() else 960
    if report['imgsz'] != size or bool(report.get('slicing')) != (name == 'slices_960'):
        raise ValueError(f'Inconsistent scale or slicing in {name}')
    if name == 'slices_960' and report['slicing'] != dict(
            grid=[2, 2], min_overlap=.2, full_frame=True, merge='class-wise NMS', iou=.7, max_det=500):
        raise ValueError('Unexpected slice or merge protocol')
    variant = '26n' if nms_free else name
    if variant in MODELS:
        if ((report['revision'], report['weights_sha256']) != MODELS[variant]
                or report['model'] != variant or report['end2end'] != nms_free):
            raise ValueError(f'Wrong pinned model in {name}')
    elif report['weights_sha256'] != baseline['weights_sha256']:
        raise ValueError(f'Inconsistent weights for {name}')


def compare(dataset, roots):
    truth, digest = read_truth(dataset)
    keys = sorted(set(map(prefix, truth)))
    reference = json.loads((roots[REFERENCE]/'report.json').read_text())
    result = dict(data_sha256=digest, calibration_prefixes=[k for k in keys if calibration(k)],
                  control_prefixes=[k for k in keys if not calibration(k)],
                  primary_budget_fppi=5, iou=.5, positive_rule='score >= threshold; null means reject all',
                  guarded_fit=dict(draws=GUARD_DRAWS, required_within_budget=GUARD_REQUIRED,
                                   seed=SEED, unit='calibration prefix'),
                  bootstrap=dict(unit='control prefix', seed=SEED, draws=REPLICATES, reference=REFERENCE,
                                 conditional_on_fixed_thresholds=True), runs={})
    reference_counts = {}
    for name in [REFERENCE, *(key for key in roots if key != REFERENCE)]:
        root = roots[name]
        report = json.loads((root/'report.json').read_text())
        verify(name, report, reference, digest)
        scenes, predictions_digest = replay(truth, root, report)
        row = dict(predictions_sha256=predictions_digest, weights_sha256=report['weights_sha256'],
                   map50=report['map50'], map50_95=report['map50_95'], budgets={},
                   sensitivity_5fold=crosscheck(scenes))
        if name in MODELS or name == '26n_free':
            row['model_report'] = report
        if name == '11n':
            original = result['runs'][REFERENCE]
            row['baseline_check'] = dict(
                equal_predictions_sha256=predictions_digest == original['predictions_sha256'],
                delta_map50=report['map50'] - original['map50'],
                delta_map50_95=report['map50_95'] - original['map50_95'],
                equal_counts_at_030=all(report['per_class'][c][k] == reference['per_class'][c][k]
                                        for c in CLASSES.values() for k in ('tp', 'fp', 'fn')),
            )
        for budget in BUDGETS:
            scores, matrix = score(scenes, budget)
            if name == REFERENCE:
                reference_counts[budget] = matrix
            else:
                scores['paired_vs_960'] = paired(matrix, reference_counts[budget])
            if budget == 5:
                scores['control_by_prefix'] = dict(zip(result['control_prefixes'], matrix.tolist(), strict=True))
            row['budgets'][budget] = scores
        result['runs'][name] = row
        print(name, row['budgets'][5]['control'], flush=True)
    result['control_by_prefix_columns'] = ['images', 'gt', 'small_gt', 'tp', 'small_tp', 'fp']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    parser.add_argument('--root', type=Path, default=Path('runs/detection_study'))
    parser.add_argument('--slices', type=Path, default=Path('runs/detection_slices_960'))
    parser.add_argument('--models', type=Path, help='Include all pinned variants from scripts.det_models')
    parser.add_argument('--nms-free', type=Path, help='Also include the separate 26n one-to-one run')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roots = {size: args.root/size for size in ('640', '960', '1280')}
    roots['slices_960'] = args.slices
    if args.models:
        roots.update({variant: args.models/variant/'960' for variant in MODELS})
    if args.nms_free:
        if not args.models:
            parser.error('--nms-free requires --models for the matching 26n baseline')
        roots['26n_free'] = args.nms_free
    result = compare(args.data, roots)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
