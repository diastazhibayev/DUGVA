"""Pair detections to individual annotations across three whole-image resolutions."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

from detection_lab.core import iou
from scripts.evaluate_detection import CLASSES, labels

SIZES = (640, 960, 1280)
PROTOCOL = ('images', 'weights_sha256', 'data_sha256', 'confidence', 'ap_floor', 'nms_iou', 'max_det')
BANDS = ('small', 'medium', 'large')


def matched(truth, predictions, confidence):
    """Identify true positives using the same IoU, order and tie rule as evaluate()."""
    used = set()
    for pred in sorted(predictions, key=lambda p: -p[4]):
        if pred[4] < confidence:
            break
        score, index = max(((iou(pred[:4], box), j)
                            for j, (box, cls) in enumerate(truth)
                            if cls == pred[5] and j not in used), default=(0, -1))
        if score >= .5:
            used.add(index)
    return used


def band(box):
    x, y, r, b = box
    area = (r-x)*(b-y)
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def compare(reports, original):
    baseline = reports[640]
    for size in SIZES:
        row = reports[size]
        if (row.get('slicing') or row['imgsz'] != size or row['runtime'] != baseline['runtime']
                or any(row[k] != original[k] for k in PROTOCOL)):
            raise ValueError(f'Incompatible protocol, runtime or input for {size}')
    if original['imgsz'] != 640:
        raise ValueError('Expected a 640 reference')
    return dict(
        identical_counts=all(baseline['per_class'][c][key] == original['per_class'][c][key]
                             for c in original['per_class'] for key in ('tp', 'fp', 'fn', 'ignored')),
        difference={key: baseline[key] - original[key] for key in ('map50', 'map50_95')},
    )


def breakdown(data, logs, reports):
    digest = hashlib.sha256()
    truth = {key: set() for key in BANDS}
    hits = {s: set() for s in logs}
    classes = {name: set() for name in CLASSES.values()}
    files = sorted((data/'images').glob('*.jpg'))
    for i, path in enumerate(files):
        annotation = (data/'annotations'/path.with_suffix('.txt').name).read_bytes()
        digest.update(path.name.encode()+annotation+path.read_bytes())
        targets = [(b, c) for b, c in map(labels, annotation.decode().splitlines()) if c in CLASSES]
        for j, (box, cls) in enumerate(targets):
            truth[band(box)].add((i, j))
            classes[CLASSES[cls]].add((i, j))
        for size, stream in logs.items():
            record = next(stream, None)
            if record is None:
                raise ValueError(f'Missing {path.name} at size {size}')
            name, predictions = json.loads(record)
            if name != path.name:
                raise ValueError(f'Expected {path.name} at size {size}, got {name}')
            indices = matched(targets, predictions, reports[size]['confidence'])
            hits[size].update((i, j) for j in indices)
    for size, stream in logs.items():
        rep = reports[size]
        if (next(stream, None) is not None or len(files) != rep['images']
                or digest.hexdigest() != rep['data_sha256']):
            raise ValueError(f'Data or record count mismatch at {size}')
        for cls, ids in classes.items():
            row = rep['per_class'][cls]
            if len(ids & hits[size]) != row['tp'] or len(ids - hits[size]) != row['fn']:
                raise ValueError(f'Inconsistent counts for {cls} at {size}')
    result = {}
    for group, ids in dict(truth, all=set.union(*truth.values())).items():
        result[group] = {
            'gt': len(ids),
            'tp': {s: len(ids & hits[s]) for s in hits},
            'recall': {s: len(ids & hits[s])/len(ids) if ids else None for s in hits},
            'paired': {f'{a}_to_{b}': dict(gained=len((ids & hits[b])-hits[a]),
                                          lost=len((ids & hits[a])-hits[b]))
                       for a, b in combinations(hits, 2)},
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('docs/results/det.json'))
    parser.add_argument('--data', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slices', type=Path, help='Optional matching sliced run')
    args = parser.parse_args()
    reports = {s: json.loads((args.root/str(s)/'report.json').read_text()) for s in SIZES}
    checks = compare(reports, json.loads(args.reference.read_text()))
    with ExitStack() as stack:
        logs = {s: stack.enter_context((args.root/str(s)/'predictions.jsonl').open()) for s in SIZES}
        if args.slices:
            report = json.loads((args.slices/'report.json').read_text())
            base = reports[report['imgsz']]
            if (not report.get('slicing') or report['runtime'] != base['runtime']
                    or any(report[k] != base[k] for k in PROTOCOL)):
                raise ValueError('Incompatible sliced run')
            label = f"slices_{report['imgsz']}"
            reports[label] = report
            logs[label] = stack.enter_context((args.slices/'predictions.jsonl').open())
        result = breakdown(args.data, logs, reports)
    out = dict(reference_640_check=checks, runs=reports, by_original_area_px2=result)
    with args.output.open('x') as stream:
        json.dump(out, stream, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
