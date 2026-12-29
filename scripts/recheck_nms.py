"""Apply a second class-wise NMS pass to capped DET-val predictions, without retraining."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.evaluate_detection import CLASSES, evaluate, labels
from scripts.compare_detection import PROTOCOL, band, matched


def suppress(rows, threshold=.5):
    import torch
    from torchvision.ops import batched_nms
    if not rows:
        return []
    boxes = torch.tensor(rows, dtype=torch.float32)
    indices = batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5].long(), threshold)
    return [rows[i] for i in indices.tolist()]


def replay(root, data):
    report = json.loads((root / 'report.json').read_text())
    if report['nms_iou'] != .7 or report['confidence'] != .30:
        raise ValueError('Expected the original 0.70 NMS, 0.30 counting protocol')
    rows = []
    digest = hashlib.sha256()
    small = recovered = 0
    files = sorted((data / 'images').glob('*.jpg'))
    with (root / 'predictions.jsonl').open() as predictions:
        for path, line in zip(files, predictions, strict=True):
            name, boxes = json.loads(line)
            if name != path.name:
                raise ValueError('Mismatched image order')
            gt, ignored = {k: [] for k in CLASSES}, []
            annotation = (data / 'annotations' / (path.stem + '.txt')).read_bytes()
            digest.update(path.name.encode() + annotation + path.read_bytes())
            truth = []
            for box, cls in map(labels, annotation.decode().splitlines()):
                if cls in gt:
                    gt[cls].append(box)
                    truth.append((box, cls))
                elif cls is None:
                    ignored.append(box)
            filtered = suppress(boxes)
            ids = {i for i, (box, _) in enumerate(truth) if band(box) == 'small'}
            small += len(ids)
            recovered += len(ids & matched(truth, filtered, .30))
            rows.append((gt, ignored, filtered))
    if len(rows) != report['images'] or digest.hexdigest() != report['data_sha256']:
        raise ValueError('Input data changed')
    stats = {name: evaluate(rows, k) for k, name in CLASSES.items()}
    return dict(imgsz=report['imgsz'], slicing=report.get('slicing'), per_class=stats,
                small_objects=small, small_tp=recovered, small_recall=recovered/small,
                **{'m'+k: float(np.mean([v[k] for v in stats.values()])) for k in ('ap50','ap50_95')},
                **{k: sum(v[k] for v in stats.values()) for k in ('tp','fp','fn')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    parser.add_argument('--full', type=Path, required=True)
    parser.add_argument('--slices', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    full, sliced = [json.loads((root/'report.json').read_text()) for root in (args.full,args.slices)]
    if full.get('slicing') or not sliced.get('slicing') or any(full[k] != sliced[k] for k in PROTOCOL):
        raise ValueError('Incompatible inputs')
    result = dict(protocol={k: full[k] for k in PROTOCOL}, second_nms=.5,
                  full=replay(args.full, args.data), slices=replay(args.slices, args.data))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
