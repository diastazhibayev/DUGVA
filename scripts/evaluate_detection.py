"""Vehicle-only VisDrone DET validation. Project metrics, not official leaderboard AP."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from detection_lab.core import iou, check_box

CLASSES = {3: 'car', 4: 'van', 5: 'truck', 8: 'bus'}


def peak_rss_mib():
    """High-water mark of this process, including model and in-memory predictions."""
    if sys.platform not in ('linux', 'darwin'):
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 2 if sys.platform == 'darwin' else 1024)


def latency(samples):
    """Time in predict(), excluding the first call, which initializes the backend."""
    warm = samples[1:]
    return dict(warmup_s=samples[0], timed_images=len(warm),
                mean_ms=float(np.mean(warm)*1000) if warm else None,
                p50_ms=float(np.percentile(warm, 50)*1000) if warm else None,
                p95_ms=float(np.percentile(warm, 95)*1000) if warm else None,
                images_per_s=len(warm)/sum(warm) if sum(warm) else None)


def labels(line):
    x, y, w, h, valid, category = map(int, line.split(',')[:6])
    box = [x, y, x+w, y+h]
    check_box(box)
    return box, category-1 if valid and category not in (0, 11) else None


def ignored(box, regions):
    x, y, r, b = box
    return any(max(0, min(r, u)-max(x, a))*max(0, min(b, v)-max(y, c))
               >= .5*(r-x)*(b-y) for a, c, u, v in regions)


def evaluate(rows, cls):
    total = sum(len(gt[cls]) for gt, _, _ in rows)
    ranked = sorted(((p[4], i, p[:4]) for i, (_, _, preds) in enumerate(rows)
                     for p in preds if p[5] == cls), key=lambda x: -x[0])
    overlaps = [(s, i, [iou(box, g) for g in rows[i][0][cls]], ignored(box, rows[i][1]))
                for s, i, box in ranked]
    aps = []
    result = {}
    for level in range(50, 100, 5):
        used = set()
        hits = []
        scores = []
        for score, i, values, skip in overlaps:
            best, j = max(((v, j) for j, v in enumerate(values) if (i, j) not in used),
                          default=(0, -1))
            hit = best >= level/100
            if hit:
                used.add((i, j))
            elif skip:
                continue
            hits.append(hit)
            scores.append(score)
        if level == 50:
            n = sum(s >= .30 for s in scores)
            tp = sum(hits[:n])
            result.update(tp=tp, fp=n-tp, fn=total-tp, precision=tp/n if n else None,
                          recall=tp/total if total else None, ignored=len(ranked)-len(hits))
        if total:
            cum = np.cumsum(hits)
            precision = cum / np.arange(1, len(cum)+1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            idx = np.searchsorted(cum/total, np.arange(101)/100)
            aps.append(float(np.append(envelope, 0)[idx].mean()))
    return dict(result, ap50=aps[0] if aps else None,
                ap50_95=sum(aps)/len(aps) if aps else None)


def model_for(weights):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    model = YOLO(str(weights))
    if any(model.names.get(i) != name for i, name in CLASSES.items()):
        raise ValueError('Expected VisDrone class indices')
    return model


def windows(width, height):
    """Full frame and 2x2 grid. Overlap is 20% of the tile, rounded up."""
    yield 0, 0, width, height
    w, h = (5*width+8)//9, (5*height+8)//9
    for y in (0, height-h):
        for x in (0, width-w):
            yield x, y, x+w, y+h


def predict_slices(model, image, imgsz):
    """SAHI-style full + slice inference, class-wise NMS in original pixels."""
    import torch
    from torchvision.ops import batched_nms
    outputs = []
    for x, y, right, bottom in windows(image.shape[1], image.shape[0]):
        result = model.predict(image[y:bottom, x:right], conf=.001, iou=.7, imgsz=imgsz,
                               max_det=500, classes=list(CLASSES), device='cpu', verbose=False)[0]
        boxes = result.boxes.data.clone()
        boxes[:, [0, 2]] += x
        boxes[:, [1, 3]] += y
        outputs.append(boxes)
    combined = torch.cat(outputs)
    keep = batched_nms(combined[:, :4], combined[:, 4], combined[:, 5].long(), .7)
    return combined[keep[:500]].tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640, choices=(640, 960, 1280))
    parser.add_argument('--slices', action='store_true', help='Full frame plus four overlapping crops')
    args = parser.parse_args()
    files = sorted((args.data/'images').glob('*.jpg'))
    if not files or {p.stem for p in files} != {p.stem for p in (args.data/'annotations').glob('*.txt')}:
        raise ValueError('Expected matching images and labels')
    args.output.mkdir(parents=True)
    import torch
    import ultralytics
    from ultralytics.utils import torch_utils
    # select_device('cpu') resets torch's thread count during first predict().
    torch_utils.NUM_THREADS = 2
    cv2.setNumThreads(1)
    torch.set_num_interop_threads(1)
    model = model_for(args.model)
    print(f'VisDrone DET, {args.imgsz}, {len(files)} images', flush=True)
    rows = []
    elapsed = []
    digest = hashlib.sha256()
    with (args.output/'predictions.jsonl').open('w') as log:
        for path in files:
            gt = {k: [] for k in CLASSES}
            regions = []
            annotation = (args.data/'annotations'/path.with_suffix('.txt').name).read_bytes()
            data = path.read_bytes()
            digest.update(path.name.encode()+annotation+data)
            for line in annotation.decode().splitlines():
                box, cls = labels(line)
                if cls is None:
                    regions.append(box)
                elif cls in gt:
                    gt[cls].append(box)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(path)
            start = time.perf_counter()
            if args.slices:
                preds = predict_slices(model, image, args.imgsz)
            else:
                preds = model.predict(image, conf=.001, iou=.7, imgsz=args.imgsz, max_det=500,
                                      classes=list(CLASSES), device='cpu', verbose=False)[0].boxes.data.tolist()
            elapsed.append(time.perf_counter()-start)
            rows.append((gt, regions, preds))
            log.write(json.dumps([path.name, preds])+'\n')
            if len(rows) % 100 == 0:
                print(len(rows), 'images', round(sum(elapsed), 1), 's', flush=True)
    rss = peak_rss_mib()
    (args.output/'predict_times_s.json').write_text(json.dumps(elapsed))
    metrics = {name: evaluate(rows, k) for k, name in CLASSES.items()}
    valid = [m for m in metrics.values() if m['ap50'] is not None]
    report = dict(images=len(rows), per_class=metrics, data_sha256=digest.hexdigest(),
                  weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  mean_seconds_including_warmup=sum(elapsed)/len(rows),
                  predict=latency(elapsed), peak_rss_mib_before_scoring=rss,
                  runtime=dict(python=platform.python_version(), platform=platform.platform(),
                               torch=torch.__version__, ultralytics=ultralytics.__version__,
                               opencv=cv2.__version__, numpy=np.__version__, device='cpu',
                               threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                               opencv_threads=cv2.getNumThreads()),
                  confidence=.30, ap_floor=.001, nms_iou=.7, imgsz=args.imgsz, max_det=500,
                  **{'m'+k: sum(m[k] for m in valid)/len(valid) if valid else None
                     for k in ('ap50', 'ap50_95')})
    if args.slices:
        report['slicing'] = dict(grid=[2, 2], min_overlap=.2, full_frame=True,
                                 merge='class-wise NMS', iou=.7, max_det=500)
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == '__main__':
    main()
