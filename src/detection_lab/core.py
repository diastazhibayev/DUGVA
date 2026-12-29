"""Dataset loading, detector adapters and fixed-threshold evaluation."""
import hashlib
import importlib
import json
import math
import re
import time
from pathlib import Path

import cv2


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', str(path))]


def frames(source):
    """Yield (unique key, BGR image). JSON manifests preserve explicit order."""
    source = Path(source)
    if source.suffix.lower() == '.json':
        manifest = json.loads(source.read_text(encoding='utf-8'))
        entries = manifest['frames']
        keys = [entry['file'] for entry in entries]
        if len(set(keys)) != len(keys):
            raise ValueError('Manifest frame filenames must be unique')
        for entry in entries:
            path = source.parent / entry['file']
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot decode image: {path}')
            yield entry['file'], image
    elif source.is_dir() or source.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
        paths = sorted((p for p in source.rglob('*') if p.suffix.lower() in
                        ('.png', '.jpg', '.jpeg', '.bmp', '.webp')), key=natural_key) if source.is_dir() else [source]
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot decode image: {path}')
            yield path.relative_to(source).as_posix() if source.is_dir() else path.name, image
    else:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError(f'Cannot open input: {source}')
        try:
            index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                yield f'{index:06d}', image
                index += 1
        finally:
            capture.release()


def ultralytics_factory(config):
    """Built-in adapter. Other architectures use a module:function factory."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(config.get('cpu_threads', 2))
    model = YOLO(config['weights'])

    class Detector:
        def predict(self, image):
            result = model.predict(image, conf=config['confidence'],
                                   imgsz=config.get('image_size', 640),
                                   device=config.get('device', 'cpu'), verbose=False)[0]
            return [{'bbox': box.xyxy[0].cpu().tolist(),
                     'score': float(box.conf[0]), 'class_id': int(box.cls[0])}
                    for box in result.boxes]
    return Detector()


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0


def check_box(box):
    if len(box) != 4 or not all(math.isfinite(float(x)) for x in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f'Invalid xyxy box: {box}')


def match(predictions, truth, threshold):
    """Confidence-ordered, class-aware one-to-one matching at a fixed IoU."""
    available = set(range(len(truth)))
    matched = set()
    for pred in sorted(predictions, key=lambda p: p['score'], reverse=True):
        candidates = [(iou(pred['bbox'], truth[j]['bbox']), j) for j in available
                      if pred['class_id'] == truth[j]['class_id']]
        if candidates:
            overlap, j = max(candidates)
            if overlap >= threshold:
                available.remove(j)
                matched.add(j)
    return matched


def run(config, output, detector=None):
    output = Path(output)
    if not 0 < config.get('match_iou', .5) <= 1 or not 0 <= config['confidence'] <= 1:
        raise ValueError('Invalid confidence or IoU threshold')
    annotations = None
    if config.get('annotations'):
        annotations = json.loads(Path(config['annotations']).read_text(encoding='utf-8'))
        for objects in annotations.values():
            for obj in objects:
                check_box(obj['bbox'])
                if not isinstance(obj['class_id'], int):
                    raise ValueError('Annotation class_id must be an integer')
    if detector is None:
        module, factory = config.get('backend', 'detection_lab.core:ultralytics_factory').split(':')
        detector = getattr(importlib.import_module(module), factory)(config)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'preview').mkdir()
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    classes = config.get('classes')
    tp = fp = fn = annotated_count = detected_frames = count = longest_empty = empty = 0
    target_runs, target_max = {}, {}
    all_targets_identified = True
    latencies = []
    digest = hashlib.sha256()
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as log:
        for index, (key, image) in enumerate(frames(config['source'])):
            digest.update(key.encode()); digest.update(str(image.shape).encode()); digest.update(image.tobytes())
            start = time.perf_counter()
            predictions = detector.predict(image)
            latencies.append(time.perf_counter() - start)
            selected = []
            for pred in predictions:
                check_box(pred['bbox'])
                if not isinstance(pred['class_id'], int) or not math.isfinite(pred['score']) or not 0 <= pred['score'] <= 1:
                    raise ValueError('Invalid detector score or class_id')
                if pred['score'] >= config['confidence'] and (classes is None or pred['class_id'] in classes):
                    selected.append(pred)
            count += 1
            detected_frames += bool(selected)
            empty = 0 if selected else empty + 1
            longest_empty = max(longest_empty, empty)
            row = {'frame': key, 'detections': selected}
            if annotations is not None and key in annotations:
                truth = [obj for obj in annotations[key] if classes is None or obj['class_id'] in classes]
                hits = match(selected, truth, config.get('match_iou', .5))
                tp += len(hits); fp += len(selected) - len(hits); fn += len(truth) - len(hits)
                annotated_count += 1
                row.update(tp=len(hits), fp=len(selected)-len(hits), fn=len(truth)-len(hits))
                active = set()
                for j, obj in enumerate(truth):
                    if 'target_id' not in obj:
                        all_targets_identified = False
                    if 'target_id' in obj:
                        ident = str(obj['target_id'])
                        if ident in active:
                            raise ValueError('Duplicate target_id within a frame')
                        active.add(ident)
                        target_runs[ident] = 0 if j in hits else target_runs.get(ident, 0) + 1
                        target_max[ident] = max(target_max.get(ident, 0), target_runs[ident])
                target_runs = {k: v for k, v in target_runs.items() if k in active}
            else:
                target_runs.clear()  # Unknown annotation breaks continuity.
            log.write(json.dumps(row, allow_nan=False) + '\n')
            if index % config.get('preview_every', 30) == 0:
                canvas = image.copy()
                for pred in selected:
                    x1, y1, x2, y2 = map(int, pred['bbox'])
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(canvas, f"{pred['class_id']} {pred['score']:.2f}", (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                if not cv2.imwrite(str(output / 'preview' / f'{index:06d}.jpg'), canvas):
                    raise OSError('Could not save preview')
    if not count:
        raise ValueError('Dataset has no decodable frames')
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    gate = 'not_evaluated'
    if annotated_count == count and recall is not None and precision is not None:
        gate = 'pass' if precision >= config.get('min_precision', .9) and recall >= config.get('min_recall', .9) else 'fail'
    elif annotated_count == count and tp + fn > 0:
        gate = 'fail'  # No predictions on known positive examples.
    continuity = 'not_evaluated'
    if config.get('sequence') and annotated_count == count and all_targets_identified and target_max:
        continuity = 'pass' if max(target_max.values()) <= config.get('max_miss_frames', 2) else 'fail'
    report = {'frames': count, 'annotated_frames': annotated_count,
              'frames_with_detections': detected_frames, 'longest_empty_run_frames': longest_empty,
              'precision': precision if annotated_count else None, 'recall': recall if annotated_count else None,
              'tp': tp, 'fp': fp, 'fn': fn, 'quality_gate': gate,
              'continuity_gate': continuity,
              'target_longest_miss_frames': target_max if config.get('sequence', False) else None,
              'mean_inference_seconds_including_warmup': sum(latencies)/count,
              'decoded_dataset_sha256': digest.hexdigest(),
              'notes': 'Fixed-threshold metrics, not mAP. Empty frames are not proven misses without labels. Target gaps require ordered sequence and visible-target annotations; no tracking/ID retention metric.'}
    for field in ('weights', 'annotations'):
        path = Path(config.get(field, ''))
        if path.is_file():
            report[field + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
