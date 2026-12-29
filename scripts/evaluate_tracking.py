"""Paired BoT-SORT replay on complete VisDrone MOT sequences."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
import yaml

from scripts.evaluate_detection import CLASSES, ignored, labels, model_for, iou

PROFILE = Path(__file__).resolve().parents[1]/'src/uav_monitoring/configs/botsort_reid.yaml'


def annotations(text, count):
    gt, regions = defaultdict(dict), defaultdict(list)
    for line in text.splitlines():
        frame, ident, rest = line.split(',', 2)
        t, key = int(frame), int(ident)
        if not 1 <= t <= count:
            raise ValueError('Annotation outside sequence')
        box, category = labels(rest)
        if category is None:
            regions[t].append(box)
        elif category in CLASSES:
            if key < 0 or key in gt[t]:
                raise ValueError('Missing or duplicate vehicle ID')
            gt[t][key] = box
    if not text.strip():
        raise ValueError('Missing sequence annotations')
    return gt, regions


def continuity(data, *, observation_log=None):
    """Prefer previous-frame associations. Empty frames also break continuity."""
    from scipy.optimize import linear_sum_assignment
    previous, last, missed = {}, {}, {}
    switches = fragments = longest = tp = 0
    gap = None
    for t, (gt, ids, similarity) in enumerate(zip(
            data['gt_ids'], data['tracker_ids'], data['similarity_scores'], strict=True), 1):
        scores = similarity.copy()
        for i, key in enumerate(gt):
            if key in previous:
                scores[i, ids == previous[key]] += 1000
        scores[similarity < .5] = 0
        rows, cols = linear_sum_assignment(-scores)
        current = {gt[i]: ids[j] for i, j in zip(rows, cols) if scores[i, j] > 0}
        if observation_log is not None:
            observation_log.append({data['original_ids'][key]: key in current for key in gt})
        tp += len(current)
        for key, value in current.items():
            switches += int(key in last and last[key] != value)
            fragments += int(key in last and key not in previous)
        missed = {key: missed.get(key, 0)+1 for key in gt if key not in current}
        for key, length in missed.items():
            if length > longest:
                longest = length
                original = data['original_ids'][key]
                gap = dict(target_id=original if isinstance(original, str) else int(original),
                           first=t-length+1, last=t)
        last.update(current)
        previous = current
    return dict(IDSW=switches, Frag=fragments, longest_miss_frames=longest, longest_gap=gap,
                CLR_TP=tp, CLR_FN=data['num_gt_dets']-tp, CLR_FP=data['num_tracker_dets']-tp)


def metrics(truth, regions, frames, *, observation_log=None):
    from trackeval.metrics import HOTA, Identity
    data = dict(num_timesteps=len(frames), similarity_scores=[], gt_ids=[], tracker_ids=[])
    mappings = {'gt': {}, 'tracker': {}}
    for t, predictions in enumerate(frames, 1):
        targets = truth.get(t, {})
        tracks = {k: b for k, b in predictions.items()
                  if not ignored(b, regions.get(t, [])) or
                  any(iou(b, g) >= .5 for g in targets.values())}
        for name, boxes in [('gt', targets), ('tracker', tracks)]:
            ids = mappings[name]
            data[name+'_ids'].append(np.array([ids.setdefault(k, len(ids)) for k in boxes], dtype=int))
        data['similarity_scores'].append(np.array([[iou(g, b) for b in tracks.values()]
                                                  for g in targets.values()]).reshape(len(targets), len(tracks)))
    for name, ids in mappings.items():
        data['num_'+name+'_ids'] = len(ids)
        data['num_'+name+'_dets'] = sum(map(len, data[name+'_ids']))
    data['original_ids'] = list(mappings['gt'])
    if not data['num_gt_dets']:
        return dict(IDF1=None, HOTA=None, frames=len(frames), gt_boxes=0, gt_ids=0,
                    CLR_FP=data['num_tracker_dets'])
    config = {'PRINT_CONFIG': False, 'THRESHOLD': .5}
    hota = HOTA().eval_sequence(data)
    return dict(IDF1=float(Identity(config).eval_sequence(data)['IDF1']),
                **{k: float(hota[k].mean()) for k in ('HOTA', 'DetA', 'AssA')},
                **continuity(data, observation_log=observation_log),
                frames=len(frames), gt_boxes=data['num_gt_dets'], gt_ids=data['num_gt_ids'])


def diagnose_gap(gap, truth, paths, folder):
    """Check for a candidate before association. One box may cover multiple targets."""
    if not gap:
        return
    counts = dict(strong=0, weak_only=0, no_candidate=0)
    sizes = []
    with zipfile.ZipFile(folder/'detections.zip') as cache:
        for t in range(gap['first'], gap['last']+1):
            box = truth[t][gap['target_id']]
            sizes.append([box[2]-box[0], box[3]-box[1]])
            with cache.open('boxes/'+Path(paths[t-1]).stem) as f:
                raw = np.load(f, allow_pickle=False)
            best = max((row[4] for row in raw if iou(row[:4], box) >= .5), default=0)
            counts['strong' if best >= .30 else 'weak_only' if best else 'no_candidate'] += 1
    gap.update(candidate_counts=counts, median_wh_px=np.median(sizes, axis=0).tolist())


def cache_detections(model, archive, paths, folder, confidence=.30, imgsz=640):
    # Same Detect pre-hook as Ultralytics native model=auto ReID.
    def capture(module, inputs):
        model.predictor._feats = list(inputs[0])

    hook = model.model.model[-1].register_forward_pre_hook(capture)
    try:
        with zipfile.ZipFile(folder/'detections.zip', 'x') as cache:
            for path in paths:
                image = decode(archive, path)
                result = model.predict(image, classes=list(CLASSES), device='cpu', conf=confidence,
                                       imgsz=imgsz, iou=.7, max_det=300, verbose=False)[0]
                boxes = result.boxes.data.cpu().numpy()
                feats = result.feats.cpu().numpy() if len(boxes) else np.empty((0, 0))
                if len(feats) != len(boxes):
                    raise ValueError('Feature count mismatch')
                for name, arr in [('boxes', boxes), ('features', feats)]:
                    with cache.open(name+'/'+Path(path).stem, 'w') as f:
                        np.save(f, arr, allow_pickle=False)
    finally:
        hook.remove()


def decode(archive, path):
    image = cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(path)
    return image


def replay(archive, paths, folder, profile, reid, floor=.30, *, update_ms=None):
    import torch
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    cls = {'botsort': BOTSORT, 'bytetrack': BYTETracker}[profile['tracker_type']]
    tracker = cls(SimpleNamespace(**(profile | dict(with_reid=reid, device='cpu'))))
    frames = []
    cv2.setRNGSeed(42)
    with zipfile.ZipFile(folder/'detections.zip') as cache:
        for path in paths:
            image = decode(archive, path)
            stem = Path(path).stem
            with cache.open('boxes/'+stem) as f:
                raw = np.load(f, allow_pickle=False)
                keep = raw[:, 4] >= floor
                boxes = Boxes(raw[keep], image.shape[:2])
            features = None
            if reid:
                with cache.open('features/'+stem) as f:
                    features = torch.from_numpy(np.load(f, allow_pickle=False)[keep])
            start = perf_counter_ns()
            tracks = tracker.update(boxes, image, feats=features)
            if update_ms is not None:
                update_ms.append((perf_counter_ns() - start) / 1e6)
            frame = {int(row[4]): row[:4].tolist() for row in tracks}
            if len(frame) != len(tracks):
                raise ValueError('Duplicate tracker ID')
            frames.append(frame)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--sequence', action='append', help='Exact sequence name, repeatable')
    parser.add_argument('--weak-association', action='store_true',
                        help='Compare 0.30 vs 0.10 continuation thresholds without ReID')
    args = parser.parse_args()
    if args.imgsz <= 0 or args.imgsz % 32:
        parser.error('imgsz must be a positive multiple of 32')
    profile = yaml.safe_load(PROFILE.read_text())
    variants = [('reid_off', False, .30), ('reid_on', True, .30)]
    if args.weak_association:
        profile = yaml.safe_load(PROFILE.with_name('botsort_motion.yaml').read_text())
        variants = [('strict', False, .30), ('weak', False, .10)]
    model = model_for(args.model)
    cv2.setNumThreads(2)
    with args.archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    confidence = min(v[2] for v in variants)
    report = dict(archive_sha256=digest, profile=profile, confidence=confidence, imgsz=args.imgsz, nms_iou=.7,
                  variants={k: dict(with_reid=r, floor=f) for k, r, f in variants},
                  weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), sequences={})
    with zipfile.ZipFile(args.archive) as archive:
        files = archive.namelist()
        labels_list = sorted(p for p in files if '/annotations/' in '/'+p and p.endswith('.txt'))
        report['available_sequences'] = len(labels_list)
        if args.sequence:
            labels_list = [p for p in labels_list if Path(p).stem in args.sequence]
            if {Path(p).stem for p in labels_list} != set(args.sequence):
                raise ValueError('Requested sequence missing')
        if not labels_list:
            raise ValueError('Check MOT archive and selection')
        args.output.mkdir(parents=True)
        for annotation in labels_list:
            name = Path(annotation).stem
            paths = sorted(p for p in files if '/sequences/'+name+'/' in '/'+p and p.endswith('.jpg'))
            if [int(Path(p).stem) for p in paths] != list(range(1, len(paths)+1)):
                raise ValueError('Missing or unordered frames')
            truth, regions = annotations(archive.read(annotation).decode('utf-8-sig'), len(paths))
            folder = args.output/name
            folder.mkdir()
            print(name, len(paths), flush=True)
            cache_detections(model, archive, paths, folder, confidence, args.imgsz)
            result = {}
            for key, reid, floor in variants:
                predictions = replay(archive, paths, folder, profile, reid, floor)
                (folder/(key+'.json')).write_text(json.dumps(predictions))
                result[key] = metrics(truth, regions, predictions)
                diagnose_gap(result[key].get('longest_gap'), truth, paths, folder)
            report['sequences'][name] = result
            print(result, flush=True)
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
