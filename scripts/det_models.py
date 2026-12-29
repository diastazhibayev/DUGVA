"""Evaluate pinned VisDrone safetensors with a locally constructed Ultralytics model."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.evaluate_detection import CLASSES, evaluate, labels, latency, peak_rss_mib

# Repository suffix -> (commit, SHA256 of model.safetensors). Never load remote .pt or code.
MODELS = {
    '11n': ('4d47c31106ea03ce7a7d6028338e1783d2635a19',
            '625d0d5521024e936171b12e83b47b39ee219269d26c38dea455dda87c83311a'),
    '11s': ('caacc7b8abfa9ef4e286686647348f90169c2944',
            '0bb8bb215205ef93ecc789f8398190691326a6e4a552d5731da07c6bc61a7ec8'),
    '11m': ('f461b87a3111f1ded7915b8326be68a503532891',
            'd462a9c964f8ef30f97b83f8284c45e96dd52a2162e5006a288d7494f31e3ad0'),
    '26n': ('4f3b34fe04207e653393a45f668cd97f6fbf4d94',
            'ff380c6f84ffe3b5a52d9882b9525d4a6b9ad9d2ed27d2941ef848dfddce82ec'),
}
NAMES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle',
         'awning-tricycle', 'bus', 'motor', 'others')


def load_model(variant, path):
    from safetensors.torch import load
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != MODELS[variant][1]:
        raise ValueError(f'Wrong weights for {variant}')
    cfg = f'yolo{variant}.yaml'
    # The hub publishes a dense FP16 state dict, without a serialized model or class map.
    # Use the ordered VisDrone classes from the author's cards and the installed YAML.
    model = YOLO(cfg, task='detect', verbose=False)
    network = DetectionModel(cfg, nc=len(NAMES), verbose=False)
    network.load_state_dict(load(blob), strict=True)
    network.names = dict(enumerate(NAMES))
    network.args = model.model.args
    network.task = 'detect'
    model.model = network.eval()
    return model


def run(variant, weights, dataset, output, nms_free=False):
    import torch
    import ultralytics
    import safetensors
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if nms_free and variant != '26n':
        raise ValueError('The NMS-free comparison requires the dual-head 26n checkpoint')
    model = load_model(variant, weights)
    files = sorted((dataset/'images').glob('*.jpg'))
    if len(files) != 548 or {p.stem for p in files} != {p.stem for p in (dataset/'annotations').glob('*.txt')}:
        raise ValueError('Expected the 548 VisDrone DET-val image/annotation pairs')
    output.mkdir(parents=True)
    rows, elapsed = [], []
    digest = hashlib.sha256()
    with (output/'predictions.jsonl').open('x') as log:
        for path in files:
            data = path.read_bytes()
            ann = (dataset/'annotations'/path.with_suffix('.txt').name).read_bytes()
            digest.update(path.name.encode()+ann+data)
            gt, regions = {key: [] for key in CLASSES}, []
            for box, cls in map(labels, ann.decode().splitlines()):
                if cls is None:
                    regions.append(box)
                elif cls in gt:
                    gt[cls].append(box)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(path)
            start = time.perf_counter()
            preds = model.predict(image, conf=.001, iou=.7, imgsz=960, max_det=500,
                                  nms=False if nms_free else None,
                                  classes=list(CLASSES), device='cpu', verbose=False)[0].boxes.data.tolist()
            elapsed.append(time.perf_counter()-start)
            if bool(model.predictor.model.end2end) != nms_free:
                raise ValueError('Unexpected active inference head')
            log.write(json.dumps([path.name, preds])+'\n')
            rows.append((gt, regions, preds))
            if len(rows) % 100 == 0:
                print(variant, len(rows), 'images', round(sum(elapsed), 1), 's', flush=True)
    rss = peak_rss_mib()
    (output/'predict_times_s.json').write_text(json.dumps(elapsed))
    metrics = {name: evaluate(rows, k) for k, name in CLASSES.items()}
    report = dict(model=variant, repository=f'dronefreak/visdrone-yolo{variant}',
                  revision=MODELS[variant][0], weights_sha256=MODELS[variant][1],
                  safetensors=safetensors.__version__, images=len(rows), data_sha256=digest.hexdigest(),
                  per_class=metrics, predict=latency(elapsed), peak_rss_mib_before_scoring=rss,
                  confidence=.30, ap_floor=.001, nms_iou=None if nms_free else .7, imgsz=960, max_det=500,
                  end2end=bool(model.predictor.model.end2end),
                  runtime=dict(python=platform.python_version(), platform=platform.platform(),
                               torch=torch.__version__, ultralytics=ultralytics.__version__,
                               opencv=cv2.__version__, numpy=np.__version__, device='cpu',
                               threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                               opencv_threads=cv2.getNumThreads()),
                  **{'m'+key: sum(m[key] for m in metrics.values())/len(metrics)
                     for key in ('ap50', 'ap50_95')})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(variant, report['map50'], report['map50_95'], report['predict'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=MODELS)
    parser.add_argument('--data', type=Path, default=Path('datasets/VisDrone2019-DET-val'))
    parser.add_argument('--root', type=Path, default=Path('runs/det_models'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nms-free', action='store_true', help='Select 26n one-to-one prediction')
    args = parser.parse_args()
    run(args.variant, args.root/args.variant/'model.safetensors', args.data, args.output, args.nms_free)


if __name__ == '__main__':
    main()
