"""Fixed 4K post-hoc sample. The inference stage never reads any annotations."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2

from scripts.diagnose_mot_scale import SEQUENCE
from scripts.evaluate_detection import CLASSES, model_for
from scripts.evaluate_tracking import decode
from scripts.tracking_study import digest

STARTS = (1, 241, 481, 721, 961)
LENGTH = 16
MODES = {'full960': (1, 960), 'full1920': (1, 1920), 'tiles2': (2, 960),
         'full2880': (1, 2880), 'tiles3': (3, 960)}
ARCHIVE = 'f35c299ca10acbee664a2950fd651035319a1e2d19d7fcdfb8811cac2e77ec97'
WEIGHTS = '97d78d933f46d693f68817fca253c728444aafcec92be42c86ad703ed67d40d5'


def sample():
    return [t for start in STARTS for t in range(start, start + LENGTH)]


def cuts(length, n):
    """20% tile overlaps with endpoints aligned to the edges of the image."""
    if not 1 <= n <= length:
        raise ValueError('Invalid grid')
    if n == 1:
        return [(0, length)]
    side = (5 * length + 4 * n) // (4 * n + 1)
    starts = [i * (length - side) // (n - 1) for i in range(n)]
    return [(x, x + side) for x in starts]


def paths_for(archive):
    names = sorted(p for p in archive.namelist()
                   if f'/sequences/{SEQUENCE}/' in '/' + p and p.endswith('.jpg'))
    if [int(Path(p).stem) for p in names] != list(range(1, 979)):
        raise ValueError('Expected consecutive 0268 frames')
    return {i: names[i - 1] for i in sample()}


def predict(model, image, grid, size):
    import torch
    from torchvision.ops import nms
    outputs = []
    for y, bottom in cuts(image.shape[0], grid):
        for x, right in cuts(image.shape[1], grid):
            result = model.predict(image[y:bottom, x:right], conf=.1, iou=.7, imgsz=size,
                                   classes=list(CLASSES), max_det=300, device='cpu', verbose=False)[0]
            boxes = result.boxes.data.clone()
            boxes[:, [0, 2]] += x
            boxes[:, [1, 3]] += y
            outputs.append(boxes)
    boxes = torch.cat(outputs)
    if grid > 1:
        # All four categories are a single superclass in the MOT protocol.
        boxes = boxes[nms(boxes[:, :4], boxes[:, 4], .5)[:300]]
    return boxes.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('datasets/mot_holdout.zip'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if digest(args.archive) != ARCHIVE or digest(args.model) != WEIGHTS:
        raise ValueError('Archive or model does not match the previous study')
    import torch
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 1
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model = model_for(args.model)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    spec = dict(exploratory=True, sequence=SEQUENCE, starts=STARTS, length=LENGTH,
                archive_sha256=ARCHIVE, weights_sha256=WEIGHTS, modes=MODES, confidence=.10,
                nms_iou=.70, tile_overlap=.20, tile_vehicle_nms=.50, max_det=300,
                versions={p: version(p) for p in ('ultralytics', 'torch', 'torchvision')},
                opencv=cv2.__version__, device='cpu', threads=1)
    with ZipFile(args.archive) as archive, (args.output / 'predictions.jsonl').open('x') as out:
        for i, (t, path) in enumerate(paths_for(archive).items()):
            image = decode(archive, path)
            if image.shape[:2] != (2160, 3840):
                raise ValueError('Expected 4K UHD')
            # Rotate the order to avoid one method always following a decode.
            modes = list(MODES)
            j = i % len(modes)
            for key in modes[j:] + modes[:j]:
                before = perf_counter()
                boxes = predict(model, image, *MODES[key])
                elapsed = perf_counter() - before
                if torch.get_num_threads() != 1:
                    raise RuntimeError('CPU thread cap was reset')
                print(json.dumps(dict(frame=t, mode=key, boxes=boxes, seconds=elapsed),
                                 allow_nan=False), file=out, flush=True)
            if i % 8 == 0:
                print('processed', i + 1, 'frames', flush=True)
    spec['predictions_sha256'] = digest(args.output / 'predictions.jsonl')
    (args.output / 'protocol.json').write_text(json.dumps(spec, indent=2) + '\n')


if __name__ == '__main__':
    main()
