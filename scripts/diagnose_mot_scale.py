"""Post-hoc resolution check on the same annotated vehicles of the 4K clip."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.evaluate_tracking import annotations, metrics, iou

SEQUENCE = 'uav0000268_05773_v'


def diagnostic(root, truth, regions, paths, expected):
    directory = root / SEQUENCE
    frames = json.loads((directory / 'strict.json').read_text())
    if len(paths) != len(frames):
        raise ValueError('Frame count mismatch')
    matched = []
    scores = metrics(truth, regions, frames, observation_log=matched)
    for key in ('IDF1', 'HOTA', 'CLR_TP', 'CLR_FP', 'CLR_FN', 'IDSW', 'Frag'):
        if abs(scores[key] - expected[key]) > 1e-8:
            raise ValueError(f'Failed to reproduce {key}')
    by_id = {}
    with ZipFile(directory / 'detections.zip') as z:
        for t, (path, assigned) in enumerate(zip(paths, matched, strict=True), 1):
            with z.open('boxes/' + Path(path).stem) as f:
                raw = np.load(f, allow_pickle=False)
            for key, gt in truth[t].items():
                row = by_id.setdefault(key, dict(visible=0, matched=0, strong=0, weak_only=0, absent=0))
                row['visible'] += 1
                row['matched'] += int(assigned[key])
                confidence = max((b[4] for b in raw if iou(b[:4], gt) >= .5), default=0)
                row['strong' if confidence >= .3 else 'weak_only' if confidence else 'absent'] += 1
    if sum(r['matched'] for r in by_id.values()) != scores['CLR_TP']:
        raise ValueError('Inconsistent match counts')
    return dict(metrics=scores, per_id=by_id, never_matched=sorted(k for k,v in by_id.items() if not v['matched']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs=3, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    with ZipFile(args.archive) as z:
        paths = sorted(p for p in z.namelist() if f'/sequences/{SEQUENCE}/' in '/'+p and p.endswith('.jpg'))
        if [int(Path(p).stem) for p in paths] != list(range(1,979)):
            raise ValueError('Expected 978 consecutive frames')
        name, = [p for p in z.namelist() if p.endswith('/annotations/'+SEQUENCE+'.txt')]
        truth, regions = annotations(z.read(name).decode('utf-8-sig'), len(paths))
    result = {}
    protocol = None
    for size, root in zip((640,960,1280), args.runs, strict=True):
        source = json.loads((root / 'report.json').read_text())
        spec = {k:source[k] for k in ('weights_sha256','archive_sha256','profile','variants','confidence','nms_iou')}
        if source['imgsz'] != size or digest != spec['archive_sha256'] or (protocol and spec != protocol):
            raise ValueError('Incompatible runs')
        if spec['variants']['strict'] != dict(with_reid=False, floor=.3) or spec['confidence'] != .1:
            raise ValueError('Unexpected thresholds')
        protocol = spec
        result[size] = diagnostic(root, truth, regions, paths, source['sequences'][SEQUENCE]['strict'])
    with args.output.open('x') as f:
        json.dump(dict(sequence=SEQUENCE, exploratory=True, protocol=protocol, runs=result),
                  f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
