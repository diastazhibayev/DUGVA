"""Look for shared source videos and similar thumbnails across MOT and DET validation."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from scripts.prepare_holdout import HELD_OUT, KNOWN, ROOT, verify


def thumbnail(data):
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if pixels is None:
        raise ValueError('Invalid JPEG')
    return cv2.resize(pixels, (64, 36), interpolation=cv2.INTER_AREA).ravel()


def nearest(queries, references):
    names, images = zip(*queries.items())
    other_names, other_images = zip(*references.items())
    scores = cdist(images, other_images, metric='cityblock') / len(images[0])
    i, j = np.unravel_index(scores.argmin(), scores.shape)
    return dict(frame=names[i], reference=other_names[j], grayscale_mae=float(scores[i, j]))


def audit(archive, images):
    det, known, hashes = {}, {}, set()
    for path in sorted(images.glob('*.jpg')):
        data = path.read_bytes()
        hashes.add(hashlib.sha256(data).digest())
        det[path.name] = thumbnail(data)
    if len(det) != 548:
        raise ValueError('Expected 548 DET-val images')
    for name in sorted(KNOWN):
        for path in sorted(archive.namelist()):
            if path.startswith(f'{ROOT}/sequences/{name}/') and path.endswith('.jpg'):
                known[path] = thumbnail(archive.read(path))
    if len(known) != 923:
        raise ValueError('Incomplete reference sequences')
    result = {}
    for name, count in HELD_OUT.items():
        query, exact = {}, 0
        for i in range(1, count+1):
            path = f'{ROOT}/sequences/{name}/{i:07d}.jpg'
            data = archive.read(path)
            query[path] = thumbnail(data)
            exact += hashlib.sha256(data).digest() in hashes
        result[name] = dict(matching_det_prefix=sum(p.startswith(name[3:10]+'_') for p in det),
                            identical_det_files=exact, closest_det=nearest(query, det),
                            closest_excluded_mot=nearest(query, known))
    return dict(known_frames=len(known), det_images=len(det), thumbnail_wh=[64, 36],
                opencv=cv2.__version__, sequences=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--images', type=Path, default=Path('datasets/VisDrone2019-DET-val/images'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    verify(args.source)
    with ZipFile(args.source) as archive:
        result = audit(archive, args.images)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
