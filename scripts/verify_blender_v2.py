"""Read back the 1,200 rendered exposures and their ID masks without Blender or YOLO."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from simulation.blender_v2.replay import CARS, DATA, REFERENCE, ROOT, digest, intrinsic, poses_707, write_json

RENDERS = ('legacy_360', 'old_1080', 'new_360', 'new_1080')
SOURCE = ROOT/'simulation/blender_v2'


def visible(ids, boxes, instances):
    """Enclose ID-positive pixels by their outer edges, separately from full mesh bounds."""
    if (ids.ndim != 2 or not np.all((ids == 0) | (ids == 1) | (ids == 2))
            or set(instances) != set(CARS) or set(boxes) != set(CARS)):
        raise ValueError('Unexpected instance IDs')
    result = []
    for index, name in enumerate(CARS, 1):
        y, x = np.nonzero(ids == index)
        if not x.size:
            raise ValueError('Missing car in ID pass')
        actual = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
        if instances[name] != dict(visible_box=actual, visible_pixels=int(x.size)):
            raise ValueError('Mask does not match recorded visible pixels')
        b = np.asarray(boxes[name], float)
        if (b.shape != (4,) or not np.isfinite(b).all() or np.any(b[:2] < 0)
                or np.any(b[2:] > ids.shape[::-1]) or np.any(b[:2] >= b[2:])):
            raise ValueError('Invalid mesh bounds')
        excess = max((actual-b) * (-1, -1, 1, 1))
        if excess > 2:
            raise ValueError('Mask extends beyond mesh projection')
        result.append((x.size, excess, np.max(np.abs(actual-b))))
    return result


def check_run(folder, cal, poses, archive):
    import cv2
    name = folder.name
    scale = 3 if name.endswith('1080') else 1
    w, h = scale*640, scale*360
    which = 'new' if name.startswith('new') else 'old'
    meta = json.loads((folder/'render_config.json').read_text())
    modules = ['replay.py', 'render.py'] + (['street.py', 'vehicles.py'] if which == 'new' else ['legacy.py'])
    if (meta['code'] != {src: digest(SOURCE/src) for src in modules}
            or meta['scene'] != which or meta['resolution'] != [w, h]
            or not np.allclose(meta['K'], intrinsic(cal, w, h), atol=1e-9, rtol=0)
            or meta['fps'] != 10 or meta['seed'] != 707 or meta['source'] != 'transfer_707/06/attempt_001'):
        raise ValueError(f'Unexpected configuration in {name}')
    rows = [json.loads(x) for x in (folder/'truth.jsonl').read_text().splitlines()]
    if (len(list((folder/'masks').glob('*.exr'))) != len(poses)
            or len(list((folder/'frames').glob('*.png'))) != len(poses)):
        raise ValueError('Unexpected image count')
    masks, normalized = [], []
    pixels = hashlib.sha256()
    for row, pose in zip(rows, poses, strict=True):
        i = pose['frame_id']
        rgb = (folder/'frames'/f'{i:06d}.png').read_bytes()
        exr = (folder/'masks'/f'id_{i:06d}.exr').read_bytes()
        if (row['frame_id'] != i or row['capture_sim_s'] != pose['capture_sim_s']
                or not 0 <= row['projection_max_px'] <= .005
                or row['rgb_sha256'] != hashlib.sha256(rgb).hexdigest()
                or row['mask_sha256'] != hashlib.sha256(exr).hexdigest()):
            raise ValueError(f'Inconsistent exposure at {name} {i}')
        ids = cv2.imdecode(np.frombuffer(exr, np.uint8), cv2.IMREAD_UNCHANGED)
        image = cv2.imdecode(np.frombuffer(rgb, np.uint8), cv2.IMREAD_COLOR)
        if (ids is None or image is None or image.shape != (h, w, 3) or ids.shape != (h, w, 3)
                or not np.array_equal(ids[:, :, 0], ids[:, :, 1])
                or not np.array_equal(ids[:, :, 0], ids[:, :, 2])):
            raise ValueError(f'Image channels or dimensions at {name} {i}')
        pixels.update(image)
        masks.extend(visible(ids[:, :, 0], row['boxes'], row['instances']))
        normalized.append(np.array([row['boxes'][c] for c in CARS])/scale)
    result = dict(config=meta, frames=len(rows), masks=len(masks),
                  pixels_sha256=pixels.hexdigest(),
                  truth_sha256=digest(folder/'truth.jsonl'),
                  min_visible_pixels=int(min(p[0] for p in masks)),
                  max_mask_overflow_px=float(max(p[1] for p in masks)),
                  max_abs_visible_full_edge_delta_px=float(max(p[2] for p in masks)),
                  max_projected_vertex_delta_px=max(r['projection_max_px'] for r in rows))
    if which == 'old':
        old = np.array([[f['targets'][c]['box'] for c in CARS] for f in archive['frames']])
        result['max_archive_delta_at_360_px'] = float(np.abs(old-normalized).max())
        if result['max_archive_delta_at_360_px'] > .001:
            raise ValueError('Legacy projection differs from original geometry')
    return result, np.asarray(normalized)


def verify(root):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')  # Only the local renders from this project.
    cal, poses = poses_707()
    archive = json.loads(REFERENCE.read_text())
    runs, boxes, scale = {}, {}, {}
    for v in RENDERS:
        runs[v], boxes[v] = check_run(root/v, cal, poses, archive)
        print(f'{v} checked', flush=True)
    for scene, low, high in [('old', 'legacy_360', 'old_1080'), ('new', 'new_360', 'new_1080')]:
        scale[scene] = float(np.abs(boxes[low]-boxes[high]).max())
        if scale[scene] > .001:
            raise ValueError('Mesh projections do not agree across resolutions')
    for key in ('version', 'device', 'samples'):
        if len({r['config'][key] for r in runs.values()}) != 1:
            raise ValueError(f'Inconsistent renderer {key}')
    assets = ['world.sdf', 'assets/car.dae', 'assets/car.png', 'assets/asphalt.png',
              'assets/ground.png', 'assets/facade.png']
    return dict(archive_sha256=digest(REFERENCE), assets_sha256={a: digest(DATA/a) for a in assets},
                resolution_max_delta_at_360_px=scale, renders=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/blender_v2'))
    args = parser.parse_args()
    write_json(args.root/'validation.json', verify(args.root))
