"""Offline pixel and pose controls for completed Blender sweep replays."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset_generator.common import write_json
from dataset_generator.evaluate import ground_intersection
from dataset_generator.framework_benchmark import to_enu
from dataset_generator.scene import project
from dataset_generator.validation import read_jsonl
from scripts.blender_benchmark import CARS, digest, load
from scripts.blender_geometry import tracked_pixel
from scripts.blender_sweep_score import PLAN, ROOT, replay_inputs
from uav_monitoring.geolocation import FlatGroundGeolocator


def rmse(vectors):
    if not vectors:
        return None
    return float(np.sqrt(np.mean(np.sum(np.square(vectors), axis=1))))


def decompose(report, poses, records, samples, locator, origin):
    """Compute horizontal residuals at the same physical car and exposure."""
    K = np.asarray(report['camera']['K'])
    names = CARS if report['condition']['scenario'] == '06' else CARS[:1]
    errors = {(i, name): (e, n) for i, name, e, n in report['errors']}
    ids = report['stages']['canonical_ids']
    if (len(errors) != len(report['errors']) or len(errors) != report['usable']
            or len(errors) != report['stages']['stages']['end_to_end']['count']
            or len(poses) != report['frames'] or len(poses)*len(names) != report['opportunities']):
        raise ValueError('Inconsistent control population')
    pixel, pose, combined, all_pose = [], [], [], []
    for i, (frame, row, sample) in enumerate(zip(poses, records, samples, strict=True)):
        if (frame['frame_id'] != i or row['frame_id'] != i or row['uav'] != sample.as_dict()
                or row['timestamp'] != sample.timestamp or set(frame['cars']) != set(names)
                or not np.isclose(frame['capture_sim_s'] - poses[0]['capture_sim_s'],
                                  sample.timestamp, atol=1e-8, rtol=0)):
            raise ValueError(f'Exposure or PX4 mismatch at frame {i}')
        camera, rotation = np.asarray(frame['camera']), np.asarray(frame['R'])
        for name in names:
            point = np.asarray(frame['cars'][name][0])
            if point.shape != (3,) or not np.isfinite(point).all() or abs(point[2]) > 1e-8:
                raise ValueError('Expected a ground reference point')

            def px4_error(uv):
                loc = locator.locate(*uv, sample)
                return to_enu(loc.latitude, loc.longitude, origin)[:2] - point[:2]

            # This control is defined even when the detector/tracker produced no car.
            ideal = project(point, camera, rotation, K)
            all_pose.append(px4_error(ideal))
            if (i, name) not in errors:
                continue
            uv = tracked_pixel(row, ids.get(name))
            actual = px4_error(uv)
            if not np.allclose(actual, errors[i, name], rtol=0, atol=1e-8):
                raise ValueError(f'Recomputed residual differs from report for {name} at frame {i}')
            pixel.append(ground_intersection(*uv, camera, rotation, K)[:2] - point[:2])
            pose.append(all_pose[-1])
            combined.append(actual)
    total = rmse(combined)
    expected = report['geo']['rmse_m']
    if (len(combined) != len(errors) or (total is None) != (expected is None)
            or (total is not None and not np.isclose(total, expected, atol=1e-8, rtol=0))):
        raise ValueError('Reconstructed count or RMSE differs from report')
    return dict(count=len(combined), botsort_oracle_m=rmse(pixel), oracle_px4_m=rmse(pose),
                botsort_px4_m=total, oracle_px4_all_m=rmse(all_pose))


def analyze(root, plan, available=False):
    runs = {}
    for condition in plan['runs']:
        name = condition['id']
        folder = root/name
        if available and not (folder/'report.json').is_file():
            continue
        report = load(folder/'report.json')
        meta, camera, _, samples = replay_inputs(folder, condition, plan)
        if (report['condition'] != condition or report['frames'] != plan['frames']
                or report['camera'] != dict(width=camera.width, height=camera.height, K=meta['K'])
                or report['input_sha256'] != digest(folder/'input.json')
                or report['predictions_sha256'] != digest(folder/'targets.jsonl')
                or report['poses_sha256'] != digest(folder/'poses.jsonl')
                or any(report[k] != meta[k] for k in ('poses_sha256', 'telemetry_sha256'))):
            raise ValueError(f'Inconsistent report or changed files in {folder}')
        runs[name] = decompose(report, read_jsonl(folder/'poses.jsonl'), read_jsonl(folder/'targets.jsonl'),
                               samples, FlatGroundGeolocator(camera), meta['origin'])
    return dict(runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--available', action='store_true', help='Skip runs still awaiting a report')
    args = parser.parse_args()
    result = analyze(args.root, load(PLAN), args.available)
    write_json(args.root/'decomposition.json', result)
    for key, row in result['runs'].items():
        print(key, json.dumps(row))


if __name__ == '__main__':
    main()
