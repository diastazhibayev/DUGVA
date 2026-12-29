"""Separate pixel and PX4 errors on the accepted pairs in the 707/06 replay reports."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset_generator.common import write_json
from dataset_generator.evaluate import ground_intersection
from dataset_generator.framework_benchmark import to_enu
from dataset_generator.scene import project
from dataset_generator.validation import read_jsonl
from detection_lab.core import check_box
from scripts.blender_benchmark import ARCHIVE, CARS, N, VARIANTS, digest, load, residuals
from scripts.study_707 import centre
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample

MODES = ('botsort_oracle', 'oracle_px4', 'botsort_px4')
ENDPOINTS = ('old_360', 'new_1080')


def tracked_pixel(record, tid):
    cars = [t for t in record['targets'] if t['class'] == 'car' and t['tracking_id'] == tid]
    if tid is None or len(cars) != 1:
        raise ValueError('Expected one car with the accepted canonical ID')
    car, = cars
    xyxy = [car['bbox'][k] for k in ('x1', 'y1', 'x2', 'y2')]
    check_box(xyxy)
    u, v = centre(xyxy)
    if (car['frame_id'] != record['frame_id'] or car['timestamp'] != record['timestamp']
            or car['geolocation_pixel'] != dict(anchor='center', u=u, v=v)):
        raise ValueError('Recorded anchor differs from the BoT-SORT box centre')
    return u, v


def project_errors(frame, name, pixel, K, locator, origin):
    """Only this offline decomposition can use the recorded camera pose and ground point."""
    camera = np.asarray(frame['camera_enu_m'])
    rotation = np.asarray(frame['camera_flu_to_enu'])
    target = frame['targets'][name]
    en = np.asarray(target['ground_en_m'])
    pose = TelemetrySample(**frame['px4'])

    def px4_error(uv):
        loc = locator.locate(*uv, pose)
        return to_enu(loc.latitude, loc.longitude, origin)[:2]-en

    oracle = project([*en, 0.], camera, rotation, K)
    pose_error = np.asarray(target['errors_en_m']['oracle_px4'])
    if not np.allclose(px4_error(oracle), pose_error, atol=1e-8, rtol=0):
        raise ValueError('Scaled ground-centre projection differs from the archived PX4 control')
    return dict(botsort_oracle=ground_intersection(*pixel, camera, rotation, K)[:2]-en,
                oracle_px4=pose_error, botsort_px4=px4_error(pixel))


def replay(folder, report, archive):
    cal = archive['calibration']
    scale = 3 if report['variant'].endswith('1080') else 1
    K = np.diag([scale, scale, 1]) @ cal['K']
    model, recorded = CameraModel.from_json(folder/'camera.json', cal['width']*scale, cal['height']*scale)
    if recorded != report['camera'] or recorded['K'] != K.tolist():
        raise ValueError('Replay camera differs from scaled 707 intrinsics')
    locator = FlatGroundGeolocator(model)
    records = read_jsonl(folder/'targets.jsonl')
    if len(records) != N or digest(folder/'targets.jsonl') != report['predictions_sha256']:
        raise ValueError('Missing or changed predictions')
    ids = report['stages']['canonical_ids']
    errors = {}
    for key, estimate in residuals(report).items():
        i, name = key
        row, frame = records[i], archive['frames'][i]
        if (row['frame_id'] != i or frame['frame_id'] != i or row['uav'] != frame['px4']
                or row['timestamp'] != frame['px4']['timestamp']):
            raise ValueError(f'Different exposure or telemetry at {key}')
        uv = tracked_pixel(row, ids.get(name))
        vectors = project_errors(frame, name, uv, K, locator, cal['origin'])
        if not np.allclose(vectors['botsort_px4'], estimate, atol=1e-8, rtol=0):
            raise ValueError(f'Recomputed position differs from pipeline result at {key}')
        errors[key] = vectors
    return errors


def summarize(points, keys):
    keys = sorted(keys)
    if not keys:
        return dict(count=0, rmse_m=dict.fromkeys(MODES), mean_en_m=None, pixel_effect=None)
    vectors = {k: np.asarray([points[key][k] for key in keys]) for k in MODES}
    rmse = {k: float(np.sqrt(np.mean(np.sum(v*v, axis=1)))) for k, v in vectors.items()}
    means = {k: v.mean(axis=0).tolist() for k, v in vectors.items()}
    # The detector's incremental effect is measured at the same PX4 pose.
    pose = vectors['oracle_px4']
    increment = vectors['botsort_px4']-pose
    effect = dict(mean_increment_en_m=increment.mean(axis=0).tolist(),
                  increment_mse_m2=float(np.mean(np.sum(increment**2, axis=1))),
                  mean_dot_m2=float(np.mean(np.sum(pose*increment, axis=1))))
    return dict(count=len(keys), rmse_m=rmse, mean_en_m=means, pixel_effect=effect)


def common(points, variants):
    keys = set.intersection(*(set(points[v]) for v in variants))
    return dict(count=len(keys), variants={v: summarize(points[v], keys) for v in variants})


def check_control(points, archive):
    expected = {(frame['frame_id'], name): row['errors_en_m'] for frame in archive['frames']
                for name, row in frame['targets'].items() if row['accepted']}
    if len(expected) != 574 or points.keys() != expected.keys():
        raise ValueError('Gazebo control population differs from study 707')
    largest = max(float(np.max(np.abs(points[key][k]-expected[key][k]))) for key in points for k in MODES)
    if not largest <= 1e-8:
        raise ValueError('Gazebo control does not reproduce the archived vectors')
    return dict(count=len(points), max_abs_component_difference_m=largest)


def analyze(metrics, variants=VARIANTS):
    archive = load(ARCHIVE)
    archive_hash = digest(ARCHIVE)
    points, reports = {}, {}
    profile = load(metrics/'old_360'/'report.json')['profile']
    for variant in variants:
        folder = metrics/variant
        report = load(folder/'report.json')
        if (report['variant'] != variant or report['archive_sha256'] != archive_hash
                or report['profile'] != profile):
            raise ValueError(f'Incompatible report for {variant}')
        reports[variant] = digest(folder/'report.json')
        points[variant] = replay(folder, report, archive)
    control = check_control(points['old_360'], archive)
    return dict(domain='simulation', seed=707, scenario='06', opportunities=N*len(CARS),
                archive_sha256=archive_hash, report_sha256=reports, control=control,
                modes=dict(botsort_oracle='tracked box centre with measured Gazebo camera pose',
                           oracle_px4='projected ground centre with PX4 camera pose',
                           botsort_px4='tracked box centre with PX4 camera pose'),
                pairing='intersection of accepted (frame_id, physical car) keys',
                variants={v: summarize(points[v], points[v]) for v in variants},
                common_old_360_new_1080=common(points, ENDPOINTS) if set(ENDPOINTS) <= points.keys() else None,
                common_all=common(points, VARIANTS) if set(VARIANTS) == points.keys() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=Path('runs/blender_v2/metrics'))
    args = parser.parse_args()
    result = analyze(args.metrics)
    write_json(args.metrics/'geometry.json', result)
    for v, data in result['variants'].items():
        print(v, data['count'], json.dumps(data['rmse_m']))
    print(args.metrics/'geometry.json')


if __name__ == '__main__':
    main()
