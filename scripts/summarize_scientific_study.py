"""Summarize complete Gazebo runs without any real-video inputs."""
import argparse
import json
from pathlib import Path
import numpy as np

MODES = ('oracle_pixel_oracle_pose', 'oracle_pixel_px4_pose',
         'detector_pixel_oracle_pose', 'detector_pixel_px4_pose')


def paired(report):
    rows = [target for frame in report['samples'] for target in frame['targets'].values()
            if all(target.get(m+'_error_m') is not None for m in MODES)]
    result = dict(common_count=len(rows), available=report['aggregate'])
    if rows:
        result['common_rmse_m'] = {m: float(np.sqrt(np.mean(
            [r[m+'_error_m']**2 for r in rows]))) for m in MODES}
        if all(m+'_en_m' in r for r in rows for m in MODES):
            vectors = np.array([[r[m+'_en_m'] for m in MODES] for r in rows])
            pose = vectors[:, 1]
            increment = vectors[:, 3] - pose
            result['pose_mean_en_m'] = pose.mean(axis=0).tolist()
            result['pixel_increment_mean_en_m'] = increment.mean(axis=0).tolist()
            result['mean_dot_m2'] = float(np.mean(np.sum(pose*increment, axis=1)))
    return result


def common_errors(left, right):
    def index(report):
        values = {}
        for frame in report['samples']:
            for name, target in frame['targets'].items():
                key = (frame['frame_id'], name)
                if key in values:
                    raise ValueError('Duplicate frame and target')
                values[key] = target.get('detector_pixel_px4_pose_error_m')
        return values

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError('Different reference observations')
    keys = [k for k in a if a[k] is not None and b[k] is not None]

    def rmse(values):
        return float(np.sqrt(np.mean([values[k]**2 for k in keys]))) if keys else None

    return dict(common_count=len(keys), baseline_rmse_m=rmse(a), candidate_rmse_m=rmse(b),
                gained=sum(a[k] is None and b[k] is not None for k in a),
                lost=sum(a[k] is not None and b[k] is None for k in a))


def compare(baseline, candidate):
    a, b = summarize(baseline), summarize(candidate)
    if a['flights'].keys() != b['flights'].keys() or a['weights_sha256'] != b['weights_sha256']:
        raise ValueError('Expected matching flights and weights')
    paired_results = {}
    for label in a['flights']:
        roots = [base/label for base in (baseline, candidate)]
        inputs = [json.loads((r/'prepared/prepared.json').read_text()) for r in roots]
        hashes = ('decoded_pixels_sha256', 'telemetry_sha256')
        if any(inputs[0][k] != inputs[1][k] for k in hashes) or (
                (roots[0]/'camera.json').read_bytes() != (roots[1]/'camera.json').read_bytes()):
            raise ValueError('Different video, telemetry or calibration')
        raw = [json.loads((r/'ground/evaluation_raw.json').read_text()) for r in roots]
        paired_results[label] = dict(**common_errors(*raw), **{k: inputs[0][k] for k in hashes})
    return dict(baseline=a, candidate=b, paired=paired_results)


def summarize(root):
    report = json.loads((root/'report.json').read_text())
    if report.get('domain', 'simulation') != 'simulation' or not report.get('complete', True):
        raise ValueError('Expected complete simulation report')
    flights = {}
    for item in report['datasets']:
        label = item['label']
        if label in flights or Path(item['dataset']).name.split('_')[0] != 'attempt':
            raise ValueError('Expected distinct Gazebo captures')
        raw = json.loads((root/label/'ground/evaluation_raw.json').read_text())
        flights[label] = dict(frames=raw['frames'], **paired(raw),
                              stage_metrics=raw.get('stage_metrics'),
                              capture=item.get('capture'),
                              observation_counts=raw.get('observation_counts'),
                              unmatched_car_predictions=raw.get('unmatched_car_predictions'),
                              variants=item['variants'])
    if not flights:
        raise ValueError('No flights')
    return dict(domain='simulation', weights_sha256=report['weights_sha256'],
                vision=report.get('vision'), uncertainty_sigmas=report.get('uncertainty_sigmas'), flights=flights)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('simulation', type=Path)
    parser.add_argument('--compare', type=Path, help='Second configuration on identical captures')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = compare(args.simulation, args.compare) if args.compare else summarize(args.simulation)
    with args.output.open('x') as out:
        json.dump(summary, out, indent=2, allow_nan=False)
