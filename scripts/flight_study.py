"""Fit ellipse cutoffs on designated flights and audit a disjoint set of replays."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from dataset_generator.common import write_json
from scripts.summarize_scientific_study import common_errors, paired

LEVELS = (.5, .8, .9, .95, .99)
ERROR = 'detector_pixel_px4_pose_error_m'


def cutoff(groups, level):
    """Inverse empirical CDF, giving each flight equal mass irrespective of length."""
    if not groups or not 0 < level < 1 or any(not len(group) for group in groups):
        raise ValueError('Need nonempty calibration flights and a probability')
    scores = np.concatenate(groups)
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Invalid squared Mahalanobis distance')
    weights = np.concatenate([np.full(len(g), 1 / len(g)) for g in groups])
    order = scores.argsort()
    cdf = np.cumsum(weights[order])
    index = np.searchsorted(cdf, level * len(groups) - 1e-12)
    return float(scores[order[min(index, len(scores)-1)]])


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_runs(paths):
    profile = None
    flights = []
    for path in paths:
        run = read(path / 'report.json')
        if not run['complete'] or run['domain'] != 'simulation' or not run['uncertainty_sigmas']:
            raise ValueError('Completed simulation with uncertainty required')
        spec = {k: run[k] for k in ('weights_sha256', 'vision', 'uncertainty_sigmas')}
        if profile is not None and profile != spec:
            raise ValueError('Different model, tracker or noise assumptions')
        profile = spec
        for item in run['datasets']:
            root = path / item['label']
            prepared = read(root / 'prepared/prepared.json')
            cap = item['capture']
            raw = read(root / 'ground/evaluation_raw.json')
            rows = [r for f in raw['samples'] for r in f['targets'].values() if ERROR in r]
            pairs = [(r['mahalanobis_sq'], r['ellipse_area_factor_m2'])
                     for r in rows if 'mahalanobis_sq' in r]
            if (not prepared['valid'] or prepared['frames'] != cap['frame_count']
                    or len(raw['samples']) != cap['frame_count'] or len(rows) != len(pairs)
                    or not pairs or not np.isfinite(pairs).all()
                    or any(x < 0 or area <= 0 for x, area in pairs)):
                raise ValueError(f'Invalid or missing projection uncertainty in {root}')
            metadata = dict(seed=cap['seed'], scenario=cap['scenario']['id'],
                            pixels=prepared['decoded_pixels_sha256'], telemetry=prepared['telemetry_sha256'])
            flights.append((metadata, np.asarray(pairs), root, item, raw))
    if not flights:
        raise ValueError('No flights')
    return profile, flights


def check_split(calibration, test):
    seen, pixels, telemetry = set(), set(), set()
    for row in calibration + test:
        key = row['seed'], row['scenario']
        if key in seen or row['pixels'] in pixels or row['telemetry'] in telemetry:
            raise ValueError('Repeated seed/scenario, decoded video or telemetry')
        seen.add(key)
        pixels.add(row['pixels'])
        telemetry.add(row['telemetry'])
    if {r['seed'] for r in calibration} & {r['seed'] for r in test}:
        raise ValueError('Seeds cross the calibration/test boundary')


def fit(paths):
    profile, flights = load_runs(paths)
    sources = [f[0] for f in flights]
    check_split(sources, [])
    groups = [pairs[:, 0] for _, pairs, *_ in flights]
    return dict(method='equal-flight empirical squared Mahalanobis quantiles, no coverage guarantee',
                profile=profile, calibration=sources, counts=list(map(len, groups)),
                thresholds={str(p): cutoff(groups, p) for p in LEVELS})


def reliability(pairs, thresholds):
    result = {}
    for p in LEVELS:
        q = thresholds[str(p)]
        if not math.isfinite(q) or q < 0:
            raise ValueError('Invalid threshold')
        inside = int(np.count_nonzero(pairs[:, 0] <= q))
        result[str(p)] = dict(inside=inside, coverage=inside / len(pairs),
                              mean_area_m2=float(np.mean(pairs[:, 1]) * q))
    return result


def evaluate(model, paths):
    profile, flights = load_runs(paths)
    if profile != model['profile']:
        raise ValueError('Frozen calibration profile mismatch')
    check_split(model['calibration'], [f[0] for f in flights])
    nominal = {str(p): -2 * math.log1p(-p) for p in LEVELS}
    results = []
    for meta, pairs, root, item, raw in flights:
        checks = {}
        for name, variant, kind in [('filter', 'ground', 'filtered'), ('roof', 'roof_1_5m', 'raw'),
                                    ('bottom', 'bottom', 'raw')]:
            candidate = read(root / variant / f'evaluation_{kind}.json')
            checks[name] = common_errors(raw, candidate)
        g = item['variants']['ground']
        perf = item['pipelines']['ground']
        results.append(dict(**meta, n=len(pairs), stages=g['stages'], tracking=g['tracking'],
                            observations=raw['observation_counts'], projection=paired(raw),
                            unmatched_car_predictions=raw['unmatched_car_predictions'],
                            performance={k: perf[k] for k in ('wall_s', 'wall_fps', 'warm_frames',
                                         'compute_ms_p50_p95', 'peak_process_rss_mib')},
                            nominal=reliability(pairs, nominal), empirical=reliability(pairs, model['thresholds']),
                            paired=checks))
    macro = {}
    for key in ('nominal', 'empirical'):
        rates = np.array([[row[key][str(p)]['coverage'] for p in LEVELS] for row in results])
        macro[key] = dict(coverage_by_level=dict(zip(map(str, LEVELS), rates.mean(axis=0).tolist())),
                          mean_absolute_flight_level_gap=float(np.abs(rates - LEVELS).mean()))
    return dict(fit=model, test=results, macro=macro)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--frozen', type=Path, help='Test a saved fit. Omit to calibrate.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    result = evaluate(read(args.frozen), args.runs) if args.frozen else fit(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == '__main__':
    main()
