"""Join the independently checked renders, scored observations and pose controls for flight 707."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def paired_shift(first, second):
    keys = sorted(first.keys() & second.keys())

    def stats(selection):
        n = len(selection)
        if not n:
            return dict(count=0)
        def rms(vectors):
            return math.sqrt(math.fsum(x*x+y*y for x, y in vectors)/n)
        return dict(count=n, gazebo_rmse_m=rms(first[k] for k in selection),
                    blender_rmse_m=rms(second[k] for k in selection),
                    rms_estimate_displacement_m=rms((second[k][0]-first[k][0], second[k][1]-first[k][1])
                                                    for k in selection))
    return dict(all=stats(keys), by_car={c: stats([k for k in keys if k[1] == c])
                                         for c in ('car_01', 'car_02')})


def collect(root):
    archive = Path('docs/results/study_707.json')
    frames = read(archive)['frames']
    metrics = root/'metrics'
    summary = read(metrics/'comparison.json')
    decomposition = read(metrics/'geometry.json')
    verification = read(root/'validation.json')
    variants = summary['variants']
    if (not summary['control_reproduced'] or len(frames) != 300 or
            set(variants) != {'old_360', 'legacy_360', 'old_1080', 'new_360', 'new_1080'} or
            any(obj['archive_sha256'] != digest(archive) for obj in (summary, decomposition, verification))):
        raise ValueError('Mismatched reference or failed control')
    results, residuals = [], {}
    for name, run in variants.items():
        folder = metrics/name
        report = read(folder/'report.json')
        if (run['report_sha256'] != digest(folder/'report.json')
                or decomposition['report_sha256'][name] != run['report_sha256']
                or run['predictions_sha256'] != digest(folder/'targets.jsonl')
                or any(report[key] != run[key] for key in ('tracking', 'detection', 'geo', 'stages', 'usable'))
                or not math.isclose(decomposition['variants'][name]['rmse_m']['botsort_px4'],
                                    run['geo']['rmse_m'], abs_tol=1e-9, rel_tol=0)):
            raise ValueError(f'Stale metrics in {name}')
        if name != 'old_360':
            render = verification['renders'][name]
            if (render['pixels_sha256'] != run['pixels_sha256']
                    or render['truth_sha256'] != run['truth_sha256']
                    or render['config'] != read(root/name/'render_config.json')
                    or digest(root/name/'truth.jsonl') != run['truth_sha256']):
                raise ValueError(f'Render differs from the verified images in {name}')
        rows = [json.loads(line) for line in (folder/'targets.jsonl').read_text().splitlines()]
        counts = Counter(b['category'] for r in rows for b in r['detector_boxes'])
        detection = run['detection']
        if (counts['car'] != detection['tp']+detection['fp']
                or counts.total()-counts['car'] != detection['other_vehicle_predictions']):
            raise ValueError(f'Inconsistent detection counts for {name}')
        detection['raw_by_class'] = dict(counts)
        detection['correct_car_fraction_all_predictions'] = detection['tp']/counts.total() if counts else None
        points = {(i, car): (de, dn) for i, car, de, dn in report['errors']}
        residuals[name] = points
        if len(points) != len(report['errors']) or len(points) != run['usable']:
            raise ValueError(f'Duplicate or missing observations in {name}')
        run['max_error_m'] = max((math.hypot(*d) for d in points.values()), default=None)
        for i, (ref, pred) in enumerate(zip(frames, rows, strict=True)):
            if pred['frame_id'] != i or pred['uav'] != ref['px4']:
                raise ValueError(f'Wrong pose in {name} frame {i}')
            for car in ('car_01', 'car_02'):
                e, n = ref['targets'][car]['ground_en_m']
                prefix = (name, i, pred['timestamp'], ref['capture_sim_s'], car, e, n)
                if (i, car) not in points:
                    results.append((*prefix, 0, '', '', '', '', '', ''))
                    continue
                de, dn = points[i, car]
                tid = run['stages']['canonical_ids'][car]
                results.append((*prefix, 1, tid, e+de, n+dn, de, dn, math.hypot(de, dn)))
    shift = paired_shift(residuals['old_360'], residuals['new_1080'])
    summary.update(validation=verification, geometry=decomposition, paired_gazebo_to_new_1080=shift)
    return summary, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/blender_v2'))
    args = parser.parse_args()
    obj, rows = collect(args.root)
    folder = args.root/'metrics'
    csv_file = folder/'positions.csv'
    with csv_file.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['variant', 'frame_id', 'video_s', 'capture_sim_s', 'physical_target',
                         'truth_east_m', 'truth_north_m', 'accepted', 'track_id', 'estimate_east_m',
                         'estimate_north_m', 'delta_east_m', 'delta_north_m', 'horizontal_error_m'])
        writer.writerows(rows)
    obj['positions_csv_sha256'] = digest(csv_file)
    (folder/'blender_v2.json').write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n',
                                         encoding='utf-8', newline='\n')
    print(f'Verified {len(rows)} candidate observations across {len(obj["variants"])} replays.')


if __name__ == '__main__':
    main()
