"""Publish the fixed sweep with explicit denominators and paired common-support comparisons."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

PLAN = Path('configs/blender_sweep.json')
ROOT = Path('runs/blender_sweep')


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding='utf8').splitlines()]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rms(values):
    values = list(values)
    return math.sqrt(fmean(x*x for x in values)) if values else None


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    z = q*(len(values)-1)
    i = math.floor(z)
    return values[i]+(values[math.ceil(z)]-values[i])*(z-i)


def same(a, b):
    return a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-9, rel_tol=0))


def residuals(report):
    names = ['car_01', 'car_02'] if report['condition']['scenario'] == '06' else ['car_01']
    points = {}
    for frame, car, e, n in report['errors']:
        key = frame, car
        if (type(frame) != int or not 0 <= frame < report['frames'] or car not in names
                or key in points or not math.isfinite(math.hypot(e, n))):
            raise ValueError('Invalid or repeated accepted observation')
        points[key] = math.hypot(e, n)
    if (len(points) != report['usable'] or report['opportunities'] != report['frames']*len(names)
            or report['stages']['stages']['end_to_end']['count'] != len(points)
            or not same(rms(points.values()), report['geo']['rmse_m'])
            or not same(quantile(list(points.values()), .95), report['geo']['p95_m'])):
        raise ValueError('Inconsistent position counts or errors')
    return points


def aggregate(conditions):
    """Pool detections and distances. Average sequence metrics, never concatenate tracker IDs."""
    tp, fp, fn, noncar = (sum(s['detection'][k] for s in conditions)
                         for k in ('tp', 'fp', 'fn', 'other_vehicle_predictions'))
    total = sum(s['opportunities'] for s in conditions)
    if tp+fn != total:
        raise ValueError('Wrong detection population')
    distances = [v for s in conditions for v in residuals(s).values()]
    return dict(repeats=len(conditions), opportunities=total, tp=tp, fp=fp, fn=fn, other=noncar,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/total,
                idf1=fmean(s['tracking']['IDF1'] for s in conditions),
                hota=fmean(s['tracking']['HOTA'] for s in conditions),
                idsw=sum(s['tracking']['IDSW'] for s in conditions),
                fragments=sum(s['tracking']['Frag'] for s in conditions),
                accepted=len(distances), coverage=len(distances)/total, rmse_m=rms(distances),
                p95_m=quantile(distances, .95), maximum_m=max(distances, default=None),
                within_05_m=sum(x <= .5 for x in distances), within_1_m=sum(x <= 1 for x in distances),
                within_2_m=sum(x <= 2 for x in distances))


def paired(before, after):
    """Only compare shared source exposures. Speed changes move the physical target within the frame."""
    first = {r['condition']['seed']: r for r in before}
    second = {r['condition']['seed']: r for r in after}
    if first.keys() != second.keys() or len(first) != len(before) or len(second) != len(after):
        raise ValueError('Different flights cannot be treated as the same observation')
    def keyed(records):
        return {(seed, i, car): v for seed, r in records.items() for (i, car), v in residuals(r).items()}
    a, b = keyed(first), keyed(second)
    both = sorted(a.keys() & b.keys())
    ea, eb = (rms(table[k] for k in both) for table in (a, b))
    return dict(common=len(both), lost=len(a.keys()-b.keys()), gained=len(b.keys()-a.keys()),
                before_rmse_m=ea, after_rmse_m=eb, delta_rmse_m=eb-ea if both else None)


def load_reports(root, plan, audit, decomp):
    expected = {c['id'] for c in plan['runs']}
    if (not audit['complete'] or audit['plan_sha256'] != digest(PLAN) or set(audit['runs']) != expected
            or set(decomp['runs']) != expected or len(expected) != len(plan['runs'])):
        raise ValueError('Incomplete or stale verification')
    reports = {}
    profile = None
    for cond in plan['runs']:
        name = cond['id']
        folder, check = root/name, audit['runs'][name]
        report, control = read(folder/'report.json'), decomp['runs'][name]
        if profile is None:
            profile = report['profile']
        if (report['profile'] != profile or report['condition'] != cond or report['frames'] != plan['frames']
                or any(report[k] != check[k] for k in ('input_sha256', 'poses_sha256', 'telemetry_sha256'))
                or any(report[k] != check['render'][k] for k in
                       ('truth_sha256', 'render_config_sha256', 'pixels_sha256'))
                or control['count'] != report['usable'] or not same(control['botsort_px4_m'], report['geo']['rmse_m'])):
            raise ValueError(f'Incompatible validation or scores for {name}')
        for key, path in [('predictions', 'targets.jsonl'), ('input', 'input.json'), ('poses', 'poses.jsonl'),
                          ('truth', 'truth.jsonl'), ('telemetry', 'telemetry.csv'), ('render_config', 'render_config.json')]:
            if report[key+'_sha256'] != digest(folder/path):
                raise ValueError(f'Mismatched {path} for {name}')
        report['report_sha256'] = digest(folder/'report.json')
        reports[name] = report
    return reports


def positions(root, reports):
    yield ['id', 'seed', 'source_frame_id', 'frame_id', 'capture_sim_s', 'car', 'truth_east_m', 'truth_north_m',
           'accepted', 'track_id', 'estimate_east_m', 'estimate_north_m', 'delta_e_m', 'delta_n_m', 'error_m']
    for name, report in reports.items():
        points = {(i, car): (e, n) for i, car, e, n in report['errors']}
        for p in rows(root/name/'poses.jsonl'):
            for car, (xyz, _, _) in p['cars'].items():
                i = p['frame_id']
                prefix = [name, report['condition']['seed'], p['source_frame_id'], i, p['capture_sim_s'], car, *xyz[:2]]
                if (i, car) in points:
                    e, n = points[i, car]
                    yield prefix+[1, report['stages']['canonical_ids'][car], xyz[0]+e, xyz[1]+n, e, n, math.hypot(e, n)]
                else:
                    yield prefix+[0]+['']*6


def csv_out(path, items):
    with path.open('w', encoding='utf8', newline='') as file:
        csv.writer(file, lineterminator='\n').writerows(items)


def publish(root):
    plan, audit, decomp = read(PLAN), read(root/'validation.json'), read(root/'decomposition.json')
    reports = load_reports(root, plan, audit, decomp)
    groups = {}
    for name, record in reports.items():
        groups.setdefault(name.rsplit('_', 1)[0], []).append(record)
    if any(len(r) != 2 or r[0]['condition']['seed'] == r[1]['condition']['seed'] for r in groups.values()):
        raise ValueError('Need two distinct flights per condition')
    combined = {k: aggregate(v) for k, v in groups.items()}
    matched = {}
    for effect in ('car_speed', 'tilt', 'light'):
        ref, *others = plan['contrasts'][effect]
        for target in others:
            matched[target] = paired(groups[ref], groups[target])
    counts = dict(flights=audit['flights'], runs=len(reports), frames=sum(r['frames'] for r in reports.values()),
                  opportunities=sum(r['opportunities'] for r in reports.values()))
    csv_out(root/'positions.csv', positions(root, reports))
    header = list(next(iter(combined.values())))
    csv_out(root/'summary.csv', [['condition', *header]]+[[k, *(v[field] for field in header)] for k, v in combined.items()])
    compact = {name: {k: v for k, v in r.items() if k not in ('profile', 'errors')}
               for name, r in reports.items()}
    result = dict(domain='simulation', counts=counts, plan=plan, profile=next(iter(reports.values()))['profile'],
                  groups=combined, paired_vs_base=matched, runs=compact, validation=audit,
                  decomposition=decomp['runs'], csv_sha256={k: digest(root/k) for k in ('positions.csv', 'summary.csv')})
    (root/'blender_sweep.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n',
                                           encoding='utf8', newline='\n')
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    publish(parser.parse_args().root)
