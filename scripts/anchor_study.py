"""Export paired horizontal errors for the six published anchor comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path


FLIGHTS = ((505, '02'), (505, '03'), (606, '02'), (606, '03'), (202, '06'), (707, '06'))
SOURCES = {
    'ground': ('ground/evaluation_raw.json', 'ground/targets.jsonl'),
    'filter': ('ground/evaluation_filtered.json', 'ground/filtered_scoring.jsonl'),
    'roof': ('roof_1_5m/evaluation_raw.json', 'roof_1_5m/targets.jsonl'),
    'bottom': ('bottom/evaluation_raw.json', 'bottom/targets.jsonl'),
}
MODE = 'detector_pixel_px4_pose'


def read_tracks(content, variant):
    """Check the recorded anchor and retain the inputs that must match across replays."""
    frames = []
    for i, line in enumerate(content.splitlines()):
        frame = json.loads(line)
        if frame['frame_id'] != i:
            raise ValueError(f'Unexpected frame in {variant} at {i}')
        tracks = {}
        for target in frame['targets']:
            if target['class'] != 'car':
                continue
            tid = target['tracking_id']
            if tid in tracks:
                raise ValueError(f'Duplicate car ID in {variant} at {i}')
            box = target['bbox']
            tracks[tid] = box
            u = (box['x1'] + box['x2']) / 2
            v = box['y2'] if variant == 'bottom' else (box['y1'] + box['y2']) / 2
            anchor = 'bottom_center' if variant == 'bottom' else 'center'
            if target['geolocation_pixel'] != dict(u=u, v=v, anchor=anchor):
                raise ValueError(f'Unexpected anchor in {variant} at {i}')
        frames.append((frame['timestamp'], frame['uav'], tracks))
    return frames


def extract(evaluation, tracks):
    rows, squared = [], {}
    for i, (frame, (_, _, cars)) in enumerate(zip(evaluation['samples'], tracks, strict=True)):
        if frame['frame_id'] != i:
            raise ValueError(f'Unexpected evaluation frame at {i}')
        for name, target in sorted(frame['targets'].items()):
            tid = target.get('tracking_id')
            vector = target.get(MODE + '_en_m')
            error = target.get(MODE + '_error_m')
            if vector is None:
                if error is not None or tid is not None or target['status'] == 'located':
                    raise ValueError(f'Incomplete observation at {i}, {name}')
            else:
                east, north = vector
                d2 = east * east + north * north
                if (not math.isfinite(d2) or not math.isclose(math.sqrt(d2), error, rel_tol=1e-12)
                        or target['status'] != 'located' or not target['raw_match']
                        or tid not in cars or tid != evaluation['stage_metrics']['canonical_ids'][name]):
                    raise ValueError(f'Invalid observation at {i}, {name}')
                squared[i, name] = d2
            rows.append([i, name, tid, vector])
    if not squared or len(rows) != evaluation['stage_metrics']['expected']:
        raise ValueError('Invalid sample counts')
    return rows, squared


def flight(runs, seed, scenario):
    study = runs / ('study_reference' if seed == 202 else f'study_{seed}')
    report = json.loads((study / 'report.json').read_bytes())
    if not report['complete'] or report['domain'] != 'simulation':
        raise ValueError(f'Expected a completed simulation in {study}')
    item, = [d for d in report['datasets'] if d['capture']['seed'] == seed
             and d['capture']['scenario']['id'] == scenario]
    root = study / item['label']
    prepared = json.loads((root / 'prepared/prepared.json').read_bytes())
    if not prepared['valid'] or prepared['frames'] != item['capture']['frame_count']:
        raise ValueError(f'Invalid recording in {root}')

    variants = {}
    for variant, (evaluation_file, tracks_file) in SOURCES.items():
        raw = (root / evaluation_file).read_bytes()
        outputs = (root / tracks_file).read_bytes()
        tracks = read_tracks(outputs, variant)
        evaluation = json.loads(raw)
        rows, squared = extract(evaluation, tracks)
        keys = [row[:3] for row in rows]
        if variant == 'ground':
            baseline, base_keys, base_tracks = squared, keys, tracks
        if (len(tracks) != prepared['frames'] or tracks != base_tracks
                or keys != base_keys or squared.keys() != baseline.keys()):
            raise ValueError(f'Unpaired observations or changed tracks in {root} / {variant}')
        rmse = math.sqrt(math.fsum(squared.values()) / len(squared))
        aggregate = evaluation['aggregate'][MODE]
        if (aggregate['valid_count'] != len(squared)
                or not math.isclose(rmse, aggregate['rmse_m'], rel_tol=1e-12)):
            raise ValueError(f'Inconsistent aggregate in {root} / {variant}')
        result = dict(rmse_m=rmse, evaluation_sha256=hashlib.sha256(raw).hexdigest(),
                      tracks_sha256=hashlib.sha256(outputs).hexdigest())
        if variant != 'ground':
            result['improved'] = sum(d2 < baseline[k] for k, d2 in squared.items())
            result['tied'] = sum(d2 == baseline[k] for k, d2 in squared.items())
        variants[variant] = dict(**result, samples=rows)
    return dict(seed=seed, scenario=scenario, pixels=prepared['decoded_pixels_sha256'],
                telemetry=prepared['telemetry_sha256'], n=len(baseline), variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(columns=['frame_id', 'target', 'tracking_id', 'error_en_m'],
                  flights=[flight(args.runs, *key) for key in FLIGHTS])
    with args.output.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, indent=1, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
