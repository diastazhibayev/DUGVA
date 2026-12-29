"""Verify and pool per-sequence tracker study results against the final MOT holdout cache."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.prepare_holdout import HELD_OUT
from scripts.tracking_study import digest, validate_cache, variants

SHARED_SCENE = 'uav0000117_02622_v'


def summarize(rows):
    return {method: {
        'macro_idf1': mean(row['results'][method]['IDF1'] for row in rows),
        'macro_hota': mean(row['results'][method]['HOTA'] for row in rows),
        'switches': sum(row['results'][method]['IDSW'] for row in rows),
        'fragments': sum(row['results'][method]['Frag'] for row in rows),
        'total_frames': sum(row['results'][method]['frames'] for row in rows),
        'mean_update_ms': sum(row['results'][method]['update']['mean_ms'] *
                              row['results'][method]['frames'] for row in rows) /
                          sum(row['results'][method]['frames'] for row in rows),
    } for method in rows[0]['results']}


def combine(parts, source, manifest, hashes):
    weights = source['weights_sha256']
    validate_cache(source, manifest['subset_sha256'], weights, 960)
    if set(source['sequences']) != set(HELD_OUT):
        raise ValueError('Holdout cache must cover all four sequences')
    profiles = variants()
    rows = {}
    for part in parts:
        if not part['complete'] or part['profiles'] != profiles:
            raise ValueError('Incomplete run or incompatible profile')
        for key in ('weights_sha256', 'confidence', 'imgsz', 'nms_iou'):
            if part[key] != source[key]:
                raise ValueError(f'Incompatible input: {key}')
        if any(part[key] != parts[0][key] for key in ('versions', 'opencv')):
            raise ValueError('Library versions differ')
        for name, row in part['sequences'].items():
            if name not in HELD_OUT or name in rows:
                raise ValueError(f'Unexpected or repeated sequence: {name}')
            if hashes[name] != row['cache_sha256'] or set(row['results']) != set(profiles):
                raise ValueError(f'Incompatible detector cache or missing method: {name}')
            for scores in row['results'].values():
                if (scores['frames'] != HELD_OUT[name] or scores['update']['frames'] != scores['frames']
                        or scores['gt_boxes'] != manifest['sequences'][name]['vehicle_boxes']):
                    raise ValueError(f'Incompatible frame or annotation counts: {name}')
            for metric in ('IDF1', 'HOTA', 'CLR_FP', 'CLR_FN', 'IDSW', 'Frag'):
                if row['results']['gmc'][metric] != source['sequences'][name]['weak'][metric]:
                    raise ValueError(f'Incompatible replay: {name} {metric}')
            rows[name] = row
    if set(rows) != set(HELD_OUT):
        raise ValueError('Missing holdout sequences')
    return dict(archive_sha256=manifest['subset_sha256'], weights_sha256=weights,
                versions=parts[0]['versions'], opencv=parts[0]['opencv'], imgsz=960,
                confidence=source['confidence'], nms_iou=source['nms_iou'], profiles=profiles,
                sequences=rows, complete=True, all_sequences=summarize(list(rows.values())),
                excluded_for_sensitivity=[SHARED_SCENE],
                without_0117=summarize([r for name, r in rows.items() if name != SHARED_SCENE]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, action='append', required=True)
    for key in ('manifest', 'cache', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    parts = [json.loads(path.read_text(encoding='utf-8')) for path in args.part]
    source = json.loads((args.cache/'report.json').read_text(encoding='utf-8'))
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    hashes = {name: digest(args.cache/name/'detections.zip') for name in HELD_OUT}
    result = combine(parts, source, manifest, hashes)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
