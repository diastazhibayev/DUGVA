"""Summarize the preregistered four-sequence comparison without pooling identities."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.prepare_holdout import HELD_OUT, SHA256

WEIGHTS = '97d78d933f46d693f68817fca253c728444aafcec92be42c86ad703ed67d40d5'


def summarize(manifest, reports):
    if set(reports) != {640, 960}:
        raise ValueError('Expected 640 and 960 reports')
    if manifest['source_sha256'] != SHA256 or manifest['shared_frame_hashes'] != 0:
        raise ValueError('Unexpected data source or development frame overlap')
    results = {}
    for size, report in reports.items():
        if report['archive_sha256'] != manifest['subset_sha256'] or report['imgsz'] != size:
            raise ValueError('Archive or image size mismatch')
        if (report['variants']['strict'] != {'with_reid': False, 'floor': .3}
                or report['confidence'] != .1 or report['nms_iou'] != .7
                or report['profile']['gmc_method'] != 'sparseOptFlow'
                or report['profile']['tracker_type'] != 'botsort'
                or report['profile']['new_track_thresh'] != .3):
            raise ValueError('Unexpected tracking variant')
        if set(report['sequences']) != set(HELD_OUT):
            raise ValueError('Missing or extra sequences')
        strict = results[str(size)] = {}
        for name, runs in report['sequences'].items():
            row = runs['strict']
            if (row['frames'] != HELD_OUT[name]
                    or row['gt_boxes'] != manifest['sequences'][name]['vehicle_boxes']):
                raise ValueError(f'Ground truth mismatch for {name}')
            strict[name] = {key: row[key] for key in [
                'frames', 'gt_boxes', 'gt_ids', 'IDF1', 'HOTA', 'DetA', 'AssA', 'IDSW', 'Frag',
                'CLR_FP', 'CLR_FN', 'longest_miss_frames', 'longest_gap']}
    for field in ('weights_sha256', 'profile', 'variants'):
        if reports[640][field] != reports[960][field]:
            raise ValueError(f'Confounded comparison: {field}')
    if reports[960]['weights_sha256'] != WEIGHTS:
        raise ValueError('Unexpected model checkpoint')
    macro = {size: {k: mean(r[k] for r in rows.values()) for k in ('IDF1', 'HOTA')}
             for size, rows in results.items()}
    totals = {size: {k: sum(r[k] for r in rows.values())
                     for k in ('frames', 'gt_boxes', 'IDSW', 'Frag', 'CLR_FP', 'CLR_FN')}
              for size, rows in results.items()}
    return dict(weights_sha256=reports[960]['weights_sha256'], archive_sha256=manifest['subset_sha256'],
                profile=reports[960]['profile'], confidence=.30, nms_iou=.70, max_det=300,
                sequences=results, macro=macro, totals=totals,
                delta_percentage_points={k: 100 * (macro['960'][k] - macro['640'][k]) for k in macro['960']})


def sensitivity(results, overlap):
    if set(overlap['sequences']) != set(HELD_OUT):
        raise ValueError('Incomplete cross-dataset audit')
    include = [name for name, row in overlap['sequences'].items()
               if not row['matching_det_prefix'] and not row['identical_det_files']]
    if not include:
        raise ValueError('No series without matching DET prefixes')
    macro = {sz: {k: mean(rows[n][k] for n in include) for k in ('IDF1', 'HOTA')}
             for sz, rows in results['sequences'].items()}
    return dict(included=include, macro=macro,
                delta_percentage_points={k: 100 * (macro['960'][k] - macro['640'][k]) for k in macro['960']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--overlap', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.manifest.read_text()),
                       {640: json.loads(args.baseline.read_text()), 960: json.loads(args.candidate.read_text())})
    if args.overlap:
        result['sensitivity_exclude_shared_det_prefix'] = sensitivity(result, json.loads(args.overlap.read_text()))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
