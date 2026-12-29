"""Cross-check compact evidence without model weights, media or a simulator."""
import json
import math
from pathlib import Path
from statistics import mean
import unittest


def report(name):
    path = Path(__file__).resolve().parents[1] / 'docs' / 'results' / (name + '.json')
    return json.loads(path.read_text(encoding='utf-8'))


class PublishedResults(unittest.TestCase):
    def test_held_out_sequences(self):
        manifest = report('holdout_manifest')
        summary = report('holdout_summary')
        factors = report('tracking_holdout_960')
        scale = report('scale_0268')
        self.assertTrue(factors['complete'])
        self.assertEqual(manifest['shared_frame_hashes'], 0)
        for study in (factors, summary, scale['protocol']):
            self.assertEqual(study['archive_sha256'], manifest['subset_sha256'])
            self.assertEqual(study['weights_sha256'], report('ellipse_fit_404')['profile']['weights_sha256'])
        for size, runs in summary['sequences'].items():
            self.assertEqual(set(runs), set(factors['sequences']))
            self.assertEqual(sum(row['frames'] for row in runs.values()), 1923)
            for name, row in runs.items():
                self.assertEqual(row['gt_boxes'], manifest['sequences'][name]['vehicle_boxes'])
            for metric in ('IDF1', 'HOTA'):
                self.assertAlmostEqual(mean(row[metric] for row in runs.values()), summary['macro'][size][metric])
                self.assertAlmostEqual(runs[scale['sequence']][metric], scale['runs'][size]['metrics'][metric])
        for method, row in factors['all_sequences'].items():
            for key in ('IDF1', 'HOTA'):
                value = mean(s['results'][method][key] for s in factors['sequences'].values())
                self.assertAlmostEqual(value, row['macro_' + key.lower()])
        for study in scale['runs'].values():
            for row in study['per_id'].values():
                self.assertEqual(row['visible'], row['strong'] + row['weak_only'] + row['absent'])
            self.assertEqual(sum(r['matched'] for r in study['per_id'].values()), study['metrics']['CLR_TP'])

    def test_identical_detector_inputs(self):
        data = report('detection_study')
        full = data['runs']['640']
        self.assertTrue(data['reference_640_check']['identical_counts'])
        for size, row in data['runs'].items():
            for key in ('weights_sha256', 'data_sha256', 'images', 'confidence', 'ap_floor', 'max_det'):
                self.assertEqual(row[key], full[key])
            gt = data['by_original_area_px2']['all']
            self.assertEqual(sum(c['tp'] for c in row['per_class'].values()), gt['tp'][size])
            self.assertAlmostEqual(gt['recall'][size], gt['tp'][size] / gt['gt'])
            for cls in row['per_class'].values():
                self.assertAlmostEqual(cls['recall'], cls['tp'] / (cls['tp'] + cls['fn']))
        for group in data['by_original_area_px2'].values():
            for pair, counts in group['paired'].items():
                left, right = pair.split('_to_')
                self.assertEqual(group['tp'][right]-group['tp'][left], counts['gained']-counts['lost'])
        second = report('nms_replay')
        self.assertEqual(second['protocol']['data_sha256'], full['data_sha256'])
        for method in ('full', 'slices'):
            self.assertEqual(second[method]['tp']+second[method]['fn'], gt['gt'])

    def test_tracking_replays(self):
        for size in (640, 960):
            data = report(f'tracking_{size}')
            self.assertTrue(data['complete'])
            self.assertEqual(data['weights_sha256'], report('ellipse_fit_404')['profile']['weights_sha256'])
            for seq in data['sequences'].values():
                self.assertEqual(set(seq['results']), set(data['profiles']))
                self.assertEqual(len({m['frames'] for m in seq['results'].values()}), 1)
                for m in seq['results'].values():
                    self.assertEqual(m['gt_boxes'], m['CLR_TP'] + m['CLR_FN'])

    def test_no_video_or_telemetry_reuse(self):
        fit = report('ellipse_fit_404')
        seen = list(fit['calibration'])
        for group in ('control', 'reference', 'transfer'):
            doc = report('flight_' + group)
            self.assertEqual(doc['fit'], fit)
            for flight in doc['test']:
                self.assertNotEqual(flight['seed'], 404)
                seen.append(flight)
                self.assertEqual(sum(flight['observations'].values()), flight['stages']['expected'])
                self.assertEqual(flight['n'], flight['observations']['located'])
                self.assertEqual(flight['n'], flight['projection']['common_count'])
                for name in ('nominal', 'empirical'):
                    previous = 0
                    for key in sorted(flight[name], key=float):
                        cell = flight[name][key]
                        self.assertTrue(previous <= cell['inside'] <= flight['n'])
                        self.assertAlmostEqual(cell['inside']/flight['n'], cell['coverage'])
                        previous = cell['inside']
                ratio = flight['empirical']['0.95']['mean_area_m2']/flight['nominal']['0.95']['mean_area_m2']
                self.assertAlmostEqual(ratio, fit['thresholds']['0.95']/(-2*math.log(.05)))
                for candidate in flight['paired'].values():
                    self.assertEqual(candidate['common_count'] + candidate['lost'], flight['n'])
        for key in ('pixels', 'telemetry'):
            self.assertEqual(len(seen), len({f[key] for f in seen}))
