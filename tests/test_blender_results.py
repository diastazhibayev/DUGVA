"""Portable cross-checks for the published summary, without local videos or weights."""
import hashlib
import json
from pathlib import Path
import unittest

from scripts.blender_export import paired_shift


class BlenderEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1]/'docs/results'
        cls.folder = folder
        cls.r = json.loads((folder/'blender_v2.json').read_text(encoding='utf-8'))

    def test_archived_controls(self):
        r = self.r
        self.assertTrue(r['control_reproduced'])
        archive = (self.folder/'study_707.json').read_bytes()
        self.assertEqual(r['archive_sha256'], hashlib.sha256(archive).hexdigest())
        self.assertEqual(r['archive_sha256'], r['validation']['archive_sha256'])
        self.assertEqual(r['geometry']['control']['count'], 574)
        self.assertEqual(r['common_all']['count'], 320)
        for name, render in r['validation']['renders'].items():
            self.assertEqual(render['frames'], 300)
            self.assertEqual(render['masks'], 600)
            self.assertLess(render['max_projected_vertex_delta_px'], .005)
            self.assertGreater(render['min_visible_pixels'], 0)
            for key in ('pixels_sha256', 'truth_sha256'):
                self.assertEqual(r['variants'][name][key], render[key])

    def test_denominators_and_pairs(self):
        r = self.r
        self.assertEqual(len(r['contrasts']), 10)
        for name, v in r['variants'].items():
            d = v['detection']
            self.assertEqual(d['tp']+d['fn'], 600)
            self.assertEqual(d['tp']+d['fp']+d['other_vehicle_predictions'], sum(d['raw_by_class'].values()))
            self.assertEqual(v['usable']+v['missing'], 600)
            self.assertEqual(v['usable'], v['stages']['stages']['end_to_end']['count'])
            self.assertAlmostEqual(v['geo']['rmse_m'], r['geometry']['variants'][name]['rmse_m']['botsort_px4'])
        for c in r['contrasts']:
            count = c['common']['count']
            self.assertEqual(r['variants'][c['before']]['usable'], count+c['lost'])
            self.assertEqual(r['variants'][c['after']]['usable'], count+c['gained'])
            self.assertEqual(count+c['lost']+c['gained']+c['missed_by_both'], 600)
        pair = r['paired_gazebo_to_new_1080']
        self.assertEqual(pair['all']['count'], 574)
        self.assertEqual(sum(c['count'] for c in pair['by_car'].values()), 574)
        for field, variant in [('gazebo_rmse_m', 'old_360'), ('blender_rmse_m', 'new_1080')]:
            control = r['geometry']['common_old_360_new_1080']['variants'][variant]
            self.assertAlmostEqual(pair['all'][field], control['rmse_m']['botsort_px4'])

    def test_equal_rmse_can_hide_movement(self):
        common = (0, 'car_01')
        result = paired_shift({common: (1, 0)}, {common: (-1, 0), (1, 'car_01'): (4, 0)})
        self.assertEqual(result['all']['count'], 1)
        self.assertEqual(result['all']['gazebo_rmse_m'], result['all']['blender_rmse_m'])
        self.assertEqual(result['all']['rms_estimate_displacement_m'], 2)
        self.assertEqual(result['by_car']['car_02']['count'], 0)
