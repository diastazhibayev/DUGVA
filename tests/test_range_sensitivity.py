import math
import unittest

from scripts.range_sensitivity import run_study


class RangeSensitivityTests(unittest.TestCase):
    def test_ideal_recovers_independent_ground_truth(self):
        report = run_study()
        ideal = report['summary'][0]
        self.assertEqual(ideal['samples'], 27)
        self.assertLess(ideal['range_rmse_m'], 1e-10)
        self.assertLess(ideal['horizontal_rmse_m'], 1e-10)

    def test_height_bias_scales_range_by_known_geometry(self):
        report = run_study()
        for row in report['observations']:
            if row['case'] == 'height_plus_1m':
                expected = math.sqrt(1 + (row['north_m'] / row['height_m'])**2
                                     + (row['east_m'] / row['height_m'])**2)
                self.assertAlmostEqual(row['range_error_m'], expected, places=10)
