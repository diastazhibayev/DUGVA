import math
import unittest
from dataclasses import replace

import numpy as np

from dataset_generator.stages import stage_metrics
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries
from uav_monitoring.uncertainty import Noise, estimate


class StageTests(unittest.TestCase):
    def test_untracked_switch_and_missing_raw_match(self):
        rows = [dict(targets={'car': dict(raw_match=raw, tracking_id=tid,
                                         detector_pixel_px4_pose_error_m=error)})
                for tid, raw, error in [(1, True, 2), (1, False, 8), (2, True, 5),
                                         (None, True, 9), (1, True, None)]]
        result = stage_metrics(rows)
        counts = {k: v['count'] for k, v in result['stages'].items()}
        self.assertEqual(counts['tracking'], 4)
        self.assertEqual(counts['consistent_id'], 3)
        self.assertEqual(counts['geolocation'], 4)
        self.assertEqual(counts['end_to_end'], 1)
        self.assertEqual(result['end_to_end_rmse_m'], 2)
        rows[0]['targets']['car'].pop('raw_match')
        self.assertIsNone(stage_metrics(rows)['stages']['end_to_end'])

    def test_swapped_ids_are_unresolved(self):
        frames = [dict(targets={k: dict(raw_match=True, tracking_id=i,
                       detector_pixel_px4_pose_error_m=0) for k, i in zip('ab', ids)})
                  for ids in [(1, 2), (2, 1)]]
        self.assertEqual(stage_metrics(frames)['stages']['end_to_end']['count'], 0)


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.geo = FlatGroundGeolocator(CameraModel(1000, 800, 500, 500, 500, 400))
        self.pose = TelemetrySample(0, 0, 0, 100, 0, 0, 0)
        self.noise = Noise(2, 1, 0, 0, 0, 0, 0, 0, 0)

    def test_analytic_nadir_and_time(self):
        result = estimate(self.geo, 500, 400, self.pose, self.noise)
        np.testing.assert_allclose(result['covariance_ne_m2'], np.diag([.04, .16]))
        self.assertAlmostEqual(result['ellipse95']['azimuth_deg'], 90)
        series = TelemetrySeries([self.pose, replace(self.pose, timestamp=.1,
                                 latitude=math.degrees(1/6335439.327))])
        result = estimate(self.geo, 500, 400, self.pose, replace(self.noise, time_s=.1), series)
        self.assertAlmostEqual(result['covariance_ne_m2'][0][0], 1.04, places=5)

    def test_invalid_and_grazing(self):
        with self.assertRaises(ValueError):
            replace(self.noise, altitude_m=-1)
        with self.assertRaises(ValueError):
            estimate(self.geo, 500, 400, replace(self.pose, pitch=89),
                     replace(self.noise, pitch_deg=1))
