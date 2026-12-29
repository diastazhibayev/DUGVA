import math
import unittest

import numpy as np

from scripts.flight_study import LEVELS, check_split, cutoff, reliability
from scripts.terrain_sensitivity import experiment
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


class StudyTests(unittest.TestCase):
    def test_flight_weight(self):
        groups = [[1], [4] * 100]
        self.assertEqual(cutoff(groups, .5), 1)
        self.assertEqual(cutoff(groups, .95), 4)
        for invalid in ([], [[]], [[math.inf]], [[-1]]):
            with self.assertRaises(ValueError):
                cutoff(invalid, .95)

    def test_no_shared_seed_or_renamed_inputs(self):
        a = dict(seed=1, scenario='02', pixels='a', telemetry='b')
        b = dict(seed=2, scenario='03', pixels='c', telemetry='d')
        check_split([a], [b])
        for key in ('seed', 'pixels', 'telemetry'):
            with self.assertRaises(ValueError):
                check_split([a], [dict(b, **{key: a[key]})])

    def test_boundary_and_area(self):
        row = reliability(np.array([[1., 4.], [2., 6.]]), {str(p): 1. for p in LEVELS})['0.95']
        self.assertEqual(row, dict(inside=1, coverage=.5, mean_area_m2=5.))

    def test_slope_cross_section(self):
        result = experiment()
        self.assertEqual(len(result['cases']), 75)
        self.assertLess(result['max_plane_error_m'], 1e-10)

    def test_east_slope_with_mount_offset_and_surface(self):
        cam = CameraModel(1000, 800, 500, 500, 500, 400)
        pose = TelemetrySample(0, 0, 0, 100, 0, 0, 0)
        geo = FlatGroundGeolocator(cam, ground_gradient_ne=(0, .2), surface_height_m=1,
                                    camera_translation_body_frd_m=(0, 2, 3))
        self.assertAlmostEqual(geo.locate(750, 400, pose).east_m, (2 + .5 * 96) / 1.1)
        with self.assertRaises(ValueError):
            FlatGroundGeolocator(cam, ground_gradient_ne=(0, -1)).locate(1000, 400, pose)
        for slope in ((1,), (1, math.nan), (1, 2, 3)):
            with self.assertRaises(ValueError):
                FlatGroundGeolocator(cam, ground_gradient_ne=slope)
