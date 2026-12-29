"""Cross-check the offline pixel/pose decomposition without running inference."""
import unittest

import numpy as np

from scripts import blender_geometry as geometry
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator


class GeometryTest(unittest.TestCase):
    def test_scaling_the_box_and_intrinsics_preserves_the_archived_residuals(self):
        archive = geometry.load(geometry.ARCHIVE)
        frame = archive['frames'][0]
        car = frame['targets']['car_01']
        tid = car['track_id']
        xyxy, = [box for track, _, box in frame['botsort'] if track == tid]
        for scale in (1, 3):
            K = np.diag([scale, scale, 1]) @ archive['calibration']['K']
            camera = CameraModel(640*scale, 360*scale, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            uv = np.asarray(geometry.centre(xyxy))*scale
            errors = geometry.project_errors(frame, 'car_01', uv, K, FlatGroundGeolocator(camera),
                                             archive['calibration']['origin'])
            for key in geometry.MODES:
                np.testing.assert_allclose(errors[key], car['errors_en_m'][key], atol=1e-8, rtol=0)

    def test_canonical_id_and_geolocation_anchor_must_agree(self):
        car = {'class': 'car', 'frame_id': 4, 'timestamp': .4, 'tracking_id': 8,
               'bbox': dict(x1=0, x2=8, y1=3, y2=5), 'geolocation_pixel': dict(anchor='center', u=4, v=4)}
        record = dict(frame_id=4, timestamp=.4, targets=[car])
        self.assertEqual(geometry.tracked_pixel(record, 8), (4, 4))
        with self.assertRaisesRegex(ValueError, 'canonical ID'):
            geometry.tracked_pixel(record, 9)
        with self.assertRaisesRegex(ValueError, 'canonical ID'):
            geometry.tracked_pixel(record | dict(targets=[car, car]), 8)
        car['geolocation_pixel']['v'] = 3
        with self.assertRaisesRegex(ValueError, 'anchor'):
            geometry.tracked_pixel(record, 8)

    def test_common_physical_pair_and_cancellation(self):
        errors = dict(botsort_oracle=[-.5, 0], oracle_px4=[1., 0], botsort_px4=[.5, 0])
        points = dict(a={(1, 'car_02'): errors, (2, 'car_02'): errors},
                      b={(1, 'car_02'): errors, (2, 'car_01'): errors}, c={})
        paired = geometry.common(points, ('a', 'b'))
        self.assertEqual(paired['count'], 1)
        summary = paired['variants']['a']
        self.assertEqual(summary['pixel_effect']['mean_dot_m2'], -.5)
        self.assertEqual(summary['pixel_effect']['increment_mse_m2'], .25)
        self.assertEqual(summary['rmse_m']['botsort_px4'], .5)
        empty = geometry.common(points, ('a', 'b', 'c'))
        self.assertEqual(empty['count'], 0)
        self.assertIsNone(empty['variants']['a']['rmse_m']['botsort_px4'])
