"""Synthetic cases for controls with exact compensation and missed frames."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset_generator.prepare_framework import camera_sample
from dataset_generator.scene import camera_rotation
from scripts.blender_sweep_decompose import analyze, decompose
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator


class SweepControls(unittest.TestCase):
    def setUp(self):
        self.origin = dict(latitude=0., longitude=0.)
        self.locator = FlatGroundGeolocator(CameraModel(100, 100, 50, 50, 50, 50))
        rotation = camera_rotation(0, 0)
        # PX4 is 1 m east on the accepted frame and 2 m east on the missed one.
        self.samples = [camera_sample(i/10, [i+1, 0., 50.], rotation, self.origin) for i in range(2)]
        self.poses = [dict(frame_id=i, capture_sim_s=30+i/10, camera=[0., 0., 50.], R=rotation,
                           cars={'car_01': [[0., 0., 0.], np.eye(3), 0.]}) for i in range(2)]
        self.records = [dict(frame_id=i, timestamp=i/10, uav=s.as_dict(), targets=[])
                        for i, s in enumerate(self.samples)]
        # The centre of this tracked box falls 1 m west of the car on the ground.
        self.records[0]['targets'].append({
            'class': 'car', 'tracking_id': 9, 'frame_id': 0, 'timestamp': 0.,
            'bbox': dict(x1=45, y1=48, x2=53, y2=52),
            'geolocation_pixel': dict(anchor='center', u=49, v=50)})
        self.report = dict(camera=dict(K=[[50, 0, 50], [0, 50, 50], [0, 0, 1]]), frames=2,
                           condition=dict(scenario='04'), usable=1, opportunities=2, geo=dict(rmse_m=0.),
                           errors=[[0, 'car_01', 0., 0.]], stages=dict(canonical_ids=dict(car_01=9),
                           stages=dict(end_to_end=dict(count=1))))

    def run_controls(self):
        return decompose(self.report, self.poses, self.records, self.samples, self.locator, self.origin)

    def test_matched_population_and_compensation(self):
        result = self.run_controls()
        self.assertEqual(result['count'], 1)
        self.assertAlmostEqual(result['botsort_oracle_m'], 1.)
        self.assertAlmostEqual(result['oracle_px4_m'], 1.)
        self.assertAlmostEqual(result['botsort_px4_m'], 0.)
        self.assertAlmostEqual(result['oracle_px4_all_m'], np.sqrt(2.5))

    def test_missing_predictions_retain_all_pose_control(self):
        self.records[0]['targets'].clear()
        self.report.update(usable=0, errors=[], geo=dict(rmse_m=None))
        self.report['stages']['stages']['end_to_end']['count'] = 0
        result = self.run_controls()
        self.assertEqual(result['count'], 0)
        for field in ('botsort_oracle_m', 'oracle_px4_m', 'botsort_px4_m'):
            self.assertIsNone(result[field])
        self.assertAlmostEqual(result['oracle_px4_all_m'], np.sqrt(2.5))

    def test_signed_vector_is_verified(self):
        self.report['errors'][0][2] = -.15
        with self.assertRaisesRegex(ValueError, 'residual differs'):
            self.run_controls()

    def test_incomplete_runs_are_skipped_only_when_requested(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = {'runs': [dict(id='pending')]}
            self.assertEqual(analyze(Path(folder), plan, available=True), {'runs': {}})
            with self.assertRaises(FileNotFoundError):
                analyze(Path(folder), plan)
