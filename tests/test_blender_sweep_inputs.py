"""Camera calibration, source-time mapping and interventions in the Blender sweep."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import blender_sweep_inputs as sweep
from dataset_generator.geolocation_experiment import estimated_pose
from dataset_generator.prepare_framework import camera_sample
from dataset_generator.scene import calibration, camera_rotation


class SweepInputs(unittest.TestCase):
    def setUp(self):
        self.plan = dict(width=1920, height=1080, fps=10, first_frame=30, frames=2)
        self.run = dict(id='base', scenario='06', uav_speed_m_s=0, altitude_m=40,
                        car_speed_m_s=.65, mount_deg=25, light='day')
        self.scenario = dict(id='06', altitude_m=40, camera_tilt_deg=25)
        self.cal = calibration(dict(width=640, height=360), 100, 25)
        self.row = dict(north_m=-18, east_m=1, down_m=-41, qw=1, qx=.02, qy=.03, qz=.1)
        self.px4 = estimated_pose(self.row, self.cal)
        self.camera = np.array([0., -18., 40.])
        self.times = [31., 31.1]
        truth = []
        for i in range(2):
            x = -.65 + .065*i
            cars = dict(car_01=(np.array([x, -1.05, 0]), np.eye(3)),
                        car_02=(np.array([-x, 1.05, 0]), np.diag([-1, -1, 1])))
            truth.append(((self.camera, camera_rotation(5, 25)), cars))
        self.source = self.scenario, self.cal, {}, self.times, truth, [self.px4]*2

    def prepare(self, **changes):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run = {**self.run, **changes}
            sweep.make_inputs(self.plan, run, self.source, out)
            meta = sweep.read(out/'input.json')
            self.assertEqual(meta['condition'], run)
            self.assertEqual(meta['telemetry_sha256'], sweep.digest(out/'telemetry.csv'))
            self.assertEqual(meta['poses_sha256'], sweep.digest(out/'poses.jsonl'))
            poses = [json.loads(row) for row in (out/'poses.jsonl').read_text().splitlines()]
            return poses, sweep.rows(out/'telemetry.csv'), meta

    def test_tilt_recalibrates_both_sensors_without_changing_position(self):
        for tilt in (10, 25, 35):
            with self.subTest(tilt=tilt):
                poses, samples, meta = self.prepare(mount_deg=tilt)
                self.assertEqual(meta['local_camera_pitch_delta_deg'], 25-tilt)
                np.testing.assert_array_equal(poses[0]['camera'], self.camera)
                np.testing.assert_allclose(poses[0]['R'], camera_rotation(5, tilt), atol=1e-12)
                cal = calibration(dict(width=640, height=360), 100, tilt)
                position, rotation = estimated_pose(self.row, cal)
                sample = camera_sample(0., position, rotation, cal['origin']).as_dict()
                for key, value in sample.items():
                    self.assertAlmostEqual(float(samples[0][key]), value, places=10)

    def test_only_longitudinal_motion_changes_with_car_speed(self):
        fast, samples, meta = self.prepare(car_speed_m_s=6)
        base, reference, _ = self.prepare()
        self.assertEqual(samples, reference)
        self.assertEqual(meta['vehicle_x_scale'], 6/.65)
        for i, frame in enumerate(fast):
            self.assertEqual(frame['camera'], base[i]['camera'])
            self.assertEqual(frame['R'], base[i]['R'])
            for name, direction in [('car_01', 1), ('car_02', -1)]:
                p, R, distance = frame['cars'][name]
                self.assertEqual(R, base[i]['cars'][name][1])
                np.testing.assert_allclose(p, [direction*(-6 + .6*i), -1.05*direction, 0])
                self.assertAlmostEqual(distance, .6*i)
                self.assertAlmostEqual(base[i]['cars'][name][2], .065*i)

    def test_light_keeps_geometry_and_timing(self):
        poses, samples, meta = self.prepare(light='overcast')
        self.assertEqual((poses, samples), self.prepare()[:2])
        self.assertEqual([p['capture_sim_s'] for p in poses], self.times)
        self.assertEqual([p['frame_id'] for p in poses], [0, 1])
        self.assertEqual([p['source_frame_id'] for p in poses], [30, 31])
        self.assertEqual([float(s['timestamp']) for s in samples], [0., .1])
        np.testing.assert_allclose(meta['K'], np.diag([3, 3, 1]) @ self.cal['K'])

    def test_mismatched_flight_conditions_and_out_of_frame_rejected(self):
        for change in (dict(altitude_m=60), dict(uav_speed_m_s=3), dict(mount_deg=90)):
            with self.subTest(**change), self.assertRaises(ValueError):
                self.prepare(**change)
        with self.assertRaises(ValueError):
            sweep.changes(self.run, dict(id='04', altitude_m=40, speed_m_s=3, camera_tilt_deg=0))

    @unittest.skipUnless((sweep.ROOT/'datasets/maneuvers/9437/06/attempt_001/ground_truth.jsonl').is_file()
                         and (sweep.ROOT/'runs/maneuvers/9437/prepared/telemetry.csv').is_file(),
                         'Local Gazebo/PX4 archive required')
    def test_archived_px4_telemetry_at_selected_exposures(self):
        self.run['seed'] = 9437
        self.source = sweep.archive(self.plan, self.run)
        poses, samples, meta = self.prepare()
        self.assertEqual(len(meta['source_sha256']), 8)
        reference = sweep.rows(sweep.ROOT/'runs/maneuvers/9437/prepared/telemetry.csv')
        for i, (sample, frame) in enumerate(zip(samples, poses, strict=True)):
            for key, value in sample.items():
                expected = i/10 if key == 'timestamp' else float(reference[i+30][key])
                self.assertAlmostEqual(float(value), expected, places=9)
            self.assertAlmostEqual(frame['cars']['car_01'][2], i*.065)


if __name__ == '__main__':
    unittest.main()
