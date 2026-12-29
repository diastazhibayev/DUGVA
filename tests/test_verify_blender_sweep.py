"""Independent clock, mounting, mesh and paired-condition checks for the V2 sweep."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import verify_blender_sweep as audit


class SweepGeometry(unittest.TestCase):
    def test_clock_coverage_and_quaternion_sign(self):
        clock = np.array([1., 1.02])
        xyz = [[0, 0, 0], [3, 4, 12]]
        q = [[1, 0, 0, 0], [-1, 0, 0, 0]]
        p, r = audit.interpolate(clock, np.array([1., 1.01]), xyz, q, .04)
        np.testing.assert_allclose(p[1], [1.5, 2., 6.])
        np.testing.assert_allclose(r[1], np.eye(3))
        self.assertAlmostEqual(audit.speed(p, np.array([1., 1.01])), 250.)
        for t, gap in [([.99, 1.], .04), ([1., 1.03], .04), ([1., 1.01], .01), ([1., 1.], .04)]:
            with self.assertRaises(ValueError):
                audit.interpolate(clock, np.array(t), xyz, q, gap)

    def test_pitch_is_off_nadir_and_uses_the_local_axis(self):
        row = dict(latitude=47., longitude=8., altitude=40., roll=0., pitch=30., yaw=90.)
        p, r = audit.decode_telemetry([row], dict(latitude=47., longitude=8.))
        np.testing.assert_allclose(p[0], [0, 0, 40])
        np.testing.assert_allclose(r[0, :, 0], [.5, 0, -np.sqrt(.75)], atol=1e-12)
        np.testing.assert_allclose(r[0, :, 1], [0, 1, 0], atol=1e-12)

    def test_full_box_between_mesh_anchors_and_outer_envelope(self):
        pose = dict(camera=[0, 0, 20], R=[[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
                    cars={'car_01': ([0., 0., 0.], np.eye(3), 0.)})
        K = [[100, 0, 200], [0, 100, 100], [0, 0, 1]]
        good = np.array([188., 94.8, 212., 105.2])
        audit.check_projection(pose, 'car_01', good, K)
        for delta in ([1, 0, 1, 0], [0, 1, 0, -1], [-2, 0, 2, 0]):
            with self.assertRaises(ValueError):
                audit.check_projection(pose, 'car_01', good+delta, K)

    def test_active_ids_and_partial_silhouettes(self):
        ids = np.array([[0, 1, 0, 2], [0, 1, 2, 2]], np.float32)
        boxes = dict(car_01=[0, 0, 3, 2], car_02=[2, 0, 4, 2])
        instances = dict(car_01=dict(visible_box=[1, 0, 2, 2], visible_pixels=2),
                         car_02=dict(visible_box=[2, 0, 4, 2], visible_pixels=3))
        self.assertEqual(audit.visible(ids, boxes, instances, sorted(boxes))[0], [2, 3])
        del boxes['car_02'], instances['car_02']
        with self.assertRaises(ValueError):
            audit.visible(ids, boxes, instances, ['car_01'])
        ids[ids == 2] = 0
        self.assertEqual(audit.visible(ids, boxes, instances, ['car_01'])[0], [2])
        instances['car_01']['visible_pixels'] = 1
        with self.assertRaises(ValueError):
            audit.visible(ids, boxes, instances, ['car_01'])


class SweepPairing(unittest.TestCase):
    def test_watch_accepts_out_of_order_completed_series(self):
        a, b = dict(id='base_1'), dict(id='base_2')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in (a, b):
                (root/run['id']).mkdir()
            (root/'base_1'/'truth.tmp').touch()
            (root/'base_2'/'truth.jsonl').touch()
            with patch.object(audit.time, 'sleep', side_effect=lambda _: (root/'base_1'/'truth.jsonl').touch()):
                self.assertEqual(list(audit.ready_renders(root, [a, b], True)), [b, a])

    def test_light_requires_same_geometry_and_changed_pixels(self):
        base = dict(id='base_1', seed=1, scenario='06', light='day', mount_deg=25, car_speed_m_s=.65)
        cloud = dict(base, id='cloud_1', light='overcast')
        contrasts = dict(light=['base', 'cloud'], tilt=['base'], car_speed=['base'])
        plan = dict(runs=[base, cloud], contrasts=contrasts)
        render = dict(pixels_sha256='day', boxes_sha256='mesh', id_pixels_sha256='mask')
        a = dict(telemetry_sha256='telemetry', poses_sha256='pose', render=render)
        b = dict(a, render=None)
        results = dict(base_1=a, cloud_1=b)
        self.assertFalse(audit.check_contrasts(plan, results)[0]['renders_checked'])
        b['render'] = dict(render, pixels_sha256='overcast')
        self.assertTrue(audit.check_contrasts(plan, results)[0]['renders_checked'])
        for k in ('boxes_sha256', 'id_pixels_sha256', 'pixels_sha256'):
            b['render'][k] = 'changed' if k != 'pixels_sha256' else 'day'
            with self.assertRaises(ValueError):
                audit.check_contrasts(plan, results)
            b['render'] = dict(render, pixels_sha256='overcast')
        cloud['car_speed_m_s'] = 3
        with self.assertRaises(ValueError):
            audit.check_contrasts(plan, results)
