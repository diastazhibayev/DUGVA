"""Synthetic and archived checks of the camera and instance label conventions."""
import unittest

import numpy as np

from simulation.blender_v2 import replay
from scripts.verify_blender_v2 import visible


class TestBlenderProjection(unittest.TestCase):
    def setUp(self):
        self.cal = dict(width=640, height=360, distortion_model='none', hfov_deg=90,
                        K=[[320, 0, 320], [0, 320, 180], [0, 0, 1]])
        self.K = replay.intrinsic(self.cal, 640, 360)

    def test_camera_and_image_axes(self):
        M = replay.BLENDER_TO_FLU
        np.testing.assert_allclose(M.T @ M, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(M), 1)
        np.testing.assert_array_equal(M @ [0, 0, -1], [1, 0, 0])
        np.testing.assert_array_equal(M @ [0, 1, 0], [0, 0, 1])
        pts = [[10, 0, 0], [10, -1, 0], [10, 0, 2]]
        expected = np.array([[320, 180], [352, 180], [320, 116]])
        for scale in (1, 3):
            K = replay.intrinsic(self.cal, 640*scale, 360*scale)
            np.testing.assert_allclose(replay.project(pts, np.zeros(3), np.eye(3), K), expected*scale)

    def test_oblique_world_transform(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pix = replay.project([[11., 30., 1.]], np.array([10., 20., 3.]), rotation, self.K)
        np.testing.assert_allclose(pix, [[352., 244.]])

    def test_calibration_and_fov(self):
        with self.assertRaises(ValueError):
            replay.intrinsic(self.cal, 640, 480)
        for change in [dict(hfov_deg=100), dict(distortion_model='plumb_bob')]:
            with self.assertRaises(ValueError):
                replay.intrinsic({**self.cal, **change}, 640, 360)
        for point in [[-1, 0, 0], [0, 1, 0], [np.nan, 0, 0]]:
            with self.assertRaises(ValueError):
                replay.project([point], np.zeros(3), np.eye(3), self.K)
        self.assertEqual(replay.bounds([[-1, 2], [4, 8]], 7, 6), [0., 2., 4., 6.])
        with self.assertRaises(ValueError):
            replay.bounds([[-4, 2], [-1, 8]], 7, 6)

    @unittest.skipUnless((replay.DATA/'ground_truth.jsonl').is_file(), 'Local archive required')
    def test_archived_geometry(self):
        cal, poses = replay.poses_707()
        self.assertEqual(len(poses), 300)
        self.assertEqual((poses[0]['capture_sim_s'], poses[-1]['capture_sim_s']), (26., 55.9))
        self.assertEqual(cal['width'], 640)
        for name in replay.CARS:
            self.assertAlmostEqual(poses[-1]['cars'][name][2], .65*29.9, delta=.01)


class TestMasks(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[1, 1, 0, 0, 2, 2], [1, 1, 0, 0, 2, 2]])
        self.boxes = dict(car_01=[0, 0, 3, 2], car_02=[4, 0, 6, 2])
        self.seen = dict(car_01=dict(visible_pixels=4, visible_box=[0, 0, 2, 2]),
                         car_02=dict(visible_pixels=4, visible_box=[4, 0, 6, 2]))

    def test_one_pixel_partial_occlusion(self):
        self.assertEqual(visible(self.ids, self.boxes, self.seen)[0], (4, 0, 1))

    def test_bad_mask_or_labels(self):
        for ids in (self.ids * 2, self.ids[:, ::-1], self.ids % 2):
            with self.assertRaises(ValueError):
                visible(ids, self.boxes, self.seen)
        self.seen['car_01']['visible_pixels'] = 6
        with self.assertRaises(ValueError):
            visible(self.ids, self.boxes, self.seen)
