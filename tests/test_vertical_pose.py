"""Check rotations and ground intersections against independent SciPy poses."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from dataset_generator.prepare_framework import camera_sample
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import quaternion_euler
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries


def rotation(angles):
    # Extrinsic x, y, z implements the aerospace product Rz Ry Rx.
    return Rotation.from_euler("xyz", angles, degrees=True)


class VerticalPoseTests(unittest.TestCase):
    locator = FlatGroundGeolocator(CameraModel(1000, 800, 500, 500, 500, 400))

    def assert_pose(self, sample, expected):
        actual = rotation([sample.roll, sample.pitch, sample.yaw])
        self.assertLess((actual.inv() * expected).magnitude(), 1e-13)

    def test_reviewer_midpoint_and_mirrored_pitch(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                endpoints = [(0, sign * 89, 30), (180, sign * 89, -150)]
                series = TelemetrySeries([
                    TelemetrySample(0, 47, 8, 40, *endpoints[0]),
                    TelemetrySample(0.1, 47, 8, 40, *endpoints[1]),
                ])
                sample = series.interpolate(0.05)
                expected = Slerp([0, 0.1], rotation(endpoints))(0.05)
                self.assert_pose(sample, expected)
                point = self.locator.locate(500, 400 + sign * 300, sample)
                # The downward ray has horizontal length 1 and down component 0.6.
                ne = sign * (40 / 0.6) * np.array([np.sqrt(3) / 2, 0.5])
                np.testing.assert_allclose([point.north_m, point.east_m], ne, atol=1e-10, rtol=0)
                for v in (400, 400 - sign * 300):
                    with self.assertRaisesRegex(ValueError, "does not intersect"):
                        self.locator.locate(500, v, sample)

    def test_slerp_crosses_both_poles_with_nonzero_roll(self):
        for sign in (1, -1):
            endpoints = [(27, sign * 85, 62), (-153, sign * 85, -118)]
            reference = Slerp([0, 0.1], rotation(endpoints))
            series = TelemetrySeries([
                TelemetrySample(t, 47, 8, 40, *angles)
                for t, angles in zip([0, 0.1], endpoints)
            ])
            for t in (0, 0.025, 0.05 - 1e-11, 0.05, 0.05 + 1e-11, 0.075, 0.1):
                with self.subTest(sign=sign, t=t):
                    sample = series.interpolate(t)
                    self.assert_pose(sample, reference(t))
                    ray = reference(t).apply([-sign * 0.6, 0.2, 1])
                    ne = ray[:2] * (40 / ray[2])
                    point = self.locator.locate(600, 400 + sign * 300, sample)
                    np.testing.assert_allclose([point.north_m, point.east_m], ne, atol=1e-10, rtol=0)

    def test_quaternion_round_trip_at_near_and_away_from_poles(self):
        pitches = [0, 13, -36, 65, -79]
        for pole in (90, -90):
            pitches.extend(pole + delta for delta in (0, 1e-13, -1e-13, 1e-9, -1e-9, 1e-5, -1e-5))
        for pitch in pitches:
            for roll, yaw in ((0, 30), (37, -142), (179, -179), (-122, 91)):
                with self.subTest(angles=(roll, pitch, yaw)):
                    expected = rotation([roll, pitch, yaw])
                    wxyz = np.roll(expected.as_quat(), 1)
                    for q in (wxyz, -wxyz):
                        actual = rotation(quaternion_euler(q))
                        self.assertLess((actual.inv() * expected).magnitude(), 1e-13)

    def test_camera_export_csv_and_direct_enu_ray(self):
        origin = {"latitude": 47, "longitude": 8}
        cases = []
        for pitch in (12, 90, -90, 90 - 1e-9, -90 - 1e-9):
            expected = rotation([37, pitch, -142])
            # Camera forward, left, up are body down, left, forward.
            axes_ned = expected.apply([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
            flu_to_enu = axes_ned[:, [1, 0, 2]].T * np.array([[1], [1], [-1]])
            sample = camera_sample(len(cases), [0, 0, 40], flu_to_enu, origin)
            cases.append((sample, expected, flu_to_enu, 700 if pitch > 0 else 100))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "telemetry.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=TelemetrySeries.REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerows(sample.as_dict() for sample, *_ in cases)
            series = TelemetrySeries.from_csv(path, strict=True)

        for sample, expected, flu_to_enu, v in cases:
            with self.subTest(timestamp=sample.timestamp):
                loaded = series.interpolate(sample.timestamp)
                self.assert_pose(loaded, expected)
                ray = flu_to_enu @ [1, -(600 - 500) / 500, -(v - 400) / 500]
                self.assertLess(ray[2], 0)
                en = ray[:2] * (-40 / ray[2])
                point = self.locator.locate(600, v, loaded)
                np.testing.assert_allclose([point.east_m, point.north_m], en, atol=1e-10, rtol=0)
