import unittest

from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


class FlatGroundGeolocatorTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraModel.from_fov(100, 100, 90.0, 90.0)
        self.geolocator = FlatGroundGeolocator(self.camera)
        self.telemetry = TelemetrySample(
            0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 0.0
        )

    def test_image_center_projects_below_uav(self):
        result = self.geolocator.locate(50.0, 50.0, self.telemetry)
        self.assertAlmostEqual(result.latitude, 30.0, places=10)
        self.assertAlmostEqual(result.longitude, 70.0, places=10)
        self.assertAlmostEqual(result.north_m, 0.0)
        self.assertAlmostEqual(result.east_m, 0.0)
        self.assertAlmostEqual(result.slant_range_m, 40.0)

    def test_image_right_projects_east_at_zero_yaw(self):
        result = self.geolocator.locate(100.0, 50.0, self.telemetry)
        self.assertAlmostEqual(result.north_m, 0.0, places=8)
        self.assertAlmostEqual(result.east_m, 40.0, places=8)
        self.assertGreater(result.longitude, self.telemetry.longitude)

    def test_image_bottom_projects_south(self):
        result = self.geolocator.locate(50.0, 100.0, self.telemetry)
        self.assertAlmostEqual(result.north_m, -40.0, places=8)
        self.assertAlmostEqual(result.east_m, 0.0, places=8)
        self.assertLess(result.latitude, self.telemetry.latitude)

    def test_yaw_rotates_image_right_toward_south(self):
        east_facing = TelemetrySample(
            0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 90.0
        )
        result = self.geolocator.locate(100.0, 50.0, east_facing)
        self.assertAlmostEqual(result.north_m, -40.0, places=8)
        self.assertAlmostEqual(result.east_m, 0.0, places=8)

    def test_rejects_ray_at_horizon(self):
        rolled = TelemetrySample(0.0, 30.0, 70.0, 40.0, 90.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            self.geolocator.locate(50.0, 50.0, rolled)


if __name__ == "__main__":
    unittest.main()
