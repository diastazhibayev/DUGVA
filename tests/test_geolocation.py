import math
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

    def test_sloped_plane_recovers_known_point_with_camera_offset(self):
        # Ground rises north and falls east. A roof point sits 2 m above it.
        # Camera NED = (3, 4, 1), point NED = (13, 24, 37.9),
        # so the optical ray has components (20, -10, 36.9).
        geolocator = FlatGroundGeolocator(
            self.camera, camera_translation_body_frd_m=(3.0, 4.0, 1.0),
            surface_height_m=2.0, terrain_grade_north=0.1, terrain_grade_east=-0.05,
        )
        u = self.camera.cx + self.camera.fx * 20.0 / 36.9
        v = self.camera.cy - self.camera.fy * 10.0 / 36.9
        result = geolocator.locate(u, v, self.telemetry)
        self.assertAlmostEqual(result.north_m, 13.0)
        self.assertAlmostEqual(result.east_m, 24.0)
        self.assertAlmostEqual(result.slant_range_m, math.hypot(10.0, 20.0, 36.9))
        projected_u, projected_v = geolocator.pixel_at_ground_offset(result.north_m, result.east_m, self.telemetry)
        self.assertAlmostEqual(projected_u, u)
        self.assertAlmostEqual(projected_v, v)

    def test_sloped_plane_rejects_ray_that_points_away_from_it(self):
        geolocator = FlatGroundGeolocator(self.camera, terrain_grade_east=-1.5)
        with self.assertRaisesRegex(ValueError, "does not intersect"):
            geolocator.locate(100.0, 50.0, self.telemetry)


if __name__ == "__main__":
    unittest.main()
