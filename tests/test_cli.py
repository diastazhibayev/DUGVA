import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from uav_monitoring.cli import build_parser, _config


class CliTests(unittest.TestCase):
    def test_motion_profile_and_detector_size(self):
        from uav_monitoring.vision import resolve_tracker_config
        args = build_parser().parse_args(['run', '--video', 'test.mp4', '--imgsz', '960',
                                         '--tracker', 'botsort_motion.yaml'])
        config = _config(args, realtime=False)
        self.assertTrue(Path(resolve_tracker_config(config.tracker)).is_file())
        self.assertEqual(config.imgsz, 960)
        config.imgsz = 959
        with self.assertRaisesRegex(ValueError, 'imgsz'):
            config.validate(require_inputs=False)

    def test_detection_only_needs_no_telemetry(self):
        args = build_parser().parse_args(["run", "--video", "footage.mp4"])
        config = _config(args, realtime=False)
        self.assertIsNone(config.telemetry_path)
        self.assertEqual(config.confidence,.3)
        config.validate(require_inputs=False)

    def test_geolocation_requires_explicit_camera_fov(self):
        args = build_parser().parse_args(["run","--video","footage.mp4","--telemetry","flight.csv"])
        config = _config(args,realtime=False)
        with self.assertRaisesRegex(ValueError,"explicitly"):
            config.validate(require_inputs=False)

    def test_old_command_removed(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["serve-sim"])
