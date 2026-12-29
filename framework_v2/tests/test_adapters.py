"""Offline adapter checks. Set UAV_EVENTS_TEST_707=1 for the full local CPU run."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from uav_events.adapters import Pose, Projector, Retracker, VideoSource, Vision
from uav_events.engine import Incomplete
from uav_events.vision import _unpack
from uav_monitoring.config import PipelineConfig
from uav_monitoring.models import BoundingBox, TrackedDetection


def target():
    return {"class": "car", "class_id": 3, "confidence": 0.875, "tracking_id": 7,
            "bbox": dict(x1=740.0, y1=390.0, x2=760.0, y2=410.0)}


class TestAdapters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.write("input.avi", "")
        self.camera = self.write("camera.json", json.dumps({
            "width": 1000, "height": 800, "K": [[500, 0, 500], [0, 500, 400], [0, 0, 1]]
        }))
        self.uav = dict(timestamp=1., latitude=47., longitude=8., altitude=100.,
                        roll=0., pitch=0., yaw=0.)

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def config(self, **kwargs):
        return PipelineConfig(self.video, camera_calibration_path=self.camera, **kwargs)

    def test_projection_and_independent_manual_marker(self):
        p = Projector(self.config(filter_geolocation=True), 1000, 800)
        original = target()
        first = p(0, 1., self.uav, [original])[0]
        self.assertEqual(first["east_m"], 50.)
        self.assertEqual(first["north_m"], 0.)
        self.assertGreater(first["longitude"], 8.)
        self.assertEqual(first["filtered_geolocation"]["status"], "initialized")
        self.assertEqual(p.point(752, 400, self.uav, 1.)["east_m"], 50.4)
        self.assertIn("geolocation_error", p.point(-1, 0, self.uav, 1.))
        self.assertIn("geolocation_error", p.point(20, 20, dict(self.uav, timestamp=-1.), -1.))
        second = p(1, 1.1, dict(self.uav, timestamp=1.1), [original])[0]
        self.assertEqual(second["filtered_geolocation"]["east_velocity_m_s"], 0.)
        self.assertEqual(original, target())
        with self.assertRaises(ValueError):
            p(0, 1., self.uav, [])

    def test_recalculate_anchor_and_surface(self):
        p = Projector(self.config(geolocation_anchor="bottom_center", surface_height_m=2), 1000, 800)
        t = p(0, 1., self.uav, [target()])[0]
        self.assertEqual(t["geolocation_pixel"], {"u": 750., "v": 410., "anchor": "bottom_center"})
        self.assertEqual(t["east_m"], 49.)
        self.assertAlmostEqual(t["north_m"], -1.96)

    def test_geometric_failures_preserve_detection(self):
        p = Projector(self.config(), 1000, 800)
        for uav in ({}, dict(self.uav, timestamp=1.1), dict(self.uav, pitch=180.),
                    dict(self.uav, altitude=0), dict(self.uav, longitude=float("nan"))):
            t = p(0, 1., uav, [target()])[0]
            self.assertEqual(t["tracking_id"], 7)
            self.assertIsNone(t["latitude"])
            self.assertIn("geolocation_error", t)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            Projector(self.config(), 500, 400)

    def test_video_only_and_cached_fields_never_leak(self):
        cfg = PipelineConfig(self.video)
        uav, sync = Pose(cfg)(5, .5)
        self.assertEqual((uav, sync), ({}, {"status": "no_telemetry"}))
        bad = dict(target(), north_m=10., latitude=47., frame_id=777, uncertainty={},
                   filtered_geolocation={}, evaluation={"error_m": 42})
        t = Projector(cfg, 1000, 800)(5, .5, uav, [bad])[0]
        self.assertEqual(t["tracking_id"], 7)
        self.assertEqual(t["timestamp"], .5)
        self.assertEqual(t["frame_id"], 5)
        self.assertIsNone(t["latitude"])
        self.assertTrue({"north_m", "filtered_geolocation", "evaluation", "uncertainty"}.isdisjoint(t))

    def test_relative_mode_has_no_global_coordinates(self):
        src = self.write("relative.csv", "timestamp,altitude,roll,pitch,yaw\n"
                         "0,90,0,0,359\n1,110,0,0,1\n")
        config = self.config(telemetry_path=src, strict=True, filter_geolocation=True)
        sync = Pose(config, relative=True)
        uav, info = sync(3, .5)
        self.assertEqual(info["status"], "interpolated")
        self.assertEqual(uav["altitude"], 100.)
        self.assertNotIn("longitude", uav)
        self.assertNotIn("latitude", uav)
        relative = Projector(config, 1000, 800, relative=True, pose=sync)
        t = relative(3, .5, uav, [target()])[0]
        self.assertAlmostEqual(t["east_m"], 50.)
        self.assertAlmostEqual(t["north_m"], 0.)
        self.assertIsNone(t["latitude"])
        self.assertIsNone(t["longitude"])
        self.assertNotIn("filtered_geolocation", t)
        with self.assertRaises(ValueError):
            Pose(config, relative=False)
        with self.assertRaises(ValueError):
            Projector(config, 1000, 800, relative=False, pose=sync)
        src.write_text("timestamp,altitude,roll,pitch,yaw\n1,90,0,0,0\n0,100,0,0,0")
        with self.assertRaises(ValueError):
            Pose(config, relative=True)

    def test_interpolation_bounded_at_both_ends_and_noise(self):
        path = self.write("pose.csv", "timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
                          "0,47,8,100,0,0,0\n.5,47,8,100,0,0,0\n2,47,8,100,0,0,0\n")
        noise = self.write("noise.json", json.dumps(dict(
            pixel_u_px=1., pixel_v_px=1., altitude_m=0., roll_deg=0., pitch_deg=0.,
            yaw_deg=0., north_m=0., east_m=0., time_s=.02)))
        cfg = self.config(telemetry_path=path, uncertainty_path=noise)
        pose = Pose(cfg)
        for t in (-1, None, float("nan"), 1., 2.01):
            uav, sync = pose(9, t)
            self.assertFalse(uav)
            self.assertEqual(sync["status"], "unavailable")
        uav = pose(1, .25)[0]
        p = Projector(cfg, 1000, 800, pose=pose)
        coords = p.point(500., 400., uav, .25)
        self.assertAlmostEqual(coords["uncertainty"]["covariance_ne_m2"][0][0], .04)
        self.assertGreater(coords["uncertainty"]["ellipse95"]["major_m"], .4)
        # The sample at 2 s is usable but timing uncertainty cannot bridge a gap.
        end = p.point(500., 400., pose(2, 2.)[0], 2.)
        self.assertIn("uncertainty_error", end)
        self.assertEqual(end["latitude"], 47.)

    def test_decoder_does_not_synthesise_time_from_fps(self):
        image = np.zeros((3, 5, 3), dtype="uint8")
        for strict, expected in ((False, 4), (True, 4), (False, 5)):
            cv = SimpleNamespace(CAP_PROP_FRAME_WIDTH=0, CAP_PROP_FRAME_HEIGHT=1,
                                 CAP_PROP_FPS=2, CAP_PROP_FRAME_COUNT=3,
                                 CAP_PROP_POS_MSEC=4, error=RuntimeError)
            times = iter([0., 500., 500., 1500.])
            cap = Mock()
            cap.get.side_effect = lambda k: next(times) if k == 4 else [5, 3, 2, expected][k]
            cap.read.side_effect = [(True, image)] * 4 + [(False, None)]
            cv.VideoCapture = Mock(return_value=cap)
            with patch.dict(sys.modules, cv2=cv):
                src = VideoSource(self.config(strict=strict))
                if strict or expected != 4:
                    with self.assertRaises(Incomplete):
                        list(src)
                else:
                    self.assertEqual([t for _, t, _ in src], [0., .5, None, 1.5])
            cap.release.assert_called()

    def test_offline_and_legacy_class_ids(self):
        with self.assertRaises(FileNotFoundError):
            Vision(self.config(model=str(self.root / "absent.pt")))
        row = dict(category="car", bbox=[1, 2, 3, 4], confidence=.75)
        self.assertEqual(_unpack(row, {"car": 3})[0], 3)
        with self.assertRaises(ValueError):
            _unpack(row, {})
        with self.assertRaises(ValueError):
            _unpack(dict(row, class_id=5), {"car": 3})
        with self.assertRaises(ValueError):
            _unpack(dict(row, confidence=float("nan")), {"car": 3})
        with self.assertRaises(ValueError):
            _unpack(dict(row, bbox=[3, 2, 1, 4]), {"car": 3})

    def test_per_session_tracker_id_and_detector_class(self):
        state = SimpleNamespace(_count=27)
        info = SimpleNamespace(BaseTrack=state)
        model = self.write("local.pt", "")
        def predict(_):
            state._count += 1
            return [TrackedDetection(state._count, 3, "car", .875, BoundingBox(1, 2, 3, 4))], None
        vision = SimpleNamespace(
            _model=SimpleNamespace(names={3: "car"}),
            detector_boxes=[dict(bbox=[1, 2, 3, 4], category="car", confidence=.875)],
            track=predict)
        with (patch.dict(sys.modules, {"ultralytics.trackers.basetrack": info}),
              patch("uav_events.vision._local_tracker", return_value=(Path("tracker"), SimpleNamespace())),
              patch("uav_events.vision.UltralyticsBotSort", return_value=vision)):
            cfg = self.config(model=str(model))
            a, b = Vision(cfg), Vision(cfg)
            for session, index in [(a, 0), (b, 0), (a, 1), (b, 1)]:
                raw, tracks = session(index, None)
                self.assertEqual(raw[0]["class_id"], 3)
                self.assertEqual(tracks[0]["class"], "car")
                self.assertEqual(tracks[0]["tracking_id"], index + 1)
                self.assertEqual(state._count, 27)
            with self.assertRaises(ValueError):
                a(1, None)

    def test_empty_cache_advances_tracker_and_pending_box_has_no_id(self):
        fake = Mock()
        fake.update.return_value = []
        modules = {
            "ultralytics.trackers.basetrack": SimpleNamespace(BaseTrack=SimpleNamespace(_count=0)),
            "ultralytics.trackers.track": SimpleNamespace(TRACKER_MAP={"bytetrack": lambda args: fake}),
            "ultralytics.engine.results": SimpleNamespace(Boxes=lambda array, shape: array),
        }
        args = SimpleNamespace(tracker_type="bytetrack")
        with (patch.dict(sys.modules, modules), patch("uav_events.vision._local_tracker", return_value=(None, args))):
            tracker = Retracker(self.config(), {"car": 3})
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            self.assertEqual(tracker(0, frame, []), ([], []))
            self.assertEqual(fake.update.call_args.args[0].shape, (0, 6))
            row = dict(category="car", bbox=[1., 2., 3., 4.], confidence=.875)
            _, targets = tracker(1, frame, [row])
            self.assertIsNone(targets[0]["tracking_id"])
            self.assertEqual(targets[0]["class_id"], 3)
            self.assertNotIn("class_id", row)


@unittest.skipUnless(os.environ.get("UAV_EVENTS_TEST_707") == "1", "optional local YOLO regression")
class Flight707(unittest.TestCase):
    def test_live_and_cached_vision(self):
        from uav_events.demo import ARCHIVE, PROFILE, ROOT, read, verify_input
        from uav_events.sessions import digest, vision_only

        profile = read(PROFILE)
        model = (ROOT / "runs/detection_lab/weights/visdrone_yolo11n" /
                 "7207f1d976e1e88a3806e8aadc438424d6375237/best.pt")
        self.assertEqual(digest(model), profile["profile"]["weights_sha256"])
        archive = ARCHIVE / "ground/targets.jsonl"
        verify_input(archive, profile)
        cfg = PipelineConfig(
            ARCHIVE / "prepared/video.avi", model=str(model), classes=(3, 4, 5, 8),
            strict=True, tracker="botsort_motion.yaml", device="cpu", cpu_threads=2, imgsz=960,
        )
        self.assertEqual(digest(cfg.video_path), profile["video_sha256"])
        cache = ROOT / "framework_v2/.work/yolo-test"
        cache.mkdir(parents=True, exist_ok=True)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": str(cache), "MPLCONFIGDIR": str(cache)}):
            import cv2
            import torch

            torch.manual_seed(42)
            torch.set_num_threads(2)
            cv2.setNumThreads(2)
            cv2.setRNGSeed(42)
            live = Vision(cfg)
            replay = Retracker(cfg, {"car": 3, "van": 4, "truck": 5, "bus": 8})
            video = VideoSource(cfg)
            self.addCleanup(video.close)
            self.assertEqual(video.expected, 300)
            observations = 0
            with archive.open(encoding="utf8") as rows:
                for (fid, ts, frame), line in zip(video, rows, strict=True):
                    row = json.loads(line)
                    self.assertEqual((fid, ts), (row["frame_id"], row["timestamp"]))
                    boxes, expected = vision_only(row)
                    actual = live(fid, frame)
                    self.assertEqual(actual[1], expected, f"Live tracking changed at {fid}")
                    self.assertEqual(actual, replay(fid, frame, boxes), f"Cache mismatch at {fid}")
                    observations += len(expected)
            self.assertEqual(observations, 574)


if __name__ == "__main__":
    unittest.main()
