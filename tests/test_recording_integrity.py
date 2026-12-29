"""Decoding, synchronization, output safety and terminal status contracts."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from uav_monitoring.cli import _config, build_parser, main
from uav_monitoring.config import PipelineConfig
from uav_monitoring.models import BoundingBox, TrackedDetection
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.replay import ReplayTracker
from uav_monitoring.runtime import make_monitoring_worker
from uav_monitoring.state import MonitoringState
from uav_monitoring.vision import UltralyticsBotSort, resolve_tracker_config


class Capture:
    """Controlled capture with timing and container metadata independent of decoding."""

    def __init__(self, milliseconds, expected):
        self.times = milliseconds
        self.expected = expected
        self.position = -1
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.times[self.position]
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_COUNT: self.expected,
        }[prop]

    def read(self):
        self.position += 1
        if self.position == len(self.times):
            return False, None
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class Tracker:
    def track(self, frame):
        return [TrackedDetection(7, 2, "car", .95, BoundingBox(20, 10, 44, 38))], frame


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "source.avi"
        self.video.write_bytes(b"original")
        self.csv = self.root / "flight.csv"
        self.csv.write_text(
            "timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
            "0,47,8,30,0,0,0\n0.4,47,8,30,0,0,0\n"
        )
        self.config = PipelineConfig(
            self.video, self.csv, horizontal_fov_deg=90, vertical_fov_deg=90,
            filter_geolocation=True, output_jsonl=self.root / "targets.jsonl",
        )
        self.pipeline = VideoPipeline(self.config, tracker=Tracker())

    def process(self, milliseconds, expected, **options):
        capture = Capture(milliseconds, expected)
        with patch("cv2.VideoCapture", return_value=capture):
            result = self.pipeline.run(**options)
        self.assertTrue(capture.released)
        return result

    def test_empty_truncated_extra_and_unverified(self):
        for frames, expected in [([], 0), ([], 3), ([0, 40], 100), ([0, 40], 1)]:
            with self.subTest(frames=frames, expected=expected):
                summary = self.process(frames, expected)
                self.assertEqual(summary.frames_read, len(frames))
                self.assertEqual(summary.frames_expected, expected or None)
                self.assertEqual(summary.status, "incomplete")
                with self.assertRaises(RuntimeError):
                    summary.require_complete()
        valid = self.process([0, 40], 2)
        valid.require_complete()
        self.assertEqual(valid.status, "finished")
        for expected in [0, -1, float("nan"), float("inf"), 1.5]:
            self.config.strict = False
            unknown = self.process([0], expected)
            self.assertIsNone(unknown.frames_expected)
            self.assertEqual(unknown.status, "finished")
            with self.assertRaisesRegex(RuntimeError, "verified"):
                unknown.require_complete()
            self.config.strict = True
            self.assertEqual(self.process([0], expected).status, "incomplete")

    def test_stop_is_separate_from_failed_decode(self):
        event = threading.Event()
        self.config.strict = True
        result = self.process([0, 40], 100, stop_event=event, on_frame=lambda *_: event.set())
        self.assertEqual(result.frames_read, 1)
        self.assertEqual(result.status, "stopped")
        self.assertIsNone(result.integrity_error)
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            result.require_complete()
        state = MonitoringState()
        state.start()
        state.finish(result.as_dict())
        self.assertEqual(state.snapshot()["status"], "stopped")

    def test_bad_pts_have_tracks_but_no_pose_and_previous_good_time_is_retained(self):
        times = [0, 40, 40, 0, -1, float("nan"), float("inf"), 20, 80]
        summary = self.process(times, len(times))
        self.assertEqual(summary.timestamp_errors, 6)
        self.assertEqual(summary.status, "finished")
        with self.assertRaisesRegex(RuntimeError, "verified"):
            summary.require_complete()
        rows = [json.loads(line) for line in self.config.output_jsonl.read_text().splitlines()]
        self.assertEqual(len(rows), len(times))
        for row in rows[2:-1]:
            target, = row["targets"]
            self.assertEqual(target["tracking_id"], 7)
            self.assertEqual(row["synchronization"]["code"], "invalid_video_timestamp")
            self.assertIsNone(row["timestamp"])
            self.assertEqual(row["uav"], {})
            self.assertIsNone(target["latitude"])
            self.assertIsNone(target["longitude"])
            self.assertNotIn("filtered_geolocation", target)
        for i, t in [(0, 0.0), (1, .04), (8, .08)]:
            self.assertEqual(rows[i]["timestamp"], t)
            self.assertEqual(rows[i]["synchronization"]["status"], "interpolated")
            self.assertIn("filtered_geolocation", rows[i]["targets"][0])
        self.config.strict = True
        self.assertEqual(self.process(times, len(times)).status, "incomplete")

    def test_stride_validates_every_decoded_pts(self):
        self.config.frame_stride = 2
        self.config.strict = True
        valid = self.process([0, 40, 80, 120], 4)
        valid.require_complete()
        self.assertEqual(valid.frames_processed, 2)
        self.assertEqual(valid.frames_read, 4)
        result = self.process([0, 0, 80, 120], 4)
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.timestamp_errors, 1)

    def test_cli_nonzero_with_structured_diagnostics(self):
        for times, expected, extra in [([0, 40], 100, []), ([0, 0], 2, ["--strict"])]:
            output, errors = io.StringIO(), io.StringIO()
            with patch("cv2.VideoCapture", return_value=Capture(times, expected)), \
                    patch("uav_monitoring.pipeline.UltralyticsBotSort", return_value=Tracker()), \
                    patch("cv2.VideoWriter"), redirect_stdout(output), redirect_stderr(errors):
                status = main(["run", "--quiet", "--video", str(self.video),
                               "--output-jsonl", str(self.config.output_jsonl),
                               "--output-video", str(self.root / "preview.mp4"), *extra])
            self.assertEqual(status, 1)
            self.assertIn("incomplete", errors.getvalue())
            summary = json.loads(output.getvalue())["summary"]
            self.assertEqual(summary["status"], "incomplete")
            self.assertEqual(summary["frames_expected"], expected)
            self.assertEqual(summary["frames_read"], 2)

    def test_worker_reports_incomplete_and_closes_streams(self):
        try:
            from fastapi.testclient import TestClient
            from uav_monitoring.api import create_app
        except ImportError:
            self.skipTest("API tests require FastAPI and httpx")
        state = MonitoringState()
        with patch("cv2.VideoCapture", return_value=Capture([0, 0], 100)):
            make_monitoring_worker(self.pipeline, state)(threading.Event())
        with TestClient(create_app(state=state)) as client:
            health = client.get("/health").json()
            self.assertFalse(health["ok"])
            self.assertEqual(health["status"], "incomplete")
            self.assertEqual(health["summary"]["frames_read"], 2)
            self.assertEqual(health["summary"]["frames_expected"], 100)
            self.assertEqual(health["summary"]["timestamp_errors"], 1)
            self.assertEqual(health["synchronization"]["code"], "invalid_video_timestamp")
            self.assertIn(b"image/jpeg", client.get("/video-feed").content)
            with client.websocket_connect("/ws") as ws:
                message = ws.receive_json()
                self.assertEqual(message["status"], "incomplete")
                self.assertIsNone(message["video_timestamp"])

    def test_aliases_rejected_before_opening_outputs(self):
        for name in ("output_jsonl", "output_video"):
            for path in (self.video, self.csv, Path(self.config.model),
                         Path(resolve_tracker_config(self.config.tracker))):
                with self.subTest(name=name, path=path):
                    config = PipelineConfig(self.video, self.csv, **{name: path})
                    with self.assertRaisesRegex(ValueError, "conflicts"):
                        config.validate()
        for field in ("camera_calibration_path", "uncertainty_path",
                      "reference_map_path", "map_weights_path"):
            config = PipelineConfig(self.video, self.csv, output_video=self.csv.with_suffix(".json"))
            setattr(config, field, config.output_video)
            with self.assertRaisesRegex(ValueError, field):
                config.validate()
        self.config.output_video = self.root / "folder" / ".." / "targets.jsonl"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.pipeline.run()
        self.assertFalse(self.config.output_jsonl.exists())
        self.config.output_video = self.video
        with patch("cv2.VideoCapture") as opening, self.assertRaisesRegex(ValueError, "conflicts"):
            self.pipeline.run()
        opening.assert_not_called()
        self.assertFalse(self.config.output_jsonl.exists())
        self.assertEqual(self.video.read_bytes(), b"original")

    def test_symlink_and_hardlink_conflicts(self):
        for method in ("hardlink_to", "symlink_to"):
            with self.subTest(method=method):
                dest = self.root / method
                try:
                    getattr(dest, method)(self.video)
                except (OSError, NotImplementedError):
                    self.skipTest(f"{method} unavailable")
                config = PipelineConfig(self.video, output_jsonl=dest)
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    VideoPipeline(config, tracker=Tracker()).run()
                self.assertEqual(dest.read_bytes(), b"original")
                config = PipelineConfig(self.csv, output_jsonl=self.video, output_video=dest)
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    config.validate()

    def test_replay_source_protected(self):
        original = self.root / "original.jsonl"
        original.write_text("untouched")
        self.config.output_jsonl = original
        replay = ReplayTracker(original)
        self.addCleanup(replay.close)
        with self.assertRaisesRegex(ValueError, "extra_input"):
            VideoPipeline(self.config, tracker=replay).run()
        self.assertEqual(original.read_text(), "untouched")

    def test_cli_json_only_and_cpu_budget(self):
        parser = build_parser()
        args = ["run", "--video", str(self.video)]
        original = _config(parser.parse_args(args), realtime=False)
        self.assertEqual(original.output_video, Path("runs/annotated.mp4"))
        options = _config(parser.parse_args(args + ["--cpu-threads", "4", "--no-output-video"]),
                          realtime=False)
        options.validate()
        self.assertEqual(options.cpu_threads, 4)
        self.assertIsNone(options.output_video)
        options.device = "cuda:0"
        with self.assertRaisesRegex(ValueError, "requires CPU"):
            options.validate()
        self.config.cpu_threads = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.config.validate()

    def test_json_only_avoids_unused_render(self):
        output = Mock(boxes=None)
        frame = np.zeros((48, 64, 3), np.uint8)
        with patch.dict("sys.modules", {"ultralytics": Mock()}):
            tracker = UltralyticsBotSort("unused", annotate=False)
            tracker._model.track.return_value = [output]
            detections, preview = tracker.track(frame)
            self.assertEqual(detections, [])
            self.assertIs(preview, frame)
            output.plot.assert_not_called()
            tracker = UltralyticsBotSort("unused", annotate=True)
            tracker._model.track.return_value = [output]
            tracker.track(frame)
            output.plot.assert_called_once()
