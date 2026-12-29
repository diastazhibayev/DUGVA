"""Exercise the live preview using synthetic images, with no camera or model."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from uav_events.live_preview import LivePreview, _jpeg
from uav_events.edge import Capture, StreamWriter, analyze
from uav_monitoring.config import PipelineConfig


def result(i, skip=0):
    return dict(frame_id=i, source_frame=10+i, timestamp=i/10, skipped=skip,
                capture_to_result_ms=21.2, fps=9.5, uav={"unused": 1}, source_id="private",
                targets=[dict(tracking_id=i, confidence=.76, **{"class": "car"},
                              east_m=11+i, north_m=12,
                              bbox=dict(x1=3, y1=4, x2=20, y2=24),
                              evaluation={"error_m": 4.6})])


def request(server, path, method="GET", headers=None):
    client = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
    try:
        client.request(method, path, headers=headers or {})
        res = client.getresponse()
        return res.status, res.headers, res.read()
    finally:
        client.close()


class PreviewTests(unittest.TestCase):
    def test_engine_publishes_aligned_snapshot_even_after_skips(self):
        cfg = PipelineConfig(video_path=Path("."), horizontal_fov_deg=90, vertical_fov_deg=60)
        def vision(i, bgr):
            return [], [dict(result(i)["targets"][0], class_id=3)]
        def frame(i):
            pose = dict(timestamp=i/10, altitude=30., latitude=45., longitude=10.,
                        pitch=0., yaw=0., roll=0.)
            return Capture(i, i/10, monotonic(), 100+i/10,
                           np.zeros((32, 48, 3), dtype=np.uint8), pose,
                           dict(status="held", age_s=.045))

        with LivePreview() as preview:
            sink = StreamWriter("fixture", preview=preview)
            report = analyze([frame(0), frame(4)], cfg, vision, sink, live=True)
            self.assertEqual(report["stats"]["frames_skipped"], 3)
            packet = json.loads(request(preview, "/api/latest")[2])
            self.assertEqual(packet["source_frame"], 4)
            self.assertEqual(packet["frame_id"], 1)
            self.assertEqual(packet["input_kind"], "camera")
            self.assertEqual(packet["skipped_total"], 3)
            self.assertEqual(packet["pose_age_ms"], 45)
            self.assertEqual(packet["targets"][0]["tracking_id"], 1)
            self.assertIsInstance(packet["targets"][0]["latitude"], float)
            self.assertNotIn("captured_unix_s", packet)
            self.assertGreaterEqual(packet["capture_to_result_ms"], 0)

    def test_immutable_packet_and_last_only(self):
        with LivePreview() as preview:
            self.assertEqual(preview.url, f"http://127.0.0.1:{preview.server_port}/")
            self.assertEqual(request(preview, "/api/latest")[0], 204)
            image = np.full((72, 160, 3), [4, 40, 230], dtype=np.uint8)
            data = result(2, 1)
            with patch("uav_events.live_preview._jpeg", wraps=_jpeg) as encode:
                preview.update(image, data)
                image[:] = 0
                data["targets"][0]["bbox"]["x1"] = 600
                self.assertEqual(encode.call_count, 0)
                code, headers, body = request(preview, "/api/latest")
                self.assertEqual(code, 200)
                self.assertEqual(headers["Cache-Control"], "no-store")
                first = json.loads(body)
                self.assertEqual(first["targets"][0]["bbox"]["x1"], 3)
                self.assertNotIn("evaluation", first["targets"][0])
                self.assertNotIn("source_id", first)
                self.assertEqual(first["source_frame"], 12)
                with Image.open(BytesIO(base64.b64decode(first["jpeg"]))) as jpeg:
                    self.assertEqual(jpeg.size, (160, 72))
                    np.testing.assert_allclose(jpeg.getpixel((1, 1)), (230, 40, 4), atol=4)
                self.assertEqual(request(preview, "/api/latest")[0], 200)
                self.assertEqual(request(preview, "/api/latest?after=1")[0], 204)
                self.assertEqual(encode.call_count, 1)
                preview.update(image[:, ::-1], result(3, 1))
                preview.update(image, result(7, 3))
                last = json.loads(request(preview, "/api/latest?after=1")[2])
                self.assertEqual(last["source_frame"], 17)
                self.assertEqual(last["skipped_total"], 5)
                self.assertEqual(last["version"], 3)
                self.assertEqual(encode.call_count, 2)
        preview.close()
        self.assertFalse(preview._thread.is_alive())
        self.assertIsNone(preview.latest())

    def test_no_capture_actions_or_foreign_origin(self):
        with LivePreview() as preview:
            for path in ("/", "/live.js", "/live.css"):
                self.assertEqual(request(preview, path)[0], 200)
            self.assertEqual(request(preview, "/api/session")[0], 404)
            self.assertEqual(request(preview, "/api/latest", method="POST")[0], 405)
            self.assertEqual(request(preview, "/api/latest", headers={"Origin":"https://example.org"})[0], 403)
            self.assertEqual(request(preview, "/api/latest", headers={"Host":"example.org"})[0], 403)
            with self.assertRaises(ValueError):
                preview.update(np.zeros((4, 4), dtype=np.uint8), result(0))

    def test_encoder_never_blocks_producer(self):
        started, release = Event(), Event()
        def slow(image):
            started.set()
            if not release.wait(5):
                raise TimeoutError()
            return _jpeg(image)

        with LivePreview() as preview, ThreadPoolExecutor(2) as pool:
            img = np.zeros((30, 50, 3), dtype=np.uint8)
            preview.update(img, result(0))
            with patch("uav_events.live_preview._jpeg", side_effect=slow):
                reading = pool.submit(request, preview, "/api/latest")
                try:
                    self.assertTrue(started.wait(3))
                    publishing = pool.submit(preview.update, img, result(1))
                    publishing.result(timeout=2)
                finally:
                    release.set()
                self.assertEqual(json.loads(reading.result()[2])["source_frame"], 10)
            self.assertEqual(preview.latest()["source_frame"], 11)
