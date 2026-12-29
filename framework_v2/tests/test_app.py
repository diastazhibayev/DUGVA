"""Exercise the CLI, SQLite, projector and real loopback server as a single system."""
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from PIL import Image

from uav_events.cli import execute, parse
from uav_events.engine import Incomplete
from uav_events.server import LocalServer
from uav_events.sessions import DB, _make, png, replay
from uav_events.store import Store
from uav_monitoring.config import PipelineConfig


class Application(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "test"
        self.make(self.folder)
        self.server = LocalServer(self.folder, 0)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(.02,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def make(self, directory, telemetry=False, relative=False):
        def capture():
            for i in range(2):
                Image.new("RGB", (100, 80), ("red", "green")[i]).save(png(directory, i))
                yield i, i / 2, None

        def vision(fid, image):
            target = {"class": "car", "tracking_id": 8, "bbox": dict(x1=5, y1=15, x2=25, y2=30),
                      "confidence": .74, "class_id": 3}
            return [], [target] if fid == 0 else []

        cfg = PipelineConfig(video_path=self.root / "test.avi", strict=True)
        if telemetry:
            cfg.telemetry_path = self.root / "telemetry.csv"
            cfg.telemetry_path.write_text("timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
                                          "0,47,8,100,0,0,0\n0.5,47,8,100,0,0,0\n", encoding="utf8")
            cfg.horizontal_fov_deg, cfg.vertical_fov_deg = 90., 70.
        return _make(directory, cfg, width=100, height=80, fps=2, source_id="fixture",
                     title="Два кадра", relative=relative, provenance={"kind": "custom"},
                     source=capture(), vision=vision, expected=2)

    def request(self, path, method="GET", data=None, status=200, headers=None):
        conn = HTTPConnection(*self.server.server_address, timeout=4)
        try:
            payload = json.dumps(data).encode() if data is not None else None
            conn.request(method, path, body=payload, headers={"Content-Type": "application/json",
                                                             **(headers or {})})
            response = conn.getresponse()
            body = response.read()
            self.assertEqual(response.status, status, body[:200])
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            if response.getheader("Content-Type") == "application/json":
                return json.loads(body)
            return body
        finally:
            conn.close()

    def test_session_uses_original_frames_and_includes_empty_frames(self):
        session = self.request("/api/session")
        self.assertEqual(session["meta"]["mode"], "video")
        self.assertEqual(session["tracks"], self.request("/api/tracks"))
        self.assertEqual(session["frames"][1], self.request("/api/record/1"))
        self.assertEqual(session["frames"][1]["targets"], [])
        self.assertEqual(self.request("/api/frame/1"), png(self.folder, 1).read_bytes())
        png(self.folder, 1).write_bytes(png(self.folder, 0).read_bytes())
        self.request("/api/frame/1", status=409)
        self.request("/api/record/2", status=404)
        self.request("/frames/000000.png", status=404)

    def test_find_and_invalid_filters(self):
        result = self.request("/api/find?track_id=8&category=car&min_confidence=0.7&start=0&end=0")
        self.assertEqual([r["frame_id"] for r in result], [0])
        self.assertEqual(self.request("/api/find?bounds=-1,-1,1,1"), [])
        for query in ("class=car", "start=0&start=1", "min_confidence=nan", "end=inf", "track_id=x",
                      "bounds=5,5,4,6", "geo_bounds=0,0,1", "start=1&end=0"):
            with self.subTest(query=query):
                self.request("/api/find?" + query, status=400)

    def test_manual_point_is_distinct_and_uses_server_projection(self):
        before = self.request("/api/record/0")
        point = dict(kind="point", frame_id=0, u=42, v=31, note="Проверка 📍",
                     latitude=44, longitude=8, timestamp=99)
        marker = self.request("/api/markers", "POST", point, status=201)
        self.assertEqual(marker["source"], "manual")
        self.assertEqual(marker["timestamp"], 0.)
        self.assertIsNone(marker["latitude"])
        self.assertIn("geolocation_error", marker)
        self.assertEqual(self.request("/api/export/markers"), [marker])
        self.assertEqual(self.request("/api/record/0"), before)
        with Store(self.folder / DB) as second:
            self.assertEqual(second.markers(), [marker])
        path = f"/api/markers/{marker['id']}"
        self.request(path, "DELETE")
        self.request(path, "DELETE", status=404)
        self.assertEqual(self.request("/api/markers"), [])

    def test_loopback_only_and_invalid_annotations(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for headers in ({"Origin": "https://example.org"}, {"Host": "example.org"},
                        {"Sec-Fetch-Site": "cross-site"}):
            self.request("/api/markers", "POST", dict(kind="bookmark", frame_id=0), 403, headers)
        for data in ([1], dict(kind="point", frame_id=0, u=100, v=30),
                     dict(kind="bookmark", frame_id=False), dict(kind="bookmark", frame_id=2),
                     dict(kind="bookmark", frame_id=0, note="x" * 1001)):
            self.request("/api/markers", "POST", data, 400)
        self.assertEqual(self.request("/api/markers"), [])

    def test_export_matches_cli_and_existing_files_survive(self):
        for fmt in ("jsonl", "csv", "kml", "geojson", "markers"):
            path = self.root / ("export." + fmt)
            args = parse(["export", str(self.folder), "--format", fmt, "--out", str(path)])
            execute(args)
            with self.assertRaises(FileExistsError):
                execute(args)
            value = self.request("/api/export/" + fmt)
            if fmt == "markers":
                self.assertEqual(json.loads(path.read_bytes()), value)
            else:
                self.assertEqual(path.read_bytes(), value)
        self.assertEqual(len((self.root / "export.jsonl").read_bytes().splitlines()), 2)

    def test_geographic_to_relative_removes_map_and_reference(self):
        parent = self.root / "geo"
        child = self.root / "relative"
        self.make(parent, telemetry=True)
        with Store(parent / DB) as db:
            db.set_evaluation(0, 0, {"error_m": .25})
            target = db.frame(0)["targets"][0]
            self.assertIn("map_east_m", target)
        replay(parent, child, relative=True)
        with Store(child / DB) as db:
            result = db.frame(0)["targets"][0]
            self.assertEqual(result["east_m"], target["east_m"])
            self.assertIsNone(result["latitude"])
            self.assertNotIn("map_east_m", result)
            self.assertNotIn("evaluation", result)

    def test_session_not_certified_cannot_be_served_or_replayed(self):
        folder = self.root / "cancelled"
        with Store.create(folder / DB, {"run_id": "r", "source_id": "s"}) as db:
            db.finish("stopped")
        with self.assertRaises(ValueError):
            LocalServer(folder, 0)
        with self.assertRaises(Incomplete):
            replay(folder, self.root / "child")
        destination = self.root / "results.jsonl"
        with self.assertRaisesRegex(ValueError, "finished"):
            execute(parse(["export", str(folder), "--format", "jsonl", "--out", str(destination)]))
        self.assertFalse(destination.exists())

    def test_partial_predictions_cannot_be_published(self):
        with Store.create(self.root / "partial.sqlite", {"run_id": "a", "source_id": "s"}) as db:
            db.append({"frame_id": 0, "timestamp": 0., "targets": []})
            with self.assertRaises(ValueError):
                db.export("jsonl")
            db.finish("incomplete")
            for fmt in ("jsonl", "csv", "kml", "geojson", "markers"):
                with self.assertRaises(ValueError):
                    db.export(fmt)
