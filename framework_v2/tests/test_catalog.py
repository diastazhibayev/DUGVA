"""Exercise clip selection and per-recording resources over the actual HTTP API."""
import json
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from uav_events.server import LocalServer, StudyServer
from uav_events.sessions import DB, _make, png
from uav_events.store import Store
from uav_monitoring.config import PipelineConfig
from study_archive import requires_studies


class Catalog(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clips = {"new_1080": "Полёт 707 · день", "base-1": "Второй клип"}
        for clip in self.clips:
            self.record(clip)

    def record(self, clip):
        folder = self.root / clip
        geo = clip == "new_1080"
        cfg = PipelineConfig(video_path=self.root / "input.avi", strict=True)
        if geo:
            cfg.telemetry_path = self.root / "pose.csv"
            cfg.telemetry_path.write_text("timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
                                          "0,47,8,100,0,0,0\n", encoding="utf8")
            cfg.horizontal_fov_deg, cfg.vertical_fov_deg = 90., 70.

        def source():
            Image.new("RGB", (100, 80), "blue" if geo else "green").save(png(folder, 0))
            yield 0, 0., None

        _make(folder, cfg, width=100, height=80, fps=10, source_id=clip, title=self.clips[clip],
              relative=False, provenance={}, source=source(), expected=1, parallel=False,
              vision=lambda *_: ([], []))

    def start(self, *, single=False):
        self.server = LocalServer(self.root / "new_1080", 0) if single else LocalServer(
            self.root, 0, clips=self.clips)
        self.serve_in_thread()

    def serve_in_thread(self):
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, path, method="GET", data=None, status=200, headers=None):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request(method, path, body=json.dumps(data).encode() if data is not None else None,
                         headers={"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            body = response.read()
            self.assertEqual(response.status, status, (path, body[:200]))
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            if status == 302:
                return response.getheader("Location")
            return json.loads(body) if response.getheader("Content-Type") == "application/json" else body
        finally:
            conn.close()

    def test_flights_without_studies(self):
        self.start()
        archive = self.root / "missing"
        with patch("uav_events.public_data.RESULTS", archive):
            for partial in (False, True):
                if partial:
                    (archive / "berlin").mkdir(parents=True)
                    (archive / "berlin/errors.csv").touch()
                session = self.request("/clips/new_1080/api/session")
                self.assertFalse(session["public_datasets"])
                self.assertEqual(session["meta"]["source_id"], "new_1080")
                self.request("/public/berlin/data", status=404)
                self.request("/public/kim/results.csv", status=404)
                self.request("/clips/new_1080/api/frame/0")

    @requires_studies
    def test_studies_from_flight_collection(self):
        self.start()
        self.assertTrue(self.request("/clips/new_1080/api/session")["public_datasets"])
        self.assertTrue(self.request("/public/kim/data")["has_flights"])
        self.assertIn(b"public.js", self.request("/public/"))

    @requires_studies
    def test_standalone_studies_load_recorded_results(self):
        self.server = StudyServer()
        self.serve_in_thread()
        for name in ("berlin", "kim", "powder"):
            path = "/public/" + name + "/"
            self.assertFalse(self.request(path + "data")["has_flights"])
            self.assertIn(b",", self.request(path + "results.csv"))

    def test_standalone_studies_are_read_only(self):
        self.server = StudyServer()
        self.serve_in_thread()
        self.assertEqual(self.request("/", status=302), "/public/")
        for name in ("berlin", "kim", "powder"):
            path = "/public/" + name + "/"
            self.request(path + "data", "POST", status=405)
            self.request(path + "results.csv", "DELETE", status=405)
        for path in ("/api/session", "/public/kim/1.jpg", "/public/berlin/99.jpg",
                     "/public/powder/840.jpg", "/public/../index.html"):
            self.request(path, status=404)
        cross = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
        self.assertIn(b"public.js", self.request("/public/", headers=cross))
        self.request("/public/kim/data", status=403, headers=cross)

    def test_selection_order_and_assets(self):
        self.start()
        self.assertEqual(self.request("/", status=302), "/clips/new_1080/")
        for clip in self.clips:
            base = f"/clips/{clip}/"
            for asset in ("", "style.css", "app.js"):
                self.assertTrue(self.request(base + asset))
            session = self.request(base + "api/session")
            self.assertEqual(session["clips"], [dict(id=k, title=t, active=k == clip)
                                                for k, t in self.clips.items()])
            self.assertEqual(session["meta"]["source_id"], clip)
            self.assertEqual(session["frames"][0], self.request(base + "api/record/0"))
            self.assertEqual(self.request(base + "api/frame/0"), png(self.root / clip, 0).read_bytes())
            self.assertEqual(self.request(base + "api/find?min_confidence=0.4"), [])
            self.assertEqual(json.loads(self.request(base + "api/export/jsonl"))["source_id"], clip)

    def test_tabs_keep_separate_markers_and_projectors(self):
        self.start()

        def add(clip):
            url = f"/clips/{clip}/api/markers"
            return self.request(url, "POST", dict(kind="point", frame_id=0, u=75, v=40, note=clip), 201)

        keys = list(self.clips) * 6
        with ThreadPoolExecutor(max_workers=4) as pool:
            for clip, point in zip(keys, pool.map(add, keys), strict=True):
                self.assertEqual(point["source_id"], clip)
                if clip == "new_1080":
                    self.assertAlmostEqual(point["east_m"], 50.)
                else:
                    self.assertIsNone(point["latitude"])
                    self.assertIn("geolocation_error", point)
        self.request("/clips/base-1/api/markers/1", "DELETE")
        for clip, count in (("new_1080", 6), ("base-1", 5)):
            markers = self.request(f"/clips/{clip}/api/export/markers")
            self.assertEqual([item["note"] for item in markers], [clip] * count)

    def test_rejects_unlisted_or_ambiguous_routes(self):
        self.start()
        for path in ("/api/session", "/clips/wrong/api/meta", "/clips/../api/session",
                     "/clips/base-1/../new_1080/api/frame/0", "/clips/%2e%2e/api/meta",
                     "/clips/base-1/frames/000000.png"):
            self.request(path, status=404)
        self.request("/", status=403, headers={"Host": "example.org"})
        self.request("/clips/base-1/api/markers", "POST", {"frame_id": 0, "kind": "bookmark"},
                     403, {"Origin": "https://example.org"})
        self.assertEqual(self.request("/clips/base-1/api/markers"), [])
        png(self.root / "base-1", 0).write_bytes(png(self.root / "new_1080", 0).read_bytes())
        self.request("/clips/base-1/api/frame/0", status=409)
        self.request("/clips/new_1080/api/frame/0")

    def test_single_run_has_no_catalog(self):
        self.start(single=True)
        self.assertNotIn("clips", self.request("/api/session"))
        self.request("/clips/new_1080/api/session", status=404)

    def test_invalid_catalog_is_refused_before_binding(self):
        for catalog in ({}, {"../": "bad"}, {"клип": "bad"}, {"new_1080": ""},
                        {"base-1": 2}, {None: "bad"}):
            with self.subTest(clips=catalog), self.assertRaises(ValueError):
                with LocalServer(self.root, 0, clips=catalog):
                    pass

    def test_close_all_stores_on_success_or_partial_startup(self):
        with LocalServer(self.root, 0, clips=self.clips) as server:
            self.assertEqual(len(server.sessions), len(self.clips))
        for _, db, _ in server.sessions.values():
            with self.assertRaises(sqlite3.ProgrammingError):
                db.meta()
        with Store.create(self.root / "stopped" / DB, dict(run_id="r", source_id="s")) as db:
            db.finish("stopped")
        with patch.object(Store, "close", autospec=True, side_effect=Store.close) as close:
            with self.assertRaisesRegex(ValueError, "completed"):
                LocalServer(self.root, 0, clips={**self.clips, "stopped": "Interrupted"})
            self.assertEqual(close.call_count, 3)
