"""Check independent review without the dataset, viewer or any scoring outputs."""
import csv
import io
import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from PIL import Image

from uav_events.review import ReviewServer, prediction


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write_clip()

    def write_clip(self, name="cam3_2", size=960, offset=3404, contaminate=False):
        frames = []
        for i in range(4):
            image = self.root / "frames" / name / f"{i}.jpg"
            image.parent.mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (160, 90), "red").save(image)
            track = dict(id=76, cls="car" if i == 0 else "van", confidence=.95,
                         bbox=[35., 45., 100., 190.], x=4., y=-2., upper=[3.5, -2.25])
            if i == 3:
                track.update(x=None, y=None, upper=None)
            frame = dict(id=i, source_id=f"{i+offset:06d}", tracks=[] if i == 2 else [track])
            if contaminate:
                track.update(in_area=False, evaluation={"error_m": 8}, ref_id=815,
                             ref_x=42, error=8, strict=True, alternative={"ref_id": 815})
                frame.update(ref_boxes=[{"id": 815}], references=[{"id": 5}])
            frames.append(frame)
        path = self.root / f"projected_{size}" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"frames": frames}), encoding="utf8")
        return path

    def serve(self):
        self.server = ReviewServer(root=self.root)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def fetch(self, path, status=200, method="GET", **headers):
        client = HTTPConnection(*self.server.server_address, timeout=4)
        try:
            client.request(method, path, headers=headers)
            response = client.getresponse()
            self.assertEqual(status, response.status, path)
            data = response.read()
            return response.getheader("Location") if status == 302 else data
        finally:
            client.close()

    def test_outputs_unchanged_when_labels_and_scoring_files_added(self):
        paths = ["session", "record/0", "frame/0", "export/csv", "export/jsonl"]
        self.serve()
        prefix = "/clips/cam3_2/api/"
        self.assertEqual("/clips/cam3_2/", self.fetch("/", 302))
        before = [self.fetch(prefix+p) for p in paths]
        self.write_clip(contaminate=True)
        for relative in ("viewer.json", "summary_960.json", "evaluated_960/cam3_2.json"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("Not even JSON", encoding="utf8")
        self.serve()
        self.assertEqual(before, [self.fetch(prefix+p) for p in paths])
        session = json.loads(before[0])
        self.assertEqual("agi_review", session["meta"]["provenance"]["kind"])
        self.assertEqual(0, session["meta"]["start_frame"])
        self.assertEqual([[2, 2]], session["tracks"][0]["gaps"])
        self.assertEqual(3, session["meta"]["summary"]["observations"])
        self.assertFalse(session["public_datasets"])
        self.assertEqual(session["frames"][0], json.loads(before[1]))
        self.assertTrue(before[2].startswith(b"\xff\xd8"))
        for k in ("references", "reference_id", "ref_id", "error_m", "strict", "in_area",
                  "evaluation", "detector_match", "iou", "ref_boxes"):
            for i in (0, 1, 3, 4):
                self.assertNotIn(k.encode(), before[i])
        rows = list(csv.DictReader(io.StringIO(before[3].decode())))
        self.assertEqual(["003404", "003405", "003407"], [r["source_frame"] for r in rows])
        self.assertEqual("0.75", rows[0]["alternative_height_m"])
        self.assertEqual("", rows[2]["local_x_m"])
        self.assertEqual(session["frames"], list(map(json.loads, before[4].splitlines())))
        self.assertNotIn("alternative", session["frames"][3]["targets"][0])
        self.assertEqual({"local_x_m": 3.5, "local_y_m": -2.25, "height_m": .75},
                         session["frames"][0]["targets"][0]["alternative"])

    def test_switches_without_shared_identity(self):
        self.write_clip("cam4_2")
        self.write_clip("cam3_2", 1280)
        self.write_clip("cam4_2", 1280)
        self.serve()
        session = json.loads(self.fetch("/clips/cam3_2/api/session"))
        meta = session["meta"]
        self.assertEqual("cam4_2", meta["view_key"])
        self.assertEqual("hi_cam3_2", meta["compare_key"])
        self.assertEqual(1280, meta["compare_size"])
        self.assertNotIn("other_start_refs", meta)
        sibling = json.loads(self.fetch("/clips/hi_cam3_2/api/session"))["meta"]
        self.assertEqual("hi_cam4_2", sibling["view_key"])
        self.assertEqual("cam3_2", sibling["compare_key"])
        self.assertNotEqual(meta["run_id"], sibling["run_id"])
        self.assertEqual(meta["source_id"], sibling["source_id"])
        self.assertEqual(4, len(session["clips"]))

    def test_misaligned_recordings(self):
        self.write_clip("cam4_2", offset=3405)
        self.serve()
        self.assertNotIn("view_key", self.server.recordings["cam3_2"].meta)
        self.write_clip("cam3_2", 1280, offset=3405)
        with self.assertRaisesRegex(ValueError, "same source"):
            ReviewServer(root=self.root)

    def test_read_only_isolation(self):
        self.serve()
        for route in ("/public/", "/public/kim/data", "/clips/cam3_2/api/export/geojson",
                      "/clips/cam3_2/api/frame/4", "/clips/cam3_2/api/frame/../1",
                      "/clips/cam3_2/api/export/evaluation"):
            self.fetch(route, 404)
        self.fetch("/clips/cam3_2/api/markers", 405, "POST")
        self.fetch("/clips/cam3_2/api/session", 403, **{"Sec-Fetch-Site": "cross-site"})

    def test_reject_bad_prediction_and_source(self):
        sample = dict(id=1, cls="car", confidence=.9, bbox=[3, 2, 11, 9], x=4, y=3)
        self.assertNotIn("alternative", prediction({**sample, "upper": [None, None]}))
        self.assertNotIn("alternative", prediction(sample))
        for change in ({"x": None}, {"x": float("nan")}, {"id": False}, {"upper": [0]},
                       {"cls": "=invalid"}, {"upper": [1, float("inf")]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                prediction({**sample, **change})
        path = self.write_clip()
        data = json.loads(path.read_bytes())
        data["frames"][1]["source_id"] = "004000"
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            ReviewServer(root=self.root)
        data["frames"][1]["source_id"] = "003405"
        data["frames"][1]["tracks"].append(sample)
        data["frames"][1]["tracks"].append(sample)
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ReviewServer(root=self.root)
