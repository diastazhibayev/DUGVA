"""Projection, smoothing and track flags through the read-only review service."""
from copy import deepcopy
import csv
from http.client import HTTPConnection
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from PIL import Image

from uav_events.quality import clean_frames, enhance
from uav_events.review import ReviewRecording, ReviewServer


class QualityIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        images = self.root / "frames" / "cam3_2"
        images.mkdir(parents=True)
        self.frames = []
        for i in range(11):
            Image.new("RGB", (64, 36), "grey").save(images / f"{i}.jpg")
            # The central measurement is off by 1 m. The long track is
            # otherwise a straight path along Y = 0 on the upper plane.
            y = 1. if i == 5 else 0.
            main = dict(id=0, cls="car", confidence=.88, bbox=[10., 10., 30., 20.],
                        x=.5*i, y=y+.25, upper=[.5*i, y])
            items = [main]
            if i == 4:
                items.append(dict(main, id=8, cls="van", confidence=.99))
            if i == 7:
                items.append(dict(main, id=9, confidence=.35, bbox=[40., 10., 55., 20.]))
            self.frames.append(dict(id=i, source_id=f"{3404+i:06d}", tracks=items))

    def recording(self, quality=True):
        return ReviewRecording(self.root, "cam3_2", 960, self.frames, quality=quality)

    def test_prediction_only_csv_has_stable_original_columns(self):
        original = deepcopy(self.frames)
        raw, enhanced = self.recording(False), self.recording()
        self.assertEqual(original, self.frames)
        self.assertNotIn("quality", raw.meta)
        self.assertEqual(raw.meta["summary"], enhanced.meta["summary"])
        self.assertEqual(raw.tracks, enhanced.tracks)
        meta = enhanced.meta["quality"]
        self.assertTrue(meta["offline"])
        self.assertEqual(4, meta["lookahead_frames"])
        self.assertEqual(2, meta["flagged"])
        self.assertEqual(13, meta["refined"])
        base, result = (list(csv.DictReader(io.StringIO(r.csv().decode()))) for r in (raw, enhanced))
        self.assertEqual(13, len(result))
        for before, after in zip(base, result, strict=True):
            self.assertNotIn("refined_x_m", before)
            self.assertNotIn("review_flag", before)
            self.assertEqual(before, {k: after[k] for k in before})
        flags = {r["track_id"]: r["review_flag"] for r in result if r["review_flag"]}
        self.assertEqual({"8": "duplicate", "9": "unconfirmed"}, flags)
        central = next(r for r in result if r["frame"] == "5")
        self.assertEqual(1.25, float(central["local_y_m"]))
        self.assertEqual(1., float(central["alternative_y_m"]))
        self.assertLess(abs(float(central["refined_y_m"])), .05)
        self.assertAlmostEqual(2.5, float(central["refined_x_m"]))

    def test_limited_shift_is_in_xy_before_smoothing(self):
        for i, f in enumerate(self.frames):
            f["tracks"][0].update(x=i, y=1., upper=[i+.6, 1.8])
        rec = self.recording()
        point = rec.frames[5]["targets"][0]
        self.assertAlmostEqual(point["limited"]["local_x_m"], 5.15)
        self.assertAlmostEqual(point["limited"]["local_y_m"], 1.20)
        self.assertAlmostEqual(point["refined"]["local_y_m"], 1.80)
        self.assertEqual(point["local_y_m"], 1.)

    def test_gaps_missing_plane_and_untracked_boxes(self):
        self.frames[2]["tracks"].clear()
        self.frames[3]["tracks"][0]["upper"] = None
        self.frames[6]["tracks"][0].update(x=None, y=None, geolocation_error="missing_camera_pose")
        self.frames[8]["tracks"][0]["id"] = None
        rec = self.recording()
        self.assertEqual([], rec.frames[2]["targets"])
        for i in (3, 6, 8):
            item = rec.frames[i]["targets"][0]
            self.assertNotIn("refined", item)
            self.assertNotIn("limited", item)
            self.assertNotIn("review_flag", item)
        self.assertEqual("missing_camera_pose", rec.frames[6]["targets"][0]["geolocation_error"])
        self.assertEqual(.25, rec.frames[3]["targets"][0]["local_y_m"])
        # The spike now lies at a segment endpoint, so no interpolation across frame 6.
        self.assertEqual(1., rec.frames[5]["targets"][0]["refined"]["local_y_m"])
        rows = list(csv.DictReader(io.StringIO(rec.csv().decode())))
        self.assertEqual(["3", "6", "8"], [r["frame"] for r in rows if not r["refined_x_m"]])

    def test_empty_and_ambiguous_input(self):
        for frame in self.frames:
            frame["tracks"] = []
        rec = self.recording()
        self.assertEqual(0, rec.meta["quality"]["refined"])
        self.assertEqual(0, rec.meta["quality"]["flagged"])
        self.assertEqual(1, len(rec.csv().splitlines()))
        p = dict(id=0, cls="car", confidence=.9, bbox=[1, 1, 2, 2], x=0, y=0, upper=[0, 0])
        self.frames[0]["tracks"] = [p, p.copy()]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.recording()
        self.frames[0]["tracks"] = [dict(p, upper=[1, float("nan")])]
        with self.assertRaises(ValueError):
            self.recording()

    def test_no_annotation_or_precomputed_flags_can_change_output(self):
        expected = self.recording()
        for frame in self.frames:
            frame.update(references=[42], ref_boxes=[1], raw_match=True)
            for point in frame["tracks"]:
                point.update(strict=True, ref_id=42, in_area=False, evaluation={"error_m": -99},
                             refined={"local_x_m": 999}, review_flag="forged")
        for filename in ("viewer.json", "evaluated_960/cam3_2.json", "summary_960.json"):
            path = self.root / filename
            path.parent.mkdir(exist_ok=True)
            path.write_text("invalid scoring data", encoding="utf8")
        clips = [(960, "cam3_2", self.frames)]
        server = ReviewServer(root=self.root, clips=clips, quality=True)
        self.addCleanup(server.server_close)
        worker = Thread(target=server.serve_forever, args=(.01,))
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

        def fetch(endpoint):
            client = HTTPConnection(*server.server_address, timeout=4)
            try:
                client.request("GET", "/clips/cam3_2/api/" + endpoint)
                response = client.getresponse()
                self.assertEqual(200, response.status)
                return response.read()
            finally:
                client.close()

        result = json.loads(fetch("session"))
        self.assertEqual(expected.frames, result["frames"])
        self.assertEqual(expected.meta, result["meta"])
        self.assertEqual(expected.frames[4], json.loads(fetch("record/4")))
        self.assertEqual(expected.frames, list(map(json.loads, fetch("export/jsonl").splitlines())))
        self.assertEqual(expected.csv(), fetch("export/csv"))
        for k in ("ref_boxes", "in_area", "evaluation", "strict", "forged", "ref_id"):
            self.assertNotIn(k, json.dumps(result))

    def test_quality_input_whitelist_and_raw_control(self):
        raw = self.recording(False)
        raw.frames[0]["targets"][0].update(ref_id=42, strict=True, in_area=False)
        item = next(clean_frames(raw.frames))["tracks"][0]
        self.assertEqual({"id", "cls", "confidence", "bbox", "x", "y", "upper"}, set(item))
        enhance(raw.frames, geometry="road", motion="raw")
        t = raw.frames[5]["targets"][0]
        self.assertEqual(1.25, t["refined"]["local_y_m"])


if __name__ == "__main__":
    unittest.main()
