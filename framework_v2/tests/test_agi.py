"""Read-only AGI-Coop review over loopback, without distributing any dataset images."""
import csv
import io
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from PIL import Image

from uav_events.agi import AGIServer, existing_viewer


class AGIReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "runs/agi_coop/viewer.json"
        self.clips = []
        for clip in ("cam3_1", "cam4_2"):
            frames = []
            for i in range(3):
                f = self.path.parent / "frames" / clip / f"{i}.jpg"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (40, 30), (i*50, 100, 100)).save(f)
                scored = i == 2 and clip == "cam4_2"
                point = dict(id=47, cls="car", confidence=.8, bbox=[15, 12, 32, 24], x=4, y=8)
                if scored:
                    point.update(ref_x=4.3, ref_y=8, ref_id="v7", error=.3)
                frame = dict(id=i, source_id=str(3404+i), image=f.relative_to(self.root).as_posix(),
                             points=[point] if i != 1 else [], ref_boxes=[
                                dict(id="v7", bbox=[12, 11, 30, 25], x=4.3, y=8)] if scored else [])
                frames.append(frame)
            self.clips.append(dict(id=clip, title=clip, width=80, height=60, fps=10, frames=frames,
                                   summary=dict(n_frames=3, n_pred=2, n_ref=int(scored), n_pairs=int(scored),
                                                within_2m=int(scored), mean_m=.3 if scored else None,
                                                rmse_m=.3 if scored else None, median_m=.3 if scored else None)))

    def make(self):
        self.path.write_text(json.dumps(dict(clips=self.clips)), encoding="utf-8")
        return AGIServer(manifest=self.path, root=self.root)

    def start(self):
        self.server = self.make()
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def get(self, path, status=200, method="GET", **headers):
        c = HTTPConnection(*self.server.server_address, timeout=4)
        try:
            c.request(method, path, headers=headers)
            r = c.getresponse()
            body = r.read()
            self.assertEqual(r.status, status, path)
            if status == 302:
                return r.getheader("Location")
            return body
        finally:
            c.close()

    def test_observations_and_clip_coordinates(self):
        self.start()
        self.assertEqual(self.get("/", 302), "/clips/cam4_2/")
        url = "/clips/cam4_2/api/"
        result = json.loads(self.get(url+"session"))
        self.assertEqual(result["meta"]["start_frame"], 2)
        self.assertEqual(result["tracks"][0]["gaps"], [[1, 1]])
        self.assertEqual(result["frames"][2]["source_id"], "3406")
        self.assertEqual(result["frames"][2]["references"][0]["id"], "v7")
        point = result["frames"][2]["targets"][0]
        self.assertEqual(point["local_y_m"], 8)
        self.assertEqual(point["evaluation"]["error_m"], .3)
        self.assertNotIn("latitude", point)
        self.assertNotIn("map_east_m", point)
        self.assertTrue(self.get(url+"frame/2").startswith(b"\xff\xd8"))
        self.assertNotIn("evaluation", json.loads(self.get("/clips/cam3_1/api/record/2"))["targets"][0])
        rows = list(csv.DictReader(io.StringIO(self.get(url+"export/csv").decode())))
        self.assertEqual([r["reference_id"] for r in rows], ["", "v7"])
        self.assertEqual(len(self.get(url+"export/jsonl").splitlines()), 3)

    def test_read_only_and_no_paths(self):
        self.start()
        url = "/clips/cam3_1/api/"
        cross = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
        self.get("/clips/cam3_1/", **cross)
        self.get(url+"session", 403, **cross)
        for path in ("frame/3", "frame/../0.jpg", "frame/-1", "export/geojson"):
            self.get(url+path, 404)
        self.get(url+"markers", 405, "POST")
        self.get(url+"markers/1", 405, "DELETE")
        self.get("/clips/unknown/", 404)

    def test_alternate_size_pairs_only_aligned_clips(self):
        alternate = json.loads(json.dumps(self.clips))
        alternate[0]["frames"][1]["source_id"] = "999999"
        self.path.with_name("viewer_1280.json").write_text(
            json.dumps(dict(clips=alternate)), encoding="utf-8")
        self.start()
        self.assertEqual(self.get("/", 302), "/clips/cam4_2/")
        original = json.loads(self.get("/clips/cam4_2/api/session"))
        self.assertEqual(len(original["clips"]), 4)
        self.assertIsNotNone(existing_viewer(self.server.server_port, self.path))
        self.assertEqual(original["meta"]["compare_key"], "hi_cam4_2")
        self.assertEqual(original["meta"]["compare_size"], 1280)
        paired = json.loads(self.get("/clips/hi_cam4_2/api/session"))
        self.assertEqual(paired["meta"]["compare_key"], "cam4_2")
        self.assertEqual(paired["meta"]["compare_size"], 960)
        for key in ("cam3_1", "hi_cam3_1"):
            self.assertNotIn("compare_key", json.loads(self.get(f"/clips/{key}/api/session"))["meta"])

    def test_relaunch_only_reuses_the_same_results(self):
        self.start()
        port = self.server.server_port
        self.assertEqual(existing_viewer(port, self.path), f"http://127.0.0.1:{port}/clips/cam4_2/")
        previous = self.path.read_bytes()
        self.path.write_bytes(previous + b"\n")
        self.assertIsNone(existing_viewer(port, self.path))
        self.path.write_bytes(previous)
        self.path.with_name("viewer_1280.json").write_bytes(previous)
        self.assertIsNone(existing_viewer(port, self.path))

    def test_other_view_uses_matching_source_frames_and_size_only(self):
        self.clips[0]["id"] = "cam3_2"
        alternate = json.loads(json.dumps(self.clips))
        alternate[1]["frames"][1]["source_id"] = "999999"
        self.path.with_name("viewer_1280.json").write_text(
            json.dumps(dict(clips=alternate)), encoding="utf-8")
        self.start()
        for key, other in (("cam3_2", "cam4_2"), ("cam4_2", "cam3_2")):
            result = json.loads(self.get(f"/clips/{key}/api/session"))
            self.assertEqual(result["meta"]["view_key"], other)
            self.assertNotIn("view_key", json.loads(self.get(f"/clips/hi_{key}/api/session"))["meta"])

    def test_no_view_switch_for_first_interval_or_missing_source_ids(self):
        self.clips[1]["id"] = "cam4_1"
        for c in json.loads(json.dumps(self.clips)):
            c["id"] = c["id"].replace("_1", "_2")
            for frame in c["frames"]:
                del frame["source_id"]
            self.clips.append(c)
        self.start()
        self.assertTrue(all("view_key" not in r.meta for r in self.server.recordings.values()))

    def test_shared_nms_is_separate_from_resolution_comparison(self):
        self.clips[0]["id"] = "cam3_2"
        original = json.dumps(dict(clips=self.clips))
        self.path.with_name("viewer_1280.json").write_text(original, encoding="utf-8")
        nms = self.path.parent / "nms_960"
        diagnostic = json.loads(original)
        for clip in diagnostic["clips"]:
            for frame in clip["frames"]:
                file = nms / "frames" / clip["id"] / f"{frame['id']}.jpg"
                file.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (40, 30), "red").save(file)
                frame["image"] = file.relative_to(self.root).as_posix()
        (nms / "viewer.json").write_text(json.dumps(diagnostic), encoding="utf-8")
        self.start()
        primary = json.loads(self.get("/clips/cam3_2/api/session"))
        self.assertEqual(primary["meta"]["compare_key"], "hi_cam3_2")
        self.assertEqual(len(primary["clips"]), 6)
        self.assertIsNotNone(existing_viewer(self.server.server_port, self.path))
        record = json.loads(self.get("/clips/nms_cam3_2/api/session"))
        self.assertIn("Shared NMS", record["meta"]["title"])
        self.assertNotIn("compare_key", record["meta"])
        self.assertEqual(record["meta"]["view_key"], "nms_cam4_2")
        self.assertNotEqual(self.get("/clips/nms_cam3_2/api/frame/0"), self.get("/clips/cam3_2/api/frame/0"))

    def test_invalid_manifest(self):
        self.clips[0]["frames"][0]["image"] = "../wrong.jpg"
        with self.assertRaisesRegex(ValueError, "JPEG"):
            self.make()
        self.clips[0] = self.clips[1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.make()
