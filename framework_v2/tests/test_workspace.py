"""Integration checks for the local workspace with no OpenCV or detector weights.

Use the real HTTP routing, projection, event graph and SQLite. The fixture is a
short variable-timestamp recording so nominal FPS cannot stand in for real PTS.
"""
import io
import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from uav_events.sessions import DB, _make, png, replay
from uav_events.store import Store
from uav_events.workspace import MAX_UPLOAD, Workspace, prepare_pose, save_video
from uav_monitoring.config import PipelineConfig


VIDEO = dict(width=100, height=80, frames=5, fps=4)
PARENT = "0123456789abcdef" * 2
CSV = "timestamp,altitude,roll,pitch,yaw\n"
GPS = "timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
PLAN = dict(parent_id=PARENT, mode="relative", confirmed=True, hfov=75, vfov=60,
            offset=-.25, max_gap=.5, telemetry=CSV + ".25,25,0,0,0\n.75,25,0,0,0\n")


def create_recording(directory):
    def source():
        for i, t in enumerate([0., .10, .55, .70, 1.]):
            Image.new("RGB", (100, 80), (75, 24, i)).save(png(directory, i))
            yield i, t, None

    def vision(i, _):
        t = {"tracking_id": 19, "class_id": 3, "class": "car", "confidence": .94,
             "bbox": dict(x1=25, y1=15, x2=45, y2=25)}
        return [], [] if i == 1 else [t]

    return _make(directory, PipelineConfig(video_path=directory/"flight.mp4", strict=True),
                 width=100, height=80, fps=4, expected=5, source_id="flight-test",
                 title="Flight A", relative=False, provenance=dict(kind="custom"),
                 source=source(), vision=vision)


class PoseChecks(TestCase):
    def plan(self, **changes):
        with TemporaryDirectory() as folder:
            return prepare_pose({**PLAN, **changes}, Path(folder), VIDEO)[1]

    def test_nominal_pose_availability_obeys_interpolation_gap(self):
        self.assertEqual(self.plan()["nominal_available"], 3)
        self.assertEqual(self.plan(max_gap=.1)["nominal_available"], 2)
        self.assertEqual(self.plan(max_gap=0)["nominal_available"], 2)
        self.assertEqual(self.plan(offset=0)["nominal_available"], 3)
        self.assertEqual(self.plan(offset=.5)["nominal_available"], 2)
        # Nominal time spans overlap entirely. Neither endpoint is near a frame.
        with self.assertRaises(ValueError):
            self.plan(telemetry=CSV + "-5,25,0,0,0\n5,25,0,0,0\n", offset=0)
        with self.assertRaises(ValueError):
            self.plan(offset=10)

    def test_confirmation_time_geometry_and_columns(self):
        self.assertEqual(self.plan(mode="video")["mode"], "video")
        for changes in (dict(confirmed=False), dict(offset=float("inf")), dict(max_gap=-1),
                        dict(mode="geographic"), dict(vfov=180), dict(mode="unknown"),
                        dict(camera=dict(width=500, height=80, K=[[20,0,50],[0,20,40],[0,0,1]])),
                        dict(telemetry=CSV + "0,NaN,0,0,0\n"),
                        dict(telemetry=CSV + "0,-10,0,0,0\n"),
                        dict(telemetry=CSV + "1,10,0,0,0\n0,10,0,0,0\n"),
                        dict(telemetry=CSV.strip() + ",yaw\n0,10,0,0,0,0\n"),
                        dict(mode="geographic", telemetry=GPS + "0,91,0,10,0,0,0\n")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.plan(**changes)

    def test_upload_length_and_space_checks(self):
        header = b"RIFF1234AVI " + bytes(20)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            for length in (0, MAX_UPLOAD+1):
                with self.assertRaises(ValueError):
                    save_video(io.BytesIO(header), length, path)
            with patch("uav_events.workspace.shutil.disk_usage") as usage:
                usage.return_value.free = len(header)
                with self.assertRaises(ValueError):
                    save_video(io.BytesIO(header), len(header), path)
            with self.assertRaises(ValueError):
                save_video(io.BytesIO(header), len(header)+1, path)


class WorkspaceAPI(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root / PARENT
        self.meta = create_recording(self.parent)

    def launch(self):
        self.server = Workspace(self.root, model=self.root/"absent.pt")
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def api(self, path="/api/workspace", data=None, status=200, *, method=None, **headers):
        connection = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            if data is not None and not isinstance(data, bytes):
                data = json.dumps(data).encode()
            connection.request(method or ("POST" if data is not None else "GET"), path, body=data,
                               headers={"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            body = response.read()
            self.assertEqual(response.status, status, (path, body[:180]))
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return json.loads(body) if response.getheader("Content-Type")=="application/json" else body
        finally:
            connection.close()

    def result(self, key, expected="finished"):
        until = monotonic()+10
        while monotonic() < until:
            state = self.api()
            job = next(j for j in state["jobs"] if j["job_id"] == key)
            if job["stage"] in ("finished", "error", "stopped"):
                self.assertEqual(job["stage"], expected, job)
                return state
            sleep(.02)
        self.fail(f"Job {key} did not finish")

    def test_real_replay_timestamps_pose_counts_and_provenance(self):
        self.launch()
        info = self.api()
        self.assertFalse(info["ready"])
        self.assertEqual([PARENT], [f["id"] for f in info["flights"]])
        path = f"/clips/{PARENT}/api/session"
        before = self.api(path)
        self.assertEqual(before["workspace_url"], "/")
        self.assertFalse(before["public_datasets"])
        for mode in ("relative", "geographic"):
            plan = dict(PLAN, mode=mode)
            if mode == "geographic":
                plan.update(telemetry=GPS + ".25,47,8,25,0,0,0\n.75,47,8,25,0,0,0\n",
                            camera=dict(width=100, height=80, K=[[80,0,50],[0,80,40],[0,0,1]]))
            self.assertEqual(self.api("/api/check", plan)["nominal_available"], 3)
            key = self.api("/api/start", plan, 202)["job_id"]
            item = next(f for f in self.result(key)["flights"] if f["id"] == key)
            self.assertEqual(item["title"], "Flight A · Telemetry")
            self.assertEqual(item["mode"], mode)
            # Timestamp .10 has a pose but no tracks, .55 has tracks but no pose.
            self.assertEqual(item["pose_frames"], 2)
            child = self.api(f"/clips/{key}/api/session")
            self.assertEqual(child["meta"]["provenance"]["parent"], self.meta["run_id"])
            frames = child["frames"]
            self.assertEqual([f["synchronization"]["status"] for f in frames],
                             ["interpolated"]*2 + ["unavailable"]*3)
            self.assertEqual(frames[1]["targets"], [])
            self.assertIsNone(frames[2]["targets"][0]["latitude"])
            target = frames[0]["targets"][0]
            self.assertIn("east_m", target)
            self.assertEqual("map_east_m" in target, mode=="geographic")
            self.assertEqual(target["latitude"] is not None, mode=="geographic")
            self.assertEqual(self.api(path), before)
            self.api("/api/start", dict(plan, parent_id=key), 400)

    def test_local_projection_with_held_out_checks(self):
        self.launch()
        endpoint = f"/clips/{PARENT}/api/"
        points = [[0,0],[16,0],[16,12],[0,12],[4,3],[12,9]]
        image = [[10+x*5, 10+y*5] for x, y in points]
        spec = dict(version=1, source_id="flight-test", rectified=True, auto_track=False,
                    tolerance_m=.1, anchors=points[:4], checks=points[4:],
                    frames=[dict(frame_id=0, anchors=image[:4], checks=image[4:])])
        self.api(endpoint+"local-check", dict(spec, source_id="another-flight"), 400)
        self.assertEqual(self.api(endpoint+"local-check", spec)["accepted"], 1)
        key = self.api(endpoint+"local-area", spec, 202)["job_id"]
        item = next(f for f in self.result(key)["flights"] if f["id"] == key)
        self.assertEqual(item["calibration"]["checked_frames"], 1)
        self.assertEqual(item["calibration"]["unmarked_frames"], 4)
        child = self.api(f"/clips/{key}/api/session")
        target = child["frames"][0]["targets"][0]
        self.assertAlmostEqual(target["local_x_m"], 5)
        self.assertAlmostEqual(target["local_y_m"], 2)
        marker = self.api(f"/clips/{key}/api/markers", dict(frame_id=0, kind="point", u=35, v=20), 201)
        self.assertAlmostEqual(marker["local_x_m"], 5)
        self.assertEqual(self.api(endpoint+"markers"), [])

    def test_bad_and_incomplete_sessions_do_not_hide_healthy_sessions(self):
        corrupt = self.root / ("a"*32)
        corrupt.mkdir()
        (corrupt/DB).write_bytes(b"corrupt database")
        with Store.create(self.root/("b"*32)/DB, {"run_id":"b", "source_id":"test"}) as db:
            db.finish("stopped")
        with Store.create(self.root/("c"*32)/DB, {"run_id":"c", "source_id":"test"}):
            pass
        stale = self.root / ("d"*32)
        opts, _ = prepare_pose(PLAN, self.root, VIDEO)
        replay(self.parent, stale, relative=True, changes=opts)
        (stale/"telemetry.csv").write_text(CSV, encoding="utf8")
        self.launch()
        state = self.api()
        self.assertEqual([f["id"] for f in state["flights"]], [PARENT])
        self.assertGreaterEqual(len(state["warnings"]), 4)
        self.assertTrue(all(isinstance(w, str) for w in state["warnings"]))
        self.assertEqual(self.api(f"/clips/{PARENT}/api/meta")["title"], "Flight A")
        self.api("/clips/" + "a"*32 + "/api/session", status=404)
        self.api("/clips/" + "d"*32 + "/api/session", status=404)

    def test_low_disk_after_start_prevents_publishing_a_partial_recording(self):
        self.launch()
        # Enough for a 256 MiB threshold but no reserve for frames in flight.
        def disk_usage(_):
            has_output = any(p.parent != self.parent for p in self.root.glob("*/"+DB))
            return SimpleNamespace(free=256*1024**2 if has_output else 2*1024**3)

        with patch("uav_events.workspace.shutil.disk_usage", side_effect=disk_usage):
            key = self.api("/api/start", PLAN, 202)["job_id"]
            state = self.result(key, "error")
        self.assertEqual([f["id"] for f in state["flights"]], [PARENT])
        self.assertIn("disk", state["jobs"][0]["error"].lower())
        self.api(f"/clips/{key}/api/session", status=404)

    def test_loopback_and_invalid_requests(self):
        self.launch()
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertIn(b"workspace.js", self.api("/"))
        for headers in ({"Origin":"https://example.org"}, {"Host":"example.org"},
                        {"Sec-Fetch-Site":"cross-site", "Sec-Fetch-Mode":"navigate"}):
            self.api("/api/check", PLAN, 403, **headers)
            self.api("/api/workspace", status=403, **headers)
        self.api("/api/start", PLAN, 400, **{"Content-Type":"text/plain"})
        for data in (b"{", [], dict(PLAN, parent_id="unknown"), dict(PLAN, video_id="x"),
                     dict(PLAN, parent_id=""), dict(PLAN, mode="video")):
            self.api("/api/start", data, 400)
        self.api("/api/video", b"not a video", 400, **{"Content-Type":"application/octet-stream"})
        self.api(f"/clips/{PARENT}/observations.sqlite", status=404)
        self.api("/public/", status=404)
        self.assertEqual(self.api()["jobs"], [])

    def test_upload_and_discard_without_a_decoder(self):
        self.launch()
        binary = {"Content-Type":"application/octet-stream"}
        with patch("uav_events.workspace.describe_video", return_value=VIDEO):
            token = self.api("/api/video", b"1234ftyp" + bytes(20), 201, **binary)["video_id"]
        self.api("/api/start", dict(mode="video",video_id=token), 400)
        self.assertTrue(self.api("/api/video/"+token, method="DELETE")["discarded"])
        self.api("/api/check", dict(mode="video",video_id=token), 400)
        self.assertFalse(self.api()["ready"])

    def test_active_job_is_exclusive_and_stop_hides_partial_output(self):
        self.launch()
        started = Event()

        def wait_for_stop(*args, stop, **kwargs):
            started.set()
            if not stop.wait(5):
                raise RuntimeError("Timed out waiting for cancellation")
            return {"status":"stopped"}

        with patch("uav_events.workspace.replay", side_effect=wait_for_stop):
            key = self.api("/api/start", PLAN, 202)["job_id"]
            self.assertTrue(started.wait(3))
            self.api("/api/start", PLAN, 400)
            self.assertTrue(self.api("/api/stop/"+key, {})["requested"])
            state = self.result(key, "stopped")
            self.assertEqual([f["id"] for f in state["flights"]], [PARENT])
            self.api(f"/clips/{key}/api/session", status=404)
