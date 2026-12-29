"""Geometry and integration tests for the AGI prediction-only replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uav_events.engine import Bus
from uav_events.review_replay import Camera, replay_clips, run_clip
from uav_events.store import Store


def sample_camera():
    # Camera at (10, 20, 50), looking straight down. Only the first two
    # exposures have a pose. The second one contains no vehicle.
    pose = dict(extrinsic=[[1, 0, 0, -10], [0, -1, 0, 20],
                           [0, 0, -1, 50], [0, 0, 0, 1]], position=[10, 20, 50])
    return dict(agent=3, image_size=[3840, 2160],
                intrinsic=[[1000, 0, 1920], [0, 1000, 1080], [0, 0, 1]],
                distortion=[0] * 5, ground_plane=dict(z0=0, gx=0, gy=0),
                frames={"000032": pose, "000033": pose})


def sample_vision():
    point = dict(id=83, cls="car", confidence=.85, bbox=[2110, 970, 2130, 990],
                 x=-1000, y=900, ref_id=8, ref_x=222, upper=[-256, 909])
    det = dict(category="car", confidence=.9, bbox=point["bbox"], ref_id=2, in_area=False)
    return dict(clip="cam3_1", config=dict(fps=10, imgsz=960),
                frames=[dict(id=i, source_id=f"{32+i:06}", tracks=[point] if i != 1 else [],
                             detector=[det] if i != 1 else []) for i in range(3)])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_engine_event_chain_on_two_planes_and_missing_pose(self):
        camera = Camera(sample_camera(), 3)
        bus = Bus()
        events = []
        bus.subscribe("*", events.append)
        meta = dict(run_id="test_replay", source_id="cam3_1")
        with Store.create(self.root / "store.sqlite", meta) as db:
            info = run_clip(sample_vision(), camera, db, bus=bus)
            rows = list(db.frames(include_evaluation=False))
            self.assertEqual(info["status"], "finished")
            self.assertEqual([0, 1, 2], [e.key.frame_id for e in events if e.topic == "FrameStored"])
            self.assertEqual({"FrameReady", "VisionReady", "PoseReady", "PositionsReady", "FrameStored"},
                             {e.topic for e in events})
            self.assertFalse(any(b"ref_id" in e.body or b"in_area" in e.body for e in events))
            self.assertNotIn("flight_log", json.dumps(rows))
            self.assertEqual([], rows[1]["targets"])
            t = rows[0]["targets"][0]
            self.assertEqual((20., 25.), (t["local_x_m"], t["local_y_m"]))
            self.assertAlmostEqual(t["alternative"]["local_x_m"], 19.85)
            self.assertAlmostEqual(t["alternative"]["local_y_m"], 24.925)
            self.assertEqual(rows[2]["synchronization"]["source_frame"], "000034")
            self.assertEqual(rows[2]["targets"][0]["geolocation_error"], "missing_camera_pose")
            self.assertIsNone(rows[2]["targets"][0]["local_x_m"])
        with Store.create(self.root / "serial.sqlite", meta) as db:
            serial = run_clip(sample_vision(), camera, db, parallel=False)
            self.assertEqual(serial["stats"]["prediction_sha256"], info["stats"]["prediction_sha256"])

    def test_reproject_with_only_camera_and_vision_and_check_tampering(self):
        camera = self.root / "camera_3.json"
        vision = self.root / "vision_960/cam3_1.json"
        vision.parent.mkdir()
        camera.write_text(json.dumps(sample_camera()), encoding="utf8")
        vision.write_text(json.dumps(sample_vision()), encoding="utf8")
        size, name, frames = next(replay_clips(self.root, self.root))
        self.assertEqual((size, name), (960, "cam3_1"))
        self.assertEqual(frames[2]["tracks"][0]["geolocation_error"], "missing_camera_pose")
        self.assertNotIn("ref_id", json.dumps(frames))
        # Both null conventions denote an unavailable second position.
        frames[2]["tracks"][0]["upper"] = [None, None]
        data = dict(camera_sha256=hashlib.sha256(camera.read_bytes()).hexdigest(),
                    vision_sha256=hashlib.sha256(vision.read_bytes()).hexdigest(), frames=frames)
        out = self.root / "projected_960/cam3_1.json"
        out.parent.mkdir()
        out.write_text(json.dumps(data), encoding="utf8")
        report = {}
        list(replay_clips(self.root, self.root, verification=report))
        self.assertEqual(report[name]["observations"], 2)
        self.assertEqual(report[name]["max_difference_m"], 0)
        data["frames"][0]["tracks"][0]["upper"][0] += .01
        out.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Projection mismatch"):
            list(replay_clips(self.root, self.root, verification={}))
        camera.write_text(json.dumps(sample_camera()) + "\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "recorded inputs"):
            list(replay_clips(self.root, self.root, verification={}))

    def test_drifted_pose_rejected_and_plane_gradient_applied(self):
        spec = sample_camera()
        spec["ground_plane"]["gx"] = .25
        camera = Camera(spec, 3)
        pose, _ = camera.pose("000032", 0.)
        target = {"bbox": dict(x1=2110, y1=970, x2=2130, y2=990)}
        result = camera.project(0, 0., pose, [target])[0]
        # x = 10 + .2*(50 - .25*x)
        self.assertAlmostEqual(result["local_x_m"], 20/1.05)
        spec["frames"]["000032"]["position"][0] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent camera centre"):
            camera.pose("000032", 0.)
        with self.assertRaisesRegex(ValueError, "does not match"):
            Camera(spec, 4)

    def test_bad_detection_prevents_publishing_a_replay(self):
        camera = Camera(sample_camera(), 3)
        meta = dict(run_id="test_invalid", source_id="cam3_1")
        for i, change in enumerate((dict(category="fish"), dict(confidence=1.25),
                                    dict(confidence=False), dict(bbox=[0, 1, 4, 1]))):
            vision = sample_vision()
            vision["frames"][0]["detector"][0].update(change)
            with self.subTest(change=change), Store.create(self.root/f"{i}.db", meta) as db:
                with self.assertRaises(ValueError):
                    run_clip(vision, camera, db)
                self.assertEqual(db.meta()["status"], "error")
