"""Event ordering, projection isolation and replay consistency on short, local fixtures."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from PIL import Image

from uav_events.engine import Bus, Engine, Incomplete
from uav_events.sessions import DB, _make, png, replay
from uav_events.store import Store
from uav_monitoring.config import PipelineConfig


class RunFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class EventIsolation(RunFixture):
    def run_graph(self, projector, parallel):
        events = {0: [], 1: []}
        bus = Bus()
        bus.subscribe("*", lambda event: events[event.key.frame_id].append(event.topic))
        engine = Engine(
            lambda fid, image: ([], []),
            lambda fid, ts: (dict(timestamp=ts, latitude=47., longitude=8.), {}),
            projector, parallel=parallel, bus=bus,
        )
        with Store.create(self.root / f"{parallel}.sqlite", dict(run_id="r", source_id="s")) as store:
            meta = engine.run([(0, 0., None), (1, 1., None)], store, expected=2)
            return events, meta, list(store.frames())

    def test_event_causality(self):
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                events, _, _ = self.run_graph(lambda *args: [], parallel)
                for topics in events.values():
                    self.assertEqual(topics[0], "FrameReady")
                    self.assertCountEqual(topics[1:3], ["VisionReady", "PoseReady"])
                    self.assertEqual(topics[3:], ["PositionsReady", "FrameStored"])

    def test_projector_cannot_rewrite_pose(self):
        def changing_projector(fid, ts, uav, tracks):
            uav["latitude"] = 88.
            return []
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                _, meta, frames = self.run_graph(changing_projector, parallel)
                self.assertEqual(meta["origin"], [47., 8.])
                self.assertEqual([f["uav"]["latitude"] for f in frames], [47., 47.])

    def test_prediction_checksum_excludes_rolled_back_frame(self):
        track = {"class": "car", "class_id": 3, "confidence": .75, "tracking_id": 8,
                 "bbox": dict(x1=10., y1=10., x2=20., y2=20.)}
        stored = []
        bus = Bus()
        bus.subscribe("FrameStored", lambda event: stored.append(event.data))
        # The second frame violates SQLite's one-observation-per-track constraint.
        engine = Engine(lambda *_: ([], []), lambda *_: ({}, {}),
                        lambda fid, *_: [track] * (fid + 1), parallel=False, bus=bus)
        with Store.create(self.root / "error.sqlite", dict(run_id="r", source_id="s")) as store:
            with self.assertRaises(sqlite3.IntegrityError):
                engine.run([(0, 0., None), (1, 1., None)], store, expected=2)
            meta = store.meta()
            self.assertEqual(meta["status"], "error")
            self.assertEqual(meta["stats"]["frames"], 1)
            self.assertIsNone(store.frame(1))
            self.assertEqual(len(stored), 1)
            line = json.dumps(stored[0], sort_keys=True, allow_nan=False) + "\n"
            self.assertEqual(meta["stats"]["prediction_sha256"], hashlib.sha256(line.encode()).hexdigest())


class ReplayInputs(RunFixture):
    def setUp(self):
        super().setUp()
        self.parent = self.root / "original"
        self.child = self.root / "new"
        camera = self.root / "camera.json"
        camera.write_text(json.dumps(dict(width=1000, height=800,
                              K=[[500, 0, 500], [0, 500, 400], [0, 0, 1]])), encoding="utf8")
        pose = self.root / "pose.csv"
        pose.write_text("timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
                        "0,47,8,100,0,0,0\n1,47,8,100,0,0,0\n", encoding="utf8")
        cfg = PipelineConfig(self.root / "input.avi", camera_calibration_path=camera, telemetry_path=pose)
        target = {"class": "car", "class_id": 3, "confidence": .875, "tracking_id": 7,
                  "bbox": dict(x1=740., y1=390., x2=760., y2=410.)}

        def source():
            Image.new("RGB", (1000, 800), "black").save(png(self.parent, 0))
            yield 0, 0., None

        _make(self.parent, cfg, width=1000, height=800, fps=1, source_id="s", title="test",
              relative=False, provenance={"kind": "custom"}, source=source(), expected=1,
              vision=lambda *_: ([], [target]), parallel=False)

    def test_override_calibration_with_fov(self):
        with Store(self.parent / DB) as parent:
            parent.set_evaluation(0, 0, {"error_m": 1.25})
            parent.add_marker({"frame_id": 0, "kind": "bookmark"})
        replay(self.parent, self.child, changes={"horizontal_fov_deg": 120, "vertical_fov_deg": 75})
        with Store(self.parent / DB) as parent, Store(self.child / DB) as child:
            self.assertEqual(parent.frame(0)["targets"][0]["east_m"], 50.)
            self.assertAlmostEqual(child.frame(0)["targets"][0]["east_m"], 86.6025403784)
            self.assertNotIn("camera.json", child.meta()["inputs"])
            self.assertNotIn("evaluation", child.frame(0)["targets"][0])
            self.assertEqual(child.markers(), [])

    def test_negative_gap_is_rejected(self):
        with self.assertRaises(ValueError):
            replay(self.parent, self.child, changes={"max_sync_gap_s": -1.})

    def test_replay_rejects_changed_pixels_at_original_size(self):
        Image.new("RGB", (1000, 800), "white").save(png(self.parent, 0))
        self.assert_replay_invalid()

    def test_replay_rejects_changed_predictions(self):
        # Simulate out-of-band edits while preserving valid dimensions, IDs and media.
        with closing(sqlite3.connect(self.parent / DB)) as db, db:
            (text,) = db.execute("SELECT target FROM observations").fetchone()
            target = json.loads(text)
            target["confidence"] = .625
            db.execute("UPDATE observations SET confidence=?, target=?",
                       (target["confidence"], json.dumps(target)))
        self.assert_replay_invalid()

    def assert_replay_invalid(self):
        with self.assertRaises((ValueError, Incomplete)):
            replay(self.parent, self.child)
        if (self.child / DB).exists():
            with Store(self.child / DB) as child:
                self.assertNotEqual(child.meta()["status"], "finished")


if __name__ == "__main__":
    unittest.main()
