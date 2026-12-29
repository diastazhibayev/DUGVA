"""Compatibility checks for the ephemeral AGI projection sink and the SQLite path."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from uav_events.review_replay import Camera, project_clip, run_clip
from uav_events.store import Store


def recording():
    # Identity 0 persists across frames. Two untracked boxes may coexist.
    pose = dict(extrinsic=[[1, 0, 0, -3], [0, -1, 0, 4],
                           [0, 0, -1, 60], [0, 0, 0, 1]], position=[3, 4, 60])
    camera = Camera(dict(agent=3, image_size=[3840, 2160],
                         intrinsic=[[1200, 0, 1920], [0, 1200, 1080], [0, 0, 1]],
                         distortion=[0] * 5, ground_plane=dict(z0=0, gx=0, gy=0),
                         frames={f"{i:06d}": pose for i in (36, 38, 39)}), 3)
    frames = []
    for fid in range(4):
        tracks, detector = [], []
        for i, tid in enumerate((0, None, None) if fid != 2 else ()):
            x = 1920 + fid * 2 + 50 * i
            bbox = [x - 10, 1070, x + 10, 1090]
            tracks.append(dict(id=tid, cls="car", confidence=.8, bbox=bbox,
                               ref_id=3, x=900, y=-50, in_area=False, upper=[0, 0]))
            detector.append(dict(confidence=.8, bbox=bbox, category="car"))
        frames.append(dict(id=fid, source_id=f"{fid+36:06d}", tracks=tracks, detector=detector))
    return dict(frames=frames), camera, dict(run_id="parity", source_id="cam3_1")


class ProjectionParityTests(unittest.TestCase):
    def test_serial_and_parallel_storage_parity(self):
        data, camera, meta = recording()
        original = deepcopy((data, meta))
        reference = None
        for backend in ("sqlite", "memory"):
            for parallel in (False, True):
                with self.subTest(storage=backend, parallel=parallel):
                    info, frames = project_clip(data, camera, meta, storage=backend, parallel=parallel)
                    self.assertEqual(info["status"], "finished")
                    stats = info["stats"]
                    self.assertEqual((4, 9), (stats["frames"], stats["observations"]))
                    self.assertEqual([f"{i:06d}" for i in range(36, 40)], [f["source_id"] for f in frames])
                    self.assertEqual([], frames[2]["tracks"])
                    self.assertEqual([0, None, None], [t["id"] for t in frames[0]["tracks"]])
                    self.assertEqual(frames[0]["tracks"][0]["upper"], [3., 4.])
                    self.assertAlmostEqual(frames[3]["tracks"][0]["x"], 3.3)
                    self.assertAlmostEqual(frames[3]["tracks"][0]["upper"][0], 3.29625)
                    for track in frames[1]["tracks"]:
                        self.assertEqual(track["geolocation_error"], "missing_camera_pose")
                        self.assertIsNone(track["x"])
                        self.assertIsNone(track["y"])
                        self.assertNotIn("upper", track)
                    self.assertNotIn("ref_id", json.dumps(frames))
                    self.assertNotIn("in_area", json.dumps(frames))
                    current = (stats["prediction_sha256"], frames)
                    if reference is None:
                        reference = current
                    self.assertEqual(reference, current)
        self.assertEqual(original, (data, meta))

    def test_duplicate_id_rejected_even_without_pose(self):
        for fid in (0, 1):
            for backend in ("memory", "sqlite"):
                data, camera, meta = recording()
                data["frames"][fid]["tracks"][1]["id"] = 0
                with self.subTest(fid=fid, storage=backend):
                    with self.assertRaises((sqlite3.IntegrityError, ValueError)):
                        project_clip(data, camera, meta, storage=backend)

    def test_malformed_inputs_never_publish_partial_results(self):
        for backend in ("memory", "sqlite"):
            for issue in ("time", "box", "score"):
                data, camera, meta = recording()
                frame = data["frames"][-1]
                if issue == "time":
                    frame["source_id"] = "000041"
                elif issue == "box":
                    frame["tracks"][0]["bbox"] = [0, 1, 0, 3]
                else:
                    frame["detector"][0]["confidence"] = float("nan")
                with self.subTest(issue=issue, storage=backend), self.assertRaises(ValueError):
                    project_clip(data, camera, meta, storage=backend)
        with self.assertRaises(ValueError):
            project_clip(*recording(), storage="unknown")

    def test_memory_run_is_separate_from_existing_persistent_recording(self):
        data, camera, meta = recording()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "existing.sqlite"
            with Store.create(path, meta) as db:
                info = run_clip(data, camera, db)
                before = list(db.frames(include_evaluation=False))
            with patch.object(Store, "create", side_effect=AssertionError("SQLite opened")):
                transient, output = project_clip(data, camera, meta, storage="memory")
            # Modifying a returned projection must never change a saved run.
            output[0]["tracks"][0]["x"] = -20.
            with Store(path) as db:
                self.assertEqual(info, db.meta())
                self.assertEqual(before, list(db.frames(include_evaluation=False)))
            self.assertEqual(info["stats"]["prediction_sha256"], transient["stats"]["prediction_sha256"])
