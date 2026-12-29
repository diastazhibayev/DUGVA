"""Regression tests for the single-run SQLite store (no model, video or network)."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

from uav_events.store import Store


def target(track=1, *, name="car", score=.8, size=4, xy=(5, 10), lonlat=(8.4, 47.2)):
    return {
        "tracking_id": track, "class": name, "class_id": 3, "confidence": score,
        "bbox": dict(x1=1, y1=1, x2=1 + size, y2=1 + size),
        "east_m": -8, "north_m": 4,  # Relative to the drone, never used for map searches.
        "map_east_m": xy[0], "map_north_m": xy[1],
        "longitude": lonlat[0], "latitude": lonlat[1],
    }


def packet(fid, *targets):
    return {
        "frame_id": fid, "timestamp": fid / 10, "uav": {"yaw": 1.0},
        "targets": [dict(t, frame_id=fid, timestamp=fid / 10) for t in targets],
        "detector_boxes": [{"category": "car", "bbox": [1, 1, 5, 5], "confidence": .8}],
        "synchronization": {"status": "interpolated"},
    }


class TestStore(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "проверка #1" / "session.sqlite"
        self.meta = {"run_id": "run-1", "source_id": "flight-707", "config": {"threshold": .3}}
        self.s = Store.create(self.path, self.meta)
        self.addCleanup(self.s.close)

    def test_identity_reopen_and_no_overwrite(self):
        item = packet(0, target())
        self.s.append(item)
        with self.assertRaises(FileExistsError):
            Store.create(self.path, self.meta)
        self.s.finish("finished", stats={"frames": 1})
        self.s.close()
        with Store(self.path) as existing:
            self.assertEqual(existing.meta(), dict(self.meta, status="finished", stats={"frames": 1}))
            self.assertEqual(existing.frame(0), dict(item, run_id="run-1", source_id="flight-707"))
            self.assertIsNone(existing.frame(1))
            with self.assertRaises(ValueError):
                existing.append(packet(1))
            with self.assertRaises(ValueError):
                existing.finish("error")
        missing = self.path.with_name("missing.sqlite")
        with self.assertRaises(sqlite3.OperationalError):
            Store(missing)
        self.assertFalse(missing.exists())

    def test_invalid_packet_cannot_move_cursor(self):
        for invalid in (packet(-1), packet(2), dict(packet(0), run_id="other"),
                        dict(packet(0), source_id="other"), dict(packet(0), timestamp=-1),
                        packet(0, target(False)), packet(0, target(score=float("nan"))),
                        packet(0, target(score=1.1)), packet(0, target(xy=(2, None))),
                        packet(0, dict(target(), north_m=None)),
                        packet(0, target(lonlat=(181, 0))), packet(0, target(size=-2)),
                        packet(0, dict(target(), evaluation={"error_m": 0})),
                        dict(packet(0), targets=[dict(target(), frame_id=False)]),
                        dict(packet(0), targets=[dict(target(), timestamp=False)]),
                        dict(packet(0), targets=[dict(target(), frame_id=1)]),
                        dict(packet(0), targets=[dict(target(), timestamp=3)])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.s.append(invalid)
        self.assertEqual(list(self.s.frames()), [])
        self.s.append(packet(0))
        self.s.append(dict(packet(1), timestamp=None))
        with self.assertRaises(ValueError):
            self.s.append(dict(packet(2), timestamp=0))
        with self.assertRaises(ValueError):
            self.s.append(packet(1))
        self.s.append(packet(2))
        self.assertEqual([f["timestamp"] for f in self.s.frames()], [0, None, .2])

    def test_rollback_on_duplicate_track_and_pending_detections(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.s.append(packet(0, target(2), target(2)))
        self.assertIsNone(self.s.frame(0))
        self.assertEqual(self.s.find(), [])
        self.s.append(packet(0, target(None), target(None), target(2)))
        self.assertEqual([t["tracking_id"] for t in self.s.find()], [None, None, 2])
        self.assertEqual([t["tracking_id"] for t in self.s.tracks()], [2])

    def test_anonymous_observations_keep_original_index_after_filtering_and_export(self):
        self.s.append(packet(0))
        items = [target(None, score=.4), target(None, score=.95)]
        self.s.append(dict(packet(1), targets=items))
        self.s.append(dict(packet(2), timestamp=None, targets=[target(None)]))
        self.s.finish("finished")
        self.s.set_evaluation(1, 1, {"error_m": .2})
        self.assertNotIn("frame_id", items[1])
        self.assertEqual(self.s.frame(1)["targets"][1]["frame_id"], 1)
        self.assertEqual(self.s.frame(1)["targets"][1]["timestamp"], .1)
        self.assertIsNone(self.s.frame(2)["targets"][0]["timestamp"])
        match, = self.s.find(min_confidence=.9)
        self.assertEqual(match["observation_index"], 1)
        self.assertEqual(match["evaluation"], {"error_m": .2})
        csv_rows = list(csv.DictReader(io.StringIO(self.s.export("csv"))))
        self.assertEqual([r["observation_index"] for r in csv_rows], ["0", "1", "0"])
        features = json.loads(self.s.export("geojson"))["features"]
        self.assertEqual([f["properties"]["observation_index"] for f in features], [0, 1, 0])
        root = ElementTree.fromstring(self.s.export("kml"))
        values = root.findall(".//{*}Data[@name='observation_index']/{*}value")
        self.assertEqual([v.text for v in values], ["0", "1", "0"])

    def test_search_inclusive_time_id_and_map_bounds(self):
        self.s.append(packet(0, target(track=0), target(track=2, name="bus", xy=(0, 0))))
        self.s.append(packet(1, target(track=0, score=.95, size=5, lonlat=(9.1, 47))))
        self.s.append(packet(2, target(track=0, xy=(None, None), lonlat=(None, None))))
        results = self.s.find(category="car", track_id=0, min_confidence=.95,
                              start=.1, end=.1, bounds=(4, 8, 5, 10))
        self.assertEqual([t["frame_id"] for t in results], [1])
        self.assertEqual(self.s.find(bounds=(-9, 2, -7, 6)), [])
        self.assertEqual(len(self.s.find(geo_bounds=(8.4, 47.2, 8.5, 49))), 2)
        self.assertEqual(len(self.s.find(bounds=(-10, -10, 10, 10))), 3)
        self.assertEqual(len(self.s.find(track_id=0)), 3)
        self.assertEqual(self.s.find(category="car' OR 1=1 --"), [])
        for kwargs in (dict(start=1, end=0), dict(min_confidence=float("nan")),
                       dict(bounds=(1, 1, 0, 1)), dict(geo_bounds=(10, -91, 11, 50))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.s.find(**kwargs)

    def test_geographic_bounds_cross_dateline(self):
        self.s.append(packet(0, target(1, lonlat=(-179, 0)), target(2, lonlat=(179, 0)),
                             target(3, lonlat=(0, 0))))
        self.assertEqual([t["tracking_id"] for t in self.s.find(geo_bounds=(178, -1, -178, 1))],
                         [1, 2])

    def test_history_excludes_leading_and_trailing_gaps(self):
        for fid in range(9):
            items = [target(1, size=(10 if fid == 4 else 3))] if fid in (1, 4, 5, 7) else []
            self.s.append(packet(fid, *items))
        self.assertEqual(self.s.tracks(), [{"tracking_id": 1, "class": "car", "count": 4,
                                             "first": 1, "last": 7, "best_frame": 4,
                                             "gaps": [[2, 3], [6, 6]]}])

    def test_reading_and_evaluating_never_modify_predictions(self):
        self.s.append(packet(0, target(None), target(2)))
        raw = self.s.frame(0)
        with self.assertRaises(ValueError):
            self.s.set_evaluation(0, 0, {})
        self.s.finish("finished")
        with self.assertRaises(sqlite3.IntegrityError):
            self.s.set_evaluation(0, 2, {})
        self.s.set_evaluation(0, 1, {"error_m": 0.25})
        self.s.frame(0)["targets"].clear()
        self.assertEqual(list(self.s.frames(include_evaluation=False)), [raw])
        self.assertNotIn("evaluation", self.s.find(include_evaluation=False)[1])
        self.assertNotIn("evaluation", self.s.frame(0)["targets"][0])
        self.assertEqual(self.s.find(track_id=2)[0]["evaluation"], {"error_m": .25})
        self.assertEqual(json.loads(self.s.export("jsonl")), self.s.frame(0))

    def test_manual_annotations_survive_reopen_but_are_never_predictions(self):
        self.s.append(packet(0))
        self.s.finish("finished")
        with self.assertRaises(ValueError):
            self.s.add_marker({"frame_id": 55, "kind": "bookmark"})
        first = self.s.add_marker({"frame_id": 0, "kind": "point", "u": 1, "v": 2, "note": "甲车"})
        second = self.s.add_marker({"frame_id": 0, "kind": "bookmark", "note": "поворот"})
        self.assertEqual(json.loads(self.s.export("markers")), [first, second])
        self.assertEqual(self.s.find(), [])
        self.assertNotIn("поворот", self.s.export("jsonl"))
        self.s.close()
        with Store(self.path) as reopened:
            self.assertEqual(reopened.markers(), [first, second])
            self.assertTrue(reopened.delete_marker(first["id"]))
            self.assertFalse(reopened.delete_marker(first["id"]))
            self.assertEqual(reopened.markers(), [second])

    def test_incomplete_run_not_scorable(self):
        self.s.append(packet(0, target()))
        self.s.finish("incomplete", error="short file")
        self.assertEqual(self.s.meta()["error"], "short file")
        with self.assertRaises(ValueError):
            self.s.set_evaluation(0, 0, {})
        self.assertEqual(len(self.s.find()), 1)

    def test_scoring_batch_is_atomic(self):
        self.s.append(packet(0, target()))
        self.s.append(packet(1, target()))
        self.s.finish("finished")
        with self.assertRaises(sqlite3.IntegrityError):
            self.s.set_evaluations([(0, 0, {"error_m": .2}), (1, 1, {"error_m": .7})])
        self.assertTrue(all("evaluation" not in t for t in self.s.find()))
        self.s.set_evaluations([(0, 0, {"error_m": .2}), (1, 0, {"error_m": .7})])
        self.assertEqual([t["evaluation"]["error_m"] for t in self.s.find()], [.2, .7])

    def test_csv_formula_cells_xml_escaping_and_coordinate_order(self):
        names = ["=1+2", " +1", "-3+1", "@SUM", "\tABC", "<公交> & car,2"]
        self.s.append(packet(0, *(target(i, name=name) for i, name in enumerate(names))))
        self.s.append(packet(1, target(1, xy=(None, None), lonlat=(None, None))))
        self.s.finish("finished")
        self.s.set_evaluation(0, 1, {"error_m": .04})
        rows = list(csv.DictReader(io.StringIO(self.s.export("csv"))))
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["class"] for r in rows[:5]], ["'" + v for v in names[:5]])
        self.assertEqual(rows[5]["class"], names[5])
        self.assertEqual(rows[1]["error_m"], "0.04")
        self.assertEqual(rows[0]["east_m"], "-8")
        features = json.loads(self.s.export("geojson"))["features"]
        self.assertEqual(len(features), 6)
        self.assertEqual(features[0]["geometry"]["coordinates"], [8.4, 47.2])
        root = ElementTree.fromstring(self.s.export("kml"))
        kml = "{http://www.opengis.net/kml/2.2}"
        self.assertEqual(len(root.findall(".//" + kml + "Placemark")), 6)
        self.assertIn(names[5], root.findall(".//" + kml + "name")[-1].text)
        self.assertEqual(root.find(".//" + kml + "coordinates").text, "8.4,47.2")
        with self.assertRaises(ValueError):
            self.s.export("xlsx")

    def test_concurrent_readers_and_marker_writers(self):
        self.s.append(packet(0, target()))
        self.s.finish("finished")

        def add(i):
            marker = self.s.add_marker({"frame_id": 0, "kind": "bookmark", "note": str(i)})
            self.assertEqual(self.s.frame(0)["frame_id"], 0)
            self.assertEqual(len(self.s.find()), 1)
            return marker["id"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(add, range(16)))
        self.assertEqual(len(set(ids)), 16)
        self.assertEqual(len(self.s.markers()), 16)


if __name__ == "__main__":
    unittest.main()
