"""Cross-check browser payloads against the archived public geolocation results."""
import ast
import json
import math
import statistics
import unittest
from collections import Counter
from unittest.mock import patch

from uav_events import public_data as data
from study_archive import requires_studies


class PublicDataTest(unittest.TestCase):
    def test_closed_catalog(self):
        for name in ("", "Berlin", "berlin/../kim", "../powder", None, []):
            with self.subTest(name=name), self.assertRaises(ValueError):
                data.dataset(name)

@requires_studies
class ArchivedPublicDataTest(unittest.TestCase):
    def test_all_coordinates_in_native_frames(self):
        for name in ("berlin", "kim", "powder"):
            collection = data.dataset(name)
            json.dumps(collection, allow_nan=False)
            for frame in collection["frames"]:
                ids = [point["id"] for point in frame["points"]]
                self.assertEqual(len(ids), len(set(ids)))
                for point in frame["points"]:
                    self.assertIsInstance(point["id"], str)
                    self.assertTrue(0 <= point["u"] < collection["width"])
                    self.assertTrue(0 <= point["v"] < collection["height"])

    def test_berlin_sample_and_multiple_markers(self):
        results = data.dataset("berlin")
        frames = results["frames"]
        self.assertEqual([f["id"] for f in frames], list(range(0, 8201, 100)))
        self.assertEqual(Counter(f["status"] for f in frames),
                         {"partial": 2, "absent": 20, "visible": 61})
        self.assertEqual([p["id"] for p in frames[7]["points"]], ["3", "7"])
        self.assertEqual([p["id"] for p in frames[8]["points"]], ["3", "7"])
        self.assertTrue(all(not f["points"] for f in frames if f["status"] != "visible"))
        points = [p for f in frames for p in f["points"]]
        self.assertEqual(len(points), 63)
        self.assertAlmostEqual(points[0]["lat"], 52.44853417172971)
        self.assertAlmostEqual(points[0]["lon"], 13.648176211797647)
        self.assertAlmostEqual(points[0]["drone_lat"], 52.44853865372168)
        self.assertAlmostEqual(points[0]["drone_lon"], 13.648248)
        if data.REFERENCE.is_file():
            self.assertEqual(points[0]["ref_lat"], 52.4485358)
            self.assertEqual(points[0]["ref_lon"], 13.6481780)
        for p in points:
            self.assertAlmostEqual(math.hypot(p["east"], p["north"]), p["values"]["direct"])
        for method, key in [("direct", "primary"), ("gps", "baseline_drone_gps")]:
            values = [p["values"][method] for p in points]
            self.assertAlmostEqual(statistics.mean(values), results["summary"][key]["mean_m"])

    def test_berlin_without_optional_reference(self):
        with patch.object(data, "REFERENCE", data.RESULTS / "no-reference.csv"):
            first = data.dataset("berlin")["frames"][1]["points"][0]
            self.assertIsNone(first["ref_lat"])
            self.assertIsNone(first["ref_lon"])
            self.assertGreater(first["values"]["direct"], 0)

    def test_kim_joins_each_method_to_its_test_point(self):
        results = data.dataset("kim")
        frame, = results["frames"]
        self.assertEqual((frame["id"], frame["status"]), (0, "visible"))
        points = frame["points"]
        self.assertEqual([p["id"] for p in points], [f"GCP{i}" for i in range(1, 10)])
        for p in points:
            for method, error in p["values"].items():
                east, north = p["positions"][method]
                self.assertAlmostEqual(math.hypot(east - p["ref_e"], north - p["ref_n"]), error)
        for name, scores in results["summary"]["metrics"].items():
            values = [p["values"][name] for p in points]
            self.assertAlmostEqual(statistics.mean(values), scores["mean_m"])
            self.assertEqual(sum(v <= 2 for v in values), scores["count_le_2m"])

    def test_powder_template_is_excluded_from_drift(self):
        results = data.dataset("powder")
        first, *others = results["frames"]
        self.assertEqual((first["id"], first["status"]), (600, "reference"))
        self.assertEqual([f["id"] for f in others], list(range(601, 840)))
        self.assertEqual([p["id"] for p in first["points"]], list("123456"))
        self.assertTrue(all(p["values"] == {"log": None, "registered": None}
                            for p in first["points"]))
        # Check against the extraction script without importing OpenCV.
        source = (data.ROOT / "scripts/public_powder.py").read_text(encoding="utf-8")
        assignment = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                          and any(getattr(t, "id", None) == "MARKS" for t in node.targets))
        self.assertEqual([(p["u"], p["v"]) for p in first["points"]],
                         ast.literal_eval(assignment.value))
        points = [p for f in others for p in f["points"]]
        self.assertEqual(len(points), 1434)
        for method in ("log", "registered"):
            scores = results["summary"]["pavement_repeatability"][method]
            self.assertAlmostEqual(statistics.mean(p["values"][method] for p in points),
                                   scores["pooled_descriptive"]["mean_m"])
