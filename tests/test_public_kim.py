"""Checks for nominal gimbal projection and leakage-free spatial folds."""

import csv
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import public_kim as kim


class PublicKimTest(unittest.TestCase):
    def test_pose_conventions(self):
        text = ("1\n00:00:00,000 --> 00:00:01,000\n"
                "RTK (129.1, 31.0, 22), HOME (1, 2, 99m), H 10.0m, "
                "F.PRY (-4.0°, 2.0°, -8.0°), G.PRY (-45.0°, 0.0°, 90.0°)")
        pose = kim.first_pose(text)
        self.assertEqual(pose, kim.TelemetrySample(0, 31, 129.1, 10, 0, -45, 90))
        model = kim.geolocator()
        center = model.locate(1920, 1080, pose)
        self.assertAlmostEqual(center.east_m, 10)
        self.assertAlmostEqual(center.north_m, 0)
        self.assertLess(model.locate(2200, 1080, pose).north_m, 0)
        self.assertLess(model.locate(1920, 1280, pose).east_m, 10)
        with self.assertRaises(ValueError):
            kim.first_pose(text.replace("00:00:00,000", "00:00:00,500"))

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "mapping extra required")
    def test_zone_52_central_meridian_and_axis_order(self):
        pose = kim.TelemetrySample(0, 0.0, 129.0, 10, 0, -90, 0)
        xy = kim.project([(1920, 1080), (2176, 1080), (1920, 824)], pose)
        # UTM has scale 0.9996 on the central meridian, with a 500 km false easting.
        np.testing.assert_allclose(xy, [[500000, 0], [500000.9996, 0], [500000, .9996]],
                                   atol=1e-6, rtol=0)

    def test_known_projective_transform_and_exclusion(self):
        uv = np.array([(u, v) for u in [900, 1500, 2200] for v in [500, 1000, 1500]])
        matrix = np.array([[1, .1, 50], [-.2, .7, 10], [.0002, -.0001, 1]])
        temp = np.column_stack([uv, np.ones(9)]) @ matrix.T
        xy = temp[:, :2] / temp[:, 2:] + [350000, 4100000]
        direct = xy + [2., -1.]
        expected = kim.leave_one_out(uv, xy, direct)
        for method in ("homography_loo", "translation_loo"):
            np.testing.assert_allclose(expected[method], xy, atol=1e-7, rtol=0)
        for i in range(9):
            changed = xy.copy()
            changed[i] += [2000, 9000]
            test = kim.leave_one_out(uv, changed, direct)
            for method in expected:
                np.testing.assert_array_equal(test[method][i], expected[method][i])

    def test_degenerate_geometry_is_rejected(self):
        line = np.arange(16.).reshape(8, 2)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            kim.fit_predict(line, line, [12, 12])

    def test_archived_metrics_and_fold_membership(self):
        archived = json.loads((kim.OUTPUT / "summary.json").read_text(encoding="utf-8"))
        with (kim.OUTPUT / "points.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        for method, metrics in archived["metrics"].items():
            subset = [r for r in rows if r["method"] == method]
            self.assertEqual(tuple(r["test_id"] for r in subset), kim.IDS)
            distances = []
            for row in subset:
                expected = set() if method == "direct" else set(kim.IDS) - {row["test_id"]}
                self.assertEqual(set(row["training_ids"].split()), expected)
                distance = math.hypot(float(row["pred_e_m"]) - float(row["ref_e_m"]),
                                      float(row["pred_n_m"]) - float(row["ref_n_m"]))
                self.assertAlmostEqual(distance, float(row["error_m"]))
                distances.append(distance)
            self.assertAlmostEqual(metrics["rmse_m"], math.sqrt(sum(d*d for d in distances) / 9))
            self.assertAlmostEqual(metrics["mean_m"], sum(distances) / 9)
            self.assertAlmostEqual(metrics["median_m"], sorted(distances)[4])
            self.assertAlmostEqual(metrics["max_m"], max(distances))
            self.assertEqual(metrics["count_le_2m"], sum(d <= 2 for d in distances))

    @unittest.skipUnless(importlib.util.find_spec("rasterio") and kim.DATA.is_dir(),
                         "mapping extra and local Kim data required")
    def test_zenodo_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            rerun = kim.run(output=Path(folder))
            for filename in ["points.csv", "sensitivity.csv"]:
                with (kim.OUTPUT / filename).open(encoding="utf-8") as source:
                    expected = list(csv.DictReader(source))
                with (Path(folder) / filename).open(encoding="utf-8") as replay:
                    actual = list(csv.DictReader(replay))
                for row, check in zip(actual, expected, strict=True):
                    for key, value in row.items():
                        if key in ["parameter", "method", "test_id", "training_ids"]:
                            self.assertEqual(value, check[key])
                        else:
                            self.assertAlmostEqual(float(value), float(check[key]), delta=1e-6)
            self.assertEqual(rerun["metrics"]["direct"]["count_le_2m"], 3)
