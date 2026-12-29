"""Regression checks for the TU Berlin static ground-marker study."""

import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import public_berlin as berlin
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries


class BerlinGeometryTests(unittest.TestCase):
    def test_nadir_cardinal_directions_and_id_independence(self):
        obs = [
            dict(frame=0, marker_id=i, u_px=2048 + berlin.FOCAL_PX / 10, v_px=1080)
            for i in (3, 7)
        ]
        for yaw, expected in [(0, (0, 1.5)), (90, (-1.5, 0))]:
            series = TelemetrySeries([TelemetrySample(0, 52, 13, 15, 0, 0, yaw)])
            ps = list(berlin.project(series, obs, 0, 1))
            for p in ps:
                ne = berlin.delta_ne(p["estimated_lat"], p["estimated_lon"], 52, 13)
                np.testing.assert_allclose(ne, expected, atol=1e-5)
            self.assertEqual(ps[0]["estimated_lat"], ps[1]["estimated_lat"])
            self.assertEqual(ps[0]["estimated_lon"], ps[1]["estimated_lon"])

    def test_reverse_wrap_and_no_extrapolation(self):
        series = TelemetrySeries([
            TelemetrySample(0, 52, 13, 15, 0, 0, 179),
            TelemetrySample(0.2, 52, 13, 15, 0, 0, -179),
        ])
        obs = [dict(frame=0, marker_id=6, u_px=2048, v_px=1000)]
        p = next(berlin.project(series, obs, 0.1, 1))
        self.assertAlmostEqual(abs(p["yaw_deg"]), 180)
        self.assertLess(p["estimated_lat"], 52)
        self.assertEqual(list(berlin.project(series, obs, 0.3, 1)), [])

    def test_macro_equal_marker_weight(self):
        rows = [
            dict(frame=k, marker_id=i, distance_m=d)
            for k, i, d in [(100, 4, 0), (200, 4, 2), (300, 5, 4)]
        ]
        stats = berlin.describe(rows)
        self.assertEqual(stats["within_2m"], 2)
        self.assertEqual(stats["marker_macro_mean_m"], 2.5)
        self.assertEqual(stats["mean_m"], 2.0)
        self.assertAlmostEqual(stats["rmse_m"], math.sqrt(20/3))

    def test_calibration_does_not_see_held_out_errors(self):
        def row(k, i, x):
            return dict(frame=k, marker_id=i, north_error_m=x, east_error_m=-x)

        rows = [row(100, 3, 1), row(200, 3, 3), row(2300, 4, 4),
                row(700, 7, 1e6), row(2400, 4, 1e6), row(2600, 5, 1e6)]
        calibration, test = berlin.split(rows)
        np.testing.assert_allclose(berlin.fit_bias(calibration), [3, -3])
        self.assertEqual(test, [rows[-1]])
        for other in rows[3:]:
            with self.assertRaises(ValueError):
                berlin.fit_bias(calibration + [other])

    def test_annotation_center_is_independent_of_background(self):
        bgr = np.zeros((170, 170, 3), dtype=np.uint8)
        bgr[40:120, 50:130, :] = (240, 248, 120)
        bgr[61:88, 70:91, :] = (50, 230, 250)
        u, v, _ = berlin.refine(bgr, 3, 85, 85)
        np.testing.assert_allclose([u, v], [89.5, 79.5], atol=0.5)


class BerlinEvidenceTests(unittest.TestCase):
    def test_all_sampled_frames_accounted_for(self):
        seeds = berlin.read_csv(berlin.OUT / "seeds.csv")
        self.assertEqual({int(s["frame"]) for s in seeds}, set(berlin.FRAMES))
        obs = berlin.read_csv(berlin.OUT / "annotations.csv")
        self.assertEqual(len(obs), 63)
        self.assertEqual(sum(1 for s in seeds if s["status"] == "partial"), 2)
        self.assertEqual(sum(1 for s in seeds if s["status"] == "absent"), 20)
        self.assertEqual(len({o["frame"] for o in obs}), 61)
        for seed, o in zip([s for s in seeds if s["status"] == "visible"], obs, strict=True):
            self.assertEqual((o["frame"], o["marker_id"]), (seed["frame"], seed["marker_id"]))
            self.assertLess(abs(float(o["u_px"]) - float(seed["seed_x"])), 10)
            self.assertLess(abs(float(o["v_px"]) - float(seed["seed_y"])), 10)

    def test_published_scores_and_exclusions(self):
        rows = berlin.read_csv(berlin.OUT / "errors.csv")
        for r in rows:
            self.assertAlmostEqual(float(r["distance_m"]),
                                   math.hypot(float(r["north_error_m"]), float(r["east_error_m"])))
        summary = json.loads((berlin.OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(float(r["distance_m"]) <= 2 for r in rows), 59)
        self.assertAlmostEqual(summary["primary"]["marker_macro_mean_m"], 0.8779449934)
        self.assertEqual(summary["held_out_raw"]["n"], 35)
        self.assertEqual(summary["calibration_n"], 21)
        self.assertEqual(len(summary["sensitivity"]), 5)
        self.assertTrue(all(v["omitted"] == 0 for v in summary["sensitivity"]))

    @unittest.skipUnless((berlin.DATA / "DJI_flight_log.csv").exists(),
                         "Original TU Berlin files not present")
    def test_replay_without_reference_then_score_and_detect_tampering(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Nothing in this directory contains the surveyed target locations.
            for name in ("seeds.csv", "protocol_ru.md", "annotations.csv"):
                shutil.copyfile(berlin.OUT / name, folder / name)
            shutil.copyfile(berlin.DATA / "DJI_flight_log.csv", folder / "DJI_flight_log.csv")
            berlin.predict(folder, folder)
            self.assertFalse((folder / "reference.csv").exists())
            shutil.copyfile(berlin.DATA / "reference.csv", folder / "reference.csv")
            berlin.score(folder, folder)
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary["primary"]["marker_macro_mean_m"], 0.8779449934)
            self.assertAlmostEqual(summary["held_out_corrected"]["marker_macro_mean_m"], 0.5914646693)
            with (folder / "predictions.csv").open("ab") as f:
                f.write(b"\n")
            with self.assertRaises(ValueError):
                berlin.score(folder, folder)
