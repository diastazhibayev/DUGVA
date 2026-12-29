"""Checks for the public POWDER geometry case study."""
import json
import math
import unittest

import numpy as np

from scripts import public_powder as experiment


class PowderChecks(unittest.TestCase):
    def test_times_are_bounded_and_yaw_wraps(self):
        rows = [{"t_unix": t, "yaw": a} for t, a in ((0, 179), (0.1, -179), (1, 0))]
        series = experiment.Samples(rows)
        self.assertAlmostEqual(series.at(.05, ["yaw"], ["yaw"])[0][0], 180)
        for t in [-.01, .5, 1.01]:
            with self.assertRaises(ValueError):
                series.at(t, ["yaw"])
        with self.assertRaises(ValueError):
            experiment.Samples(rows[::-1])

    def test_grid_interpolation_and_bounds(self):
        dem = experiment.Terrain(np.array([[1, 2, 0], [2, 2, 1], [1, 3, 2], [2, 3, 3]]))
        self.assertAlmostEqual(dem(1.5, 2.25), 1)
        self.assertEqual(dem(2, 3), 3)
        with self.assertRaises(ValueError):
            dem(0.999, 2)

    def test_cam_axes_and_terrain(self):
        geo = experiment.FlatGroundGeolocator(
            experiment.CameraModel(200, 100, 100., 100., 100., 50.),
            camera_to_body_frd=experiment.OPTICAL_TO_FRD, surface_height_m=2)
        xy = experiment.project(geo, (10., 0., 12., 0., -45., 0.), (100., 50.), 0.)
        np.testing.assert_allclose(xy, (10, 10))
        xy = experiment.project(geo, (10., 0., 12., 0., -45., 90.), (100., 50.), 0.,
                                lambda x, y: .1 * (x - 10))
        np.testing.assert_allclose(xy, (10 + 10/1.1, 0), atol=2e-6)

    def test_matching_has_no_pose_input_and_rejects_duplicates(self):
        region = np.zeros((153, 153), dtype=np.uint8)
        template = np.random.default_rng(2).integers(1, 255, (65, 65), dtype=np.uint8)
        region[30:95, 10:75] = template
        dx, dy, _, _, ok = experiment.match(template, region)
        self.assertTrue(ok)
        self.assertEqual((dx, dy), (-34, -14))
        region[30:95, 80:145] = template
        self.assertFalse(experiment.match(template, region)[-1])

    def test_archived_coverage_and_recomputed_summary(self):
        root = experiment.OUTPUT
        report = json.loads((root / "summary.json").read_text(encoding="utf8"))
        marks = experiment.rows(root / "pavement.csv")
        self.assertEqual([(int(r["clip_frame"]), int(r["mark"])) for r in marks],
                         [(f, j) for f in range(1, 240) for j in range(1, 7)])
        self.assertEqual(len(marks), report["pavement_pairs"])
        self.assertEqual(report["verified_antenna_points"], 0)
        seen = experiment.rows(root / "ambiguous_still.csv")
        self.assertEqual({r["candidate"] for r in seen}, {"A", "B"})
        for row in seen:
            d = math.hypot(float(row["predicted_e_m"]) - float(row["reference_e_m"]),
                           float(row["predicted_n_m"]) - float(row["reference_n_m"]))
            self.assertAlmostEqual(d, float(row["conditional_distance_m"]))
        for key, stats in report["pavement_repeatability"].items():
            values = [float(r[key+"_drift_m"]) for r in marks if r["accepted"] == "True"]
            self.assertEqual(len(values), report["pavement_accepted"])
            s = stats["pooled_descriptive"]
            self.assertAlmostEqual(s["mean_m"], sum(values)/len(values))
            self.assertAlmostEqual(s["rms_m"], math.sqrt(sum(d*d for d in values)/len(values)))
            self.assertAlmostEqual(s["p95_m"], float(np.quantile(values, .95)))

    @unittest.skipUnless((experiment.DATA / "video/run2_hover/camera.json").is_file(), "local POWDER input")
    def test_crosscheck_and_gnss_does_not_change_predictions(self):
        cal = json.loads((experiment.DATA / "video/run2_hover/camera.json").read_text())
        self.assertLess(experiment.verify_convention(cal), 1e-6)
        sample = experiment.DATA / "sample_600_839"
        poses = experiment.rows(sample / "camera_poses.csv")
        flight = experiment.Samples(experiment.rows(sample / "flight_samples.csv"))
        gps = experiment.rows(sample / "car_samples.csv")
        t = float(poses[0]["t_unix"])
        pose = [float(poses[0][k]) for k in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg")]
        args = [experiment.rows(experiment.OUTPUT / "observation.csv"), pose, flight.log_pose(t)[0],
                t, t+.58, cal, cal, lambda x, y: 1453., flight]
        before = experiment.reference_diagnostics(*args, experiment.Samples(gps))
        after = experiment.reference_diagnostics(*args, experiment.Samples([
            dict(row, x_m=1e5, y_m=-1e5) for row in gps]))
        for x, y in zip(before, after, strict=True):
            for key in ("predicted_e_m", "predicted_n_m"):
                self.assertEqual(x[key], y[key])
            self.assertGreater(y["conditional_distance_m"], 1e4)
