"""Reconstruct the reported orientation statistics without SciPy, ULog or simulation data."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest


REPORTS = Path(__file__).resolve().parents[1] / "docs/results"


class PoseCrosscheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads((REPORTS / "pose_crosscheck.json").read_text(encoding="utf-8"))
        cls.result = data
        cls.rows = {r["seed"]: r for r in data["flights"]}

    def test_control_membership_and_invariants(self):
        original = (REPORTS / "coverage95_test.json").read_bytes()
        self.assertTrue(self.result["post_hoc"])
        self.assertEqual(self.result["test_sha256"], hashlib.sha256(original).hexdigest())
        recorded = {r["seed"]: r for r in json.loads(original)["flights"]}
        self.assertEqual(set(self.rows), {9122, 9116, 9102})
        self.assertEqual(len(self.result["flights"]), 3)
        for seed, row in self.rows.items():
            self.assertEqual(recorded[seed]["attempt"], row["attempt"])
            self.assertEqual(row["frames"], recorded[seed]["expected"])
            self.assertEqual(row["frames"], 120)
            self.assertAlmostEqual(row["frame_time_s"][1] - row["frame_time_s"][0], 11.9)
            self.assertEqual(set(row["source_sha256"]), {
                "frame_index.csv", "synchronized_frames.jsonl", "ground_truth.jsonl",
                "calibration.json", "manifest.json", "timing_report.json", "px4_ulog"})
            for code in row["source_sha256"].values():
                self.assertRegex(code, r"^[a-f0-9]{64}$")
            for field, limit in (("mount_max_m", 8.6e-7), ("mount_max_deg", 4e-7),
                                 ("saved_vs_odometry_max_deg", 3e-14),
                                 ("attitude_vs_odometry_max_deg", .00032)):
                self.assertTrue(0 <= row[field] < limit)

    def test_attitude_and_time(self):
        for seed, roll in ((9122, 2.2089), (9116, 1.8222), (9102, 1.3127)):
            row = self.rows[seed]
            points = row["rpy_error_deg"]
            self.assertEqual(len(points), 120)
            shifts = row["shifted_truth_rpy_rms_deg"]
            self.assertEqual(set(map(int, shifts)), {-300, -152, -4, 0, 4, 152, 300})
            for i in range(3):
                data = [p[i] for p in points]
                self.assertAlmostEqual(statistics.mean(data), row["rpy_mean_deg"][i], places=10)
                self.assertAlmostEqual(statistics.pstdev(data), row["rpy_sd_deg"][i], places=10)
                self.assertAlmostEqual(math.sqrt(statistics.mean(x*x for x in data)),
                                       shifts["0"][i], places=10)
            self.assertAlmostEqual(row["rpy_mean_deg"][0], roll, places=4)
            self.assertTrue(all(p[0] > 1. for p in points))
            for ms in (-4, 4):
                self.assertLess(abs(shifts[str(ms)][0] - shifts["0"][0]), .0002)
            for ms in (-300, -152, 152, 300):
                self.assertGreater(shifts[str(ms)][0], shifts["0"][0])

    def test_acceleration_difference(self):
        for seed, east in ((9122, .3773), (9116, .3111), (9102, .2241)):
            row = self.rows[seed]
            self.assertAlmostEqual((row["imu_samples"]-1)*.004, row["imu_duration_s"])
            self.assertGreaterEqual(row["imu_samples"], 2975)
            residual = row["mean_acceleration_difference_ne_m_s2"]
            self.assertLess(abs(residual["gazebo"][1]), .00033)
            self.assertAlmostEqual(residual["px4"][1], east, places=4)
            # A roll bias under small tilt leaks the gravity term into east acceleration.
            predicted = 9.81 * math.sin(math.radians(row["rpy_mean_deg"][0]))
            self.assertLess(abs(predicted - residual["px4"][1]), .002)
