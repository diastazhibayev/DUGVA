"""Verify the post hoc EN decomposition independently of the simulation stack."""
import hashlib
import json
import math
from pathlib import Path
import unittest

REPORTS = Path(__file__).resolve().parents[1] / "docs/results"


def report(name):
    return json.loads((REPORTS / f"coverage95_{name}.json").read_text(encoding="utf-8"))


class CoverageDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = report("fit")
        cls.test_report = report("test")
        cls.result = report("diagnostic")

    def test_same_flights_points_and_threshold(self):
        self.assertTrue(self.result["post_hoc"])
        for role in ("fit", "test"):
            raw = (REPORTS / f"coverage95_{role}.json").read_bytes()
            self.assertEqual(self.result[role + "_sha256"], hashlib.sha256(raw).hexdigest())
        q = self.fit["threshold"]["q"]
        references = self.fit["flights"] + self.test_report["flights"]
        calibration = {r["seed"] for r in self.fit["flights"]}
        self.assertEqual(len(self.result["flights"]), 39)
        for ref, row in zip(references, self.result["flights"], strict=True):
            self.assertEqual((row["seed"], row["usable"]), (ref["seed"], len(ref["points"])))
            expected = ("calibration" if ref["seed"] in calibration else
                        "test_missed" if any(d > q for _, d, _ in ref["points"]) else "test_covered")
            self.assertEqual(row["group"], expected)
            means = row["components_en_m"]
            self.assertEqual(set(means), {"camera_xy", "height", "attitude_at_px4_height", "pixel_at_px4_pose"})
            for i in (0, 1):
                self.assertAlmostEqual(row["mean_en_m"][i], sum(v[i] for v in means.values()), places=10)
            bias_sq = sum(a*a for a in row["mean_en_m"])
            self.assertAlmostEqual(row["rmse_m"]**2, row["centered_rms_m"]**2 + bias_sq)
            self.assertAlmostEqual(row["bias_mse_share"], bias_sq / row["rmse_m"]**2)

    def test_equal_flight_weighting_and_within_flight_bias(self):
        for key, n in (("calibration", 19), ("test_covered", 13), ("test_missed", 7)):
            rows = [r for r in self.result["flights"] if r["group"] == key]
            group = self.result["groups"][key]
            self.assertEqual(len(rows), n)
            self.assertEqual(group["flights"], n)
            self.assertEqual(group["usable"], sum(r["usable"] for r in rows))
            mse = sum(r["rmse_m"]**2 for r in rows) / n
            centered = sum(r["centered_rms_m"]**2 for r in rows) / n
            self.assertAlmostEqual(group["rmse_m"], math.sqrt(mse))
            self.assertAlmostEqual(group["centered_rms_m"], math.sqrt(centered))
            self.assertAlmostEqual(group["flight_bias_rms_m"], math.sqrt(mse - centered))
            self.assertAlmostEqual(group["flight_bias_mse_share"], 1 - centered / mse)
            for i in (0, 1):
                self.assertAlmostEqual(group["mean_en_m"][i], sum(r["mean_en_m"][i] for r in rows) / n)
                for part, vector in group["components_en_m"].items():
                    self.assertAlmostEqual(vector[i], sum(r["components_en_m"][part][i] for r in rows) / n)
