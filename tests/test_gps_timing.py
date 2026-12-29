"""Reconstruct GPS timing comparisons from the compact NED sums of squares."""
from pathlib import Path
import json
import math
import unittest

REPORTS = Path(__file__).resolve().parents[1] / "docs/results"


def read(name):
    return json.loads((REPORTS / (name + ".json")).read_text(encoding="utf-8"))


class GpsTimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read("gps_timing")
        cls.offsets = cls.data["offsets_ms"]
        cls.rows = cls.data["flights"]

    def test_source_identity_and_clock(self):
        self.assertTrue(self.data["post_hoc"])
        self.assertEqual(self.offsets, list(range(-150,151,2)))
        self.assertEqual(self.data["axes"], ["north","east","down"])
        self.assertEqual([f["seed"] for f in self.rows], [9102,9122,9116,9138,9113])
        prior = {r["seed"]: r["attempt"] for role in ("fit","test")
                 for r in read("coverage95_"+role)["flights"]}
        for key in ("ulog_sha256","reference_sha256","frames_sha256"):
            self.assertEqual(len({f[key] for f in self.rows}),5)
            for f in self.rows:
                self.assertRegex(f[key],r"^[0-9a-f]{64}$")
        self.assertEqual(sum(f["gps_messages"] for f in self.rows),5608)
        for f in self.rows:
            self.assertEqual(prior[f["seed"]], f["attempt"])
            self.assertEqual(f["px4_version"], "d6f12ad1c4f70ad3230afd7d86e971421e02fef4")
            self.assertEqual(f["gps_delay_ms"],110)
            self.assertEqual(f["equal_timestamps"],f["gps_messages"])
            self.assertEqual(f["last_frame_us"] - f["first_frame_us"],11_900_000)
            self.assertLess(f["cubic"]["n"],f["gps_messages"])
            self.assertEqual(f["cubic"]["n"],f["central"]["n"])
            self.assertLess(f["camera_only"]["n"],f["cubic"]["n"])

    def test_individual_curves_and_nested_grid(self):
        for method in ("cubic","central","camera_only"):
            minima = []
            for row in self.rows:
                result = row[method]
                sums = result["sse_ned"]
                self.assertEqual(len(sums),len(self.offsets))
                self.assertTrue(all(len(v)==3 and all(math.isfinite(s) and s>=0 for s in v)
                                    for v in sums))
                curve = {ms: math.sqrt(math.fsum(v)/result["n"])
                         for ms,v in zip(self.offsets,sums,strict=True)}
                best = min(curve,key=curve.get)
                minima.append(best)
                self.assertEqual(best,result["best_offset_ms"])
                self.assertAlmostEqual(curve[best],result["best_rmse_m_s"])
                self.assertAlmostEqual(curve[0],result["zero_rmse_m_s"])
                self.assertAlmostEqual(curve[-110],result["delayed_rmse_m_s"])
                self.assertLess(curve[0],curve[-110])
                if method != "camera_only":
                    self.assertEqual(min(range(-150,151,10),key=curve.get),0)
            self.assertEqual(minima, [0,0,-28,-8,-6] if method=="camera_only" else [2,-2,0,2,2])

    def test_pooled_velocity_rmse(self):
        for key,n,best,minimum,zero,delayed in [
                ("cubic",4728,0,.05559,.05559,.12804),
                ("central",4728,0,.05535,.05535,.12790),
                ("camera_only",1805,-8,.03574,.03579,.04290)]:
            self.assertEqual(sum(f[key]["n"] for f in self.rows),n)
            rmse = [math.sqrt(math.fsum(s for f in self.rows for s in f[key]["sse_ned"][i])/n)
                    for i in range(len(self.offsets))]
            self.assertEqual(self.offsets[rmse.index(min(rmse))],best)
            for value,expected in [(min(rmse),minimum), (rmse[self.offsets.index(0)],zero),
                                    (rmse[self.offsets.index(-110)],delayed)]:
                self.assertEqual(round(value,5),expected)


if __name__ == "__main__":
    unittest.main()
