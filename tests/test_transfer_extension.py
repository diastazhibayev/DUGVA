"""Recompute frozen corrections and transfer decisions from the portable records."""
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
METHODS = ("raw", "constant", "lag", "ridge")
CONDITIONS = ("pass_east", "pass_west", "pass_fast", "arc", "arc_tilt", "arc_high",
              "parked", "car_straight", "follow_turn", "two_cars", "high_stress")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def residuals(model, point):
    _, _, _, e, n, *x = point
    z = [(v-m)/s for v, m, s in zip(x, model["mean_x"], model["scale"], strict=True)]
    mean = model["mean_en_m"]
    ridge = [mean[j]+sum(v*c[j] for v, c in zip(z, model["ridge"], strict=True)) for j in (0, 1)]
    for prediction in ((0, 0), mean, [v*model["lag_s"] for v in x[:2]], ridge):
        yield e-prediction[0], n-prediction[1]


def rms(values):
    return math.sqrt(fmean(v*v for v in values)) if values and None not in values else None


def percent(value, baseline):
    return 100*(value/baseline-1) if baseline and value is not None else None


class TransferEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load(RESULTS/"transfer_extension.json")
        cls.rows = cls.report["flights"]
        cls.model = load(RESULTS/"bias_fit.json")["model"]

    def test_design_and_provenance(self):
        prior = load(RESULTS/"bias_test.json")
        self.assertEqual(self.report["domain"], "simulation")
        self.assertEqual(self.report["fit_sha256"], prior["fit_sha256"])
        self.assertEqual(self.report["fit_sha256"], hashlib.sha256((RESULTS/"bias_fit.json").read_bytes()).hexdigest())
        protocol = ROOT/"configs/maneuver_study.yaml"
        self.assertEqual(self.report["protocol_sha256"], hashlib.sha256(protocol.read_bytes()).hexdigest())
        self.assertEqual(self.report["columns"][5:], self.model["features"])
        self.assertEqual(set(self.rows), {str(i) for i in range(9401, 9445)})
        seen = {v for row in prior["sources"].values() for v in row.values()}
        for seed, row in self.rows.items():
            idx = (int(seed)-9401)//4
            self.assertEqual(row["condition"], CONDITIONS[idx])
            scene = row["scenario"]
            self.assertEqual(scene["id"], ("02","02","02","03","03","03","01","04","05","06","04")[idx])
            self.assertEqual(scene["altitude_m"], (40,40,40,35,35,45,35,35,35,40,65)[idx])
            self.assertEqual(scene["camera_tilt_deg"], (0,0,0,20,30,20,0,0,0,25,0)[idx])
            self.assertEqual(row["role"] == "stress", idx == 10)
            for key in ("decoded_pixels_sha256", "telemetry_sha256", "targets_sha256", "score_sha256"):
                self.assertRegex(row[key], r"^[0-9a-f]{64}$")
                self.assertNotIn(row[key], seen)
                seen.add(row[key])

    def test_measured_maneuvers(self):
        for seed, row in self.rows.items():
            with self.subTest(seed=seed):
                routes = row["routes"]
                camera, car = routes["camera"], routes["car_01"]
                scene = row["scenario"]
                sid = scene["id"]
                for path in routes.values():
                    self.assertAlmostEqual(path["avg_speed_m_s"]*11.9, path["horizontal_path_m"])
                    self.assertGreaterEqual(path["horizontal_path_m"]+1e-8,
                                            math.hypot(path["delta_e_m"], path["delta_n_m"]))
                self.assertAlmostEqual(camera["min_z_m"], scene["altitude_m"], delta=1)
                self.assertAlmostEqual(camera["max_z_m"], scene["altitude_m"], delta=1)
                if sid == "02":
                    speed = {"pass_east": 1, "pass_west": -1, "pass_fast": 2}[row["condition"]]
                    self.assertEqual(scene["speed_m_s"], speed)
                    self.assertGreater(camera["delta_e_m"] / speed, 8)
                elif sid in ("03", "05"):
                    self.assertGreater(camera["max_cross_track_m"], .25)
                    self.assertGreater(camera["delta_e_m"], 5)
                else:
                    self.assertLess(camera["horizontal_path_m"], 1)
                if sid == "04":
                    self.assertAlmostEqual(car["avg_speed_m_s"], 3, delta=.05)
                elif sid == "05":
                    self.assertGreater(car["max_cross_track_m"], .25)
                    self.assertGreater(car["delta_n_m"], 1)
                    self.assertGreater(camera["delta_n_m"], 1)
                elif sid == "06":
                    self.assertLess(car["delta_e_m"] * routes["car_02"]["delta_e_m"], 0)
                else:
                    self.assertEqual(car["horizontal_path_m"], 0)

    def check_flight(self, row):
        cars = {"car_01", "car_02"} if row["scenario"]["id"] == "06" else {"car_01"}
        self.assertEqual(row["expected"], 120*len(cars))
        self.assertEqual(row["located"], row["counts"]["end_to_end"])
        self.assertEqual(row["missing"], row["expected"]-row["located"])
        self.assertEqual(len(row["points"]), row["located"])
        self.assertEqual(len({(p[0], p[1]) for p in row["points"]}), row["located"])
        estimates = {k: [] for k in METHODS}
        for point in row["points"]:
            frame, car, tid = point[:3]
            self.assertIn(frame, range(120))
            self.assertIn(car, cars)
            self.assertIsNotNone(tid)
            self.assertEqual(tid, row["canonical_ids"][car])
            for method, error in zip(METHODS, residuals(self.model, point), strict=True):
                estimates[method].append(error)
        for method, errors in estimates.items():
            m = row["metrics"][method]
            radii = sorted(math.hypot(*p) for p in errors)
            self.assertEqual(m["expected"], row["expected"])
            self.assertAlmostEqual(m["rmse_m"], rms(radii))
            self.assertAlmostEqual(m["change_pct"], percent(rms(radii), row["metrics"]["raw"]["rmse_m"]))
            self.assertEqual(m["within_05_m"], sum(r <= .5 for r in radii))
            self.assertEqual(m["within_1_m"], sum(r <= 1 for r in radii))
            if radii:
                i, fraction = divmod(.95*(len(radii)-1), 1)
                lo = int(i)
                self.assertAlmostEqual(m["p95_m"], radii[lo]*(1-fraction)+radii[math.ceil(i+fraction)]*fraction)
                for j in (0, 1):
                    self.assertAlmostEqual(m["mean_en_m"][j], fmean(err[j] for err in errors))
            else:
                self.assertIsNone(m["p95_m"])
                self.assertIsNone(m["mean_en_m"])

    def test_frozen_predictions(self):
        for seed, row in self.rows.items():
            with self.subTest(seed=seed):
                self.check_flight(row)

    def check_group(self, summary, seeds):
        self.assertCountEqual(summary["seeds"], seeds)
        rows = [self.rows[s] for s in seeds]
        self.assertCountEqual(summary["empty"], [s for s in seeds if not self.rows[s]["points"]])
        for field in ("located", "expected", "missing"):
            self.assertEqual(summary[field], sum(r[field] for r in rows))
        values = {k: [r["metrics"][k]["rmse_m"] for r in rows] for k in METHODS}
        passed = {}
        for method, errors in values.items():
            m = summary["metrics"][method]
            worse = [s for s, a, b in zip(seeds, values["raw"], errors, strict=True)
                     if a is not None and b > a*1.1]
            self.assertCountEqual(m["over_10pct"], worse)
            self.assertAlmostEqual(m["equal_flight_rmse_m"], rms(errors))
            self.assertAlmostEqual(m["change_pct"], percent(rms(errors), rms(values["raw"])))
            for field in ("within_05_m", "within_1_m"):
                self.assertEqual(m[field], sum(r["metrics"][method][field] for r in rows))
            if method != "raw":
                passed[method] = not worse and None not in errors and rms(errors) < rms(values["raw"])
        return passed

    def test_equal_weights_and_gates(self):
        self.assertCountEqual(self.report["conditions"], CONDITIONS)
        for i, condition in enumerate(CONDITIONS):
            self.check_group(self.report["conditions"][condition], [str(9401+i*4+j) for j in range(4)])
        groups = {}
        for key, first, last in (("passes",9401,9412), ("other_main",9413,9440),
                                 ("main",9401,9440), ("other_with_stress",9413,9444)):
            groups[key] = self.check_group(self.report[key], [str(s) for s in range(first,last+1)])
        for decision, key in (("passed","other_main"), ("passed_with_stress","other_with_stress")):
            self.assertEqual(self.report[decision],
                             {m: groups["passes"][m] and groups[key][m] for m in METHODS[1:]})


if __name__ == "__main__":
    unittest.main()
