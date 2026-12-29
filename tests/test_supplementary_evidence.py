"""Check the published stage, sensitivity and ellipse tables without external packages."""
from itertools import product
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"


def evidence(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))


def table(header):
    text = (ROOT / "docs/EVALUATION_RU.md").read_text(encoding="utf8")
    rows = text.split(header, 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    return [tuple(cell.strip() for cell in row.strip("|").split("|")) for row in rows]


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    return decimal(value * 100, 2) + "%"


class SupplementaryEvidence(unittest.TestCase):
    def test_compact_reports_have_no_paths_or_email_addresses(self):
        # These summaries only need scalar labels, model names and hashes.
        for name in ("stages_comparison", "stages_1280", "sensitivity_303"):
            encoded = json.dumps(evidence(name), allow_nan=False, ensure_ascii=False)
            self.assertNotRegex(encoded, r"[/\\@]", name)

    def test_stage_denominators_and_ellipse_counts(self):
        comparison = evidence("stages_comparison")
        sigmas = evidence("sensitivity_303")["sigmas"]
        stages, ellipses = [], []
        for report, size in [(comparison["baseline"], 640), (comparison["candidate"], 960),
                             (evidence("stages_1280"), 1280)]:
            self.assertEqual(report["domain"], "simulation")
            self.assertEqual(report["weights_sha256"], comparison["baseline"]["weights_sha256"])
            self.assertEqual(report["vision"]["imgsz"], size)
            tracker = "botsort_motion.yaml" if size == 960 else "botsort_reid.yaml"
            self.assertEqual(report["vision"]["tracker"], tracker)
            self.assertEqual(report["uncertainty_sigmas"], None if size == 640 else sigmas)
            mode = "960 без ReID" if size == 960 else f"{size} + ReID"
            for flight in report["flights"].values():
                capture = flight["capture"]
                scenario = capture["scenario"]["id"]
                self.assertEqual(capture["seed"], 202 if scenario == "06" else 303)
                self.assertEqual(flight["frames"], capture["frame_count"])
                total = flight["frames"] * (2 if scenario == "06" else 1)
                ground = flight["variants"]["ground"]
                metrics = flight["stage_metrics"]
                self.assertEqual(metrics, ground["stages"])
                self.assertEqual(metrics["expected"], total)
                self.assertEqual(sum(flight["observation_counts"].values()), total)
                self.assertEqual(ground["raw"], flight["available"]["detector_pixel_px4_pose"])
                counts = {k: v["count"] for k, v in metrics["stages"].items()}
                for row in metrics["stages"].values():
                    self.assertAlmostEqual(row["coverage"], row["count"] / total)
                located = counts["geolocation"]
                self.assertEqual(located, ground["raw"]["valid_count"])
                self.assertEqual(located, flight["observation_counts"]["located"])
                self.assertEqual(counts["located_without_id"], 3 if (scenario, size) == ("02", 640) else 0)
                hits = counts["end_to_end"]
                self.assertLessEqual(hits, min(counts["detection"], counts["located_consistent_id"]))
                self.assertEqual(hits + counts["located_without_id"], located)
                if hits == located:
                    self.assertAlmostEqual(metrics["end_to_end_rmse_m"], ground["raw"]["rmse_m"])
                else:
                    self.assertEqual(decimal(ground["raw"]["rmse_m"], 4), "0,9129")
                stages.append((scenario, mode, str(total), str(counts["detection"]), str(counts["tracking"]),
                               str(counts["consistent_id"]), str(located), f"{hits} ({percent(hits/total)})",
                               decimal(metrics["end_to_end_rmse_m"], 4)))
                check = ground.get("uncertainty_check")
                if size == 640:
                    self.assertIsNone(check)
                    continue
                self.assertEqual(check["located"], located)
                self.assertEqual(check["evaluated"], located)
                inside = check["inside_95"]
                self.assertAlmostEqual(check["fraction_95"], inside / located)
                ellipses.append((scenario, mode, f"{inside}/{located}", percent(inside / located)))
        self.assertEqual((len(stages), len(ellipses)), (7, 4))
        self.assertCountEqual(stages, table("| Полёт | Вход YOLO | Всего |"))
        self.assertCountEqual(ellipses, table("| Полёт | Вход YOLO | Внутри эллипса / проверено |"))

    def test_paired_flights_and_original_reports(self):
        comparison = evidence("stages_comparison")
        original = evidence("comparison_303")
        reference = evidence("flight_reference")["test"]
        self.assertEqual(len(comparison["paired"]), 3)
        for label, pair in comparison["paired"].items():
            a, b = (comparison[k]["flights"][label] for k in ("baseline", "candidate"))
            self.assertEqual(a["capture"], b["capture"])
            common = pair["common_count"]
            self.assertEqual(common + pair["lost"], a["observation_counts"]["located"])
            self.assertEqual(common + pair["gained"], b["observation_counts"]["located"])
            self.assertEqual(pair["lost"], 0)
            self.assertAlmostEqual(pair["baseline_rmse_m"], a["variants"]["ground"]["raw"]["rmse_m"])
            if a["capture"]["seed"] == 303:
                self.assertEqual(pair, original["paired"][label])
            else:
                self.assertEqual((common, pair["gained"]), (300, 76))
                self.assertEqual(decimal(pair["candidate_rmse_m"], 4), "0,6369")
            matches = [row for row in reference if row["pixels"] == pair["decoded_pixels_sha256"]
                       and row["telemetry"] == pair["telemetry_sha256"]]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["stages"]["stages"], b["stage_metrics"]["stages"])
        replay, original = evidence("stages_1280"), evidence("gazebo")
        self.assertEqual(replay["weights_sha256"], original["weights_sha256"])
        for label, flight in replay["flights"].items():
            self.assertEqual(flight["available"], original["flights"][label]["available"])

    def test_projection_and_timing(self):
        report = evidence("sensitivity_303")
        self.assertEqual(report["geometry"], evidence("geometry"))
        self.assertEqual(report["counts"], {"invalid_reference": 18, "ok": (270 - 18) * 58})
        self.assertEqual(report["camera"], dict(width=1000, height=800, fx=500, fy=500,
                                               cx=500, cy=400, distortion=[]))
        rows = []
        for height in (20, 30, 50, 75, 100, 150):
            shifts = [height * (math.tan(math.radians(t + 1)) - math.tan(math.radians(t)))
                      for t in (0, 15, 30, 45, 60)]
            rows.append((f"{height} м", *map(decimal, shifts)))
        self.assertEqual(rows, table("| Высота | 0° | 15° |"))
        cases = list(product((0, 5, 10, 15, 20), (0, 30), (-250, -100, -50, -25, -10, 10, 25, 50, 100, 250)))
        self.assertCountEqual(cases, [(r["speed_m_s"], r["yaw_rate_deg_s"], r["shift_ms"])
                                     for r in report["timing"]])
        for row in report["timing"]:
            dt = row["shift_ms"] / 1000
            angle = math.radians(row["yaw_rate_deg_s"] * dt)
            expected = (row["speed_m_s"] * dt - 50 * math.sin(angle), 50 * (math.cos(angle) - 1))
            self.assertAlmostEqual(math.hypot(*row["delta_ne_m"]), row["error_m"], places=12)
            self.assertAlmostEqual(math.dist(expected, row["delta_ne_m"]), row["analytic_residual_m"], places=12)
        self.assertEqual(round(max(r["analytic_residual_m"] for r in report["timing"]), 8), 3.59e-6)

    def test_monte_carlo_and_covariance(self):
        report = evidence("sensitivity_303")
        self.assertEqual(report["sigmas"], json.loads((ROOT / "configs/uncertainty_example.json").read_text()))
        self.assertEqual((report["seed"], report["draws_per_case"]), (303, 2000))
        cases = list(product((20, 75, 150), (0, 30, 60), ((500, 400), (900, 600))))
        self.assertCountEqual(cases, [(r["height_m"], r["tilt_deg"], (r["u"], r["v"]))
                                     for r in report["monte_carlo"]])
        inside, rows = 0, []
        for case in report["monte_carlo"]:
            self.assertEqual((case["speed_m_s"], case["valid"], case["rejected"]), (10, 2000, 0))
            predicted = case["predicted"]
            (a, b), (c, d) = predicted["covariance_ne_m2"]
            self.assertAlmostEqual(b, c)
            self.assertGreater(a * d - b * c, 0)
            self.assertAlmostEqual(predicted["rms_horizontal_m"], math.sqrt(a + d))
            gap = math.hypot(a - d, 2 * b)
            for axis, sign in (("major_m", 1), ("minor_m", -1)):
                length = math.sqrt(-math.log(.05) * (a + d + sign * gap))
                self.assertAlmostEqual(predicted["ellipse95"][axis], length)
            hits = case["valid"] * case["fraction_95"]
            self.assertAlmostEqual(hits, round(hits))
            inside += round(hits)
            rows.append((str(case["height_m"]), f"{case['tilt_deg']}°", f"({case['u']}, {case['v']})",
                         decimal(predicted["rms_horizontal_m"]), decimal(case["empirical_rms_m"]),
                         decimal(case["p90_m"]), percent(case["fraction_95"])))
        self.assertEqual(inside, 34195)
        self.assertCountEqual(rows, table("| Высота, м | Наклон | Пиксель (u, v) |"))
