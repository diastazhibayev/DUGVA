"""Independent consistency checks on compact reports, without a model or GPU."""
import hashlib
import json
from math import sqrt
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def evidence(name):
    return json.loads((ROOT / "docs/results" / f"{name}.json").read_text(encoding="utf8"))


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


class AuditEvidence(unittest.TestCase):
    def test_extra_scale_replications(self):
        report = evidence("altitude_scale")
        self.assertEqual(report["spec_sha256"], digest("configs/altitude_scale.yaml"))
        self.assertEqual(set(report["flights"]), {"8401", "8402"})
        used = [evidence("altitude_rescue_8203"), evidence("altitude_rescue_8301"),
                *report["flights"].values()]
        for key in ("pixels_sha256", "telemetry_sha256"):
            self.assertEqual(len({r[key] for r in used}), 4)
        verdicts = []
        for flight in report["flights"].values():
            self.assertEqual(set(flight["results"]), {"960_strict", "1280_strict"})
            ref, candidate = (flight["results"][k] for k in ("960_strict", "1280_strict"))
            self.assertEqual(ref["profile"], candidate["profile"])
            extra = candidate["correct_id_iou50_within_1m"] - ref["correct_id_iou50_within_1m"]
            verdict = (extra >= 12 and candidate["tracked_fp"] <= 2
                       and candidate["detector_fp"] <= 6 and not candidate["false_ids"])
            self.assertEqual(flight["extra_hits"], extra)
            self.assertEqual(flight["passed"], verdict)
            verdicts.append(verdict)
        self.assertEqual(report["passed"], all(verdicts))

    def test_runtime_measurements(self):
        report = evidence("runtime_404")
        self.assertEqual(len(report["runs"]), 9)
        reference = report["runs"][0]["observations_sha256"]
        for threads in (2, 4, 8):
            rows = [row for row in report["runs"] if row["threads"] == threads]
            self.assertEqual(sorted(row["repeat"] for row in rows), [1, 2, 3])
            for row in rows:
                self.assertEqual(row["frames_processed"], 120)
                self.assertEqual(row["timestamp_errors"], 0)
                self.assertAlmostEqual(row["wall_fps"], 120/row["wall_s"])
            group = report["groups"][str(threads)]
            self.assertAlmostEqual(group["median_wall_fps"], sorted(r["wall_fps"] for r in rows)[1])
            self.assertEqual(group["identical_outputs_to_first_run"],
                             all(r["observations_sha256"] == reference for r in rows))

    def test_detection_control(self):
        study = evidence("det_budget")
        self.assertTrue(set(study["calibration_prefixes"]).isdisjoint(study["control_prefixes"]))
        runs = study["runs"]
        self.assertEqual(runs["11n"]["predictions_sha256"], runs["960"]["predictions_sha256"])
        for row in runs.values():
            b = row["budgets"]["5"]
            self.assertLessEqual(b["calibration"]["fppi"], 5)
            self.assertEqual(b["calibration"]["images"] + b["control"]["images"], 548)
            self.assertEqual(b["calibration"]["gt"] + b["control"]["gt"], 17040)
            self.assertEqual(b["descriptive_control_froc"]["fp"], 1570)
            for split in ("calibration", "control", "descriptive_control_froc"):
                v = b[split]
                self.assertEqual(v["gt"], v["tp"] + v["fn"])
                self.assertAlmostEqual(v["recall"], v["tp"]/v["gt"])
                self.assertAlmostEqual(v["fppi"], v["fp"]/v["images"])

    def test_tracking_transfer_costs(self):
        study = evidence("mot_budget")
        self.assertTrue(set(study["development"]).isdisjoint(study["evaluation"]))
        for row in study["results"].values():
            pooled = row["pooled"]
            self.assertEqual(pooled["frames"], 1923)
            self.assertEqual(pooled["CLR_TP"] + pooled["CLR_FN"], pooled["gt_boxes"])
            self.assertEqual(pooled["CLR_FP"], sum(v["CLR_FP"] for v in row["per_sequence"].values()))
            self.assertEqual(row["within_dev_cap"],
                             pooled["CLR_FP"]/pooled["frames"] <= study["fp_per_frame_cap"])
        test = study["results"]["960"]
        for key, diff in [("CLR_FP", -1996), ("CLR_FN", 742), ("IDSW", -56)]:
            self.assertEqual(test["pooled"][key] - test["original_030"][key], diff)

    def test_4k_is_a_window_sample(self):
        study = evidence("mot4k")
        for name, row in study["results"].items():
            for stage in ("tracker", "detector"):
                v = row[stage]
                self.assertEqual(v["gt_boxes"], 913)
                self.assertEqual(v["CLR_TP"] + v["CLR_FN"], 913)
                self.assertEqual(v["hits_41"], v["hits_per_id"].get("41", 0))
                self.assertLessEqual(v["hits_41"], 80)
                self.assertAlmostEqual(v["CLR_TP"]/913, v["recall"])
        self.assertEqual(study["results"]["full2880"]["tracker"]["hits_41"], 59)

    def test_frozen_fit_and_tolerance(self):
        data = evidence("bias_fit")
        self.assertEqual(data["protocol_sha256"], digest("configs/paired_flights.yaml"))
        self.assertEqual(len(data["development"]), 7)
        row = data["development"]["transfer_707_06_attempt_001"]
        self.assertEqual([row[k] for k in ("within_05_m", "within_1_m", "expected")], [1, 574, 600])
        self.assertAlmostEqual(row["bias_mse_share"] + (row["centered_rms_m"]/row["rmse_m"])**2, 1.)

    def test_high_altitude_development(self):
        study = evidence("altitude_rescue_8203")
        self.assertEqual(study["protocol"]["script_sha256"], digest("scripts/altitude_rescue.py"))
        selected = study["results"][study["selected"]]
        self.assertTrue(selected["admissible"])
        self.assertEqual(study["extra_hits"], 45)
        self.assertEqual(selected["correct_id_iou50_within_1m"], 46)
        for row in study["results"].values():
            self.assertEqual(row["end_to_end"], row["stage_counts"]["end_to_end"])
            self.assertLessEqual(row["correct_id_iou50_within_1m"], row["end_to_end"])

    def test_paired_flights(self):
        study = evidence("bias_test")
        self.assertEqual(study["fit_sha256"], digest("docs/results/bias_fit.json"))
        self.assertEqual(len(study["flights"]), 17)
        for field in ("decoded_pixels_sha256", "telemetry_sha256"):
            self.assertEqual(len({row[field] for row in study["sources"].values()}), 24)
        self.assertEqual(sum(row["expected"] for row in study["flights"].values()), 2160)
        self.assertEqual(study["calibration"]["0.95"]["rank"], 5)
        self.assertIsNone(study["calibration"]["0.95"]["threshold_sq"])
        maxima = [row["max_d2"] for k, row in study["flights"].items() if k.startswith("calibration_")]
        self.assertEqual(study["cutoffs_sq"]["flight80"], max(maxima))
        for name, row in study["flights"].items():
            self.assertEqual(row["stages"]["stages"]["end_to_end"]["count"],row["located"])
            raw = row["metrics"]["raw"]
            if row["located"]:
                self.assertAlmostEqual(raw["rmse_m"], row["stages"]["end_to_end_rmse_m"])
                for axis in (0,1):
                    total = sum(r["mean_en_m"][axis] for r in study["components"][name].values())
                    self.assertAlmostEqual(total, raw["mean_en_m"][axis])
            else:
                self.assertIsNone(raw["rmse_m"])
            for result in row["metrics"].values():
                self.assertLessEqual(result["within_05_m"],result["within_1_m"])
                self.assertLessEqual(result["within_1_m"],row["located"])
            if name.startswith("pairs_"):
                self.assertGreater(study["routes"][name]["delta_e_m"]*(1 if name.endswith("east") else -1),0)
        for method, gate in study["gates"].items():
            good = not gate["undefined_groups"]
            for group in ("pairs", "transfer"):
                rows = [r["metrics"] for k,r in study["flights"].items() if k.startswith(group + "_")]
                if any(r["raw"]["rmse_m"] is None for r in rows):
                    self.assertIn(group, gate["undefined_groups"])
                    continue
                for mode in ("raw",method):
                    rms = sqrt(sum(r[mode]["rmse_m"]**2 for r in rows)/len(rows))
                    self.assertAlmostEqual(gate["equal_flight_rmse_m"][group][mode],rms)
                good &= sum(r[method]["rmse_m"]**2 - r["raw"]["rmse_m"]**2 for r in rows) < 0.
                if group == "transfer":
                    good &= all(r[method]["rmse_m"] <= 1.10*r["raw"]["rmse_m"] for r in rows)
            self.assertEqual(gate["passed"],good)

    def test_altitude_transfer_locked(self):
        train = evidence("altitude_rescue_8203")
        test = evidence("altitude_rescue_8301")
        self.assertEqual(test["lock_sha256"],digest("docs/results/altitude_rescue_8203.json"))
        self.assertEqual(test["protocol"],train["protocol"])
        self.assertEqual(test["selected"],train["selected"])
        self.assertNotEqual(test["pixels_sha256"],train["pixels_sha256"])
        self.assertNotEqual(test["telemetry_sha256"],train["telemetry_sha256"])
        winner = test["results"][test["selected"]]
        base = test["results"]["960_strict"]
        self.assertEqual(set(test["results"]),{test["selected"],"960_strict"})
        self.assertEqual(test["extra_hits"],winner["correct_id_iou50_within_1m"]-base["correct_id_iou50_within_1m"])
        self.assertEqual(test["passed"],winner["admissible"] and test["extra_hits"]>=12)
        paired = evidence("bias_test")
        for report, name in ((train,"calibration_8203_standard"),(test,"transfer_8301_standard")):
            self.assertEqual(report["pixels_sha256"],paired["sources"][name]["decoded_pixels_sha256"])
            self.assertEqual(report["results"]["960_strict"]["end_to_end"],paired["flights"][name]["located"])
