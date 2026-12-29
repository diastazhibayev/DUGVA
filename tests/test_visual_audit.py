"""Verify the published visual comparisons without datasets or ML packages."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from scripts.visual_audit import audit, missed_ids, paired, read, trackers


def document(name):
    return (ROOT / "docs" / (name + "_RU.md")).read_text(encoding="utf-8")


def signed(value, places=2):
    return f"{value:+.{places}f}".replace(".", ",").replace("-", "−")


class VisualAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read("visual_audit")

    def test_recompute_from_published_counts(self):
        self.assertEqual(audit(self.report["det_counts"]), self.report)

    def test_strict_0268_equal_counts_but_different_targets(self):
        scale = read("scale_0268")
        for size, expected in (("960", (2, 0)), ("1280", (0, 6))):
            run = scale["runs"][size]
            self.assertEqual(run["metrics"]["frames"], 978)
            self.assertEqual(len(run["per_id"]), 44)
            self.assertEqual(sum(not x["matched"] for x in run["per_id"].values()), 31)
            self.assertEqual(tuple(run["per_id"][key]["matched"] for key in ("8", "9")), expected)
        result = self.report["strict_0268"]
        self.assertEqual(len(result["common"]), 30)
        self.assertIn(41, result["common"])
        self.assertEqual(result["only_960"], [9])
        self.assertEqual(result["only_1280"], [8])

    def test_2880_recovery_uses_only_visible_misses_at_960(self):
        windows = read("mot4k")
        result = self.report["strict_0268"]
        visible = result["visible_from_960"]
        self.assertEqual(len(visible), 24)
        self.assertNotIn(8, visible)
        self.assertEqual(sum(windows["visible_per_id"][str(k)] for k in visible), 541)
        self.assertEqual(result["hits_2880_from_960"], {"9": 64, "41": 59})
        recorded = windows["results"]["full2880"]["tracker"]
        self.assertEqual(recorded["recovered_ids"], [9, 41])
        self.assertEqual(recorded["recovered_boxes"], 123)
        self.assertEqual(recorded["previously_missed_visible"], 24)
        windows["prior_never_matched"] = sorted(result["common"] + [8])
        with self.assertRaisesRegex(ValueError, "strict 960"):
            missed_ids(read("scale_0268"), windows)

    def test_leave_one_video_out(self):
        rows = self.report["idf1_delta_pp_640_960_then_960_1280_by_excluded"]
        doc = document("MOT_SIZES")
        self.assertEqual(len(rows), 5)
        negative = set()
        for name, row in rows.items():
            label = "Ничего" if name == "none" else name.split("_")[0][-4:]
            self.assertGreater(row["strict"][0], 0)
            if row["strict"][1] < 0:
                negative.add(label)
            cells = [label, *map(signed, row["strict"] + row["weak"])]
            self.assertIn("| " + " | ".join(cells) + " |", doc)
        self.assertEqual(negative, {"0137", "0182"})

    def test_five_weak_profiles_and_rejection_of_strict_substitution(self):
        doc = document("TRACKING_STUDY")
        rows = self.report["weak_trackers_960"]
        labels = dict(byte="ByteTrack", motion="База", gmc="GMC", reid="ReID", both="GMC + ReID")
        self.assertEqual(set(rows), set(labels))
        for method, row in rows.items():
            cells = [labels[method], f"{100*row['IDF1']:.2f}", f"{100*row['HOTA']:.2f}",
                     *(str(row[k]) for k in ("IDSW", "Frag", "CLR_FP", "CLR_FN")),
                     f"{row['update_ms']:.2f}"]
            self.assertIn("| " + " | ".join(cells).replace(".", ",") + " |", doc)
        self.assertEqual(rows["gmc"]["IDSW"], 138)
        sizes = read("mot_sizes")
        self.assertEqual(sizes["groups"]["all"]["sizes"]["960"]["strict"]["IDSW"], 158)
        series = next(iter(sizes["sequences"]["960"].values()))
        series["weak"] = series["strict"]
        with self.assertRaisesRegex(ValueError, "weak GMC"):
            trackers(read("tracking_holdout_960"), sizes)

    def test_five_group_results_and_intervals(self):
        det, doc = read("det_budget"), document("DET_BUDGET")
        summary = self.report["det_5fold"]
        self.assertEqual(summary["prefixes_per_fold"], [18, 14, 11, 15, 18])
        self.assertEqual(summary["draws"], 10000)
        self.assertTrue(summary["conditional_on_fixed_thresholds"])
        for i, n in enumerate(summary["prefixes_per_fold"]):
            cells = [str(i), str(n)]
            for model in ("960", "11m"):
                fold = det["runs"][model]["sensitivity_5fold"]["folds"][str(i)]
                if model == "960":
                    cells.extend(str(fold["control"][k]) for k in ("images", "gt"))
                for policy in (fold, fold["guarded"]):
                    control = policy["control"]
                    cells.append(f"{control['fppi']:.3f} / {control['recall']*100:.2f}")
            self.assertIn("| " + " | ".join(cells).replace(".", ",") + " |", doc)
        labels = {"640": "YOLO11n 640", "1280": "YOLO11n 1280",
                  "slices_960": "YOLO11n 960 с фрагментами", "11s": "YOLO11s 960",
                  "11m": "YOLO11m 960", "26n": "YOLO26n 960", "26n_free": "YOLO26n 960 без NMS"}
        for key, names in (("standard_vs_960", labels),
                           ("guarded_vs_standard", {"960": "Запас у YOLO11n 960", "11m": "Запас у YOLO11m 960"})):
            for model, label in names.items():
                cells = [label]
                for metric, places in (("recall_pp", 2), ("fppi", 3)):
                    stats = summary[key][model][metric]
                    low, high = stats["percentile_95"]
                    cells.append(f"{signed(stats['delta'], places)} [{signed(low, places)} … {signed(high, places)}]")
                self.assertIn("| " + " | ".join(cells) + " |", doc)

    def test_reject_misaligned_fold(self):
        counts = read("visual_audit")["det_counts"]
        next(iter(counts["by_prefix"].values()))[2] += 1
        with self.assertRaisesRegex(ValueError, "DET fold"):
            paired(read("det_budget"), counts)


if __name__ == "__main__":
    unittest.main()
