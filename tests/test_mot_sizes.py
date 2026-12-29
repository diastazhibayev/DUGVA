"""Portable checks for the three-size comparison, without video or ML packages."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SIZES = ("640", "960", "1280")
VARIANTS = ("strict", "weak")
RATIOS = ("IDF1", "HOTA", "DetA", "AssA")
TOTALS = ("frames", "gt_boxes", "gt_ids", "IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN")


def read(name):
    return json.loads((DOCS / "results" / (name + ".json")).read_text(encoding="utf-8"))


class MotSizesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read("mot_sizes")
        cls.rows = cls.report["sequences"]
        cls.held = {name: row for name, row in read("holdout_manifest")["sequences"].items()
                    if row["subset"] == "holdout"}

    def test_common_protocol_and_all_cells(self):
        self.assertIs(self.report["exploratory"], True)
        protocol = self.report["protocol"]
        self.assertEqual(protocol, read("scale_0268")["protocol"])
        self.assertEqual(protocol["archive_sha256"], read("holdout_manifest")["subset_sha256"])
        self.assertEqual(protocol["variants"], {"strict": {"floor": .3, "with_reid": False},
                                                "weak": {"floor": .1, "with_reid": False}})
        self.assertEqual(set(self.rows), set(SIZES))
        self.assertEqual(len(self.held), 4)
        for runs in self.rows.values():
            self.assertEqual(set(runs), set(self.held))
            for name, variants in runs.items():
                self.assertEqual(set(variants), set(VARIANTS))
                for row in variants.values():
                    self.assertRegex(row["tracks_sha256"], r"^[a-f0-9]{64}$")
                    self.assertEqual(row["frames"], self.held[name]["frames"])
                    self.assertEqual(row["gt_boxes"], self.held[name]["vehicle_boxes"])
                    self.assertEqual(row["gt_boxes"], row["CLR_TP"] + row["CLR_FN"])
                    self.assertEqual(row["gt_ids"], self.rows["640"][name]["strict"]["gt_ids"])
                    self.assertTrue(all(type(row[k]) is int and row[k] >= 0 for k in TOTALS))
                    self.assertTrue(all(0 <= row[k] <= 1 for k in RATIOS))

    def test_original_results_preserved(self):
        for prior, key in ((read("holdout_summary"), "sequences"), (read("scale_0268"), "runs")):
            for size, data in prior[key].items():
                series = data if key == "sequences" else {prior["sequence"]: data["metrics"]}
                for name, expected in series.items():
                    observed = self.rows[size][name]["strict"]
                    for metric in TOTALS + RATIOS:
                        if metric in expected:
                            self.assertAlmostEqual(observed[metric], expected[metric], places=9)
        tracking = read("tracking_holdout_960")
        self.assertEqual(self.report["protocol"]["profile"], tracking["profiles"]["gmc"])
        for name, data in tracking["sequences"].items():
            for metric in TOTALS + RATIOS:
                self.assertAlmostEqual(self.rows["960"][name]["weak"][metric],
                                       data["results"]["gmc"][metric], places=9)

    def test_macro_means_totals_and_document(self):
        matching = {name for name, row in read("holdout_overlap")["sequences"].items()
                    if row["matching_det_prefix"] or row["identical_det_files"]}
        self.assertEqual(matching, {"uav0000117_02622_v"})
        doc = (DOCS / "MOT_SIZES_RU.md").read_text(encoding="utf-8")
        for group, prefix in (("all", "Все"), ("without_0117", "Без 0117")):
            item = self.report["groups"][group]
            names = sorted(set(self.held) - (matching if group == "without_0117" else set()))
            self.assertEqual(item["included"], names)
            self.assertEqual(set(item["sizes"]), set(SIZES))
            for size in SIZES:
                for variant in VARIANTS:
                    summary = item["sizes"][size][variant]
                    rows = [self.rows[size][name][variant] for name in names]
                    for k in RATIOS:
                        self.assertAlmostEqual(summary[k], sum(row[k] for row in rows) / len(names),
                                               places=12)
                    for k in TOTALS:
                        self.assertEqual(summary[k], sum(row[k] for row in rows))
                    values = [prefix, variant, size]
                    values.extend(f"{summary[k]*100:.2f}".replace(".", ",") for k in ("IDF1", "HOTA"))
                    values.extend(str(summary[k]) for k in ("IDSW", "CLR_FP", "CLR_FN"))
                    self.assertIn("| " + " | ".join(values) + " |", doc)
        for name in self.held:
            values = [name.split("_")[0][-4:]]
            for k in ("IDF1", "HOTA", "IDSW", "CLR_FP", "CLR_FN"):
                pair = [self.rows[size][name]["strict"][k] for size in ("960", "1280")]
                if k in RATIOS:
                    pair = [f"{x*100:.2f}".replace(".", ",") for x in pair]
                values.append(" → ".join(map(str, pair)))
            self.assertIn("| " + " | ".join(values) + " |", doc)

    def test_reject_confounded_duplicate_and_incomplete_runs(self):
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from scripts.mot_sizes import index_runs
        protocol = self.report["protocol"]
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root / "report.json"
            source = dict(protocol, available_sequences=4, imgsz=640, sequences=self.rows["640"])
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                index_runs([root], protocol)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                index_runs([root, root], protocol)
            path.write_text(json.dumps(dict(source, nms_iou=.5)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                index_runs([root], protocol)


if __name__ == "__main__":
    unittest.main()
