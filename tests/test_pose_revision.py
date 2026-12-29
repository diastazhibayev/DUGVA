"""Check the published pose comparison with stdlib only, without local captures."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT/"docs/results"/f"{name}.json").read_bytes())


class PoseRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load("pose_revision")
        cls.groups = cls.report["flights"]

    def test_revisions(self):
        self.assertEqual(self.report["domain"], "simulation")
        self.assertTrue(self.report["post_hoc"])
        patch = json.loads((ROOT/"configs/historical_geometry.json").read_bytes())
        self.assertEqual(set(self.report["geometry_sha256"]), set(patch))
        plan = load("climb_study")["plan"]["inputs_sha256_lf"]
        for path, versions in self.report["geometry_sha256"].items():
            current = (ROOT/path).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(versions["current"], hashlib.sha256(current).hexdigest())
            self.assertEqual(versions["historical"], plan[path])
            self.assertEqual(versions["historical"], patch[path]["historical"])

    def test_archive_keys_and_inputs(self):
        original = load("study_707")
        row = self.groups["transfer_707"]["707"]
        targets = "runs/study_707/transfer_707_06_attempt_001/ground/targets.jsonl"
        self.assertEqual(row["targets_sha256"], original["source_sha256"][targets])
        self.assertEqual(row["telemetry_sha256"], original["telemetry_sha256"])
        self.assertEqual(row["pixels"], sum(len(f["botsort"]) for f in original["frames"]))
        self.assertEqual(row["max_abs_pitch_deg"], max(abs(f["px4"]["pitch"]) for f in original["frames"]))
        for campaign, prefix in (("coverage_95", "coverage95"), ("profile_d_coverage", "profile_d")):
            group = self.groups[campaign]
            rows = [r for split in ("fit", "test") for r in load(f"{prefix}_{split}")["flights"]]
            self.assertCountEqual(group.keys(), [str(r["seed"]) for r in rows])
            for source in rows:
                row = group[str(source["seed"])]
                self.assertEqual(row["attempt"], source["attempt"])
                self.assertEqual(row["targets_sha256"], source["targets_sha256"])
                self.assertEqual(row["telemetry_sha256"], source["telemetry"])
                self.assertGreaterEqual(row["pixels"], source["counts"]["geolocation"])
        climb = load("climb_study")["flights"]
        self.assertEqual(self.groups["climb_study"].keys(), climb.keys())
        for key, source in climb.items():
            row = self.groups["climb_study"][key]
            self.assertEqual(row["attempt"], source["attempt"])
            self.assertEqual(row["targets_sha256"], source["predictions_sha256"])
            self.assertEqual(row["telemetry_sha256"], source["telemetry_sha256"])
            self.assertGreaterEqual(row["pixels"], len(source["errors"]))

    def test_totals_and_bounds(self):
        sizes = {"transfer_707": 1, "coverage_95": 39, "profile_d_coverage": 39, "climb_study": 32}
        self.assertEqual({k: len(v) for k, v in self.groups.items()}, sizes)
        groups = {k: list(g.values()) for k, g in self.groups.items()}
        groups["all"] = [r for group in groups.values() for r in group]
        for field in ("aligned_sha256", "telemetry_sha256", "targets_sha256"):
            self.assertEqual(len({r[field] for r in groups["all"]}), 111)
        for name, group in groups.items():
            total = self.report["summary"][name]
            self.assertEqual(total["flights"], len(group))
            for field in ("frames", "pixels", "changed_ne", "changed_wgs84", "changed_angles"):
                self.assertEqual(total[field], sum(r[field] for r in group))
            for field in ("max_abs_pitch_deg", "max_rotation_deg", "max_shift_m"):
                self.assertEqual(total[field], max(r[field] for r in group))
            if name == "all":
                continue
            for row in group:
                self.assertEqual(row["frames"], 300 if name == "transfer_707" else 120)
                self.assertTrue(0 <= row["changed_angles"] <= row["frames"])
                self.assertTrue(0 <= row["changed_ne"] <= row["pixels"])
                self.assertEqual(row["changed_wgs84"], 0)
                self.assertTrue(0 <= row["max_abs_pitch_deg"] < 26)
                self.assertTrue(0 <= row["max_rotation_deg"] < 1e-13)
                self.assertTrue(0 <= row["max_shift_m"] < 1e-12)
        total = self.report["summary"]["all"]
        self.assertEqual((total["frames"], total["pixels"]), (13500, 12685))
        self.assertEqual((total["changed_angles"], total["changed_ne"]), (9887, 2268))
        self.assertGreater(total["max_rotation_deg"], 0)
        self.assertGreater(total["max_shift_m"], 0)
