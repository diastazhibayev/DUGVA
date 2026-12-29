"""Independent small-scene IDF1/HOTA and EN reconstruction with no ML dependencies."""
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import unittest

REPORTS = Path(__file__).resolve().parents[1]/"docs/results"


def load(name):
    return json.loads((REPORTS/f"{name}.json").read_text(encoding="utf-8"))


def assignment(gt, pred, scores):
    """Exact enumeration is practical for these one-car and two-car recordings."""
    if len(gt) <= len(pred):
        options = (tuple(zip(gt, p)) for p in permutations(pred, len(gt)))
    else:
        options = (tuple(zip(g, pred)) for g in permutations(gt, len(pred)))
    return max(options, key=lambda pairs: sum(scores[pair] for pair in pairs))


def identity_and_hota(frames):
    actual, predicted, id_hits, soft = Counter(), Counter(), Counter(), Counter()
    prepared = []
    for names, ids, matrix in frames:
        actual.update(names)
        predicted.update(ids)
        values = {(name, tid): v for name, row in zip(names, matrix, strict=True)
                  for tid, v in zip(ids, row, strict=True)}
        for pair, overlap in values.items():
            if overlap >= .5:
                id_hits[pair] += 1
            if overlap:
                union = sum(v for (a, b), v in values.items() if a == pair[0] or b == pair[1])
                soft[pair] += overlap / union
        prepared.append((names, ids, values))
    total = actual.total() + predicted.total()
    id_tp = sum(id_hits[p] for p in assignment(actual, predicted, id_hits))
    alignment = {pair: weight/(actual[pair[0]] + predicted[pair[1]] - weight)
                 for pair, weight in soft.items()}
    matches = [Counter() for _ in range(19)]
    for names, ids, values in prepared:
        weights = {k: alignment.get(k, 0)*v for k, v in values.items()}
        for pair in assignment(names, ids, weights):
            for j, matched in enumerate(matches, 1):
                if values[pair] >= j/20 - sys.float_info.epsilon:
                    matched[pair] += 1
    hota = []
    for matched in matches:
        numerator = sum(n*n/(actual[g] + predicted[p] - n) for (g, p), n in matched.items())
        hota.append(math.sqrt(numerator/(total - matched.total())))
    return 2*id_tp/total, fmean(hota)


class SupplementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load("flight_supplement")
        cls.runs = cls.report["runs"]
        cls.scale = load("altitude_scale")["flights"]
        cls.paired = load("bias_test")
        cls.development = load("bias_fit")["development"]

    def test_source_membership_and_same_predictions(self):
        self.assertEqual(self.report["domain"], "simulation")
        self.assertEqual(self.report["weights_sha256"], load("altitude_scale")["weights_sha256"])
        for key in ("bias_fit", "bias_test", "altitude_scale"):
            data = json.dumps(load(key), sort_keys=True, allow_nan=False).encode()
            self.assertEqual(self.report["source_json_sha256"][key], hashlib.sha256(data).hexdigest())
        names = set(self.paired["flights"])
        names.update(k for k in self.development if k.startswith("calibration_404_"))
        self.assertEqual(len(names), 19)
        for name in names:
            row = self.runs[name]
            for key, value in self.paired["sources"][name].items():
                self.assertEqual(row[key], value)
            prior = (self.development[name] if name in self.development else
                     self.paired["flights"][name]["metrics"]["raw"])
            self.assertEqual(row["geo"], prior)
        for seed in ("8401", "8402"):
            for size in (960, 1280):
                mode = f"{size}_strict"
                key = f"{seed}_{mode}"
                names.add(key)
                row = self.runs[key]
                earlier = self.scale[seed]["results"][mode]
                self.assertEqual(row["predictions_sha256"], earlier["predictions_sha256"])
                self.assertEqual(row["decoded_pixels_sha256"], self.scale[seed]["pixels_sha256"])
                self.assertEqual(row["telemetry_sha256"], self.scale[seed]["telemetry_sha256"])
                self.assertEqual(row["imgsz"], size)
                self.assertEqual(row["tracking"], earlier["tracking"])
                self.assertEqual(len(row["errors"]), earlier["end_to_end"])
                self.assertAlmostEqual(row["geo"]["rmse_m"], earlier["end_to_end_rmse_m"])
        self.assertEqual(set(self.runs), names)
        for key in ("telemetry_sha256", "decoded_pixels_sha256"):
            self.assertEqual(len({r[key] for r in self.runs.values()}), 21)

    def test_altitude_scale_kept_lost_and_gained_observations(self):
        results = []
        for seed, expected in (("8401", (5, 5, 31, 26)), ("8402", (4, 6, 22, 16))):
            with self.subTest(seed=seed):
                observations = {}
                for size in (960, 1280):
                    mode = f"{size}_strict"
                    errors = self.runs[f"{seed}_{mode}"]["errors"]
                    observations[size] = {(frame, car) for frame, car, *_ in errors}
                    strict = self.scale[seed]["results"][mode]["correct_id_iou50_within_1m"]
                    self.assertEqual(len(observations[size]), strict)
                lower, higher = observations[960], observations[1280]
                counts = (len(lower & higher), len(lower - higher), len(higher - lower),
                          len(higher) - len(lower))
                self.assertEqual(counts, expected)
                results.append(counts)
        self.assertEqual(tuple(map(sum, zip(*results))), (9, 11, 53, 42))

    def test_idf1_and_hota_from_box_overlaps(self):
        for name, row in self.runs.items():
            with self.subTest(run=name):
                frames = row["overlap"]
                result = row["tracking"]
                self.assertEqual(len(frames), 120)
                self.assertEqual(result["frames"], 120)
                self.assertEqual(sum(len(f[0]) for f in frames), result["gt_boxes"])
                self.assertEqual(sum(len(f[1]) for f in frames), result["CLR_TP"] + result["CLR_FP"])
                for names, ids, matrix in frames:
                    self.assertIn(len(names), (1, 2))
                    self.assertEqual(len(names), len(set(names)))
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertTrue(all(0 <= x <= 1 for line in matrix for x in line))
                identity, hota = identity_and_hota(frames)
                self.assertAlmostEqual(result["IDF1"], identity, places=12)
                self.assertAlmostEqual(result["HOTA"], hota, places=12)

    def test_end_to_end_bias_and_tolerance_from_signed_errors(self):
        for name, row in self.runs.items():
            with self.subTest(run=name):
                errors, summary = row["errors"], row["geo"]
                self.assertEqual(summary["expected"], row["tracking"]["gt_boxes"])
                self.assertEqual(len(set((i, k) for i, k, *_ in errors)), len(errors))
                for i, key, *_ in errors:
                    self.assertTrue(0 <= i < len(row["overlap"]))
                    self.assertIn(key, row["overlap"][i][0])
                east = fmean(p[2] for p in errors)
                north = fmean(p[3] for p in errors)
                distances = [math.hypot(x, y) for _, _, x, y in errors]
                mse = fmean(d*d for d in distances)
                self.assertAlmostEqual(summary["rmse_m"], math.sqrt(mse))
                self.assertAlmostEqual(summary["mean_en_m"][0], east)
                self.assertAlmostEqual(summary["mean_en_m"][1], north)
                self.assertAlmostEqual(summary["bias_mse_share"], (east**2 + north**2)/mse)
                variance = fmean((x-east)**2+(y-north)**2 for _, _, x, y in errors)
                self.assertAlmostEqual(summary["centered_rms_m"], math.sqrt(variance))
                self.assertEqual(summary["within_05_m"], sum(d <= .5 for d in distances))
                self.assertEqual(summary["within_1_m"], sum(d <= 1 for d in distances))
