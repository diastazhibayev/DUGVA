"""Small synthetic cases for the AGI-Coop evaluation, without any dataset files."""
from collections import Counter
import unittest

from scripts.agi_report import reason
from scripts.agi_score import (
    add_motion, compare_views, describe, detect_pairs, identity_map,
    select, summarise, track_pairs,
)


class AGIEvaluationTest(unittest.TestCase):
    def test_detector_priority_and_inclusive_threshold(self):
        gt = [{"id": "A", "bbox": [0, 0, 10, 10]}]
        predictions = [
            {"bbox": [0, 0, 10, 10], "confidence": 0.5},
            {"bbox": [0, 0, 5, 10], "confidence": 0.9},
        ]
        self.assertEqual(detect_pairs(predictions, gt), {"A": 1})
        self.assertFalse(detect_pairs(predictions, []))

    def test_area_and_truncated_reference(self):
        box = [1, 1, 4, 4]
        inside = {"bbox": box, "in_area": True}
        outside = {"bbox": box, "in_area": False}
        self.assertEqual(select([inside, outside], [], [box]), [])
        self.assertEqual(select([inside, outside], [{"bbox": box}], [box]), [inside])

    def test_previous_identity_must_still_meet_overlap_threshold(self):
        ref = {"id": "A", "bbox": [0, 0, 8, 4]}
        exact = {"id": 1, "bbox": ref["bbox"]}
        previous = {"id": 2, "bbox": [0, 0, 4, 4]}
        self.assertEqual(track_pairs([exact, previous], [ref], {"A": 2}), {1: (ref, 0.5)})
        previous["bbox"][2] = 3
        self.assertEqual(track_pairs([exact, previous], [ref], {"A": 2}), {0: (ref, 1.)})
        self.assertFalse(track_pairs([], [ref], {}))
        self.assertFalse(track_pairs([exact], [], {}))

    def test_assignment_optimises_over_all_ids(self):
        counts = Counter({("a", 8): 6, ("a", 3): 5, ("b", 8): 4})
        self.assertEqual(identity_map(counts), {"a": 3, "b": 8})

    def test_speed_uses_contiguous_support(self):
        frames = [{"ref_boxes": [dict(id="A", x=i/5, y=0)] if i != 6 else []}
                  for i in range(12)]
        add_motion(frames)
        self.assertTrue(frames[0]["ref_boxes"][0]["moving"])
        self.assertEqual(frames[5]["ref_boxes"][0]["speed_mps"], 2.)
        self.assertIsNone(frames[-1]["ref_boxes"][0]["speed_mps"])

    def test_position_error_excludes_misses_but_strict_denominator_includes_them(self):
        stats = summarise([dict(
            ref_boxes=[dict(moving=True), dict(moving=True)],
            n_detector=1, tp_detector=1,
            points=[dict(ref_id=1, moving=True, error=2., error_h075=1., valid=True, strict=True),
                    dict(ref_id=None)],
        )])
        self.assertEqual(stats["n_ref"], 2)
        self.assertEqual(stats["n_strict"], 1)
        self.assertEqual(stats["n_pairs"], 1)
        self.assertEqual(stats["within_2m"], 1)
        self.assertEqual(stats["moving"]["n_ref"], 2)
        self.assertIsNone(describe([])["mean_m"])

    def test_common_pairs_require_same_source_and_reference(self):
        pairs = {("cam3_2", "000012", "a"): dict(x=0, y=0),
                 ("cam4_2", "000012", "a"): dict(x=3, y=4),
                 ("cam4_2", "000013", "a"): dict(x=1, y=1),
                 ("cam4_2", "000012", "b"): dict(x=2, y=2)}
        self.assertEqual(compare_views(pairs), describe([5.]))

    def test_losses_are_disjoint_and_ordered(self):
        row = dict(detected="0", track_id="", consistent="", error_m="")
        self.assertEqual(reason(row), "detector")
        row["detected"] = "1"
        self.assertEqual(reason(row), "track")
        row.update(track_id="1", consistent="False", error_m="3")
        self.assertEqual(reason(row), "identity")
        row["consistent"] = "True"
        self.assertEqual(reason(row), "distance")
        row["error_m"] = "2"
        self.assertEqual(reason(row), "pass")
