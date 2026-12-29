"""Offline quality flags on complete synthetic clips, independent of AGI files."""
from copy import deepcopy
from itertools import combinations
from math import nan
from random import Random
import unittest

from uav_events.quality_tracks import _conflicts, track_flags
from experiment_tracks import compare


def point(tid, x=0, confidence=.8):
    return {"bbox": [x, 2, x + 12, 14], "id": tid, "confidence": confidence, "cls": "car"}


def clip(*rows):
    return [{"id": i, "tracks": list(row)} for i, row in enumerate(rows)]


class QualityTracksTests(unittest.TestCase):
    def test_temporal_confirmation_offline(self):
        rows = clip([point(1, confidence=.2), point(2, 30, .1)],
                    [point(1, confidence=.2), point(2, 30, .8)],
                    [point(1, confidence=.2)])
        expected = {(0, 2): "unconfirmed", (1, 2): "unconfirmed"}
        self.assertEqual(track_flags(rows), expected)
        self.assertEqual(track_flags(rows, "temporal"), expected)
        self.assertFalse(track_flags(clip([point(7, confidence=.50)])))

    def test_mature_track_beats_strong_single_at_exact_iou_threshold(self):
        rows = clip([point(1, confidence=.52), point(2, 4, .99)], [point(1)])
        self.assertEqual(track_flags(rows), {(0, 2): "duplicate"})
        self.assertFalse(track_flags(rows, "cautious"))
        self.assertFalse(track_flags(rows, "confidence_nms"))
        rows[0]["tracks"][1] = point(2, 4.01)
        self.assertFalse(track_flags(rows))

    def test_duplicate_only_at_overlapping_frames(self):
        rows = clip([point(1), point(2)], [point(1), point(2, 20)],
                    [point(1)], [point(1)])
        self.assertEqual(track_flags(rows), {(0, 2): "duplicate"})

    def test_tied_tracks_retained_and_untracked_not_grouped(self):
        rows = clip([point(11), point(5), point(None), point(None)])
        self.assertFalse(track_flags(rows))
        self.assertEqual(track_flags(rows, "confidence_nms"), {(0, 11): "duplicate"})
        self.assertEqual(track_flags(rows, "support_nms"), {(0, 11): "duplicate"})

    def test_suppressed_detection_never_removes_another(self):
        rows = clip([point(1), point(2, 4), point(3, 8)], [point(1), point(2, 35)],
                    [point(1)], [point(1)])
        self.assertEqual(track_flags(rows), {(0, 2): "duplicate"})

    def test_input_order_and_labels_do_not_decide(self):
        rows = clip([point(17), point(8), point(14, 40, .3)], [point(17)])
        before = deepcopy(rows)
        result = track_flags(iter(rows))
        self.assertEqual(rows, before)
        self.assertEqual(result, {(0, 8): "duplicate", (0, 14): "unconfirmed"})
        for row in rows:
            row["tracks"].reverse()
            for p in row["tracks"]:
                p.update(in_area=False, ref_id="999", strict=True, error=.3,
                         cls="bus", x=0., y=1., upper=[1., 2.])
        self.assertEqual(result, track_flags(rows))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            track_flags([], "unknown")
        for rows in (clip([point(7), point(7)]), clip([point(True)]),
                     clip([point(-1)]), clip([point(1, confidence=nan)]),
                     clip([point(1, confidence=1.5)]), clip([point(1, nan)]),
                     clip([dict(point(1), bbox=[1, 2, 1, 3])]), clip([], [])[::-1]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                track_flags(rows)

    def test_overlap_sweep_agrees_with_exhaustive_pairs(self):
        rng = Random(7)
        boxes = []
        for k in range(80):
            x, y = rng.randrange(25), rng.randrange(25)
            boxes.append((x, y, x+rng.randrange(3, 16), y+rng.randrange(3, 16), k))
        for threshold in (.50, .70):
            expected = set()
            for a, b in combinations(boxes, 2):
                common = 1
                for axis in (0, 1):
                    common *= max(0, min(a[2+axis], b[2+axis]) - max(a[axis], b[axis]))
                total = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b))
                if common / (total - common) >= threshold:
                    expected.add((a[4], b[4]))
            graph = _conflicts(boxes, threshold)
            self.assertEqual({(i, j) for i in graph for j in graph[i] if j > i}, expected)
            self.assertEqual(sum(map(len, graph.values())), len(expected) * 2)

    def test_scoring_does_not_treat_unscored_boxes_as_false(self):
        rows = clip([point(1), point(2), point(3), point(4)], [point(1)])
        evaluated = {"frames": [], "summary": {"n_ref": 4, "n_pairs": 3,
                                                "n_strict": 2, "n_pred": 4}}
        for f in rows:
            f["source_id"] = str(f["id"])
            scored = [dict(p, ref_id=None if p["id"] == 2 else "car",
                           strict=p["id"] == 1, moving=True)
                      for p in f["tracks"] if p["id"] != 4]
            evaluated["frames"].append(dict(id=f["id"], source_id=f["source_id"], points=scored))
        flags = {(0, i): "duplicate" for i in (2, 3, 4)}
        stats = compare(rows, evaluated, flags)
        self.assertEqual(stats["hidden_matched"], 1)
        self.assertEqual(stats["hidden_unmatched"], 1)
        self.assertEqual(stats["hidden_unscored"], 1)
        self.assertEqual(stats["hidden_strict"], 0)
        self.assertEqual(stats["ids_losing_all_matches"], 1)
        self.assertEqual(stats["visible_never_matched_ids"], 0)
        self.assertEqual(stats["eligible"], 4)
