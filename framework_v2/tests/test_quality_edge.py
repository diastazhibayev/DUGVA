"""Tests for the clip-level diagnostic, with no evaluation data required."""
from copy import deepcopy
import unittest

from uav_events.quality_edge import edge_flags


def clip():
    edges = [(1, 10, 40, 30), (20, 1, 40, 30), (620, 10, 639, 30), (20, 340, 40, 359)]
    boxes = edges * 2 + [(1.01, 10, 40, 30)] * 2
    labels = ["truck", "bus"] + ["car", "van"] * 4
    return [dict(id=i * 3, tracks=[dict(id=0, bbox=box, cls=label), dict(id=None)])
            for i, (box, label) in enumerate(zip(boxes, labels))]


class TestEdgeFlags(unittest.TestCase):
    def test_exact_separate_thresholds_and_sparse_trajectory(self):
        frames = clip()
        original = deepcopy(frames)
        self.assertEqual(edge_flags(iter(frames), 640, 360), {(3*i, 0) for i in range(10)})
        self.assertEqual(frames, original)
        self.assertEqual(edge_flags(frames), set())

    def test_each_threshold_required(self):
        frames = clip()
        self.assertEqual(edge_flags(frames[:-1], 640, 360), set())
        frames[2]["tracks"][0]["cls"] = "truck"
        self.assertEqual(edge_flags(frames, 640, 360), set())
        frames = clip()
        frames[2]["tracks"][0]["bbox"] = (2, 2, 638, 358)
        self.assertEqual(edge_flags(frames, 640, 360), set())

    def test_only_persistent_track_marked(self):
        frames = clip()
        for row in frames:
            row["tracks"].extend([dict(id=1, bbox=[0, 0, 20, 20], cls="bus"),
                                  dict(id=2, bbox=[10, 20, 30, 40], cls="van"),
                                  dict(id=3, bbox=[10, 20, 3840, 40], cls="car")])
        self.assertEqual(edge_flags(frames), {(row["id"], 3) for row in frames})
        self.assertFalse(edge_flags([]))

    def test_reject_invalid_dimensions_or_box(self):
        for arg in (0, -1, float("inf"), True):
            with self.assertRaises(ValueError):
                edge_flags([], height=arg)
        for box in ([2, 3, 2, 4], [0, 0, 3, float("nan")], [1, 2]):
            frames = clip()
            frames[0]["tracks"][0]["bbox"] = box
            with self.assertRaises(ValueError):
                edge_flags(frames)

    def test_reject_duplicate_and_invalid_keys(self):
        frames = clip()
        with self.assertRaises(ValueError):
            edge_flags(reversed(frames))
        frames[0]["tracks"].append(frames[0]["tracks"][0])
        with self.assertRaises(ValueError):
            edge_flags(frames)
        for tid in (-1, False, "2"):
            frames = clip()
            frames[0]["tracks"][0]["id"] = tid
            with self.assertRaises(ValueError):
                edge_flags(frames)
