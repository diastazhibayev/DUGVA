"""Pure projection and score invariants on synthetic inputs."""
import copy
import math
import unittest

from experiment_geo import CHECK, DEV, summary
from uav_events.quality_geo import MAX_SHIFT_M, MODES, UPPER_M, project_point


class GeoQualityTests(unittest.TestCase):
    def test_inclined_plane_from_independent_intersection(self):
        # Explicit E/N/Z ray and plane z = a*x + b*y + c + height.
        origin = (3., -2., 40.)
        d = (.1, -.2, -1.)
        a, b, c = .038, .010, -1.258

        def actual(h):
            x, y, z = origin
            dx, dy, dz = d
            t = (a*x + b*y + c + h - z) / (dz - a*dx - b*dy)
            return x + t*dx, y + t*dy

        x, y = actual(0)
        p = dict(x=x, y=y, upper=list(actual(UPPER_M)), cls="truck")
        for mode, h in zip(MODES, [0., .75, 1.5, 1., 1.], strict=True):
            self.assertLess(math.dist(project_point(p, mode), actual(h)), 1e-10)

    def test_bound_and_label_agnostic(self):
        p = dict(x=-10., y=6., upper=[-10.75, 7.], cls="car")
        base = project_point(p, "road")
        limited = project_point(p, "capped")
        self.assertAlmostEqual(math.dist(base, limited), MAX_SHIFT_M)
        self.assertAlmostEqual(limited[0], -10.24)
        self.assertAlmostEqual(limited[1], 6.32)
        for label in ("van", "truck", "bus"):
            self.assertEqual(limited, project_point(dict(p, cls=label), "capped"))
        self.assertEqual(project_point(dict(p, upper=base), "capped"), base)
        self.assertEqual(project_point(p), tuple(p["upper"]))

    def test_missing_pair_never_synthesised(self):
        for mode in MODES:
            self.assertIsNone(project_point(dict(x=None, y=None, upper=[1., 2.]), mode))
            for upper in (None, [None, None]):
                self.assertEqual(project_point(dict(x=3, y=2, upper=upper), mode), (3, 2))

    def test_reject_bad_coordinates(self):
        for upper in ((None, 0), (0, False), [math.inf, 0], [0, math.nan], [1], "ab"):
            with self.assertRaises(ValueError):
                project_point(dict(x=2, y=1, upper=upper))
        with self.assertRaises(ValueError):
            project_point(dict(x=0), "road")
        with self.assertRaises(ValueError):
            project_point({}, "unknown")

    def test_no_annotation_input_or_mutation(self):
        clean = dict(x=1, y=2, upper=[.8, 1.5], cls="car")
        contaminated = dict(clean, ref_id=1, ref_x=72, ref_y=-11, ref_class="Truck",
                            in_area=False, error=9.9, speed_mps=40.)
        original = copy.deepcopy(contaminated)
        for mode in MODES:
            self.assertEqual(project_point(clean, mode), project_point(contaminated, mode))
        self.assertEqual(original, contaminated)

    def test_score_denominator_and_boundary(self):
        sample = [(False, [math.inf]*len(MODES)), (True, [.50]*len(MODES)),
                  (False, [.01]*len(MODES)), (True, [2.]*len(MODES))]
        row = summary(sample)
        self.assertEqual((row["eligible"], row["matched"], row["identity_and_detection"]), (4, 3, 2))
        for mode in MODES:
            self.assertEqual(row[mode]["strict_05m"], 1)
            self.assertEqual(row[mode]["strict_2m"], 2)
        sample[0][1][0] = 0.
        with self.assertRaises(ValueError):
            summary(sample)

    def test_splits_do_not_reuse_camera_interval(self):
        self.assertTrue(set(DEV).isdisjoint(CHECK))
        self.assertTrue({k[-1] for k in DEV}.isdisjoint(k[-1] for k in CHECK))
