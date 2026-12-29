"""Motion filtering invariants and synthetic evaluation cases, no dataset required."""
import math
import unittest

from uav_events.quality_motion import LOOKAHEAD_FRAMES, smooth_track, smooth_tracks


class MotionTests(unittest.TestCase):
    def test_no_lag_on_constant_velocity(self):
        rows = [(i, i*.8, 3-i*.1) for i in range(15)]
        for method in ("raw", "mean5", "robust"):
            result = smooth_track(rows, method)
            self.assertEqual(len(rows), len(result))
            for (_, x, y), point in zip(rows, result):
                self.assertAlmostEqual(x, point[0])
                self.assertAlmostEqual(y, point[1])
        self.assertLess(smooth_track(rows, "ema")[6][0], rows[6][1])

    def test_suppresses_spike_without_spreading_it_across_track(self):
        rows = [(i, .5*i, 2.0 if i == 6 else 0.) for i in range(13)]
        copy = rows[:]
        filtered = smooth_track(rows)
        self.assertEqual(rows, copy)
        self.assertLess(max(abs(y) for x, y in filtered), .05)
        self.assertGreater(smooth_track(rows, "mean5")[4][1], .3)
        self.assertEqual(filtered[0], rows[0][1:])
        self.assertEqual(filtered[-1], rows[-1][1:])

    def test_missing_and_gaps_break_history(self):
        rows = [(0, 1, 1), (1, 2, 2), (3, 1, 1), (4, 2, 2),
                (5, None, None), (6, 2, 2), (7, 3, 3), (8, 30, 30), (9, 31, 31)]
        for method in ("raw", "mean5", "robust"):
            self.assertEqual(smooth_track(rows, method),
                             [(x, y) if x is not None else None for _, x, y in rows])
        self.assertEqual(smooth_track(rows, "ema")[7], (30, 30))

    def test_no_cross_track_contamination(self):
        rows = [(i, tid, x, x) for i in range(10) for tid, x in ((1, 0), (2, 1))]
        outputs = smooth_tracks(rows)
        self.assertEqual(len(outputs), len(rows))
        for fid, tid, x, y in rows:
            self.assertEqual(outputs[fid, tid], (x, y))
        self.assertEqual(smooth_tracks([(0, 42, None, None)]), {(0, 42): None})

    def test_lookahead_bound(self):
        for method, future in LOOKAHEAD_FRAMES.items():
            rows = [(i, math.sin(i), 0.) for i in range(20)]
            self.assertEqual(smooth_track(rows, method)[6], smooth_track(rows[:7+future], method)[6])

    def test_reject_invalid_input(self):
        for rows in ([(0, 1, None)], [(1, math.inf, 0)], [(1, 0, math.nan)],
                     [(1, 1, 2), (1, 1, 3)], [(3, 0, 0), (2, 1, 1)],
                     [(True, 0, 0)], [(-1, 0, 0)], [(0, True, 0)]):
            with self.assertRaises(ValueError):
                smooth_track(rows)
        with self.assertRaises(ValueError):
            smooth_tracks([(0, None, 1, 1)])
        for fn in (smooth_track, smooth_tracks):
            self.assertFalse(fn([]))
            with self.assertRaises(ValueError):
                fn([], "unknown")


if __name__ == "__main__":
    unittest.main()
