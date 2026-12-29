"""Coverage denominators, repeat pooling and the boundary of paired analysis."""
import unittest

from scripts.blender_sweep_report import PLAN, read, aggregate, paired, residuals


def report(seed, values):
    hits = [[i, 'car_01', x, 0.] for i, x in enumerate(values) if x is not None]
    n = len(hits)
    value = None if not n else hits[0][2]  # Synthetic runs have constant radial error.
    return dict(condition=dict(seed=seed, scenario='06'), frames=2, opportunities=4, errors=hits,
                usable=n, stages=dict(stages={'end_to_end': dict(count=n)}),
                geo=dict(rmse_m=value, p95_m=value),
                tracking=dict(IDF1=.7, HOTA=.45, IDSW=0, Frag=1),
                detection=dict(tp=n, fp=1, fn=4-n, other_vehicle_predictions=2))


class SweepReportTest(unittest.TestCase):
    def test_frozen_conditions(self):
        plan = read(PLAN)
        self.assertEqual(len(plan['runs']), 22)
        self.assertEqual(len({r['seed'] for r in plan['runs']}), 10)
        self.assertEqual(sum((2 if r['scenario'] == '06' else 1)*plan['frames']
                             for r in plan['runs']), 2160)
        ids = {r['id'] for r in plan['runs']}
        self.assertEqual(ids, {k+'_'+repeat for group in plan['contrasts'].values()
                               for k in group for repeat in ('1', '2')})

    def test_pool_positions_keep_false_positives(self):
        result = aggregate([report(1, [.5, None]), report(2, [2., 2.])])
        self.assertEqual(result['opportunities'], 8)
        self.assertEqual(result['accepted'], 3)
        self.assertAlmostEqual(result['rmse_m'], (8.25/3)**.5)
        self.assertEqual(result['within_1_m'], 1)
        self.assertEqual(result['within_2_m'], 3)
        self.assertAlmostEqual(result['precision'], 3/5)
        self.assertEqual(result['other'], 4)

    def test_no_position(self):
        r = aggregate([report(1, [None, None])])
        self.assertIsNone(r['rmse_m'])
        self.assertEqual(r['coverage'], 0.)

    def test_same_exposures_only(self):
        r = paired([report(1, [.2, .2]), report(2, [None, None])],
                   [report(2, [.7, .7]), report(1, [None, .6])])
        self.assertEqual((r['common'], r['gained'], r['lost']), (1, 2, 1))
        self.assertAlmostEqual(r['delta_rmse_m'], .4)
        with self.assertRaises(ValueError):
            paired([report(1, [.2])], [report(2, [.2])])

    def test_duplicate_position(self):
        data = report(1, [.2, .2])
        data['errors'][1][0] = 0
        with self.assertRaises(ValueError):
            residuals(data)
