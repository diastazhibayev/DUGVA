import unittest
from importlib.util import find_spec

from scripts.evaluate_detection import evaluate, labels
from scripts.evaluate_geometry import evaluate as geometry
from scripts.evaluate_tracking import annotations, metrics
from scripts.summarize_scientific_study import MODES, paired, common_errors
from dataset_generator.framework_benchmark import observation_status


class ProtocolTest(unittest.TestCase):
    def test_comparison_tracks_losses_and_gains(self):
        def report(errors):
            return dict(samples=[dict(frame_id=i, targets={'car': {} if e is None else
                                {MODES[-1]+'_error_m': e}}) for i, e in enumerate(errors)])
        result = common_errors(report([1, None, 30]), report([2, 40, None]))
        self.assertEqual(result, dict(common_count=1, baseline_rmse_m=1, candidate_rmse_m=2,
                                     gained=1, lost=1))
        self.assertIsNone(common_errors(report([1]), report([None]))['candidate_rmse_m'])

    def test_ambiguous_observation_is_not_counted_as_missing_detection(self):
        box = [0, 0, 20, 20]
        truth = {'car': box}
        self.assertEqual(observation_status('car', truth, [box, box], {}, []), 'ambiguous_match')
        self.assertEqual(observation_status('car', truth, [box], {0: 'car'}, [{}]), 'no_coordinate')
        self.assertEqual(observation_status('car', truth, [], {}, []), 'no_car_prediction')

    def test_ranked_duplicates_and_ignore(self):
        box, cls = labels('0,0,10,10,1,4,0,0')
        self.assertEqual(cls, 3)
        rows = [({3: [box]}, [[20, 20, 40, 40]],
                 [[20, 20, 30, 30, .99, 3], box+[.9, 3], box+[.8, 3]]),
                ({3: [box]}, [], [box+[.2, 3]])]
        result = evaluate(rows, 3)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 1))
        self.assertAlmostEqual(result['ap50'], (51+50*2/3)/101)

    def test_geometry(self):
        values = geometry()['sensitivity']
        self.assertAlmostEqual(values['pixel_u']['error_m'], .4)
        self.assertAlmostEqual(values['height']['error_m'], .5)
        self.assertAlmostEqual(values['time']['error_m'], 1)

    def test_common_support(self):
        complete = {m+'_error_m': i for i, m in enumerate(MODES)}
        partial = {MODES[1]+'_error_m': 100}
        result = paired(dict(aggregate={}, samples=[dict(targets=dict(a=complete, b=partial))]))
        self.assertEqual(result['common_count'], 1)
        self.assertEqual(result['common_rmse_m'][MODES[1]], 1)

    @unittest.skipUnless(find_spec('trackeval'), 'requires evaluation extra')
    def test_identity_break_and_gap(self):
        gt, regions = annotations('\n'.join(f'{i},7,0,0,10,10,1,4,0,0' for i in range(1, 4)), 3)
        box = gt[1][7]
        perfect = metrics(gt, regions, [{1: box}]*3)
        self.assertAlmostEqual(perfect['HOTA'], 1)
        broken = metrics(gt, regions, [{1: box}, {}, {2: box}])
        self.assertEqual((broken['IDSW'], broken['Frag'], broken['CLR_FN']), (1, 1, 1))
        self.assertAlmostEqual(broken['IDF1'], .4)
        self.assertEqual(broken['longest_gap'], dict(target_id=7, first=2, last=2))
