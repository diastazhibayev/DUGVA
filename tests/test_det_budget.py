import json
from pathlib import Path
import unittest

import numpy as np

from scripts.det_budget import (Scene, calibration, classify, crosscheck, guarded_threshold,
                                paired, prefix, score, threshold, verify)
from scripts.det_models import MODELS, NAMES
from scripts.evaluate_detection import CLASSES, evaluate


class DetectorBudgetTest(unittest.TestCase):
    def test_prefix_is_immutable_across_frames(self):
        self.assertEqual(prefix('0000242_02122_d_001.jpg'), prefix('0000242_99999_d_002.jpg'))
        self.assertFalse(calibration('0000242'))
        self.assertTrue(calibration('0000001'))
        with self.assertRaises(ValueError):
            prefix('000242_00001.jpg')

    def test_unsupported_scores_and_classes(self):
        targets = {cls: [] for cls in CLASSES}
        for confidence, cls in [(0., 3), (.8, 7), (float('nan'), 3)]:
            with self.assertRaises(ValueError):
                list(classify(targets, [], [[0., 0., 1., 1., confidence, cls]]))

    def test_threshold_ties_ignored_and_empty_detections(self):
        # One remaining error slot cannot be used by splitting an equal-score group.
        scene = Scene(1, 2, 1, [(.83, 1), (.76, 0), (.76, 0), (.76, 2)])
        self.assertEqual(threshold([scene], 1), .83)
        self.assertEqual(threshold([scene], 2), .001)
        self.assertEqual(threshold([Scene(1)], 1), .001)
        self.assertIsNone(threshold([Scene(1, events=[(1., 0)])], 0))

    def test_control_cannot_change_fit_or_hide_budget_violation(self):
        scenes = {'0000001': Scene(1, 2, 1, [(.88, 2), (.6, 0), (.3, 0)]),
                  '0000242': Scene(1, 1, 1, [(.85, 0), (.8, 0), (.77, 2)])}
        row, _ = score(scenes, 1)
        self.assertEqual(row['threshold'], .6)
        self.assertEqual(row['control']['fppi'], 2)
        self.assertFalse(row['control']['within_budget'])
        self.assertTrue(row['descriptive_control_froc']['within_budget'])
        scenes['0000242'].events.clear()
        self.assertEqual(score(scenes, 1)[0]['threshold'], .6)

    def test_guard_penalizes_concentration_on_a_single_scene(self):
        scenes = [Scene(1, events=[(.9, 1)]), Scene(1, events=[(.8, 0), (.8, 0)])]
        self.assertEqual(threshold(scenes, 1), .001)
        self.assertEqual(guarded_threshold(scenes, 1), .9)
        scenes[1].images = 2
        self.assertEqual(guarded_threshold(scenes, 1), .001)
        self.assertIsNone(guarded_threshold([Scene(1, events=[(.8, 0)])], 0))
        with self.assertRaises(ValueError):
            guarded_threshold([], 1)

    def test_five_fold_check_counts_every_image_once(self):
        keys = ('0000001', '0000026', '0000117', '0000023', '0000242')
        scenes = {key: Scene(2, 3, 1, [(.85, 2), (.81, 0)]) for key in keys}
        check = crosscheck(scenes)
        self.assertEqual(check['pooled']['images'], 10)
        self.assertEqual(check['pooled']['gt'], 15)
        self.assertEqual(check['pooled']['tp'], 5)
        self.assertEqual(check['pooled']['fp'], 5)
        del scenes[keys[0]]
        with self.assertRaises(ValueError):
            crosscheck(scenes)

    def test_match_before_ignore_and_same_class_duplicates(self):
        targets = {cls: [] for cls in CLASSES}
        targets[3] = [[0, 0, 10, 10], [20, 20, 60, 60]]
        rows = [[0, 0, 10, 10, .9, 3], [0, 0, 10, 10, .8, 3], [0, 0, 10, 10, .6, 4],
                [20, 20, 60, 60, .5, 4], [20, 20, 60, 60, .7, 3], [20, 20, 60, 60, .3, 3]]
        ignored = [[0, 0, 10, 10]]
        events = list(classify(targets, ignored, rows))
        self.assertEqual(events, [(.9, 2, 3), (.7, 1, 3), (.5, 0, 4), (.3, 0, 3)])
        for key in CLASSES:
            expected = evaluate([(targets, ignored, rows)], key)
            observed = [hit for _, hit, cls in events if cls == key]
            self.assertEqual(observed.count(0), expected['fp'])
            self.assertEqual(sum(hit > 0 for hit in observed), expected['tp'])

    def test_greedy_ties_match_original_at_multiple_cutoffs(self):
        # Same IoU against two boxes. Choosing the second leaves the first box available.
        targets = {cls: [] for cls in CLASSES}
        targets[3] = [[0, 0, 10, 10], [4, 0, 14, 10]]
        rows = [[2, 0, 12, 10, .8, 3], [0, 0, 10, 10, .8, 3],
                [4, 0, 14, 10, .5, 3], [0, 0, 10, 10, .1, 4]]
        events = list(classify(targets, [], rows))
        self.assertEqual(events[:2], [(.8, 2, 3), (.8, 2, 3)])
        for threshold_value in (.9, .8, .55, .4, .1):
            accepted = [r[:4]+[.9, r[5]] for r in rows if r[4] >= threshold_value]
            for key in CLASSES:
                expected = evaluate([(targets, [], accepted)], key)
                observed = [hit for score, hit, cls in events if cls == key and score >= threshold_value]
                self.assertEqual(observed.count(0), expected['fp'])
                self.assertEqual(sum(hit > 0 for hit in observed), expected['tp'])

    def test_paired_intervals_keep_scene_groups(self):
        matrix = np.array([[10, 10, 1, 5, 1, 1], [1, 5, 1, 4, 1, 0]])
        self.assertEqual(paired(matrix, matrix)['percentile_95'], [0., 0.])
        with self.assertRaises(ValueError):
            paired(matrix, matrix[::-1])

    def test_published_counts_and_splits(self):
        root = Path(__file__).resolve().parents[1] / 'docs' / 'results'
        data = json.loads((root/'det_budget.json').read_text(encoding='utf-8'))
        original = json.loads((root/'detection_study.json').read_text(encoding='utf-8'))
        self.assertEqual(data['data_sha256'], original['runs']['960']['data_sha256'])
        cal = set(data['calibration_prefixes'])
        control = set(data['control_prefixes'])
        self.assertEqual((len(cal), len(control), len(cal & control)), (32, 44, 0))
        self.assertTrue(all(calibration(key) for key in cal))
        self.assertFalse(any(calibration(key) for key in control))
        runs = data['runs']
        self.assertEqual(set(runs), {'640', '960', '1280', 'slices_960', *MODELS, '26n_free'})
        self.assertEqual(runs['960']['predictions_sha256'], runs['11n']['predictions_sha256'])
        for name, row in runs.items():
            if name in MODELS or name == '26n_free':
                verify(name, row['model_report'], original['runs']['960'], data['data_sha256'])
            else:
                self.assertEqual(row['weights_sha256'], original['runs']['960']['weights_sha256'])
            for budget, point in row['budgets'].items():
                self.assertEqual(point['control']['gt']+point['calibration']['gt'], 17040)
                for split in ('calibration', 'control', 'descriptive_control_froc'):
                    score_row = point[split]
                    self.assertEqual(score_row['within_budget'],
                                     score_row['fp'] <= int(budget)*score_row['images'])
                    self.assertAlmostEqual(score_row['recall'], score_row['tp']/score_row['gt'])
                    self.assertAlmostEqual(score_row['fppi'], score_row['fp']/score_row['images'])
                    if split != 'control':
                        self.assertTrue(score_row['within_budget'])
            primary = row['budgets']['5']
            self.assertEqual(set(primary['control_by_prefix']), control)
            for i, key in enumerate(data['control_by_prefix_columns']):
                self.assertEqual(sum(x[i] for x in primary['control_by_prefix'].values()),
                                 primary['control'][key])
            self.assertEqual(primary['control']['images'], 314)
            self.assertEqual(primary['control']['gt'], 9346)
            self.assertGreaterEqual(primary['guarded']['threshold'], primary['threshold'])
            sensitivity = row['sensitivity_5fold']
            self.assertEqual(sensitivity['pooled']['images'], 548)
            self.assertEqual(sensitivity['guarded_pooled']['gt'], 17040)
            for key in ('images', 'gt', 'tp', 'fp'):
                folds = list(sensitivity['folds'].values())
                self.assertEqual(sum(f['control'][key] for f in folds), sensitivity['pooled'][key])
                self.assertEqual(sum(f['guarded']['control'][key] for f in folds),
                                 sensitivity['guarded_pooled'][key])

    def test_require_pinned_models_and_runtime(self):
        self.assertEqual({key: NAMES[key] for key in CLASSES}, CLASSES)
        revision, sha = MODELS['11s']
        row = dict(data_sha256='data', images=548, runtime={'threads': 2}, confidence=.30,
                   ap_floor=.001, nms_iou=.7, max_det=500, imgsz=960, revision=revision,
                   weights_sha256=sha, model='11s', end2end=False)
        verify('11s', row, row, 'data')
        for change in (dict(runtime={}), dict(revision='wrong'), dict(model='11m'), dict(end2end=True)):
            with self.assertRaises(ValueError):
                verify('11s', dict(row, **change), row, 'data')
        revision, sha = MODELS['26n']
        free = dict(row, model='26n', revision=revision, weights_sha256=sha,
                    end2end=True, nms_iou=None)
        verify('26n_free', free, row, 'data')
        with self.assertRaises(ValueError):
            verify('26n', free, row, 'data')


if __name__ == '__main__':
    unittest.main()
