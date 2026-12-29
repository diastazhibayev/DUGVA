import unittest

import numpy as np

from scripts.evaluate_tracking import continuity
from scripts.prepare_holdout import HELD_OUT
from scripts.tracking_holdout import SHARED_SCENE, combine
from scripts.tracking_study import contrasts, timing, validate_cache, variants


class TrackingStudyTest(unittest.TestCase):
    def test_holdout_macro_exclusion_and_cache_provenance(self):
        profiles = variants()
        common = dict(imgsz=960, nms_iou=.7, confidence=.1, weights_sha256='model')
        source = dict(common, archive_sha256='zip', sequences={})
        manifest = dict(subset_sha256='zip', sequences={})
        part = dict(common, profiles=profiles, versions={}, opencv='cv', complete=True, sequences={})
        hashes = {name: name for name in HELD_OUT}
        for name, count in HELD_OUT.items():
            value = float(name == SHARED_SCENE)
            metrics = dict(IDF1=value, HOTA=value, IDSW=1, Frag=1, CLR_FP=2, CLR_FN=0,
                           gt_boxes=count, frames=count, update=dict(frames=count, mean_ms=1))
            part['sequences'][name] = dict(cache_sha256=name, results={k: metrics for k in profiles})
            source['sequences'][name] = dict(weak=metrics.copy())
            manifest['sequences'][name] = dict(vehicle_boxes=count)
        report = combine([part], source, manifest, hashes)
        self.assertEqual(report['all_sequences']['byte']['macro_idf1'], .25)
        self.assertEqual(report['without_0117']['byte']['macro_idf1'], 0.)
        self.assertEqual(report['without_0117']['gmc']['total_frames'], 1574)
        with self.assertRaisesRegex(ValueError, 'repeated'):
            combine([part, part], source, manifest, hashes)
        with self.assertRaisesRegex(ValueError, 'cache'):
            combine([part], source, manifest, dict(hashes, **{SHARED_SCENE: 'different'}))
        source['sequences'][SHARED_SCENE]['weak']['HOTA'] = 0
        with self.assertRaisesRegex(ValueError, 'replay'):
            combine([part], source, manifest, hashes)

    def test_string_ids_in_simulation_gaps(self):
        data = dict(gt_ids=[np.array([0])], tracker_ids=[np.array([], dtype=int)],
                    similarity_scores=[np.empty((1, 0))], original_ids=['car_0'],
                    num_gt_dets=1, num_tracker_dets=0)
        self.assertEqual(continuity(data)['longest_gap'], dict(target_id='car_0', first=1, last=1))

    def test_factorial_design_with_shared_thresholds(self):
        profiles = variants()
        self.assertEqual(profiles['byte']['tracker_type'], 'bytetrack')
        for profile in profiles.values():
            self.assertEqual((profile['track_low_thresh'], profile['track_high_thresh'],
                              profile['new_track_thresh']), (.10, .30, .30))
        factors = {(p['with_reid'], p['gmc_method']) for p in profiles.values()
                   if p['tracker_type'] == 'botsort'}
        self.assertEqual(factors, {(False, None), (True, None), (False, 'sparseOptFlow'),
                                   (True, 'sparseOptFlow')})

    def test_rejects_foreign_or_incomplete_cache(self):
        cache = dict(archive_sha256='v', weights_sha256='m', imgsz=640, confidence=.1,
                     nms_iou=.7, sequences={'clip': {}})
        validate_cache(cache, 'v', 'm', 640)
        for key, wrong in [('sequences', {}), ('archive_sha256', 'x'), ('weights_sha256', 'x'),
                           ('imgsz', 960), ('confidence', .3), ('nms_iou', .5)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_cache(dict(cache, **{key: wrong}), 'v', 'm', 640)

    def test_conditional_effects_and_interaction(self):
        scores = dict(motion=.5, reid=.7, gmc=.8, both=.9, byte=.4)
        result = contrasts({k: dict(IDF1=s, HOTA=s, IDSW=10, Frag=1) for k, s in scores.items()})
        self.assertAlmostEqual(result['reid_given_gmc']['IDF1'], .1)
        self.assertAlmostEqual(result['gmc_given_reid']['HOTA'], .2)
        self.assertAlmostEqual(result['interaction']['IDF1'], -.1)
        self.assertEqual(contrasts({'motion': {'IDF1': None}}), {})

    def test_update_rate_uses_total_duration(self):
        result = timing([1, 2, 3, 4])
        self.assertEqual(result['frames'], 4)
        self.assertEqual(result['p50_ms'], 2.5)
        self.assertEqual(result['fps'], 400.0)
