from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.mot4k_infer import ARCHIVE, LENGTH, MODES, SEQUENCE, STARTS, WEIGHTS, cuts, predict, sample
from scripts.mot4k_occlusion import audit
from scripts.mot4k_score import read_cache, score_clip, summarize
from scripts.mot_budget import aggregate, main as run_budget, select
from scripts.tracking_study import digest


class MOT4KTest(unittest.TestCase):
    def test_budget_honours_development_cache_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for custom in (False, True):
                expected = {640: root / "weak_vehicles", 960: root / "weak_960"}
                argv = ["mot_budget", "--runs", str(root), "--output", str(root / "out.json")]
                if custom:
                    for size in expected:
                        expected[size] = root / f"tracking_study_cache_{size}"
                        argv += [f"--dev-{size}", str(expected[size])]
                with patch("sys.argv", argv), patch("scripts.mot_budget.evaluate", side_effect=LookupError) as call, \
                        patch.dict("sys.modules", torch=SimpleNamespace(set_num_threads=lambda n: None)), \
                        patch("scripts.mot_budget.cv2.setNumThreads"):
                    with self.assertRaises(LookupError):
                        run_budget()
                    self.assertEqual(call.call_args.args[2], expected)

    def test_grid_and_clips(self):
        self.assertEqual(len(sample()), 80)
        self.assertEqual(len(set(sample())), 80)
        self.assertEqual(sample()[0], 1)
        self.assertEqual(sample()[-1], 976)
        for length in (3840, 2160):
            self.assertEqual(cuts(length, 1), [(0, length)])
            for n in (2, 3):
                cells = cuts(length, n)
                self.assertEqual((cells[0][0], cells[-1][1]), (0, length))
                self.assertEqual(len(set(r - l for l, r in cells)), 1)
                for left, right in zip(cells, cells[1:]):
                    overlap = left[1] - right[0]
                    self.assertAlmostEqual(overlap / (left[1] - left[0]), .20, delta=.002)
        with self.assertRaises(ValueError):
            cuts(200, 0)

    def test_cache_rejects_duplicate_or_missing_rows(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / 'predictions.jsonl'
            spec = dict(starts=STARTS, length=LENGTH, sequence=SEQUENCE, modes=MODES,
                        confidence=.10, nms_iou=.70, tile_overlap=.20, tile_vehicle_nms=.50,
                        max_det=300, weights_sha256=WEIGHTS, archive_sha256=ARCHIVE)
            row = json.dumps(dict(frame=1, mode='full960', boxes=[], seconds=.1)) + '\n'
            for content, reason in ((row, 'Missing'), (row + row, 'Invalid')):
                path.write_text(content)
                spec['predictions_sha256'] = digest(path)
                (folder / 'protocol.json').write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, reason):
                    read_cache(folder)

    def test_vehicle_nms_merges_shifted_tile_coordinates_across_classes(self):
        import numpy as np
        import torch
        image = np.zeros((180, 180, 3), dtype=np.uint8)
        origins = iter([(0, 0), (80, 0), (0, 80), (80, 80)])

        def fake_model(tile, **kwargs):
            self.assertEqual(tile.shape, (100, 100, 3))
            x, y = next(origins)
            # The same vehicle is visible in all four overlapping tiles.
            box = [85-x, 85-y, 95-x, 95-y, .9 if x and y else .6, 3 if x and y else 5]
            return [SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([box])))]

        predictions = predict(SimpleNamespace(predict=fake_model), image, 2, 960)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0][:4], [85, 85, 95, 95])
        self.assertEqual(predictions[0][5], 3)

    @unittest.skipUnless(find_spec('trackeval'), 'requires evaluation extra')
    def test_ignore_region_and_one_to_one_detector_scoring(self):
        gt = {1: {41: [0, 0, 10, 10]}}
        regions = {1: [[50, 50, 60, 60]]}
        frames = [{(1, 0): [0, 0, 10, 10], (1, 1): [0, 0, 10, 10], (1, 2): [50, 50, 60, 60]}]
        row, hits = score_clip(gt, regions, frames, tracking=False)
        self.assertEqual((row['CLR_TP'], row['CLR_FP'], row['CLR_FN']), (1, 1, 0))
        self.assertEqual(hits[41], 1)
        self.assertNotIn('IDF1', row)

    def test_visible_count_excludes_absent_ids(self):
        row = dict(gt_boxes=4, CLR_TP=2, CLR_FP=1, CLR_FN=2)
        result = summarize({1: row}, Counter({41: 2}), Counter({41: 3, 42: 1}), {41, 42, 43})
        self.assertEqual(result['previously_missed_visible'], 2)
        self.assertEqual(result['previously_missed_boxes'], 4)
        self.assertEqual(result['recovered_ids'], [41])
        self.assertEqual(result['never_hit'], [42])

    def test_occlusion_is_grouped_by_id_not_only_successful_frames(self):
        study = dict(protocol=dict(starts=[1], length=2), visible_per_id={'1': 2, '2': 1},
                     prior_never_matched=[1, 2, 3],
                     results={'mode': dict(tracker=dict(recovered_ids=[1], never_hit=[2]))})
        text = '1,1,3,3,4,4,1,4,0,0\n2,1,3,3,4,4,1,4,0,2\n1,2,3,3,4,4,1,4,1,1'
        row = audit(study, text)['modes']['mode']
        self.assertEqual(row['ids_with_some_match']['occlusion'], {0: 1, 1: 0, 2: 1})
        self.assertEqual(row['ids_still_unmatched']['ids'], [2])
        self.assertEqual(row['ids_still_unmatched']['truncated'], 1)
        with self.assertRaisesRegex(ValueError, 'visibility'):
            audit(study, text + '\n1,2,3,3,4,4,1,4,1,1')

    def test_threshold_selection_respects_constraint_and_ties(self):
        curve = {t: dict(CLR_TP=tp, CLR_FP=fp, fp_per_frame=fp/10)
                 for t, tp, fp in [(.20, 99, 11), (.30, 97, 10), (.35, 97, 8),
                                   (.40, 97, 8), (.50, 88, 6)]}
        self.assertEqual(select(curve, 1), .40)
        with self.assertRaises(ValueError):
            select(curve, .5)

    def test_pooling_boxes_but_macro_averaging_identity(self):
        common = dict(IDSW=0, Frag=0, CLR_FN=0)
        rows = {'a': dict(common, frames=1, gt_boxes=1, CLR_TP=1, CLR_FP=3, IDF1=0, HOTA=.2),
                'b': dict(common, frames=9, gt_boxes=10, CLR_TP=10, CLR_FP=2, IDF1=1, HOTA=.6)}
        pooled = aggregate(rows)
        self.assertEqual(pooled['fp_per_frame'], .5)
        self.assertEqual(pooled['IDF1'], .5)
        self.assertAlmostEqual(pooled['HOTA'], .4)
        rows['b']['CLR_TP'] = 9
        with self.assertRaises(ValueError):
            aggregate(rows)
