import hashlib
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import prepare_holdout as prep
from scripts.holdout_report import WEIGHTS, sensitivity, summarize


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / 'all.zip'
        self.output = Path(work.name) / 'new.zip'
        subset = patch.multiple(prep, KNOWN={'old'}, HELD_OUT={'new': 2})
        subset.start()
        self.addCleanup(subset.stop)

    def source_zip(self, repeated=False, missing=False):
        with ZipFile(self.source, 'w') as z:
            for seq in ['new', 'old']:
                z.writestr(f'{prep.ROOT}/annotations/{seq}.txt', '1,5,4,6,10,14,1,4,0,0')
                for i in range(1, 3):
                    if missing and seq == 'new' and i == 1:
                        continue
                    z.writestr(f'{prep.ROOT}/sequences/{seq}/{i:07d}.jpg',
                               f'{i}' if repeated else f'{seq}-{i}')

    def test_split_hashes_and_no_overwrite(self):
        self.source_zip()
        prep.build(self.source, self.output)
        with ZipFile(self.output) as result:
            self.assertEqual(len(result.namelist()), 3)
            self.assertFalse(any('old' in f for f in result.namelist()))
            self.assertEqual({info.create_system for info in result.infolist()}, {0})
        self.assertIn(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                      self.output.with_suffix('.json').read_text())
        with self.assertRaises(FileExistsError):
            prep.build(self.source, self.output)

    def test_reject_shared_content(self):
        self.source_zip(repeated=True)
        with self.assertRaisesRegex(ValueError, 'also present'):
            prep.build(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_reject_holes(self):
        self.source_zip(missing=True)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            prep.build(self.source, self.output)

    def test_reject_wrong_archive(self):
        self.source_zip()
        with self.assertRaisesRegex(ValueError, 'Incorrect archive'):
            prep.verify(self.source)

    def test_only_scored_vehicle_classes(self):
        rows = [f'1,1,0,0,1,1,1,{k},0,0' for k in range(12)]
        rows.append('1,1,0,0,1,1,0,4,0,0')
        self.assertEqual(prep.annotation_count('\n'.join(rows).encode(), 1), 4)


class HoldoutComparisonTests(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(subset_sha256='reference', sequences={}, source_sha256=prep.SHA256,
                             shared_frame_hashes=0)
        baseline = dict(archive_sha256='reference', imgsz=640, weights_sha256=WEIGHTS,
                        confidence=.1, nms_iou=.7, profile=dict(gmc_method='sparseOptFlow',
                        tracker_type='botsort', new_track_thresh=.3),
                        variants=dict(strict=dict(with_reid=False, floor=.3)), sequences={})
        for name, frames in prep.HELD_OUT.items():
            self.manifest['sequences'][name] = dict(vehicle_boxes=frames)
            baseline['sequences'][name] = dict(strict=dict(
                frames=frames, gt_boxes=frames, gt_ids=1, IDF1=.5, HOTA=.25, IDSW=2, Frag=3,
                DetA=.4, AssA=.3, CLR_FP=4, CLR_FN=5, longest_miss_frames=6, longest_gap=None))
        self.reports = {640: baseline, 960: copy.deepcopy(baseline)}
        self.reports[960]['imgsz'] = 960

    def test_equal_weights_for_different_sequence_lengths(self):
        row = next(iter(self.reports[960]['sequences'].values()))
        row['strict']['IDF1'] = .9
        summary = summarize(self.manifest, self.reports)
        self.assertAlmostEqual(summary['delta_percentage_points']['IDF1'], 10)
        self.assertEqual(summary['totals']['960']['frames'], 1923)

    def test_ground_truth_counts_must_match_manifest(self):
        next(iter(self.reports[960]['sequences'].values()))['strict']['gt_boxes'] = 0
        with self.assertRaisesRegex(ValueError, 'Ground truth mismatch'):
            summarize(self.manifest, self.reports)

    def test_reject_confounding(self):
        self.reports[960]['weights_sha256'] = 'new-weights'
        with self.assertRaisesRegex(ValueError, 'Confounded'):
            summarize(self.manifest, self.reports)

    def test_sensitivity_does_not_change_primary_split(self):
        report = summarize(self.manifest, self.reports)
        audit = {'sequences': {n: {'matching_det_prefix': int(n.startswith('uav0000117')),
                                   'identical_det_files': 0} for n in prep.HELD_OUT}}
        self.assertEqual(len(sensitivity(report, audit)['included']), 3)
        self.assertEqual(len(report['sequences']['640']), 4)

    def test_thumbnail_distance_is_in_grayscale_levels(self):
        from scripts.holdout_overlap import nearest
        result = nearest({'a': [0, 255], 'b': [20, 20]}, {'c': [20, 18], 'd': [0, 0]})
        self.assertEqual(result, dict(frame='b', reference='c', grayscale_mae=1.0))
