"""Scoring and pairing checks that do not need the detector weights or flight capture."""
import hashlib
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts import blender_benchmark as bench


class BlenderBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.cal = dict(width=640, height=360)
        self.ref = dict(frame_id=0, capture_sim_s=26., px4={'timestamp': 0.},
                        targets={car: dict(ground_en_m=[.3, .4]) for car in bench.CARS})
        self.boxes = dict(car_01=[10, 10, 20, 20], car_02=[60, 60, 70, 70])
        self.label = dict(frame_id=0, capture_sim_s=26., boxes=self.boxes)
        self.origin = dict(latitude=47., longitude=8.)

    def test_intrinsics_scale_focal_length_and_principal_point(self):
        cal = dict(self.cal, hfov_deg=100, K=[[270, 0, 320], [0, 270, 180], [0, 0, 1]])
        with patch.object(bench, 'load', return_value=cal):
            self.assertEqual(bench.camera('legacy_360')['K'], cal['K'])
            self.assertEqual(bench.camera('new_1080'), dict(
                width=1920, height=1080, K=[[810, 0, 960], [0, 810, 540], [0, 0, 1]]))

    def test_truth_requires_the_same_exposure_and_both_cars(self):
        self.assertEqual(bench.check_truth(self.label, self.ref, self.cal), self.boxes)
        for change in [dict(frame_id=1), dict(capture_sim_s=26.01), dict(boxes={}),
                       dict(boxes=self.boxes | dict(car_01=[0, 0, 1, float('nan')])),
                       dict(boxes=self.boxes | dict(car_02=[0, 0, 10, 361]))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.check_truth(self.label | change, self.ref, self.cal)

    @patch.object(bench, 'N', 3)
    def test_lossless_decoded_pixels_and_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = np.random.default_rng(707).integers(256, size=(3, 36, 64, 3), dtype=np.uint8)
            for i, img in enumerate(images):
                self.assertTrue(cv2.imwrite(str(root/f'{i:06d}.png'), img))
            result, hashes = bench.lossless(root, root/'video.avi', (64, 36))
            self.assertEqual(result, hashlib.sha256(images).hexdigest())
            self.assertEqual(hashes, [bench.digest(path) for path in sorted(root.glob('*.png'))])
            (root/'000001.png').rename(root/'000003.png')
            with self.assertRaisesRegex(ValueError, 'consecutive'):
                bench.lossless(root, root/'video.avi', (64, 36))

    def test_rejects_mislabelled_render_and_stale_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal = dict(self.cal, K=[[270, 0, 320], [0, 270, 180], [0, 0, 1]])
            (root/'truth.jsonl').touch()
            bench.write_json(root/'render_config.json',
                             dict(scene='old', fps=10, resolution=[640, 360], K=cal['K'],
                                  source='transfer_707/06/attempt_001', seed=707))
            labels = [self.label | dict(rgb_sha256='a', projection_max_px=.001,
                                        instances={k: dict(visible_pixels=10) for k in bench.CARS})]
            bench.verify_render(root, 'legacy_360', cal, labels, ['a'])
            with self.assertRaisesRegex(ValueError, 'scene'):
                bench.verify_render(root, 'new_360', cal, labels, ['a'])
            with self.assertRaisesRegex(ValueError, 'PNG'):
                bench.verify_render(root, 'legacy_360', cal, labels, ['b'])
            labels[0]['instances']['car_02']['visible_pixels'] = 0
            with self.assertRaisesRegex(ValueError, 'invisible'):
                bench.verify_render(root, 'legacy_360', cal, labels, ['a'])

    @unittest.skipUnless(find_spec('trackeval'), 'requires evaluation extra')
    @patch.object(bench, 'N', 1)
    def test_stage_denominators_are_not_interchangeable(self):
        # A .43 IoU detection passes the original .25 gate but fails detection at .50.
        pred = dict(bbox=[14, 10, 24, 20], category='car', confidence=.9)
        track = {'class': 'car', 'tracking_id': 8, 'bbox': dict(x1=10, y1=10, x2=20, y2=20)}
        row = dict(frame_id=0, timestamp=0., uav=self.ref['px4'], detector_boxes=[pred],
                   synchronization=dict(status='interpolated'), targets=[track | self.origin])
        report = bench.evaluate([row], [self.ref], [self.label], self.cal, self.origin)
        self.assertEqual(report['detection']['tp'], 0)
        self.assertEqual(report['detection']['fp'], 1)
        self.assertEqual(report['tracking']['CLR_TP'], 1)
        self.assertAlmostEqual(report['tracking']['IDF1'], 2/3)
        self.assertEqual(report['geo']['expected'], 2)
        self.assertEqual(report['geo']['rmse_m'], .5)
        self.assertEqual(bench.residuals(report), {(0, 'car_01'): (-.3, -.4)})
        report['errors'] *= 2
        with self.assertRaisesRegex(ValueError, 'residual'):
            bench.residuals(report)
        row['targets'] = []
        empty = bench.evaluate([row], [self.ref], [self.label], self.cal, self.origin)
        self.assertEqual(empty['usable'], 0)
        self.assertIsNone(empty['geo']['rmse_m'])
        self.assertEqual(empty['geo']['within_1_m'], 0)

    def test_rejects_unsynchronized_or_different_telemetry(self):
        row = dict(frame_id=0, timestamp=0., uav=self.ref['px4'], synchronization=dict(status='interpolated'))
        for change in (dict(uav={}), dict(timestamp=.01), dict(synchronization=dict(status='missing'))):
            with self.assertRaisesRegex(ValueError, 'PX4'):
                bench.evaluate([row | change], [self.ref], [self.label], self.cal, self.origin)

    @patch.object(bench, 'N', 2)
    def test_compare_by_frame_and_car_excludes_new_and_lost_pairs(self):
        points = dict(a={(0, 'car_01'): (3, 4), (1, 'car_01'): (10, 0)},
                      b={(0, 'car_01'): (0, 2), (1, 'car_02'): (0, 5)}, c={})
        pair = bench.contrast(points, 'a', 'b')
        self.assertEqual((pair['gained'], pair['lost'], pair['missed_by_both']), (1, 1, 1))
        self.assertEqual(pair['common']['count'], 1)
        self.assertEqual(pair['delta_common_rmse_m'], -3.)
        self.assertIsNone(bench.contrast(points, 'a', 'c')['delta_common_rmse_m'])
        self.assertEqual(bench.common_positions(points, points)['count'], 0)

    def test_variants_have_distinct_outputs_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, metrics = Path(tmp), Path(tmp)/'metrics'
            variant = 'legacy_360'
            (root/variant).mkdir()
            with self.assertRaises(FileNotFoundError):
                bench.run(root, metrics, variant)
            self.assertFalse(metrics.exists())
            (root/variant/'truth.jsonl').touch()
            (metrics/variant).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                bench.run(root, metrics, variant)

    @patch.object(bench, 'N', 1)
    def test_summary_separates_gazebo_from_the_factorial_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, metrics = Path(tmp), Path(tmp)/'metrics'
            archive = root/'archive.json'
            targets = dict(car_01=dict(accepted=True, errors_en_m=dict(botsort_px4=[0., 1.])))
            bench.write_json(archive, dict(frames=[dict(frame_id=0, targets=targets)]))
            with patch.object(bench, 'ARCHIVE', archive), patch.object(bench, 'camera', return_value=self.cal):
                for v in bench.VARIANTS:
                    directory = metrics/v
                    directory.mkdir(parents=True)
                    (directory/'targets.jsonl').touch()
                    is_control = v == 'old_360'
                    errors = [[0, 'car_01' if is_control else 'car_02', 0., 1.]]
                    report = dict(variant=v, profile={}, camera=self.cal, usable=1, errors=errors,
                                  stages=dict(stages=dict(end_to_end=dict(count=1))),
                                  archive_sha256=bench.digest(archive),
                                  predictions_sha256=bench.digest(directory/'targets.jsonl'),
                                  geo=bench.error_metrics(np.array([[0., 1.]]), 2))
                    if not is_control:
                        (root/v).mkdir()
                        (root/v/'truth.jsonl').touch()
                        report['truth_sha256'] = bench.digest(root/v/'truth.jsonl')
                    bench.write_json(directory/'report.json', report)
                bench.compare(root, metrics)
                result = bench.load(metrics/'comparison.json')
                self.assertTrue(result['control_reproduced'])
                self.assertEqual(result['variants']['new_1080']['within_2_m_fraction_all'], .5)
                self.assertEqual(result['variants']['new_1080']['missing'], 1)
                self.assertEqual(result['common_blender']['count'], 1)
                self.assertEqual(result['common_all']['count'], 0)
                self.assertEqual(len(result['contrasts']), 10)
                (root/'legacy_360'/'truth.jsonl').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'stale'):
                    bench.compare(root, metrics)
