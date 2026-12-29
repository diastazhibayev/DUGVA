"""Small independent sequence replays. No flight captures or model weights required."""
import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts import blender_benchmark as bench
from scripts import blender_sweep_score as sweep
from uav_monitoring.config import PipelineConfig
from uav_monitoring.models import BoundingBox, TrackedDetection
from uav_monitoring.telemetry import TelemetrySample


ORIGIN = dict(latitude=47., longitude=8.)
BOXES = dict(car_01=[10, 10, 20, 20], car_02=[40, 10, 50, 20])
requires_tracking = unittest.skipUnless(find_spec('trackeval'), 'requires evaluation extra')


class TestTracker:
    __test__ = False

    def track(self, frame):
        score = .8 + int(frame[0, 0, 0])/2000
        self.detector_boxes = [dict(bbox=BOXES['car_01'], category='car', confidence=score)]
        return [TrackedDetection(1, 3, 'car', score, BoundingBox(*BOXES['car_01'])),
                TrackedDetection(2, 3, 'car', .2, BoundingBox(*BOXES['car_02']))], frame


class SweepTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.condition = dict(id='test_1', scenario='04')
        self.folder = self.root/self.condition['id']
        self.plan = dict(first_frame=30, frames=3, fps=10, width=64, height=36, runs=[self.condition])
        self.meta = dict(condition=self.condition, origin=ORIGIN, K=[[30, 0, 32], [0, 30, 18], [0, 0, 1]],
                         first_frame=30, frames=3, fps=10)
        self.samples = [TelemetrySample(i/10, **ORIGIN, altitude=35+i, roll=0., pitch=0., yaw=0.)
                        for i in range(3)]
        self.hashes = ['hash0', 'hash1', 'hash2']
        self.poses, self.labels, self.records = [], [], []
        for i, sample in enumerate(self.samples):
            timing = dict(frame_id=i, source_frame_id=i+30, capture_sim_s=26+i/10)
            self.poses.append(dict(**timing, cars=dict(car_01=[[.3, .4, 0.], [], 0.])))
            self.labels.append(dict(**timing, boxes=dict(car_01=BOXES['car_01']),
                                    rgb_sha256=self.hashes[i], projection_max_px=.001,
                                    instances=dict(car_01=dict(visible_pixels=80))))
            pred = dict(bbox=BOXES['car_01'], category='car', confidence=.8)
            car = {'class': 'car', 'tracking_id': 9, 'bbox': dict(x1=10, y1=10, x2=20, y2=20)}
            self.records.append(dict(frame_id=i, uav=sample.as_dict(), timestamp=i/10, targets=[car | ORIGIN],
                                     detector_boxes=[pred], synchronization=dict(status='interpolated')))

    def evaluate(self):
        return sweep.evaluate(self.records, self.poses, self.labels, self.hashes, self.samples, self.plan, self.meta)

    def prepare_inputs(self):
        folder = self.folder
        (folder/'frames').mkdir(parents=True)
        images = np.random.default_rng(707).integers(256, size=(3, 36, 64, 3), dtype=np.uint8)
        for i, image in enumerate(images):
            file = folder/'frames'/f'{i:06d}.png'
            self.assertTrue(cv2.imwrite(str(file), image))
            self.labels[i]['rgb_sha256'] = sweep.digest(file)
        with (folder/'telemetry.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.samples[0].as_dict())
            writer.writeheader()
            writer.writerows(s.as_dict() for s in self.samples)
        for name, rows in [('truth', self.labels), ('poses', self.poses)]:
            (folder/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        hashes = dict(telemetry_sha256=sweep.digest(folder/'telemetry.csv'),
                      poses_sha256=sweep.digest(folder/'poses.jsonl'))
        sweep.write_json(folder/'input.json', self.meta | hashes)
        sweep.write_json(folder/'render_config.json', dict(
            condition=self.condition, input_sha256=sweep.digest(folder/'input.json'), **hashes,
            resolution=[64, 36], K=self.meta['K'], fps=10, plan_sha256=sweep.digest(sweep.PLAN)))

    @patch.object(bench, 'N', 3)
    def test_direct_png_replay_equals_lossless_video_pipeline(self):
        self.prepare_inputs()
        folder = self.folder
        meta, camera, paths, samples = sweep.replay_inputs(folder, self.condition, self.plan)
        video = folder/'input.avi'
        expected = bench.lossless(folder/'frames', video, (64, 36))
        actual = sweep.predict_png(paths, folder/'direct.jsonl', camera, samples, TestTracker())
        self.assertEqual(actual, expected)
        sweep.write_json(folder/'camera.json', dict(width=64, height=36, K=meta['K']))
        config = PipelineConfig(video_path=video, telemetry_path=folder/'telemetry.csv',
                                camera_calibration_path=folder/'camera.json', strict=True, record_detector=True,
                                output_jsonl=folder/'ffv1.jsonl')
        sweep.VideoPipeline(config, tracker=TestTracker()).run().require_complete()
        records = sweep.read_jsonl(config.output_jsonl)
        for row in records:
            row.pop('processing_fps')
        self.assertEqual(sweep.read_jsonl(folder/'direct.jsonl'), records)

    @requires_tracking
    def test_one_car_signed_errors_detection_extras_and_noncanonical_id(self):
        self.records[0]['detector_boxes'][0]['bbox'] = [14, 10, 24, 20]  # IoU .43
        for category in ['van', 'van', 'bus']:
            self.records[0]['detector_boxes'].append(dict(category=category))
        self.records[2]['targets'][0]['tracking_id'] = 10
        report = self.evaluate()
        self.assertEqual(report['detection'], dict(tp=2, fp=1, fn=1, precision=2/3, recall=2/3,
                         other_vehicle_predictions=3, other_by_class={'van': 2, 'bus': 1}))
        self.assertEqual(report['tracking']['IDSW'], 1)
        self.assertEqual(report['opportunities'], 3)
        self.assertEqual(report['errors'], [[0, 'car_01', -.3, -.4], [1, 'car_01', -.3, -.4]])
        self.assertEqual(report['geo']['p95_m'], .5)
        self.assertEqual(report['geo']['mean_en_m'], [-.3, -.4])
        self.assertEqual(report['geo']['within_2_m'], 2)
        self.assertEqual(report['by_car']['car_01']['usable'], 2)

    def add_second_car(self):
        self.condition['scenario'] = '06'
        for label, pose in zip(self.labels, self.poses, strict=True):
            label['boxes']['car_02'] = BOXES['car_02']
            label['instances']['car_02'] = dict(visible_pixels=70)
            pose['cars']['car_02'] = [[1., 0., 0.], [], 0.]

    @requires_tracking
    @patch.object(bench, 'N', 3)
    def test_two_car_scores_reproduce_flight_707_rules(self):
        self.add_second_car()
        refs = []
        for pose, row in zip(self.poses, self.records, strict=True):
            row['detector_boxes'].append(dict(bbox=BOXES['car_02'], confidence=.75, category='car'))
            row['targets'].append({'class': 'car', 'tracking_id': 2, **ORIGIN,
                                   'bbox': dict(x1=40, y1=10, x2=50, y2=20)})
            refs.append(dict(frame_id=pose['frame_id'], capture_sim_s=pose['capture_sim_s'], px4=row['uav'],
                             targets={k: dict(ground_en_m=v[0][:2]) for k, v in pose['cars'].items()}))
        self.records[1]['targets'].pop()
        previous = bench.evaluate(self.records, refs, self.labels, self.plan, ORIGIN)
        current = self.evaluate()
        for key, value in previous.items():
            if isinstance(value, dict):
                self.assertEqual(value, {k: current[key][k] for k in value})
            else:
                self.assertEqual(value, current[key])
        self.assertEqual(current['by_car']['car_02']['usable'], 2)
        self.assertEqual(current['by_car']['car_02']['geo']['rmse_m'], 1.)

    @requires_tracking
    def test_two_cars_with_misses_and_tied_identity(self):
        self.add_second_car()
        self.records[1]['targets'][0]['tracking_id'] = 11
        self.records[2]['targets'] = []
        report = self.evaluate()
        self.assertEqual(report['opportunities'], 6)
        self.assertEqual(report['detection']['fn'], 3)
        self.assertEqual(report['tracking']['CLR_FN'], 4)
        self.assertEqual(report['stages']['canonical_ids'], {})
        self.assertEqual(report['errors'], [])
        self.assertIsNone(report['geo']['p95_m'])
        self.assertIsNone(report['by_car']['car_02']['geo']['rmse_m'])

    def test_invalid_frame_raw_predictions_or_ground_truth_fail_closed(self):
        for target, key, change in [
            (self.records[0], 'targets', self.records[0]['targets']*2),
            (self.records[0], 'uav', self.samples[1].as_dict()),
            (self.poses[0], 'source_frame_id', 39),
            (self.poses[0], 'cars', dict(car_01=[[float('nan'), 0, 0], [], 0])),
            (self.labels[0], 'boxes', dict(car_01=[10, 10, 65, 30])),
            (self.labels[0], 'instances', dict(car_01=dict(visible_pixels=0))),
            (self.labels[0], 'rgb_sha256', 'stale'),
            (self.labels[0], 'capture_sim_s', 26.01),
        ]:
            with self.subTest(key=key), patch.dict(target, {key: change}), self.assertRaises(ValueError):
                self.evaluate()
        self.labels.pop()
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_rejects_changed_px4_or_missing_png(self):
        self.prepare_inputs()
        path = self.folder/'frames'/'000001.png'
        path.rename(path.with_name('000003.png'))
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            sweep.replay_inputs(self.folder, self.condition, self.plan)
        (self.folder/'telemetry.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'telemetry'):
            sweep.replay_inputs(self.folder, self.condition, self.plan)

    @requires_tracking
    @patch.object(sweep, 'begin_sequence', return_value=TestTracker())
    def test_watch_only_opens_truth_after_complete_inference_and_rejects_stale_reports(self, start):
        self.prepare_inputs()
        read = sweep.read_jsonl
        def checked_read(path):
            if path.name in ('poses.jsonl', 'truth.jsonl'):
                predictions, = self.folder.glob('*/targets.jsonl')
                self.assertEqual(len(read(predictions)), 3)
            return read(path)

        with patch.object(sweep, 'read_jsonl', side_effect=checked_read):
            sweep.watch(self.root, self.plan)
        report = sweep.load(self.folder/'report.json')
        self.assertEqual(report['predictions_sha256'], sweep.digest(self.folder/'targets.jsonl'))
        self.assertEqual(report['usable'], 3)
        sweep.watch(self.root, self.plan)
        start.assert_called_once()
        (self.folder/'targets.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            sweep.watch(self.root, self.plan)

    def test_watch_processes_ready_order_and_passes_model_between_sequences(self):
        runs = [dict(id=key) for key in ('later', 'first')]
        for i, row in enumerate(runs):
            folder = self.root/row['id']
            folder.mkdir()
            marker = folder/'truth.jsonl'
            marker.touch()
            os.utime(marker, (100-i, 100-i))
        with patch.object(sweep, 'run') as run:
            sweep.watch(self.root, dict(runs=runs))
        first, second = run.call_args_list
        self.assertEqual(first.args[1], runs[1])
        self.assertIsNone(first.args[3])
        self.assertEqual(second.args[1], runs[0])
        self.assertIs(second.args[3], run.return_value)
