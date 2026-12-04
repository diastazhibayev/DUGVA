import csv
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset_generator.__main__ import main
from dataset_generator.prepare_framework import camera_sample
from dataset_generator.scene import calibration, camera_rotation
from uav_monitoring.geolocation import FlatGroundGeolocator


class FrameworkRangeBenchmarkTests(unittest.TestCase):
    def test_score_cli_reports_signed_range_on_the_same_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / 'capture'
            prepared = Path(directory) / 'prepared'
            prepared.mkdir()
            (dataset / 'assets').mkdir(parents=True)
            cal = calibration({'width': 640, 'height': 480}, 90, 0)
            (dataset / 'calibration.json').write_text(json.dumps(cal))
            (dataset / 'manifest.json').write_text(json.dumps({'max_gap_s': 0.04}))
            (dataset / 'assets/car.dae').write_text(
                '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">'
                '<source id="positions"><float_array>'
                '-.5 -.5 0  -.5 .5 0  .5 -.5 0  .5 .5 0'
                '</float_array></source></COLLADA>'
            )

            times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
            poses = [
                {'name': 'camera/sensor', 'position': [0, 0, 4],
                 'quaternion': [math.sqrt(0.5), 0, math.sqrt(0.5), 0]},
                {'name': 'car_01', 'position': [0, 3, 0], 'quaternion': [1, 0, 0, 0]},
            ]
            with (dataset / 'ground_truth.jsonl').open('w') as handle:
                for timestamp in times:
                    handle.write(json.dumps({'timestamp': 10 + timestamp, 'poses': poses}) + '\n')
            with (prepared / 'frame_mapping.jsonl').open('w') as handle:
                for frame_id, timestamp in enumerate(times):
                    handle.write(json.dumps({'frame_id': frame_id, 'capture_sim_s': 10 + timestamp,
                                             'video_timestamp_s': timestamp}) + '\n')
            samples = [camera_sample(t, np.array([0., 0., 5.]), camera_rotation(90, 0),
                                     cal['origin']).as_dict() for t in times[:-1]]
            with (prepared / 'telemetry.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=samples[0].keys())
                writer.writeheader()
                writer.writerows(samples)

            lat, lon = FlatGroundGeolocator._offset_wgs84(
                cal['origin']['latitude'], cal['origin']['longitude'], 3, 0)
            detection = {'class': 'car', 'bbox': {'x1': 40, 'x2': 120, 'y1': 200, 'y2': 280},
                         'latitude': lat, 'longitude': lon, 'tracking_id': 7}
            predictions = Path(directory) / 'targets.jsonl'
            targets_by_frame = [
                [dict(detection, slant_range_m=7)],
                [dict(detection, slant_range_m=4, geolocation_pixel={'u': 80, 'v': 280})],
                [detection],  # Saved predictions from before range was exported.
                [],
                [detection],
                [],
                [dict(detection, tracking_id=500)],
                [],
            ]
            with predictions.open('w') as handle:
                for frame_id, timestamp in enumerate(times):
                    status = 'interpolated' if frame_id < len(times) - 1 else 'unavailable'
                    handle.write(json.dumps({'frame_id': frame_id, 'timestamp': timestamp,
                                             'synchronization': {'status': status},
                                             'targets': targets_by_frame[frame_id]}) + '\n')

            report_file = Path(directory) / 'reports' / 'evaluation.json'
            argv = ['dataset_generator', 'score', '--dataset', str(dataset), '--prepared', str(prepared),
                    '--predictions', str(predictions), '--output', str(report_file)]
            with patch('sys.argv', argv), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(), 0)
            report = json.loads(report_file.read_text())
            mode = 'detector_pixel_px4_pose'
            ranges = report['slant_range']
            final = ranges['aggregate'][mode]
            self.assertEqual(json.loads(stdout.getvalue()), final)
            self.assertAlmostEqual(final['rmse_m'], math.sqrt(2.5))
            self.assertAlmostEqual(final['bias_m'], 0.5)
            self.assertAlmostEqual(final['p90_absolute_error_m'], 1.9)
            self.assertEqual(final['coverage'], 0.25)
            self.assertEqual(final, ranges['per_target']['car_01'][mode])
            self.assertAlmostEqual(report['aggregate'][mode]['rmse_m'], 0, places=7)
            self.assertEqual(report['aggregate'][mode]['valid_count'], 5)
            self.assertEqual(report['unavailable_telemetry_frames'], 1)
            oracle = ranges['aggregate']['oracle_pixel_oracle_pose']
            self.assertAlmostEqual(oracle['rmse_m'], 0)
            self.assertEqual(oracle['valid_count'], len(times))
            self.assertTrue(all(v['valid_count'] == 2 for v in ranges['paired_aggregate'].values()))

            observations = [f['targets']['car_01']['slant_range'] for f in report['samples']]
            self.assertEqual(observations[0]['reference_m'], 5)
            self.assertEqual(observations[0]['modes'][mode]['error_m'], 2)
            self.assertEqual(observations[1]['modes'][mode]['error_m'], -1)
            self.assertAlmostEqual(observations[0]['modes']['oracle_pixel_px4_pose']['estimate_m'], 6.25)
            self.assertAlmostEqual(observations[1]['modes']['detector_pixel_oracle_pose']['estimate_m'],
                                   math.sqrt(25.25))
            self.assertNotIn(mode, observations[2]['modes'])
            self.assertNotIn('oracle_pixel_px4_pose', observations[-1]['modes'])

            tracks = report['car_tracking']
            self.assertEqual(tracks['unique_ids'], 2)
            self.assertEqual(tracks['max_active_ids_per_frame'], 1)
            self.assertEqual(tracks['max_new_ids_per_frame'], 1)
            self.assertEqual(report['id_changes_between_unambiguous_matches']['car_01'], 1)
            gaps = tracks['gaps_between_unambiguous_matches']['car_01']
            self.assertEqual([(g['missing_frames'], g['same_id']) for g in gaps], [(1, True), (1, False)])
            self.assertAlmostEqual(gaps[1]['elapsed_s'], 0.2)
