import math
import json
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from dataset_generator.prepare_framework import camera_sample, check_frame_times, prepare
from dataset_generator.evaluate import ground_intersection
from dataset_generator.geolocation_experiment import estimated_pose
from dataset_generator.scene import calibration
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import euler_quaternion
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


class FrameworkPreparationTests(unittest.TestCase):
    def test_effective_camera_pose_matches_independent_ray_intersection(self):
        # Covers lever arm, nonzero position, body attitude and oblique mount.
        for tilt in (0, 20, 25):
            cal = calibration({'width': 640, 'height': 360}, 100, tilt)
            K = cal['K']
            geo = FlatGroundGeolocator(CameraModel(640, 360, K[0][0], K[1][1], 320, 180))
            q = euler_quaternion(8, -5, 37)
            row = dict(timestamp=1, north_m=4, east_m=9, down_m=-40,
                       **dict(zip(('qw','qx','qy','qz'), q)))
            position, rotation = estimated_pose(row, cal)
            sample = camera_sample(0, position, rotation, cal['origin'])
            for u, v in ((320, 180), (30, 40), (600, 310)):
                result = geo.locate(u, v, sample)
                actual = position+np.array([result.east_m, result.north_m, -position[2]])
                np.testing.assert_allclose(actual, ground_intersection(u,v,position,rotation,K), atol=1e-9)
            self.assertNotEqual(sample.latitude, cal['origin']['latitude'])

    def test_cfr_export_rejects_dropped_reset_and_nonfinite_times(self):
        for times in ([10,10.1,10.3], [10,10.1,10], [10,math.nan,10.2]):
            with self.assertRaises(ValueError):
                check_frame_times([{'capture_sim_s': t} for t in times], 10)
        times, residual = check_frame_times([{'capture_sim_s':t} for t in (10,10.1,10.2)],10)
        self.assertLess(residual, 1e-12)

    def test_legacy_or_failed_timing_cannot_be_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); output = root/'prepared'
            (root/'manifest.json').write_text(json.dumps({'status':'complete'}))
            with self.assertRaisesRegex(ValueError, 'Legacy capture'):
                prepare(root, output)
            (root/'manifest.json').write_text(json.dumps({'status':'complete','timing_required':True}))
            with patch('dataset_generator.prepare_framework.validate',
                       return_value={'valid':False,'errors':['render checksum mismatch']}):
                with self.assertRaisesRegex(ValueError, 'render checksum mismatch'):
                    prepare(root, output)
            self.assertFalse(output.exists())

    def test_prepared_video_and_telemetry_reach_first_and_last_framework_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'frames').mkdir()
            cal = calibration({'width':64,'height':48},100,25)
            (root/'calibration.json').write_text(json.dumps(cal))
            (root/'manifest.json').write_text(json.dumps(
                {'status':'complete','timing_required':True,'profile':{'fps':10}}))
            frames = [{'frame_id':i,'filename':f'frames/{i}.png','capture_sim_s':10+i/10}
                      for i in range(3)]
            with (root/'frame_index.csv').open('w',newline='') as handle:
                writer = csv.DictWriter(handle,fieldnames=list(frames[0]))
                writer.writeheader(); writer.writerows(frames)
            source = cv2.VideoWriter(str(root/'video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
            if not source.isOpened():
                self.skipTest('MP4 encoder unavailable')
            for i in range(3):
                image = np.full((48,64,3),i*100,dtype=np.uint8)
                cv2.imwrite(str(root/f'frames/{i}.png'),image); source.write(image)
            source.release()
            rows = [dict(timestamp=10+i/10,north_m=4,east_m=9,down_m=-40,
                         qw=1,qx=0,qy=0,qz=0) for i in range(3)]
            with (root/'telemetry_aligned.csv').open('w',newline='') as handle:
                writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            output = root/'prepared'
            with patch('dataset_generator.prepare_framework.validate',return_value={'valid':True}):
                report = prepare(root,output)

            class EmptyTracker:
                def track(self,frame):
                    return [],frame

            records = []
            config = PipelineConfig(video_path=output/'video.avi',telemetry_path=output/'telemetry.csv',
                                    horizontal_fov_deg=report['horizontal_fov_deg'],
                                    vertical_fov_deg=report['vertical_fov_deg'])
            VideoPipeline(config,tracker=EmptyTracker()).run(on_frame=lambda r,j:records.append(r))
            self.assertEqual(len(records),3)
            self.assertEqual(records[0]['timestamp'],0)
            self.assertAlmostEqual(records[-1]['timestamp'],.2)
            self.assertTrue(all(r['synchronization']['status']=='interpolated' for r in records))
            self.assertNotEqual(records[0]['uav']['latitude'],cal['origin']['latitude'])
            # Reordering source PNGs while retaining MP4/time index must fail.
            from dataset_generator.prepare_framework import audit_preview
            cv2.imwrite(str(root/'frames/0.png'),np.full((48,64,3),255,dtype=np.uint8))
            self.assertFalse(audit_preview(root)['valid'])


if __name__ == '__main__':
    unittest.main()
