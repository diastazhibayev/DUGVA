import unittest
import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from dataset_generator.alignment import align
from dataset_generator.live_sync import LivePairer
from dataset_generator.timing import audit_timing


def pose(t, x=None, reset=0, frame=1):
    return dict(type='ODOMETRY',source_timestamp_s=t,received_monotonic_s=10+t,
                message=dict(x=t if x is None else x,y=0,z=-30,q=[1,0,0,0],
                             frame_id=frame,reset_counter=reset))


def image(t, i=0, received=10):
    return dict(frame_id=i,filename=f'frames/{i:06d}.png',capture_sim_s=t,received_monotonic_s=received)


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.now=10.; self.rows=[]
        self.sync=LivePairer(self.rows.append,clock=lambda:self.now)

    def test_nonfinite_limits_cannot_disable_synchronization_bounds(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                LivePairer(self.rows.append,max_gap_s=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                LivePairer(self.rows.append,max_wait_s=value)

    def test_waits_for_sample_bracket_and_interpolates_motion(self):
        self.sync.pose(pose(1.,x=10)); self.sync.frame(image(1.005))
        self.assertFalse(self.rows)
        self.now+=.02; self.sync.pose(pose(1.01,x=12))
        row=self.rows[0]
        self.assertTrue(row['valid']); self.assertAlmostEqual(row['north_m'],11)
        self.assertAlmostEqual(row['nearest_sample_delta_s'],.005)
        self.assertAlmostEqual(row['pairing_wait_wall_s'],.02)
        self.assertEqual(row['pose_time_source'],'ODOMETRY.timestamp_sample')

    def test_telemetry_first_and_exact_timestamp_zero(self):
        self.sync.pose(pose(0)); self.sync.frame(image(0))
        self.assertTrue(self.rows[0]['valid'])
        self.assertEqual(self.rows[0]['position_gap_s'],0)

    def test_microsecond_float_roundoff_at_latest_endpoint(self):
        self.sync.pose(pose(27300000*1e-6))
        self.sync.frame(image(27.3))
        self.assertTrue(self.rows[0]['valid'])
        self.assertEqual(self.rows[0]['position_gap_s'],0)

    def test_startup_resets_before_capture_are_not_capture_failures(self):
        self.sync.pose(pose(0,reset=0)); self.sync.pose(pose(1,reset=15))
        self.sync.frame(image(1))
        self.assertTrue(self.rows[0]['valid'])
        self.assertTrue(align([image(1.005)],[pose(0),pose(1,reset=15),pose(1.01,reset=15)],.04)[0]['valid'])

    def test_missing_and_late_streams_never_produce_stale_coordinates(self):
        self.sync.frame(image(1))
        self.now+=.51; self.sync.poll()
        self.assertFalse(self.rows[0]['valid'])
        self.assertNotIn('north_m',self.rows[0])
        self.sync.pose(pose(1)); self.assertEqual(len(self.rows),1)

    def test_long_gap_and_extrapolation_are_rejected(self):
        self.sync.pose(pose(0)); self.sync.pose(pose(.1)); self.sync.frame(image(.05))
        self.assertFalse(self.rows[0]['valid'])
        self.sync.frame(image(.2,i=1)); self.sync.poll(closing=True)
        self.assertFalse(self.rows[1]['valid'])

    def test_estimator_reset_invalidates_subsequent_frames(self):
        self.sync.pose(pose(1)); self.sync.frame(image(1.005))
        self.sync.pose(pose(1.01,reset=1))
        self.assertFalse(self.rows[0]['valid'])
        self.assertIn('reset',self.rows[0]['reason'])

    def test_clock_reset_and_duplicate_sample_are_fatal(self):
        for t in (0,1):
            with self.subTest(t=t):
                rows=[]; sync=LivePairer(rows.append,clock=lambda:10)
                sync.pose(pose(1)); sync.pose(pose(t)); sync.frame(image(1))
                self.assertFalse(rows[0]['valid'])

    def test_wrong_coordinate_frame_cannot_fallback_to_legacy(self):
        raw=[pose(1,frame=20),dict(type='LOCAL_POSITION_NED',source_timestamp_s=1,
                                  message=dict(x=100,y=100,z=100))]
        row=align([image(1)],raw,.04)[0]
        self.assertFalse(row['valid']); self.assertIn('LOCAL_NED',row['reason'])

    def test_sample_timestamp_wins_over_legacy_publication_timestamp(self):
        raw=[pose(1,x=2),pose(1.01,x=4),
             dict(type='LOCAL_POSITION_NED',source_timestamp_s=1.005,message=dict(x=999,y=0,z=0)),
             dict(type='ATTITUDE_QUATERNION',source_timestamp_s=1.005,message=dict(q1=1,q2=0,q3=0,q4=0))]
        row=align([image(1.005)],raw,.04)[0]
        self.assertTrue(row['valid']); self.assertAlmostEqual(row['north_m'],3)

    def test_nan_and_invalid_quaternion_do_not_reach_geolocation(self):
        for field,value in [('x',float('nan')),('q',[0,0,0,0])]:
            sample=pose(1); sample['message'][field]=value
            self.assertFalse(align([image(1)],[sample],.04)[0]['valid'])


class TimingAuditTests(unittest.TestCase):
    def fixture(self, folder, crc=123, scene_ns=1000000000, pose_error=0):
        frame=dict(image(1,received=10.02),width=640,height=360,pixel_crc32=crc)
        with (folder/'frame_index.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(frame)); writer.writeheader(); writer.writerow(frame)
        raw=[pose(1)]
        paired=align([frame],raw,.04)[0]
        paired.update(pairing_wait_wall_s=.001,nearest_sample_delta_s=0,latest_endpoint_arrival_delta_wall_s=-.01)
        paired['north_m']+=pose_error
        for name,rows in [('telemetry_raw',raw),('synchronized_frames',[paired]),
                         ('camera_timing',[dict(scene_sim_ns=scene_ns,pixel_crc32=123,width=640,height=360,
                             render_begin_monotonic_s=10,render_end_monotonic_s=10.01,probe_end_monotonic_s=10.011)])]:
            (folder/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (folder/'manifest.json').write_text(json.dumps(dict(max_gap_s=.04,max_pair_wait_wall_s=.5)))
        (folder/'world.sdf').write_text('<sdf><world><physics><max_step_size>0.004</max_step_size></physics></world></sdf>')

    def test_independent_evidence_rejects_wrong_pixels_time_and_pose(self):
        measured={'logs':[], 'selected_estimator_instances':[],
                  'output_sample_age_s':{name:dict(count=1,min=0,max=.004) for name in
                      ('vehicle_attitude','vehicle_local_position','vehicle_odometry')}}
        for options in ({},{'crc':456},{'scene_ns':1004000000},{'pose_error':.1},{'pose_error':float('nan')}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp); self.fixture(folder,**options)
                with patch('dataset_generator.timing.estimator_latency',return_value=measured):
                    report=audit_timing(folder)
                self.assertEqual(report['valid'],not bool(options))


if __name__=='__main__': unittest.main()
