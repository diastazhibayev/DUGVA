"""Deterministic checks for camera loss, pose age and streaming output, without a physical camera."""
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from uav_monitoring.config import PipelineConfig
from uav_events.edge import CameraSource, Capture, StreamWriter, analyze, recording, snapshot_pose
from uav_events.engine import Incomplete


def image():
    return np.zeros((60, 80, 3), dtype=np.uint8)


def vision(fid, bgr):
    return [], [{"class_id":3, "class":"car", "tracking_id":1,
                 "bbox":dict(x1=30, x2=50, y1=20, y2=40), "confidence":.8}]


POSE = dict(timestamp=111., latitude=45., longitude=10., roll=0., pitch=0., yaw=0., altitude=30.)


class EdgeTests(unittest.TestCase):
    def test_camera_overwrite_and_failure(self):
        ended = threading.Event()

        class Device:
            def __init__(self):
                self.i = 0
            def read(self):
                self.i += 1
                return self.i <= 6, image()
            def release(self):
                ended.set()

        camera = CameraSource(Device())
        self.addCleanup(camera.close)
        sequence = iter(camera)
        pending = next(sequence)
        self.assertTrue(ended.wait(2))
        if pending.index != 5:
            pending = next(sequence)
        self.assertEqual(pending.index, 5)
        with self.assertRaises(Incomplete):
            next(sequence)

    def test_bad_clock_and_missing_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"current.json"
            for sample in [None, {"timestamp":111}, dict(POSE, timestamp=111.2),
                           dict(POSE, timestamp=109.), dict(POSE, altitude=-1),
                           dict(POSE, pitch=True), dict(POSE, longitude=181.)]:
                if sample is not None:
                    p.write_text(json.dumps(sample))
                pose, sync = snapshot_pose(p, 111.1, .2, .15, False)
                self.assertFalse(pose)
                self.assertEqual(sync["status"], "unavailable")
            p.write_text(json.dumps(POSE))
            pose, sync = snapshot_pose(p, 111.1, .2, .15, True)
            self.assertNotIn("longitude",pose)
            self.assertEqual(pose["timestamp"], .2)
            self.assertAlmostEqual(sync["age_s"], .1)
            self.assertEqual(sync["source_epoch_s"],111.)

    def test_position_not_reused_and_frame_loss_explicit(self):
        cfg = PipelineConfig(video_path=Path("."), horizontal_fov_deg=90, vertical_fov_deg=60)
        p = dict(POSE, timestamp=0.)
        frames = [Capture(2,0.,time.monotonic(),111.,image(),p,{"status":"held"}),
                  Capture(5,.3,time.monotonic(),111.3,image(),{},{"status":"unavailable"})]
        handle=io.StringIO()
        writer=StreamWriter("mock", handle)
        meta=analyze(frames, cfg, vision, writer, live=True)
        self.assertIsNone(writer.current)
        self.assertEqual(meta["stats"]["frames_skipped"], 4)
        self.assertEqual(meta["stats"]["unavailable_pose_frames"],1)
        self.assertEqual(meta["stats"]["peak_inflight"],1)
        a,b=map(json.loads,handle.getvalue().splitlines())
        self.assertEqual(a["targets"][0]["latitude"],45.)
        self.assertIsNone(b["targets"][0]["latitude"])
        self.assertEqual([a["source_frame"],b["source_frame"]],[2,5])
        self.assertEqual([a["frame_id"],b["frame_id"]],[0,1])

    def test_recorded_stream_limit_and_timing(self):
        cfg = PipelineConfig(video_path=Path("."))
        writer = StreamWriter("file", io.StringIO())
        source = recording([(i,i/10,image()) for i in range(6)])
        report = analyze(source,cfg,vision,writer,limit=3)
        self.assertEqual(report["stats"]["frames"],3)
        self.assertEqual(report["stats"]["observations"],3)
        self.assertEqual(report["stats"]["frames_skipped"],0)
        with self.assertRaises(Incomplete):
            next(recording([(0,None,image())]))

    def test_incomplete_stream_fails_closed(self):
        cfg=PipelineConfig(video_path=Path("."))
        with self.assertRaises(Incomplete):
            analyze([],cfg,vision,StreamWriter("file"))
        writer=StreamWriter("bad")
        frames=[(0,0.,image()),(1,.1,image()[:10])]
        with self.assertRaises(Incomplete):
            analyze(recording(frames),cfg,vision,writer)
        self.assertEqual(writer.meta()["status"],"incomplete")
