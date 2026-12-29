import unittest

from uav_monitoring.state import MonitoringState


class MonitoringStateTests(unittest.TestCase):
    def test_diagnostics_are_published_and_detached(self):
        state = MonitoringState()
        state.start()
        accuracy = {"mean_error_m": 2.0}
        state.update_frame(uav={}, targets=[], jpeg=None, frame_id=0,
                           video_timestamp=0, processing_fps=1,
                           synchronization={"status":"unavailable"}, accuracy=accuracy)
        accuracy["mean_error_m"] = 99
        self.assertEqual(state.snapshot()["accuracy"]["mean_error_m"], 2.0)
        self.assertEqual(state.snapshot()["synchronization"]["status"], "unavailable")
        state.start()
        self.assertEqual(state.snapshot()["accuracy"], {})

    def test_lifecycle_and_detached_snapshots(self):
        state = MonitoringState()
        state.start()
        uav = {"latitude": 30.0}
        targets = [{"tracking_id": 1}]
        state.update_frame(
            uav=uav,
            targets=targets,
            jpeg=b"jpeg",
            frame_id=3,
            video_timestamp=0.1,
            processing_fps=25.0,
        )
        uav["latitude"] = 99.0
        targets[0]["tracking_id"] = 9
        snapshot = state.snapshot()
        self.assertEqual(snapshot["status"], "running")
        self.assertEqual(snapshot["uav"]["latitude"], 30.0)
        self.assertEqual(snapshot["targets"][0]["tracking_id"], 1)
        self.assertEqual(snapshot["processed_frames"], 1)
        self.assertTrue(snapshot["has_video"])
        state.finish({"frames_processed": 1})
        self.assertEqual(state.snapshot()["status"], "finished")

    def test_update_requires_running_state(self):
        state = MonitoringState()
        with self.assertRaises(RuntimeError):
            state.update_frame(
                uav={}, targets=[], jpeg=None, frame_id=0,
                video_timestamp=0.0, processing_fps=1.0,
            )


if __name__ == "__main__":
    unittest.main()
