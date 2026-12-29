import importlib.util
import unittest


HAS_WEB_TEST_DEPS = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


@unittest.skipUnless(HAS_WEB_TEST_DEPS, "FastAPI test dependencies not installed")
class ApiTests(unittest.TestCase):
    def test_health_uav_targets_and_dashboard(self):
        from fastapi.testclient import TestClient

        from uav_monitoring.api import create_app
        from uav_monitoring.state import MonitoringState

        state = MonitoringState()
        state.start()
        state.update_frame(
            uav={"latitude": 30.0, "longitude": 70.0},
            targets=[{"tracking_id": 2, "class": "car"}],
            jpeg=b"jpeg",
            frame_id=1,
            video_timestamp=0.1,
            processing_fps=20.0,
        )
        with TestClient(create_app(state=state)) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "running")
            self.assertEqual(client.get("/uav").json()["latitude"], 30.0)
            self.assertEqual(client.get("/targets").json()[0]["tracking_id"], 2)
            self.assertIn("Development of an Al-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video", client.get("/").text)


if __name__ == "__main__":
    unittest.main()
