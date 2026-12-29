"""Offline replay checks. Only the package integration test needs the two recordings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import defense_demo as demo


class LossReplayTests(unittest.TestCase):
    def setUp(self):
        stages = dict(detection=3, matched_output=3, tracking=2, consistent_id=1,
                      geolocation=3, located_without_id=1, located_consistent_id=1, end_to_end=1)
        self.raw = dict(stage_metrics=dict(expected=4, canonical_ids={"car": 1},
                                           stages={k: dict(count=n) for k, n in stages.items()}),
                        samples=[])
        self.records = []
        for i, track in enumerate([None, None, 3, 1]):
            score = dict(raw_match=bool(i), status="located" if i else "no_car_prediction",
                         tracking_id=track, detector_pixel_px4_pose_error_m=0.1)
            self.raw["samples"].append(dict(frame_id=i, targets={"car": score}))
            box = dict(category="car", bbox=[10, 11, 20, 21], confidence=0.7)
            target = {"class": "car", "tracking_id": track, "east_m": 1, "north_m": 2,
                      "bbox": dict(x1=12, y1=13, x2=22, y2=23)}
            self.records.append(dict(detector_boxes=[box] if i else [], targets=[target] if i else []))

    def test_raw_and_track_boxes_have_distinct_origins(self):
        data = demo.loss_data(self.raw, self.records)
        miss, no_id, other, kept = data["frames"]
        self.assertEqual(miss, {"state": "miss"})
        self.assertEqual(no_id["state"], "untracked")
        self.assertIsNone(no_id["trackBox"])
        self.assertEqual(no_id["error"], 0.1)
        self.assertEqual(other["rawBox"], [10, 11, 20, 21])
        self.assertEqual(other["trackBox"], [12, 13, 22, 23])
        self.assertEqual((other["state"], other["id"]), ("other", 3))
        self.assertEqual((kept["state"], kept["id"]), ("kept", 1))
        self.assertEqual((data["located"], data["tracked"], data["counts"]["kept"]), (3, 2, 1))

    def test_reject_missing_detection_despite_output(self):
        self.records[1]["detector_boxes"].clear()
        with self.assertRaisesRegex(ValueError, "frame 1"):
            demo.loss_data(self.raw, self.records)

    def test_reject_inconsistent_tracker_and_score(self):
        self.records[2]["targets"][0]["tracking_id"] = 1
        with self.assertRaisesRegex(ValueError, "frame 2"):
            demo.loss_data(self.raw, self.records)

    def test_reject_inconsistent_stage_counts(self):
        self.raw["stage_metrics"]["stages"]["geolocation"]["count"] = 1
        with self.assertRaisesRegex(ValueError, "stage counts"):
            demo.loss_data(self.raw, self.records)


class OfflinePackageTests(unittest.TestCase):
    def test_package_both_recorded_flights(self):
        origins = [Path("datasets/transfer_707/06/attempt_001/frames"),
                   Path("datasets/paired/transfer_8301_standard/04/attempt_001/frames")]
        if not all(p.is_dir() for p in origins + [demo.ROOT, demo.LOSS_ROOT]):
            self.skipTest("Local flight recordings and reports required")
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "Flight_707"
            demo.package(demo.ROOT, dest)
            for origin, page, folder, count in zip(origins, ["index.html", "8301.html"],
                                                    ["frames", "frames_8301"], [300, 120], strict=True):
                html = (dest / page).read_text(encoding="utf-8")
                self.assertIn('href="index.html"', html)
                self.assertIn('href="8301.html"', html)
                self.assertNotIn("https://", html)
                data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
                self.assertEqual(len(data["frames"]), count)
                self.assertEqual(len(list((dest / folder).glob("*.png"))), count)
                for i in range(count):
                    name = f"{i:06}.png"
                    self.assertEqual((dest / folder / name).read_bytes(), (origin / name).read_bytes(), name)
                if page == "index.html":
                    self.assertEqual(data["n"], 574)
                    self.assertAlmostEqual(data["rms"][-1], 0.67726006146)
                else:
                    self.assertEqual(data["counts"], dict(miss=101, untracked=10, other=4, kept=5))
                    self.assertEqual((data["located"], data["tracked"], data["canonical"]), (19, 9, 1))
                    self.assertEqual([data["frames"][i]["state"] for i in [0, 2, 35, 48]],
                                     ["kept", "miss", "untracked", "other"])
