import unittest

from uav_monitoring.geolocation import FlatGroundGeolocator
from uav_monitoring.track_continuity import TrackContinuity


def vehicle(raw_id, east_m, north_m=0., *, category="car", score=.82):
    lat, lon = FlatGroundGeolocator._offset_wgs84(30., 70., north_m, east_m)
    x, y = 150. + east_m * 3, 100. - north_m * 3
    return dict(tracking_id=raw_id, confidence=score, latitude=lat, longitude=lon,
                bbox=dict(x1=x-9, y1=y-14, x2=x+9, y2=y+14),
                geolocation_pixel=dict(u=x, v=y), **{"class": category})


class TrackContinuityTests(unittest.TestCase):
    def following_eastbound_vehicle(self):
        tracker = TrackContinuity(.30, road_bearing_deg=90.)
        for i in range(5):
            measured, _, _ = tracker.update([vehicle(10, 2.0 * i)], i * .2)
        return tracker, measured[0]["tracking_id"]

    def test_restores_id_after_short_gap_even_if_vehicle_stopped(self):
        for return_east in (12., 8.):
            with self.subTest(return_east=return_east):
                tracker, stable_id = self.following_eastbound_vehicle()
                measured, weak, predicted = tracker.update([], 1.0)
                self.assertEqual((measured, weak), ([], []))
                self.assertEqual(predicted[0]["tracking_id"], stable_id)
                self.assertNotIn("slant_range_m", predicted[0])
                measured, _, _ = tracker.update([vehicle(87, return_east)], 1.2)
                self.assertEqual(measured[0]["raw_tracking_id"], 87)
                self.assertEqual(measured[0]["tracking_id"], stable_id)

    def test_two_similar_reappearances_do_not_take_old_id(self):
        tracker, stable_id = self.following_eastbound_vehicle()
        tracker.update([], 1.0)
        measured, _, predicted = tracker.update([vehicle(87, 12., -.1), vehicle(92, 12., .1)], 1.2)
        self.assertEqual(len({target["tracking_id"] for target in measured}), 2)
        self.assertNotIn(stable_id, {target["tracking_id"] for target in measured})
        self.assertEqual(predicted, [])

    def test_aligned_road_cost_favors_position_along_the_road(self):
        tracker, stable_id = self.following_eastbound_vehicle()
        tracker.update([], 1.0)
        # The lateral candidate has the same forward offset as the preferred candidate.
        measured, _, _ = tracker.update([vehicle(87, 12., 2.3), vehicle(92, 12.)], 1.2)
        ids = {target["raw_tracking_id"]: target["tracking_id"] for target in measured}
        self.assertEqual(ids[92], stable_id)
        self.assertNotEqual(ids[87], stable_id)

    def test_class_voting_and_weak_observation_for_parked_vehicle(self):
        tracker = TrackContinuity(.30)
        for i in range(3):
            tracker.update([vehicle(10, 0.)], i * .1)
        measured, _, _ = tracker.update([vehicle(10, 0., category="truck", score=.35)], .3)
        stable_id = measured[0]["tracking_id"]
        self.assertEqual(measured[0]["class"], "truck")
        self.assertEqual(measured[0]["stable_class"], "car")
        measured, weak, predicted = tracker.update([vehicle(10, 0., score=.17), vehicle(20, 5., score=.18)], .4)
        self.assertEqual(measured, [])
        self.assertEqual(predicted, [])
        self.assertEqual([item["tracking_id"] for item in weak], [stable_id])
        self.assertNotIn("slant_range_m", weak[0])
        for i in range(5, 12):
            measured, _, _ = tracker.update([vehicle(10, 0., category="truck", score=.90)], i * .1)
        self.assertEqual(measured[0]["stable_class"], "truck")

    def test_prediction_uses_current_camera_projection_and_expires(self):
        tracker = TrackContinuity(.30)
        for i in range(3):
            tracker.update([vehicle(10, 0.)], i * .1)
        _, _, predicted = tracker.update([], .3, project=lambda ground, velocity: (180., 100.))
        self.assertAlmostEqual(predicted[0]["bbox"]["x1"], 171.)
        self.assertEqual(tracker.update([vehicle(10, 0., score=.17)], .7), ([], [], []))

    def test_parked_vehicle_can_use_unassigned_weak_box_after_short_overlay_expired(self):
        tracker = TrackContinuity(.30)
        for i in range(7):
            measured, _, _ = tracker.update([vehicle(10, 0., category="truck")], i * .2)
        stable_id = measured[0]["tracking_id"]
        _, weak, predicted = tracker.update([vehicle(None, .6, category="truck", score=.18)], 2.8)
        self.assertEqual(predicted, [])
        self.assertEqual(weak[0]["tracking_id"], stable_id)
        self.assertEqual(weak[0]["matched_by"], "parked_position")
        self.assertEqual(tracker.update([vehicle(None, .6, category="truck", score=.18)], 4.0),
                         ([], [], []))

    def test_parked_box_between_two_tracks_is_not_assigned(self):
        tracker = TrackContinuity(.30)
        for i in range(7):
            tracker.update([vehicle(10, -1.), vehicle(20, 1.)], i * .2)
        self.assertEqual(tracker.update([vehicle(None, 0., score=.18)], 2.0), ([], [], []))
