import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset_generator.scene import route, preflight
from scripts.flight_bias import (FEATURES, check_gate, feature_stream, fit, metrics, predict, rank_threshold)
from scripts.paired_flights import lock, plan
from scripts.flight_bias import calibrate, trajectory, verify_development
from scripts.score_paired import verified_report


class FlightBiasTest(unittest.TestCase):
    def test_development_replay_requires_same_flights_and_coefficients(self):
        reference = dict(settings={"vision": {"imgsz": 960}}, protocol_sha256="abc",
                         model=dict(features=["x"], ridge=[[.5, 1.]]),
                         development={"a": dict(expected=120, rmse_m=.4, bias_mse_share=None)})
        replay = json.loads(json.dumps(reference))
        replay["model"]["ridge"][0][0] += 1e-14
        verify_development(reference, replay)
        for change in [dict(settings={}), dict(development={"b": reference["development"]["a"]}),
                       dict(development={"a": dict(reference["development"]["a"], expected=119)}),
                       dict(model=dict(features=["y"], ridge=[[.5, 1.]])),
                       dict(model=dict(features=["x"], ridge=[[.5, 1.1]])),
                       dict(model=dict(features=["x"], ridge=[.5, 1.]))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_development(reference, dict(replay, **change))

    def test_route_sign_is_measured(self):
        west = dict(id="02", speed_m_s=-1)
        positions = [[5, 0, 40.1], [-6, 0, 40.]]
        self.assertEqual(trajectory(positions, west)["delta_e_m"], -11.)
        with self.assertRaises(ValueError):
            trajectory(positions[::-1], west)

    def test_design_and_routes(self):
        jobs = dict(plan())
        self.assertEqual(len(jobs), 17)
        for job in jobs.values():
            preflight(job["scenarios"][0], job["profiles"]["low"], job["hfov_deg"], job["duration_s"])
        east = jobs["pairs_8101_east"]["scenarios"][0]
        west = jobs["pairs_8101_west"]["scenarios"][0]
        for t in [0, 3, 6, 12]:
            self.assertEqual(route(east, t, 12), route(west, 12-t, 12))
        self.assertEqual(len({s["seed"] for s in jobs.values()}), 12)

    def test_protocol_locked(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "spec.json"
            lock(f, "1")
            lock(f, "1")
            with self.assertRaises(ValueError):
                lock(f, "2")
            self.assertEqual(json.loads(f.read_text()), 1)

    def test_flight_max_order_statistic(self):
        self.assertEqual(rank_threshold([2., 3., 7., 4.], .8)["threshold_sq"], 7.)
        self.assertIsNone(rank_threshold([1.] * 18, .95)["threshold_sq"])
        self.assertEqual(rank_threshold([2.] * 19, .95)["threshold_sq"], 2.)
        with self.assertRaises(ValueError):
            rank_threshold([1., np.nan], .95)

    def test_missing_calibration_disables_threshold(self):
        scores = {"a": [1., 2.], "b": [], "c": [.4], "d": [5.]}
        result = calibrate(scores)
        self.assertEqual(result["0.8"]["missing"], ["b"])
        self.assertIsNone(result["0.8"]["threshold_sq"])
        scores["b"] = [9., .2]
        self.assertEqual(calibrate(scores)["0.8"]["threshold_sq"], 9.)

    def test_reuse_requires_same_model_and_protocol(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = dict(complete=True, datasets=[dict(dataset=str(path))], domain="simulation",
                          weights_sha256="abc", uncertainty_sigmas={"roll": .1},
                          vision=dict(imgsz=960, tracker="botsort_motion.yaml", confidence=.30,
                                      nms_iou=.70, classes=[3, 4, 5, 8]))
            (path / "report.json").write_text(json.dumps(report))
            self.assertEqual(verified_report(path, path, "abc", {"roll": .1}), report)
            for digest, sigmas in [("def", {"roll": .1}), ("abc", {"roll": .2})]:
                with self.assertRaises(ValueError):
                    verified_report(path, path, digest, sigmas)

    def test_weighting_and_lag(self):
        def samples(n, v):
            x = np.zeros((n, len(FEATURES)))
            x[:, 0] = v
            return x, -.3 * x[:, :2]
        fitted = fit([samples(500, 1), samples(1, -1)])
        self.assertAlmostEqual(fitted["mean_en_m"][0], 0.)
        self.assertAlmostEqual(fitted["lag_s"], -.3)
        x, y = samples(3, 2.)
        np.testing.assert_allclose(predict(fitted, x)["lag"], y)
        np.testing.assert_allclose(predict(fitted, x)["raw"], 0)

    def test_no_noncausal_features(self):
        pose = dict(latitude=0., longitude=0., altitude=30, pitch=0, roll=0, yaw=0)
        target = dict(tracking_id=3, east_m=2., north_m=1., bbox=dict(y1=0., y2=10.))
        frames = [dict(timestamp=i, frame_id=i, uav=dict(pose, longitude=i * 1e-5),
                       targets=[target]) for i in [0., .1, .2, .8]]
        rows = list(feature_stream(frames))
        self.assertEqual(rows[:2], list(feature_stream(frames[:2])))
        self.assertAlmostEqual(rows[1][1][0], 1.11319, places=4)
        self.assertEqual(rows[-1][1][0], 0.)
        with self.assertRaises(ValueError):
            list(feature_stream(frames[:1]*2))
        frames[0]["uav"]["longitude"] = 179.999999
        frames[1]["uav"]["longitude"] = -179.999999
        self.assertAlmostEqual(list(feature_stream(frames[:2]))[1][1][0], 2.22639, places=4)

    def test_bias_decomposition_and_denominator(self):
        result = metrics(np.array([[1., 0], [3., 0]]), 4)
        self.assertAlmostEqual(result["bias_mse_share"], .8)
        self.assertAlmostEqual(result["centered_rms_m"], 1.)
        self.assertEqual((result["within_1_m"], result["expected"]), (1, 4))

    def test_bad_transfer_overrides_mean(self):
        def row(error):
            return dict(metrics=dict(raw=dict(rmse_m=1.), lag=dict(rmse_m=error)))
        rows = dict(pairs_1=row(.8), transfer_a=row(.01), transfer_b=row(1.12))
        self.assertFalse(check_gate(rows, "lag")["passed"])
        rows["transfer_b"] = row(1.05)
        self.assertTrue(check_gate(rows, "lag")["passed"])

    def test_flight_without_matches_cannot_qualify(self):
        missing = metrics(np.empty((0, 2)), 120)
        self.assertIsNone(missing["rmse_m"])
        self.assertEqual(missing["within_1_m"], 0)
        good = dict(metrics=dict(raw=dict(rmse_m=2.), lag=dict(rmse_m=1.)))
        empty = dict(metrics=dict(raw=missing, lag=missing))
        gate = check_gate(dict(pairs_1=good, transfer_a=good, transfer_b=empty), "lag")
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["undefined_groups"], ["transfer"])
