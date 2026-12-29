import json
import math
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dataset_generator.runner import save_px4_work, valid_attempt
from dataset_generator.stages import stage_metrics
from scripts.coverage_campaign import fixed_length_complete, study_plan
from scripts.flight_coverage import (binomial_limits, collect, disjoint, fit, order_statistic,
                                     previous_attempts, summarize, usable_points, verify_source)
from scripts.flight_bias import fit_development


class CampaignTests(unittest.TestCase):
    def test_new_profile_requires_a_frozen_fit_before_control_access(self):
        from scripts.profile_d_coverage import analyze, study
        plan = study()
        flights = [dict(seed=job["seed"], pixels=str(job["seed"]), telemetry=str(job["seed"]),
                        maximum=float(i)) for i,job in enumerate(plan["jobs"])
                   if job["role"] == "calibration"]
        with TemporaryDirectory() as tmp, patch("scripts.profile_d_coverage.rows",return_value=flights) as get:
            root = Path(tmp)
            (root/"plan.json").write_text(json.dumps(plan, indent=2))
            frozen = root/"fit.json"
            report = analyze(plan,root,root,frozen,True)
            get.assert_called_once_with(plan,root,root,"calibration")
            get.reset_mock()
            report["threshold"]["q"] += 1.
            frozen.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "frozen fit"):
                analyze(plan,root,root,frozen,False)
            get.assert_called_once_with(plan,root,root,"calibration")

    def test_profile_d_checks_actual_simulator_release(self):
        from scripts.profile_d_campaign import inspect_attempt, study
        suite = study()["suite"]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory/"manifest.json"
            with patch("scripts.profile_d_campaign.check_delay",return_value=path) as check:
                for height in (4.99, float("nan"), 5.01):
                    path.write_text(json.dumps({"lateral_release":{"ned_m":[0,0,-height]}}))
                    if height >= 5:
                        result = inspect_attempt(directory,suite)
                        self.assertEqual(result["release_m"],height)
                    else:
                        with self.assertRaisesRegex(ValueError,"release"):
                            inspect_attempt(directory,suite)
                    check.assert_called_with(directory,0)

    def test_frame_count_gate_and_technical_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root/"02/attempt_001"
            first.mkdir(parents=True)
            (root/"suite_manifest.json").write_text(json.dumps(
                dict(status="complete", attempts={"02": "02/attempt_001"})))
            meta = first/"manifest.json"
            meta.write_text(json.dumps(dict(status="complete", frame_count=121)))
            with patch("dataset_generator.runner.validate", return_value=dict(valid=True, frame_count=121)):
                self.assertTrue(valid_attempt(first))
                self.assertFalse(valid_attempt(first,120))
            self.assertFalse(fixed_length_complete(root,"02",120))
            second = root/"02/attempt_002"
            second.mkdir()
            self.assertEqual(previous_attempts(second,2,120)[0]["frames"],121)
            with self.assertRaisesRegex(ValueError,"history"):
                previous_attempts(second,1,120)
            meta.write_text(json.dumps(dict(status="complete", frame_count=120)))
            self.assertTrue(fixed_length_complete(root,"02",120))
            with self.assertRaisesRegex(ValueError,"eligible capture"):
                previous_attempts(second,2,120)

    def test_capture_root_camera_and_original_pixels_are_bound_to_score(self):
        import cv2
        import hashlib
        import numpy as np
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            capture = folder/"new"/"attempt_001"
            capture.mkdir(parents=True)
            cal = dict(width=4, height=3, K=[[1,0,2],[0,1,1],[0,0,1]])
            (capture/"calibration.json").write_text(json.dumps(cal))
            (folder/"camera.json").write_text(json.dumps(cal))
            (capture/"frame_index.csv").write_text("filename\nimage.png\n")
            image = np.zeros((3,4,3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(capture/"image.png"), image))
            prep = dict(source_dataset=str(capture),frames=1,
                        decoded_pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest())
            verify_source(capture,folder,prep)
            with self.assertRaisesRegex(ValueError,"different capture"):
                verify_source(folder/"old"/"attempt_001",folder,prep)
            self.assertTrue(cv2.imwrite(str(capture/"image.png"), image+1))
            with self.assertRaisesRegex(ValueError,"Source pixels"):
                verify_source(capture,folder,prep)
            (folder/"camera.json").write_text(json.dumps(dict(cal,width=5)))
            with self.assertRaisesRegex(ValueError,"Camera calibration"):
                verify_source(capture,folder,prep)

    def test_randomized_membership(self):
        p = study_plan()
        self.assertEqual(p, study_plan())
        self.assertEqual(sorted(j["seed"] for j in p["jobs"]), list(range(9101,9140)))
        self.assertEqual(sum(j["role"] == "test" for j in p["jobs"]),20)
        self.assertEqual(p["suite"]["duration_s"],12)
        self.assertEqual(p["suite"]["scenarios"][0]["speed_m_s"],1)
        self.assertEqual(p["suite"]["scenarios"][0]["camera_tilt_deg"],0)
        self.assertEqual(len(p["suite"]["scenarios"]),1)
        self.assertEqual(p["spec"]["vision"]["imgsz"],960)

    def test_threshold_uses_only_calibration_maxima(self):
        plan = study_plan()
        seeds = [j["seed"] for j in plan["jobs"] if j["role"] == "calibration"]
        rows = [dict(seed=s,pixels=str(s),telemetry=str(s*2),maximum=i+.25) for i,s in enumerate(seeds)]
        self.assertEqual(fit(plan,rows),dict(rank=19,q=18.25,status="finite"))
        rows[0]["maximum"] = None
        self.assertIsNone(fit(plan,rows)["q"])
        rows[1]["seed"] = next(j["seed"] for j in plan["jobs"] if j["role"] == "test")
        with self.assertRaises(ValueError):
            fit(plan,rows)

    def test_role_excluded_before_file_access(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"plan.json").write_text("{}")
            plan = dict(jobs=[dict(seed=1,role="test")],suite={})
            with patch("scripts.flight_coverage.ready",side_effect=AssertionError("test accessed")):
                self.assertEqual(collect(plan,root,root,"calibration"),[])

    def test_group_boundary(self):
        for k in ("seed","pixels","telemetry"):
            a=dict(seed=1,pixels="a",telemetry="b")
            b=dict(seed=2,pixels="c",telemetry="d")
            b[k]=a[k]
            with self.assertRaises(ValueError):
                disjoint([a,b])

    def test_small_samples_do_not_fake_quantiles(self):
        self.assertEqual(order_statistic([1.]*18,.95)["status"],"insufficient_flights")
        self.assertEqual(order_statistic([1.]*19,.95)["q"],1.)
        self.assertEqual(order_statistic(list(range(99)),.95)["q"],94)
        self.assertEqual(order_statistic([2.,2.,2.,2.],.8)["q"],2.)
        for value in (math.inf, math.nan,-1):
            with self.assertRaises(ValueError):
                order_statistic([value],.95)

    def test_points_need_detection_and_canonical_id(self):
        observations = [dict(frame_id=i,targets={"car_01":dict(raw_match=True,tracking_id=1,
                       detector_pixel_px4_pose_error_m=.25,mahalanobis_sq=1.,ellipse_area_factor_m2=2.)})
                        for i in range(120)]
        observations[0]["targets"]["car_01"]["raw_match"] = False
        observations[1]["targets"]["car_01"]["tracking_id"] = 2
        observations[2]["targets"]["car_01"]["tracking_id"] = None
        data = dict(samples=observations,stage_metrics=stage_metrics(observations),
                    unavailable_telemetry_frames=0)
        points = usable_points(data)
        self.assertEqual(len(points),117)
        self.assertEqual(points[0],[3,1.,2.])
        observations[10]["targets"]["car_01"]["mahalanobis_sq"] = math.nan
        with self.assertRaises(ValueError):
            usable_points(data)

    def test_empty_flight_never_implies_success(self):
        rows = [dict(seed=1,expected=120,points=[]),
                dict(seed=2,expected=120,points=[[0,1.,2.],[1,2.,2.]]),
                dict(seed=3,expected=120,points=[[0,2.1,2.]])]
        result = summarize(rows,2.)
        self.assertEqual(result["covered_whole"],1)
        self.assertEqual(result["nonempty"],2)
        self.assertEqual(result["empty"],1)
        self.assertIsNone(result["per_flight"][0]["covered_whole"])
        self.assertAlmostEqual(result["mean_area_m2"],4.)
        self.assertAlmostEqual(result["availability"],3/360)
        self.assertAlmostEqual(result["covered_per_opportunity"],2/360)
        self.assertAlmostEqual(result["pointwise"],2/3)
        self.assertAlmostEqual(result["simultaneous"],.5)
        self.assertIsNone(summarize(rows[:1],2.)["simultaneous"])
        self.assertIsNone(summarize(rows,None))

    def test_exact_interval_endpoints(self):
        self.assertIsNone(binomial_limits(0,0))
        self.assertEqual(binomial_limits(0,20)["two_sided_95"][0],0.)
        self.assertEqual(binomial_limits(20,20)["two_sided_95"][1],1.)
        self.assertAlmostEqual(binomial_limits(20,20)["one_sided_lower_95"],.05**(1/20))

    def test_repeated_development_path_never_reads_default_root(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            protocol=root/"protocol.yaml"
            protocol.write_text("development: [404, 505]")
            with patch("scripts.flight_bias.load_reports",side_effect=LookupError()) as reader:
                with self.assertRaises(LookupError):
                    fit_development(protocol,root)
                reader.assert_called_once_with([root/"study_404",root/"study_505"])

    def test_only_static_px4_configuration_is_archived(self):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"px4"
            (src/"etc/logging").mkdir(parents=True)
            (src/"etc/logging/logger_topics.txt").write_bytes(b"topics")
            (src/"log").mkdir()
            (src/"log/run.ulg").write_bytes(b"flight")
            for archive in (False,True):
                dest=Path(tmp)/str(archive)
                save_px4_work(src,dest,archive_etc=archive)
                self.assertEqual((dest/"log/run.ulg").read_bytes(),b"flight")
                if archive:
                    with tarfile.open(dest/"etc.tar") as file:
                        self.assertEqual(file.extractfile("etc/logging/logger_topics.txt").read(), b"topics")
                    self.assertFalse((dest/"etc").exists())
                else:
                    self.assertEqual((dest/"etc/logging/logger_topics.txt").read_bytes(),b"topics")
