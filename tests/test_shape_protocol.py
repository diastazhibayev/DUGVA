"""Guard the order of analysis and the joint eligibility rule at the simulator boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dataset_generator.stages import stage_metrics
from scripts.maneuver_campaign import study
from scripts.shape_comparison import collect, cutoffs, points, prospective


class ShapeProtocol(unittest.TestCase):
    def test_calibration_rechecks_inputs_before_reading_test_or_stress(self):
        plan = study()
        rows = [dict(seed=i, pixels=str(i), telemetry=str(i), points=[[0,"car",i,i+1,1.]])
                for i in range(20)]
        with TemporaryDirectory() as td, patch("scripts.shape_comparison.collect",return_value=rows) as get:
            root = Path(td)
            (root/"plan.json").write_text(json.dumps(plan,indent=2))
            args = SimpleNamespace(root=root,work=root,frozen=root/"fit.json",action="fit")
            report = prospective(args)
            get.assert_called_once_with(plan,root,root,"calibration")
            self.assertEqual(report["thresholds"]["radius_m"],dict(q=19,rank=20,status="finite"))
            self.assertEqual(report["thresholds"]["d2"],dict(q=20,rank=20,status="finite"))
            args.action = "test"
            args.frozen.write_text(json.dumps(report))
            for problem in ("observation", "threshold"):
                get.reset_mock()
                if problem == "observation":
                    rows[0]["points"][0][3] += .1  # Below the maximum, still a different input.
                else:
                    rows[0]["points"][0][3] = 1
                    report["thresholds"]["d2"]["q"] += 1
                    args.frozen.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError,"Calibration differs"):
                    prospective(args)
                get.assert_called_once_with(plan,root,root,"calibration")

    def test_calibration_filter_precedes_access_to_files(self):
        plan = study()
        jobs = plan["jobs"]
        test = next(n for n in jobs if plan["labels"][n]["role"]=="test")
        stress = next(n for n in jobs if plan["labels"][n]["role"]=="stress")
        cal = next(n for n in jobs if plan["labels"][n]["role"]=="calibration")
        plan["jobs"] = {name:jobs[name] for name in (test,stress,cal)}
        with patch("scripts.maneuver_campaign.validate_scored",side_effect=FileNotFoundError) as access:
            with self.assertRaises(FileNotFoundError):
                collect(plan,None,None,"calibration")
            access.assert_called_once_with(plan,None,None,cal)

    def test_both_calibrations_blocked_by_empty_flight(self):
        rows = [dict(points=[[0,"car",1,2,3]])]*19 + [dict(points=[])]
        self.assertEqual({v["status"] for v in cutoffs(rows).values()},{"empty_calibration_flight"})

    def test_two_cars_reciprocal_ids_raw_hits_and_coordinates(self):
        def target(tid):
            return dict(raw_match=True, tracking_id=tid, detector_pixel_px4_pose_error_m=5.,
                        detector_pixel_px4_pose_en_m=[3.,4.], mahalanobis_sq=1., ellipse_area_factor_m2=2.)
        frames = [dict(frame_id=i,targets={"car_01":target(11),"car_02":target(12)}) for i in range(120)]
        frames[0]["targets"]["car_01"]["raw_match"] = False
        frames[1]["targets"]["car_02"]["tracking_id"] = 77
        frames[2]["targets"]["car_02"]["detector_pixel_px4_pose_error_m"] = None
        score = dict(samples=frames,stage_metrics=stage_metrics(frames),unavailable_telemetry_frames=0)
        eligible = points(score,240)
        self.assertEqual(len(eligible),237)
        self.assertEqual([r[:2] for r in eligible[:3]],[[0,"car_02"],[1,"car_01"],[2,"car_01"]])
        frames[0]["targets"]["car_02"]["ellipse_area_factor_m2"] = 0.
        with self.assertRaises(ValueError):
            points(score,240)
