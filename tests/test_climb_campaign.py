import math
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from dataset_generator.flight import climb_command
from dataset_generator.recording import in_capture_window
from dataset_generator.runner import sitl_environment
from dataset_generator.scene import route
from scripts.climb_campaign import snapshot, check_delay


class ClimbCampaignTest(unittest.TestCase):
    def test_tilted_camera_optical_axis_depends_on_yaw(self):
        from scripts.climb_analysis import camera_axis_error
        from scipy.spatial.transform import Rotation
        # Gazebo points north and down 65 degrees, PX4 points south. Both bodies are level.
        reference=Rotation.from_euler("ZYX", [[90,65,0],[90,65,0]],degrees=True)
        estimate=Rotation.from_euler("ZYX", [[0,0,0],[180,0,0]],degrees=True)
        separation=camera_axis_error(reference,estimate,math.radians(65))
        self.assertAlmostEqual(separation[0],0.)
        self.assertAlmostEqual(separation[1],50.)

    def test_pose_convention_yaw_wrap_and_tilt(self):
        from scripts.climb_analysis import attitude_error
        from scipy.spatial.transform import Rotation
        import numpy as np
        # Level platform pointing north in ENU. A positive FRD roll is retained.
        reference = Rotation.from_euler("z", [[90.], [-89.]], degrees=True)
        actual = Rotation.from_euler("ZYX", [[0,0,2],[-179,0,0]], degrees=True)
        errors = attitude_error(reference,actual)
        np.testing.assert_allclose(errors, [[2,0,0,2],[0,0,2,0]],atol=2e-6)

    def test_gate_preserves_undefined_and_adverse_changes(self):
        from scripts.climb_analysis import contrast
        self.assertTrue(contrast([2.]*6,[1.]*6)["passed"])
        self.assertFalse(contrast([2.]*6,[1.]*5+[2.])["passed"])
        self.assertFalse(contrast([2.]*6,[1.1]*6)["passed"])
        self.assertFalse(contrast([2.]*5,[0.]*5)["passed"])
        self.assertIsNone(contrast([0.,1.],[0.,.5])["median_reduction"])
        with self.assertRaises(ValueError):
            contrast([math.nan],[1.])

    def test_half_open_recorder_window(self):
        for start in (0.,26.4,26.348,29.100000000000005):
            samples = [round(10*start)/10 + k/10 for k in range(-1,122)]
            self.assertEqual(sum(in_capture_window(t,start,start+12) for t in samples),120)
        self.assertTrue(in_capture_window(26.4,26.400000000000006,38.4))
        self.assertFalse(in_capture_window(38.4,26.4,38.400000000000006))
        self.assertFalse(in_capture_window(26.4,None,None))
        self.assertFalse(in_capture_window(26.4,26.,None))
        self.assertTrue(in_capture_window(38.399999999,26.4,38.4))

    def test_latched_vertical_intervention_never_changes_altitude_or_yaw(self):
        desired=(-6,0,40,24)
        released=False
        for armed,height,expect in [(False,9,False),(True,-1,False),(True,4.99,False),(True,5,True),(True,4.6,True)]:
            target,released=climb_command(desired,5,(0,0,-height),armed,released)
            self.assertEqual(released,expect)
            self.assertEqual(target,desired if expect else (0,0,40,24))
        self.assertEqual(climb_command(desired,0,(0,0,0),False,False),(desired,True))
        for bad in [-1,40,math.nan,math.inf]:
            with self.assertRaises(ValueError):
                climb_command(desired,bad,(0,0,0),True,False)

    def test_only_owned_px4_child_gets_the_delay(self):
        env={"PATH":"local","PX4_PARAM_EKF2_GPS_DELAY":"17","PX4_PARAM_OTHER":"x"}
        self.assertIs(sitl_environment(env,{}),env)
        self.assertEqual(sitl_environment(env,{"sitl_gps_delay_ms":0}),
                         {"PATH":"local","PX4_PARAM_EKF2_GPS_DELAY":"0"})
        self.assertEqual(env["PX4_PARAM_EKF2_GPS_DELAY"],"17")
        for value in (-1,301,False,1.1,"0"):
            with self.assertRaises(ValueError):
                sitl_environment(env,{"sitl_gps_delay_ms":value})

    def test_ulog_verification_checks_runtime_changes(self):
        for initial,changes,valid in [(0.,[],True),(110.,[],False),(0.,[(1,"EKF2_GPS_DELAY",20.)],False)]:
            fake=SimpleNamespace(initial_parameters={"EKF2_GPS_DELAY":initial},changed_parameters=changes)
            with patch("pathlib.Path.rglob",return_value=[Path("flight.ulg")]), \
                 patch("scripts.climb_campaign.load",return_value={"sitl_gps_delay_ms":0}), \
                 patch("pyulog.ULog",return_value=fake):
                if valid:
                    self.assertEqual(check_delay(Path("sample"),0),Path("flight.ulg"))
                else:
                    with self.assertRaises(ValueError):
                        check_delay(Path("sample"),0)

    def test_balanced_order_and_fixed_recording_route(self):
        p=snapshot()
        self.assertEqual(len(p["jobs"]),32)
        spec=p["protocol"]
        for slot in zip(*(block[2] for block in spec["blocks"])):
            for arm in spec["arms"]:
                self.assertEqual(slot.count(arm),2)
        for seed,direction,arms in spec["blocks"]:
            observations=[]
            for arm in arms:
                suite=p["jobs"][f"{seed}_{direction}_{arm}"]
                scene,=suite["scenarios"]
                self.assertEqual([scene.get("vertical_until_m",0),suite["sitl_gps_delay_ms"]],spec["arms"][arm])
                observations.append([route(scene,k/10,12) for k in range(120)])
            self.assertTrue(all(x==observations[0] for x in observations))
