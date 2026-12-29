import math
import unittest
import numpy as np
from dataset_generator.geolocation_experiment import associate, estimate_pixel, estimated_pose
from dataset_generator.evaluate import ground_intersection
from dataset_generator.scene import calibration, project
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import euler_quaternion


class GeolocationExperimentTests(unittest.TestCase):
    def test_association_rejects_ambiguous_overlap_and_duplicates(self):
        targets={'a':[0,0,10,10],'b':[5,0,15,10]}
        self.assertEqual(associate([[4,0,11,10]],targets),{})
        self.assertEqual(associate([[0,0,10,10],[0,0,10,10]],{'a':targets['a']}),{})
        self.assertEqual(associate([[0,0,10,10],[20,0,30,10]],{'a':targets['a'],'b':[20,0,30,10]}),{0:'a',1:'b'})

    def test_existing_geolocator_agrees_with_full_pose_for_rotated_nadir(self):
        cal=calibration({'width':640,'height':360},100,0)
        K=cal['K']; geo=FlatGroundGeolocator(CameraModel(640,360,K[0][0],K[1][1],320,180))
        q=euler_quaternion(8,-5,37)
        row=dict(timestamp=1,north_m=4,east_m=9,down_m=-40,**dict(zip(('qw','qx','qy','qz'),q)))
        position,rotation=estimated_pose(row,cal)
        for u,v in ((320,180),(30,40),(600,310)):
            np.testing.assert_allclose(estimate_pixel(u,v,row,cal,geo),ground_intersection(u,v,position,rotation,K),atol=1e-9)

    def test_oblique_projection_round_trip(self):
        cal=calibration({'width':640,'height':360},100,25)
        K=cal['K']; geo=FlatGroundGeolocator(CameraModel(640,360,K[0][0],K[1][1],320,180))
        q=euler_quaternion(3,4,50)
        row=dict(timestamp=1,north_m=4,east_m=9,down_m=-40,**dict(zip(('qw','qx','qy','qz'),q)))
        position,rotation=estimated_pose(row,cal)
        point=np.array([14,11,0.])
        u,v=project(point,position,rotation,K)
        np.testing.assert_allclose(estimate_pixel(u,v,row,cal,geo),point,atol=1e-9)
