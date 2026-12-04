import unittest
from pathlib import Path
import yaml
import tempfile
import cv2
from dataset_generator.validation import validate
import numpy as np
from dataset_generator.alignment import interpolate
from dataset_generator.scene import build, calibration, camera_rotation, preflight, project, car_mesh
import xml.etree.ElementTree as ET
from uav_monitoring.synchronization import euler_quaternion,quaternion_matrix


class DatasetGeometryTests(unittest.TestCase):
    def test_two_car_settings_reach_world_and_render_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mono_cam = root / 'Tools/simulation/gz/models/mono_cam'
            mono_cam.mkdir(parents=True)
            (mono_cam / 'model.sdf').write_text(
                '<sdf><model><link><sensor><update_rate/><visualize/><camera>'
                '<horizontal_fov/><image><width/><height/></image><clip><far/></clip>'
                '</camera></sensor></link></model></sdf>'
            )
            capture = root / 'capture'
            capture.mkdir()
            scenario = {'id': '06', 'altitude_m': 40, 'camera_tilt_deg': 25,
                        'lane_separation_m': 4, 'car_colors': ['red', 'blue']}
            profile = {'width': 640, 'height': 360, 'fps': 10}
            suite = {'duration_s': 30, 'seed': 42, 'hfov_deg': 100, 'px4_root': root}
            preflight(scenario, profile, 100, 30)
            world = ET.parse(build(capture, scenario, profile, suite, root / 'plugin.so'))
            self.assertEqual(float(world.findtext('.//plugin[@name="DatasetSystem"]/lane_separation_m')), 4)
            poses = [world.findtext(f'.//model[@name="car_0{i}"]/pose').split() for i in (1, 2)]
            self.assertEqual([float(pose[1]) for pose in poses], [-2, 2])
            meshes = [Path(world.findtext(f'.//model[@name="car_0{i}"]//mesh/uri')) for i in (1, 2)]
            paints = [cv2.imread(str(mesh.parent / 'car.png'))[20, 20] for mesh in meshes]
            self.assertGreater(paints[0][2], paints[0][0])
            self.assertGreater(paints[1][0], paints[1][2])
            with self.assertRaisesRegex(ValueError, 'car_colors'):
                preflight(dict(scenario, car_colors=['blue']), profile, 100, 30)
            with self.assertRaisesRegex(ValueError, 'lane_separation_m'):
                preflight(dict(scenario, lane_separation_m=0), profile, 100, 30)

    def test_car_mesh_has_nondegenerate_triangles_and_uvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            car_mesh(Path(tmp),42)
            ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
            root=ET.parse(Path(tmp)/'car.dae').getroot()
            positions=np.fromstring(root.find(".//c:source[@id='positions']/c:float_array",ns).text,sep=' ').reshape(-1,3)
            uv=np.fromstring(root.find(".//c:source[@id='uv']/c:float_array",ns).text,sep=' ').reshape(-1,2)
            indices=np.fromstring(root.find('.//c:triangles/c:p',ns).text,sep=' ',dtype=int).reshape(-1,3)[:,0].reshape(-1,3)
            for index in indices:
                a,b,c=positions[index]; self.assertGreater(np.linalg.norm(np.cross(b-a,c-a)),1e-6)
                a,b,c=uv[index]; self.assertGreater(abs(np.linalg.det(np.array([b-a,c-a]))),1e-6)

    def test_round_trip_rotations_and_edges(self):
        cal=calibration({'width':640,'height':360},100,20)
        origin=np.array([13.,-7.,42.])
        for angles in [(0,0,0),(12,-8,31),(-7,5,-42)]:
            rotation=quaternion_matrix(euler_quaternion(*angles))@camera_rotation(0,20)
            for u,v in [(320,180),(8,8),(632,352),(8,352),(632,8)]:
                ray=rotation@np.array([1,-(u-320)/cal['K'][0][0],-(v-180)/cal['K'][1][1]])
                self.assertLess(ray[2],0)
                point=origin-ray*origin[2]/ray[2]
                actual=project(point,origin,rotation,cal['K'])
                np.testing.assert_allclose(actual,(u,v),atol=1e-9)
                ray2=rotation@np.array([1,-(actual[0]-320)/cal['K'][0][0],-(actual[1]-180)/cal['K'][1][1]])
                reconstructed=origin-ray2*origin[2]/ray2[2]
                self.assertLess(np.linalg.norm(reconstructed-point),.001)

    def test_enu_ned_is_involution(self):
        convert=np.array([[0,1,0],[1,0,0],[0,0,-1]])
        p=np.array([12,-3,45])
        np.testing.assert_array_equal(convert@convert@p,p)

    def test_reject_impossible_pass(self):
        with self.assertRaisesRegex(ValueError,'leaves frame'):
            preflight({'id':'02','altitude_m':40,'camera_tilt_deg':0,'speed_m_s':10},
                {'width':640,'height':360},70,30)

    def test_all_configured_routes_keep_target_in_frame(self):
        suite=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/dataset_suite.yaml').read_text())
        for scenario in suite['scenarios']:
            for profile in suite['profiles'].values():
                with self.subTest(scenario=scenario['id'],profile=profile):
                    report=preflight(scenario,profile,suite['hfov_deg'],suite['duration_s'])
                    self.assertGreater(report['minimum_nominal_car_width_px'],7)


class DatasetAlignmentTests(unittest.TestCase):
    def test_linear_and_quaternion(self):
        p,gap=interpolate([(0,[0,2,4]),(.1,[2,4,6])],.05,.2)
        np.testing.assert_allclose(p,[1,3,5]); self.assertAlmostEqual(gap,.1)
        q,_=interpolate([(0,[1,0,0,0]),(.1,[-1,0,0,0])],.05,.2,True)
        self.assertAlmostEqual(abs(q[0]),1)

    def test_no_extrapolation_gap_or_reset(self):
        with self.assertRaises(LookupError): interpolate([(1,[1]),(2,[2])],0,2)
        with self.assertRaises(LookupError): interpolate([(1,[1]),(2,[2])],1.5,.2)
        with self.assertRaises(ValueError): interpolate([(1,[1]),(.1,[2])],.5,2)
        with self.assertRaises(ValueError): interpolate([(1,[1]),(1,[2])],1,2)

    def test_nonfinite_or_invalid_quaternion_rejected(self):
        with self.assertRaises(ValueError): interpolate([(0,[float('nan')])],0,.2)
        with self.assertRaises(ValueError): interpolate([(0,[0,0,0,0])],0,.2,True)

    def test_empty_dataset_is_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=validate(Path(tmp),write=False)
            self.assertFalse(report['valid'])
            self.assertTrue(report['errors'])
            self.assertEqual(list(Path(tmp).iterdir()),[])


if __name__=='__main__': unittest.main()
