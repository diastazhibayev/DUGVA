import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from uav_monitoring.geolocation import CameraModel,FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample
from uav_monitoring.synchronization import euler_quaternion,quaternion_matrix
from uav_monitoring.trajectory import GeoTrackFilter,local_offset


class ScientificImprovementsTests(unittest.TestCase):
    def test_mount_lever_and_surface_against_independent_forward_projection(self):
        camera=CameraModel(640,480,500,510,301,221)
        mount=quaternion_matrix(euler_quaternion(5,12,-4))@np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        lever=np.array([.4,-.2,.1]); ground_point=np.array([4.,8.,38.5])
        sample=TelemetrySample(0,47,8,40,7,-9,37)
        rotation=quaternion_matrix(euler_quaternion(7,-9,37))
        optical=(rotation@mount).T@(ground_point-rotation@lever)
        u=camera.cx+camera.fx*optical[0]/optical[2]
        v=camera.cy+camera.fy*optical[1]/optical[2]
        result=FlatGroundGeolocator(camera,camera_to_body_frd=mount,
                     camera_translation_body_frd_m=lever,surface_height_m=1.5).locate(u,v,sample)
        np.testing.assert_allclose([result.north_m,result.east_m],ground_point[:2],atol=1e-10)

    def test_distortion_roundtrip_and_calibration_size(self):
        import cv2
        k=np.array([[500.,0,310],[0,510,230],[0,0,1.]])
        dist=np.array([.1,-.03,.002,-.001,.005])
        p=np.array([[[.2,-.1,1.]]])
        uv,_=cv2.projectPoints(p,np.zeros(3),np.zeros(3),k,dist)
        cam=CameraModel(640,480,500,510,310,230,tuple(dist))
        np.testing.assert_allclose(cam.ray_camera(*uv[0,0]),p[0,0],atol=1e-8)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'camera.json'
            path.write_text(json.dumps(dict(width=640,height=480,K=k.tolist())))
            with self.assertRaisesRegex(ValueError,'dimensions'): CameraModel.from_json(path,320,240)
        with self.assertRaises(ValueError): FlatGroundGeolocator(cam,camera_to_body_frd=np.diag([1,1,-1]))

    def test_physical_magnetic_contract_at_arbitrary_attitudes(self):
        # Fixed world ENU field; rotations include flips and wraparound.
        field=np.array([.013,.217,-.430])
        ned_enu=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        d=np.diag([1,-1,-1])
        for r,p,y in [(0,0,0),(10,-8,179),(-15,12,-179),(35,-20,65)]:
            body_ned=quaternion_matrix(euler_quaternion(r,p,y))
            body_enu=ned_enu@body_ned@d
            flu=body_enu.T@field
            frd=d@flu
            wire=np.array([-frd[1],-frd[0],frd[2]])
            bridge=np.array([-wire[1],-wire[0],wire[2]])
            np.testing.assert_allclose(body_ned@bridge,ned_enu@field,atol=1e-12)

    def test_filter_causal_id_isolation_reset_and_psd(self):
        filt=GeoTrackFilter()
        a=filt.update(1,0,47,8)
        self.assertEqual(a['status'],'initialized')
        filt.update(2,.1,48,9)
        a=filt.update(1,.1,47.00001,8.00001)
        self.assertLess(abs(a['latitude']-47),.001)
        self.assertGreaterEqual(np.linalg.eigvalsh(a['position_covariance_en_m2']).min(),0)
        self.assertEqual(filt.update(1,3,47,8)['status'],'initialized')
        self.assertEqual(filt.update(None,3,47,8)['status'],'untracked')
        reference=GeoTrackFilter(); prefix=[]
        for t in np.arange(0,1,.1): prefix.append(reference.update(1,float(t),47+t*1e-5,8))
        frozen=json.dumps(prefix,sort_keys=True)
        reference.update(1,1,47.1,8)
        self.assertEqual(json.dumps(prefix,sort_keys=True),frozen)

    def test_filter_recovers_noisy_constant_velocity(self):
        rng=np.random.default_rng(3401); f=GeoTrackFilter(); raw=[]; filtered=[]
        for i in range(300):
            t=i*.1; true=np.array([2*t,-t]); z=true+rng.normal(0,2,2)
            lat,lon=FlatGroundGeolocator._offset_wgs84(47,8,z[1],z[0])
            result=f.update(1,t,lat,lon)
            if i>30:
                raw.append(np.linalg.norm(z-true))
                filtered.append(np.linalg.norm(local_offset(result['latitude'],result['longitude'],(47,8))-true))
        self.assertLess(np.mean(np.square(filtered)),np.mean(np.square(raw))*.6)

    def test_georeferenced_map_registration_recovers_known_crop(self):
        try:
            import rasterio
            from rasterio.transform import from_origin
            from rasterio.warp import transform
        except ImportError:
            self.skipTest('Optional rasterio not installed')
        import cv2
        from uav_monitoring.map_registration import MapRegistrar
        rng=np.random.default_rng(77)
        texture=rng.integers(0,256,(768,768,3),dtype=np.uint8)
        texture=cv2.GaussianBlur(texture,(3,3),.8)
        origin_x,origin_y=transform('EPSG:4326','EPSG:3857',[8],[47])
        affine=from_origin(origin_x[0]-384,origin_y[0]+384,1,1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'map.tif'
            with rasterio.open(path,'w',driver='GTiff',height=768,width=768,count=3,
                               dtype='uint8',crs='EPSG:3857',transform=affine) as dataset:
                dataset.write(np.moveaxis(texture,-1,0))
            registrar=MapRegistrar(path)
            try:
                frame=cv2.cvtColor(texture[200:440,230:550],cv2.COLOR_RGB2BGR)
                solution=registrar.register(frame,47,8)
                loc=solution.locate(160,120)
                x,y=affine*(390.5,320.5)
                lon,lat=transform('EPSG:3857','EPSG:4326',[x],[y])
                self.assertLess(np.linalg.norm(local_offset(loc['latitude'],loc['longitude'],(lat[0],lon[0]))),.2)
                with self.assertRaisesRegex(ValueError,'outside'):
                    registrar.register(frame,0,0)
            finally: registrar.close()

    def test_pipeline_explicit_camera_anchor_and_filtered_output(self):
        import cv2
        from uav_monitoring.config import PipelineConfig
        from uav_monitoring.pipeline import VideoPipeline
        from uav_monitoring.models import BoundingBox,TrackedDetection
        class Tracker:
            def track(self,frame):
                return [TrackedDetection(1,3,'car',.9,BoundingBox(20,10,44,38))],frame.copy()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); video=root/'video.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            if not writer.isOpened(): self.skipTest('No MJPG codec')
            for _ in range(3): writer.write(np.zeros((48,64,3),np.uint8))
            writer.release()
            telemetry=root/'telemetry.csv'; telemetry.write_text('timestamp,latitude,longitude,altitude,roll,pitch,yaw\n0,47,8,30,0,0,0\n.1,47,8,30,0,0,0\n.2,47,8,30,0,0,0\n')
            camera=root/'camera.json'; camera.write_text(json.dumps(dict(width=64,height=48,K=[[32,0,32],[0,32,24],[0,0,1]])))
            config=PipelineConfig(video_path=video,telemetry_path=telemetry,camera_calibration_path=camera,
                                   filter_geolocation=True,geolocation_anchor='bottom_center')
            rows=[]; VideoPipeline(config,tracker=Tracker()).run(on_frame=lambda r,j:rows.append(r))
            target=rows[0]['targets'][0]
            self.assertEqual(target['geolocation_pixel']['v'],38)
            self.assertAlmostEqual(target['north_m'],-30*14/32)
            self.assertEqual(target['filtered_geolocation']['status'],'initialized')
            self.assertEqual(rows[1]['targets'][0]['filtered_geolocation']['status'],'updated')


if __name__=='__main__': unittest.main()
