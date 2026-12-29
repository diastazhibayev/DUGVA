"""Offline evaluation, with ground truth confined to this module."""
import csv
import json
import math
import numpy as np
import cv2
from .alignment import align,interpolate
from .common import write_json
from .scene import project
from .validation import read_jsonl
from uav_monitoring.synchronization import quaternion_matrix, quaternion_euler
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


def ground_intersection(u,v,position,rotation,K):
    ray=rotation@np.array([1,-(u-K[0][2])/K[0][0],-(v-K[1][2])/K[1][1]])
    if ray[2]>=-1e-9: raise ValueError('Ray misses ground')
    return np.asarray(position)-ray*np.asarray(position)[2]/ray[2]


def metrics(errors,total,times,valid_times):
    values=np.asarray(errors)
    missing=[t for t in times if t not in valid_times]
    dt=float(np.median(np.diff(times))) if len(times)>1 else 0
    longest=run=0
    for t in times:
        run=run+dt if t in missing else 0; longest=max(run,longest)
    return {'rmse_m':float(np.sqrt(np.mean(values**2))) if len(values) else None,
        'median_m':float(np.median(values)) if len(values) else None,
        'p90_m':float(np.percentile(values,90)) if len(values) else None,
        'valid_fraction':len(values)/max(1,total),'valid_count':len(values),
        'longest_gap_s':longest}


def evaluate(folder,model=None,shift_s=0):
    manifest=json.loads((folder/'manifest.json').read_text())
    cal=json.loads((folder/'calibration.json').read_text()); K=cal['K']
    with (folder/'frame_index.csv').open() as h: frames=list(csv.DictReader(h))
    truth=read_jsonl(folder/'ground_truth.jsonl'); raw=read_jsonl(folder/'telemetry_raw.jsonl')
    aligned=align(frames,raw,manifest['max_gap_s'],shift_s)
    histories={}
    for row in truth:
        for p in row['poses']:
            h=histories.setdefault(p['name'],{'position':[],'quaternion':[]})
            for key in h: h[key].append((row['timestamp'],p[key]))
    cameras=[n for n in histories if n.startswith('camera/')]
    if len(cameras)!=1: raise ValueError('One ground truth camera required')
    if 'car_02' in histories: raise ValueError('Evaluation currently supports unambiguous single-target scenarios 01–05 only')
    tracker=None
    if model:
        import torch
        torch.set_num_threads(2)
        from uav_monitoring.vision import UltralyticsBotSort
        tracker=UltralyticsBotSort(str(model),classes=[2,5,7],device='cpu')
    modes={n:[] for n in ('oracle_pixel_oracle_pose','oracle_pixel_px4_pose','detector_pixel_px4_pose')}
    nadir=abs(cal['camera_pitch_body_flu_rad']-math.pi/2)<1e-8
    if nadir: modes['existing_nadir_geolocator_px4_pose']=[]
    geolocator=FlatGroundGeolocator(CameraModel(cal['width'],cal['height'],K[0][0],K[1][1],K[0][2],K[1][2]))
    valid={n:set() for n in modes}; detail=[]; detection_counts=[]
    # NED/FRD -> ENU/FLU; fixed camera extrinsics from saved simulation calibration.
    ned_enu=np.array([[0,1,0],[1,0,0],[0,0,-1]])
    flu_frd=np.diag([1,-1,-1]); p=cal['camera_pitch_body_flu_rad']
    mount=np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
    times=[float(f['capture_sim_s']) for f in frames]
    for frame,telemetry,t in zip(frames,aligned,times):
        row={'frame_id':frame['frame_id'],'timestamp':t}
        try:
            def pose(name):
                h=histories[name]
                pos,_=interpolate(h['position'],t,manifest['max_gap_s'])
                q,_=interpolate(h['quaternion'],t,manifest['max_gap_s'],True)
                return pos,quaternion_matrix(q)
            camera,R=pose(cameras[0]); target,_=pose('car_01'); target[2]=0
            u,v=project(target,camera,R,K)
            if not (0<=u<cal['width'] and 0<=v<cal['height']): raise ValueError('target not visible in ideal projection')
            oracle=ground_intersection(u,v,camera,R,K)
            error=float(np.linalg.norm((oracle-target)[:2])); modes['oracle_pixel_oracle_pose'].append(error); valid['oracle_pixel_oracle_pose'].add(t)
            row['oracle_pixel_oracle_pose_m']=error
            if telemetry['valid']:
                body_R=ned_enu@quaternion_matrix([telemetry[k] for k in ('qw','qx','qy','qz')])@flu_frd
                camera_R=body_R@mount
                position=ned_enu@np.array([telemetry[k] for k in ('north_m','east_m','down_m')])+body_R@cal['camera_translation_body_flu_m']
                estimate=ground_intersection(u,v,position,camera_R,K)
                error=float(np.linalg.norm((estimate-target)[:2])); modes['oracle_pixel_px4_pose'].append(error); valid['oracle_pixel_px4_pose'].add(t); row['oracle_pixel_px4_pose_m']=error
                if nadir:
                    angles=quaternion_euler([telemetry[k] for k in ('qw','qx','qy','qz')])
                    sample=TelemetrySample(t,cal['origin']['latitude'],cal['origin']['longitude'],position[2],*angles)
                    result=geolocator.locate(u,v,sample)
                    existing=np.array([position[0]+result.east_m,position[1]+result.north_m,0])
                    error=float(np.linalg.norm((existing-target)[:2])); modes['existing_nadir_geolocator_px4_pose'].append(error); valid['existing_nadir_geolocator_px4_pose'].add(t)
                if tracker:
                    image=cv2.imread(str(folder/frame['filename'])); detections,annotated=tracker.track(image)
                    detection_counts.append(len(detections))
                    if len(detections)==1:
                        box=detections[0].bbox
                        # This is a proxy: bbox centre is not a labelled ground anchor.
                        du,dv=(box.x1+box.x2)/2,(box.y1+box.y2)/2
                        estimate=ground_intersection(du,dv,position,camera_R,K)
                        error=float(np.linalg.norm((estimate-target)[:2])); modes['detector_pixel_px4_pose'].append(error); valid['detector_pixel_px4_pose'].add(t)
                        row['detector_proxy_error_m']=error; row['tracker_id']=detections[0].tracking_id
                    if int(frame['frame_id']) in (0,len(frames)//2,len(frames)-1): cv2.imwrite(str(folder/f"detector_{int(frame['frame_id']):06d}.jpg"),annotated)
        except (LookupError,ValueError) as exc: row['unavailable']=str(exc)
        detail.append(row)
    report={'modes':{n:metrics(e,len(frames),times,valid[n]) for n,e in modes.items()},
        'telemetry_shift_s':shift_s,'detector_run':tracker is not None,
        'detector_frame_counts':detection_counts,
        'reference_point':'car ground-centre, z=0',
        'detector_limitation':'BBox-centre proxy has geometric anchor bias; not a like-for-like labelled ground-point accuracy measurement',
        'clock_uncertainty':manifest.get('clock_verification'),
        'samples':detail}
    name='evaluation_report.json' if shift_s==0 else f'evaluation_shift_{shift_s:+.3f}.json'
    write_json(folder/name,report)
    return report
