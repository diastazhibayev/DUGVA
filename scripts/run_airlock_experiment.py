"""Exploratory AirLock adapter: explicit nadir assumptions, unchanged framework."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


def prepare(root, sid, output, step=30):
    output.mkdir(parents=True,exist_ok=False)
    source=root/'uav-video/1080p'/f'{sid}_1080p.mp4'
    csv_path=root/'telemetry/synchronized'/f'{sid}.csv'
    with csv_path.open() as handle:
        rows=list(csv.DictReader(handle))
    times=np.array([float(r['video_time_s']) for r in rows])
    if not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise ValueError('Invalid source telemetry times')
    if [int(r['frame_index']) for r in rows]!=list(range(len(rows))):
        raise ValueError('Noncontiguous source frame indices')
    fs=cv2.FileStorage(str(root/'uav-video/calibration/dji_air2s_1080p.yaml'),cv2.FILE_STORAGE_READ)
    K=fs.getNode('camera_matrix').mat(); distortion=fs.getNode('distortion_coefficients').mat(); fs.release()
    size=(1280,720); target_K=K.copy(); target_K[:2]*=2/3
    # Framework uses a centred principal point: rectify to that same camera.
    target_K[0,2]=size[0]/2; target_K[1,2]=size[1]/2
    mx,my=cv2.initUndistortRectifyMap(K,distortion,None,target_K,size,cv2.CV_32FC1)
    capture=cv2.VideoCapture(str(source))
    if not capture.isOpened(): raise ValueError('Cannot open source video')
    fps=capture.get(cv2.CAP_PROP_FPS); count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if tuple(int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))!=(1920,1080):
        raise ValueError('Input does not match 1080p calibration')
    residual=times-np.arange(len(rows))/fps
    if max(abs(residual))>.05: raise ValueError('Telemetry/frame timestamp mismatch > 50 ms')
    video=output/'video.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps/step,size)
    if not writer.isOpened(): raise ValueError('Cannot encode prepared video')
    mapping=[]; thumbnail_frames=[]
    key_times=list(range(0,int((len(rows)-1)/fps),30))
    selected={round(t*fps/step):t for t in key_times}
    try:
        for index,row in enumerate(rows):
            if not capture.grab(): raise ValueError('Missing source video frame')
            if index%step: continue
            ok,image=capture.retrieve()
            if not ok: raise ValueError('Cannot decode source video frame')
            source_pts=VideoPipeline._video_timestamp(capture,cv2,index,fps)
            if abs(source_pts-index/fps)>.001: raise ValueError('Nonuniform video PTS')
            image=cv2.remap(image,mx,my,cv2.INTER_LINEAR)
            writer.write(image)
            out_index=len(mapping)
            mapping.append({'frame_id':out_index,'source_frame_index':index,
                            'source_video_timestamp_s':source_pts,'source_telemetry_time_s':times[index],
                            'vehicle_lat':row['vehicle_lat'],'vehicle_lon':row['vehicle_lon'],
                            'vehicle_data_status':row['vehicle_data_status']})
            if out_index in selected:
                name=f'frame_{out_index:04d}.jpg'; cv2.imwrite(str(output/name),image)
                thumb=cv2.resize(image,(640,360))
                cv2.putText(thumb,f'{sid} frame {out_index} t={source_pts:.1f}s',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                thumbnail_frames.append(thumb)
            if len(mapping)%200==0: print(f'{sid}: prepared {len(mapping)} frames',flush=True)
    finally:
        capture.release(); writer.release()
    cap=cv2.VideoCapture(str(video)); samples=[]; export_residuals=[]
    try:
        for item in mapping:
            ok,_=cap.read()
            if not ok: raise ValueError('Prepared video missing frames')
            t=VideoPipeline._video_timestamp(cap,cv2,item['frame_id'],fps/step)
            export_residuals.append(abs(t-item['source_video_timestamp_s']))
            # MP4's rational timebase rounds the requested 59.94/30 rate.
            # Keep each original frame index and pose; bound this sub-frame drift.
            if export_residuals[-1]>.005:
                raise ValueError('Prepared video timeline changed')
            item['timestamp']=t
            source_row=rows[item['source_frame_index']]
            samples.append({'timestamp':t,'latitude':float(source_row['drone_lat']),
                            'longitude':float(source_row['drone_lon']),
                            'altitude':float(source_row['drone_altitude_m']),
                            'roll':0.,'pitch':0.,'yaw':0.})
        if cap.read()[0]: raise ValueError('Extra prepared video frame')
    finally: cap.release()
    with (output/'telemetry.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(samples[0])); writer.writeheader(); writer.writerows(samples)
    with (output/'frame_mapping.jsonl').open('w') as handle:
        for item in mapping: handle.write(json.dumps(item)+'\n')
    while len(thumbnail_frames)%2: thumbnail_frames.append(np.zeros((360,640,3),np.uint8))
    for start in range(0,len(thumbnail_frames),8):
        panels=thumbnail_frames[start:start+8]
        sheet=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)])
        cv2.imwrite(str(output/f'contact_{start//8:02d}.jpg'),sheet)
    report={'sequence':sid,'source_video':str(source),'source_frame_count':count,'telemetry_rows':len(rows),
            'uncovered_tail_frames':count-len(rows),'prepared_frames':len(mapping),'fps':fps/step,
            'source_frame_step':step,'last_prepared_time_s':mapping[-1]['timestamp'],
            'source_sample_minus_video_pts_max_abs_s':float(max(abs(residual))),
            'prepared_minus_source_pts_max_abs_s':max(export_residuals),
            'telemetry_sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            'calibration_K':K.tolist(),'distortion':distortion.tolist(),'prepared_K':target_K.tolist(),
            'horizontal_fov_deg':math.degrees(2*math.atan(size[0]/(2*target_K[0,0]))),
            'vertical_fov_deg':math.degrees(2*math.atan(size[1]/(2*target_K[1,1]))),
            'assumptions':{'camera':'fixed nadir','roll_deg':0,'pitch_deg':0,'yaw_deg':0,
                           'image_top':'geographic north (assumed, not measured)',
                           'altitude':'provided drone_altitude_m treated as AGL; datum not independently verified',
                           'terrain':'locally flat ground'},
            'sync_note':'Dataset supplied frame index alignment used; sampled-frame PTS verified. Vehicle/drone clock offset not independently calibrated.',
            'reference_note':'Vehicle GPS fields are excluded from framework telemetry inputs.'}
    write_json(output/'preparation.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('datasets/AirLock'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--sequence',action='append',default=[])
    parser.add_argument('--step',type=int,default=30)
    parser.add_argument('--image-size',type=int,help='YOLO input size in pixels; defaults to the model setting')
    parser.add_argument('--track-continuity',action='store_true',help='Enable recovery, class voting and track overlays')
    parser.add_argument('--reuse-prepared',action='store_true')
    args=parser.parse_args()
    if args.step<1: raise ValueError('Frame step must be positive')
    if args.image_size is not None and args.image_size < 1: parser.error('--image-size must be positive')
    import torch
    torch.set_num_threads(2); torch.manual_seed(42)
    args.output.mkdir(parents=True,exist_ok=True)
    reports=[]
    for sid in args.sequence or ['DJI_1002','DJI_1005']:
        if sid not in ('DJI_1002','DJI_1005'): raise ValueError('This baseline selects the two low-altitude recordings')
        work=args.output/sid
        preparation=(json.loads((work/'preparation.json').read_text()) if args.reuse_prepared
                     else prepare(args.dataset,sid,work,args.step))
        config=PipelineConfig(video_path=work/'video.mp4',telemetry_path=work/'telemetry.csv',
                              model=str(args.model),classes=(3,5,8),device='cpu',
                              image_size=args.image_size,
                              track_continuity=args.track_continuity,
                              horizontal_fov_deg=preparation['horizontal_fov_deg'],
                              vertical_fov_deg=preparation['vertical_fov_deg'],max_sync_gap_s=.51,
                              output_jsonl=work/'targets.jsonl',output_video=work/'annotated.mp4')
        print('Running unchanged framework on '+sid,flush=True)
        summary=VideoPipeline(config).run()
        records=[json.loads(line) for line in (work/'targets.jsonl').read_text().splitlines()]
        result={'sequence':sid,'preparation':preparation,'pipeline':summary.as_dict(),
                'requested_image_size_px':args.image_size,
                'track_continuity':args.track_continuity,
                'frames_with_cars':sum(any(t['class']=='car' for t in r['targets']) for r in records),
                'car_observations':sum(t['class']=='car' for r in records for t in r['targets']),
                'unique_car_track_ids':len({t['tracking_id'] for r in records for t in r['targets'] if t['class']=='car' and t['tracking_id'] is not None}),
                'unavailable_telemetry_frames':sum(r['synchronization']['status']=='unavailable' for r in records)}
        write_json(work/'run_summary.json',result); reports.append(result)
        write_json(args.output/'report.json',{'sequences':reports,'model':str(args.model),
                   'weights_sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   'framework':'VideoPipeline; YOLO11n VisDrone; BoT-SORT ReID; confidence .30',
                   'accuracy_status':'requires image-space reference vehicle association; detection confidence is not geolocation accuracy'})
        print(json.dumps({k:result[k] for k in ('sequence','pipeline','car_observations','unavailable_telemetry_frames')}),flush=True)


if __name__=='__main__': main()
