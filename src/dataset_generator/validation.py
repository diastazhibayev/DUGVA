"""Independent completeness checks; reports never invent absent evidence."""
import csv
import json
import zlib
from pathlib import Path
import cv2
import numpy as np
from .alignment import align, interpolate
from .common import write_json
from .scene import car_colors, project
from uav_monitoring.synchronization import quaternion_matrix


def read_jsonl(path):
    with path.open() as handle: return [json.loads(line) for line in handle if line.strip()]


def save_alignment(folder,frames,raw,max_gap,shift=0):
    rows=align(frames,raw,max_gap,shift)
    filename='telemetry_aligned.csv' if shift==0 else f'telemetry_shift_{shift:+.3f}.csv'
    fields=['frame_id','timestamp','valid','reason','position_gap_s','attitude_gap_s','pose_time_source','north_m','east_m','down_m','qw','qx','qy','qz']
    with (folder/filename).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return rows


def validate(folder,write=True):
    folder=Path(folder); errors=[]; warnings=[]
    if (folder/'suite_manifest.json').exists():
        suite=json.loads((folder/'suite_manifest.json').read_text()); reports={}
        for sid in suite['selected_scenarios']:
            if sid not in suite['attempts']:
                reports[sid]={'valid':False,'errors':['Scenario not yet recorded']}
            else:
                path=(folder/suite['attempts'][sid]).resolve()
                if not path.is_relative_to(folder.resolve()): raise ValueError('Attempt path escapes suite')
                reports[sid]=validate(path,write=write)
        report={'valid':all(r['valid'] for r in reports.values()),'scenarios':reports}
        if write: write_json(folder/'validation_report.json',report)
        return report
    required=['manifest.json','environment.json','scenario.yaml','calibration.json','assets_manifest.json','frame_index.csv','telemetry_raw.jsonl','ground_truth.jsonl','telemetry_aligned.csv','video.mp4','preview.jpg','recording_report.json']
    for name in required:
        if not (folder/name).is_file() or not (folder/name).stat().st_size: errors.append(f'Missing/empty: {name}')
    report={'valid':False,'errors':errors,'warnings':warnings}
    if (folder/'visual_review.json').exists():
        visual=json.loads((folder/'visual_review.json').read_text())
        report['visual_review']=visual
        if visual['result']=='rejected': errors.append('Visual review rejected: '+visual['notes'])
    if errors:
        if write: write_json(folder/'validation_report.json',report)
        return report
    try:
        manifest=json.loads((folder/'manifest.json').read_text()); cal=json.loads((folder/'calibration.json').read_text())
        if manifest.get('timing_required'):
            # Recompute from evidence on every validation; never trust a stale report.
            from .timing import audit_timing
            import tempfile
            if write:
                timing=audit_timing(folder)
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    timing=audit_timing(folder,Path(tmp)/'timing.json')
            report['timing']=timing
            if not timing['valid']: errors.extend(timing['errors'])
        recording=json.loads((folder/'recording_report.json').read_text())
        with (folder/'frame_index.csv').open() as h: frames=list(csv.DictReader(h))
        raw=read_jsonl(folder/'telemetry_raw.jsonl'); truth=read_jsonl(folder/'ground_truth.jsonl')
        times=np.array([float(r['capture_sim_s']) for r in frames]); gaps=np.diff(times)
        if not np.all(np.isfinite(times)): raise ValueError('Nonfinite frame timestamps')
        if [int(r['frame_id']) for r in frames]!=list(range(len(frames))): errors.append('Frame IDs are not contiguous and unique')
        if len({r['filename'] for r in frames})!=len(frames): errors.append('Duplicate frame filenames')
        if len(times)<2: errors.append('Fewer than two frames')
        if np.any(gaps<=0): errors.append('Frame timestamp reset/duplicates')
        fps=manifest['profile']['fps']; requested=manifest['duration_requested_s']
        duration=float(times[-1]-times[0]) if len(times)>1 else 0
        if duration < requested-1.5/fps: errors.append('Useful simulation duration too short')
        missing=max(0,round(requested*fps)-len(times))
        if missing>max(1,.02*requested*fps): errors.append('More than 2% expected frames missing')
        if recording['dropped_queue'] or recording['errors']: errors.append(f'Recorder errors: {recording}')
        for r in frames:
            path=(folder/r['filename']).resolve()
            if not path.is_relative_to(folder.resolve()): raise ValueError('Frame path escapes dataset')
            image=cv2.imread(str(path))
            if image is None or image.shape[:2]!=(cal['height'],cal['width']): errors.append(f"Bad image {r['filename']}"); break
            if float(image.std())<1: errors.append(f"Blank image {r['filename']}"); break
            if manifest.get('timing_required') and r.get('pixel_format')=='RGB_INT8':
                crc=zlib.crc32(cv2.cvtColor(image,cv2.COLOR_BGR2RGB).tobytes())
                if crc!=int(r['pixel_crc32']): errors.append(f"Saved image differs from timed pixels: {r['filename']}"); break
        aligned=align(frames,raw,manifest['max_gap_s'])
        with (folder/'telemetry_aligned.csv').open() as h: saved=list(csv.DictReader(h))
        if len(saved)!=len(aligned): errors.append('Saved aligned telemetry row count differs')
        else:
            for expected,actual in zip(aligned,saved):
                if str(expected['frame_id'])!=actual['frame_id'] or str(expected['valid'])!=actual['valid']:
                    errors.append('Saved aligned telemetry flags/IDs differ from raw recomputation'); break
                if expected['valid'] and any(abs(float(actual[k])-expected[k])>1e-6 for k in ('timestamp','north_m','east_m','down_m','qw','qx','qy','qz')):
                    errors.append('Saved aligned telemetry differs from raw recomputation'); break
        valid=sum(r['valid'] for r in aligned)
        if valid<len(frames): errors.append(f'Unaligned telemetry: {len(frames)-valid} frames')
        streams={}
        orientations={}
        for row in truth:
            for pose in row['poses']:
                streams.setdefault(pose['name'],[]).append((row['timestamp'],pose['position']))
                orientations.setdefault(pose['name'],[]).append((row['timestamp'],pose['quaternion']))
        targets=['car_01']+(['car_02'] if manifest['scenario']['id']=='06' else [])
        colors = dict(zip(targets, car_colors(manifest['scenario']), strict=True))
        cams=[name for name in streams if name.startswith('camera/')]
        required_entities=targets+['dataset_uav']+cams
        if len(cams)!=1: errors.append('Exactly one measured camera pose required')
        truth_valid=0
        for t in times:
            try:
                for name in required_entities: interpolate(streams.get(name,[]),t,manifest['max_gap_s'])
                truth_valid+=1
            except (ValueError,LookupError): pass
        if truth_valid<len(frames): errors.append('Ground truth does not bracket every frame')
        visible={name:0 for name in targets}; rendered={name:0 for name in targets}; measured_motion={}
        if len(cams)==1:
            for t,frame in zip(times,frames):
                try:
                    image=cv2.imread(str(folder/frame['filename']))
                    cp,_=interpolate(streams[cams[0]],t,manifest['max_gap_s'])
                    cq,_=interpolate(orientations[cams[0]],t,manifest['max_gap_s'],True)
                    rotation=quaternion_matrix(cq)
                    for name in targets:
                        point,_=interpolate(streams[name],t,manifest['max_gap_s']); point[2]=0
                        u,v=project(point,cp,rotation,cal['K'])
                        if 0<=u<cal['width'] and 0<=v<cal['height']: visible[name]+=1
                        # Check that the configured body paint reaches the render buffer.
                        radius=max(8,int(cal['K'][0][0]*5/max(1,cp[2])))
                        roi=image[max(0,int(v)-radius):min(cal['height'],int(v)+radius+1),
                                  max(0,int(u)-radius):min(cal['width'],int(u)+radius+1)]
                        if roi.size:
                            b,g,r=cv2.split(roi.astype(float))
                            body, other = (r, b) if colors[name] == 'red' else (b, r)
                            painted = (body > g*1.5) & (body > other*1.5) & (body > 35)
                            if int(painted.sum())>=3: rendered[name]+=1
                except (ValueError,LookupError): pass
            for name,count in visible.items():
                if count<len(frames): errors.append(f'{name} ground reference projects outside {len(frames)-count} frames')
            for name,count in rendered.items():
                if count<.98*len(frames): errors.append(f'{name} procedural {colors[name]} body absent from {len(frames)-count} projected image regions (render/occlusion check)')
        if len(times):
            for name in targets+['dataset_uav']:
                try:
                    first,_=interpolate(streams[name],times[0],manifest['max_gap_s'])
                    last,_=interpolate(streams[name],times[-1],manifest['max_gap_s'])
                    measured_motion[name]={'first_enu_m':first.tolist(),'last_enu_m':last.tolist(),'displacement_m':float(np.linalg.norm(last-first))}
                except (ValueError,LookupError,KeyError): pass
        sid=manifest['scenario']['id']
        if sid in ('04','05','06') and any(measured_motion.get(n,{}).get('displacement_m',0)<5 for n in targets):
            errors.append('Moving scenario target did not move at least 5 m in measured ground truth')
        capture=cv2.VideoCapture(str(folder/'video.mp4')); decoded=0
        while capture.read()[0]: decoded+=1
        capture.release()
        if decoded!=len(frames): errors.append(f'MP4 frame count {decoded} differs from index {len(frames)}')
        clock=manifest.get('clock_verification',{})
        if not clock.get('source_verified'): errors.append('PX4 source-time mapping unverified')
        rates={}
        for kind in ('LOCAL_POSITION_NED','ATTITUDE_QUATERNION','ODOMETRY'):
            stamps=np.array([r['source_timestamp_s'] for r in raw if r['type']==kind])
            diffs=np.diff(stamps)
            rates[kind]={'samples':len(stamps),'source_hz':float(1/np.median(diffs)) if len(diffs) and np.median(diffs)>0 else None,
                'maximum_interval_s':float(max(diffs)) if len(diffs) else None,
                'coverage_s':[float(stamps[0]),float(stamps[-1])] if len(stamps) else None}
        # Arrival-correspondence diagnostic only: independent queues mean this
        # cannot estimate physical exposure delay or prove clock accuracy.
        clocks=read_jsonl(folder/'clock_samples.jsonl')
        arrival_clock=[(r['received_monotonic_s'],[r['simulation_s']]) for r in clocks]
        offsets=[]
        for r in raw:
            if r['type']!='ATTITUDE_QUATERNION': continue
            try:
                observed,_=interpolate(arrival_clock,r['received_monotonic_s'],1)
                offsets.append((r['source_timestamp_s'],r['source_timestamp_s']-float(observed[0])))
            except (LookupError,ValueError): pass
        correspondence={'method':'PX4 source minus Gazebo simulation clock interpolated at host receive time; transport-delay contaminated',
            'median_delta_s':float(np.median([d for _,d in offsets])) if offsets else None,
            'p95_abs_delta_s':float(np.percentile([abs(d) for _,d in offsets],95)) if offsets else None,
            'exposure_uncertainty_s':None}
        if len(offsets)>2 and offsets[-1][0]>offsets[0][0]:
            correspondence['apparent_drift_s_per_s']=float(np.polyfit(np.array(offsets)[:,0],np.array(offsets)[:,1],1)[0])
        if not offsets or correspondence['p95_abs_delta_s']>1: errors.append('PX4/Gazebo clock correspondence missing or inconsistent by over 1s')
        warnings+=['CFR MP4 is a preview; frame_index.csv is authoritative']
        if not manifest.get('timing_required'):
            warnings+=['Legacy capture: exposure and estimator latency were not instrumented']
        report.update(frame_count=len(frames),duration_sim_s=duration,nominal_missing_frames=missing,
            max_frame_interval_s=float(max(gaps)) if len(gaps) else None,
            measured_camera_hz=(len(times)-1)/duration if duration else 0,
            telemetry_valid_fraction=valid/max(1,len(frames)),truth_valid_fraction=truth_valid/max(1,len(frames)),
            clock_verification=clock)
        report.update(stream_rates=rates,clock_correspondence=correspondence)
        report.update(projected_target_coverage={name:count/max(1,len(frames)) for name,count in visible.items()},
            rendered_target_coverage={name:count/max(1,len(frames)) for name,count in rendered.items()},measured_motion=measured_motion)
    except (ValueError,KeyError,OSError,TypeError) as exc: errors.append(str(exc))
    report['valid']=not errors
    if write: write_json(folder/'validation_report.json',report)
    return report
