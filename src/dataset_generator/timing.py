"""Auditable camera render and estimator sample-age measurements.

Simulation time and host monotonic time are deliberately never subtracted.
ULog sample age is not a benchmark of wall-clock CPU execution time.
"""
import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from .common import write_json
from .validation import read_jsonl


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values): return {'count': 0}
    if not np.all(np.isfinite(values)): raise ValueError('Nonfinite timing measurement')
    return dict(count=len(values), min=float(np.min(values)), median=float(np.median(values)),
                p95=float(np.percentile(values,95)), max=float(np.max(values)))


def estimator_latency(folder, start, end):
    from pyulog import ULog
    names = ['vehicle_attitude','vehicle_local_position','vehicle_odometry','estimator_status','estimator_selector_status']
    values = {name: [] for name in names}
    evidence = []
    for path in sorted((folder/'px4').rglob('*.ulg')):
        log = ULog(str(path), message_name_filter_list=names)
        evidence.append({'path':str(path.relative_to(folder)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'dropout_count':len(log.dropouts)})
        for dataset in log.data_list:
            if dataset.name not in values or dataset.multi_id != 0: continue
            data = dataset.data
            if dataset.name=='estimator_selector_status':
                capture=(data['timestamp']*1e-6>=start)&(data['timestamp']*1e-6<=end)
                values[dataset.name].extend(data['primary_instance'][capture].tolist())
                continue
            sample = data['timestamp_sample'].astype(np.float64)*1e-6
            publication = data['timestamp'].astype(np.float64)*1e-6
            mask = (sample >= start) & (sample <= end)
            values[dataset.name].extend((publication[mask]-sample[mask]).tolist())
    return {'clock':'PX4 shared simulation seconds',
            'method':'ULog publication timestamp minus timestamp_sample, instance 0, capture window only',
            'output_sample_age_s':{name:distribution(values[name]) for name in names[:3]},
            'delayed_fusion_horizon_age_s':distribution(values['estimator_status']),
            'selected_estimator_instances':sorted(set(values['estimator_selector_status'])),
            'note':'The EKF output predictor brings pose to the current IMU sample. Do not subtract the delayed fusion horizon from pose timestamps. Wall-clock EKF execution duration is not measured by these simulation-clock fields.',
            'logs':evidence}


def audit_timing(folder, output=None):
    folder = Path(folder)
    with (folder/'frame_index.csv').open() as handle: frames=list(csv.DictReader(handle))
    if not frames: raise ValueError('No captured frames')
    manifest=json.loads((folder/'manifest.json').read_text())
    errors=[]
    camera_path=folder/'camera_timing.jsonl'
    camera=read_jsonl(camera_path) if camera_path.exists() else []
    index={}
    for row in camera:
        key=(row['scene_sim_ns'],row['pixel_crc32'],row['width'],row['height'])
        index.setdefault(key,[]).append(row)
    camera_rows=[]; missing=0
    for frame in frames:
        t=float(frame['capture_sim_s'])
        key=(round(t*1e9),int(frame.get('pixel_crc32',-1)),int(frame['width']),int(frame['height']))
        matches=index.get(key,[])
        if len(matches)!=1:
            missing+=1; continue
        source=matches[0]
        camera_rows.append({'frame_id':int(frame['frame_id']),
            'header_minus_render_scene_s':t-source['scene_sim_ns']*1e-9,
            'render_cycle_wall_s':source['render_end_monotonic_s']-source['render_begin_monotonic_s'],
            'render_begin_to_image_callback_wall_s':float(frame['received_monotonic_s'])-source['render_begin_monotonic_s'],
            'image_delivery_lower_bound_wall_s':max(0,float(frame['received_monotonic_s'])-source['render_end_monotonic_s']),
            'probe_overhead_wall_s':source['probe_end_monotonic_s']-source['render_end_monotonic_s']})
    if missing: errors.append(f'{missing} frames lack unique render-time/pixel-checksum evidence')
    pairs_path=folder/'synchronized_frames.jsonl'
    pairs=read_jsonl(pairs_path) if pairs_path.exists() else []
    if [p['frame_id'] for p in pairs]!=[int(f['frame_id']) for f in frames]:
        errors.append('Live pairing frame IDs/count differ from captured images')
    invalid=sum(not p['valid'] for p in pairs)
    if invalid: errors.append(f'{invalid} live frame/telemetry pairs unavailable')
    # Recompute from the independent raw log; a zero resampled timestamp error
    # alone cannot demonstrate synchronization or validate a stale pose.
    from .alignment import align
    raw=read_jsonl(folder/'telemetry_raw.jsonl')
    reference=align(frames,raw,manifest['max_gap_s'])
    for pair,expected in zip(pairs,reference):
        if pair['valid'] and (not expected['valid'] or expected['pose_time_source']!='ODOMETRY.timestamp_sample'
            or any(not np.isfinite(pair[k]) or abs(pair[k]-expected[k])>1e-8 for k in ('timestamp','north_m','east_m','down_m','qw','qx','qy','qz'))):
            errors.append('Live pose differs from raw sample-time recomputation'); break
    limits={'max_bracket_sim_s':manifest['max_gap_s'],'max_pair_wait_wall_s':manifest.get('max_pair_wait_wall_s',.5),
            'max_output_sample_age_sim_s':.012}
    good=[p for p in pairs if p['valid']]
    for p in good:
        if p['pairing_wait_wall_s']<0 or p['pairing_wait_wall_s']>limits['max_pair_wait_wall_s']:
            errors.append('Live pairing exceeded deadline'); break
        if p['position_gap_s']>limits['max_bracket_sim_s']+1e-8:
            errors.append('Live pairing exceeded bracket bound'); break
    for row in camera_rows:
        if row['render_cycle_wall_s']<0 or row['render_begin_to_image_callback_wall_s']<0:
            errors.append('Invalid render/arrival monotonic clock ordering'); break
    estimator=estimator_latency(folder,float(frames[0]['capture_sim_s']),float(frames[-1]['capture_sim_s']))
    if any(log['dropout_count'] for log in estimator['logs']): errors.append('ULog has dropouts; latency maxima may be incomplete')
    if any(i!=0 for i in estimator['selected_estimator_instances']): errors.append('Estimator instance changed; instance-0 timing audit is insufficient')
    for name in ('vehicle_attitude','vehicle_local_position','vehicle_odometry'):
        stats=estimator['output_sample_age_s'][name]
        if not stats['count']: errors.append(f'Missing estimator timing evidence: {name}')
        elif stats['min']<0 or stats['max']>limits['max_output_sample_age_sim_s']+1e-8:
            errors.append(f'Estimator sample age exceeds bound: {name}')
    physics=ET.parse(folder/'world.sdf').find('.//physics/max_step_size')
    step=float(physics.text) if physics is not None else None
    report={'valid':not errors,'errors':errors,'frame_count':len(frames),'limits':limits,
        'simulation_step_s':step,
        'resolution_note':'Equal simulation timestamps do not mean zero wall-clock compute latency. Sub-step sample/publication delay cannot be resolved by the stepped simulation clock.',
        'camera':{'matched_frames':len(camera_rows),'unmatched_frames':missing,
            'method':'PostRender scene simulation timestamp and CRC32 of actual RGB render buffer must match the received image. Host steady-clock probes bracket rendering/publication; delivery latency lies between image_delivery_lower_bound and render_begin_to_image_callback. The probe adds one readback and forces scene updates at physics frequency.',
            'exposure_model':'Instantaneous virtual image of a frozen simulation scene. Render duration is not shutter exposure. No physical shutter/rolling-shutter integration is simulated or measured.',
            **{k:distribution([r[k] for r in camera_rows]) for k in ('header_minus_render_scene_s','render_cycle_wall_s','render_begin_to_image_callback_wall_s','image_delivery_lower_bound_wall_s','probe_overhead_wall_s')}},
        'pairing':{'valid_frames':len(good),'invalid_frames':invalid,
            **{k:distribution([p[k] for p in good]) for k in ('nearest_sample_delta_s','position_gap_s','pairing_wait_wall_s','latest_endpoint_arrival_delta_wall_s')}},
        'estimator':estimator}
    write_json(output or folder/'timing_report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit_timing(args.dataset,args.output)
    print(json.dumps(result,indent=2))
    raise SystemExit(not result['valid'])
