"""Repeat the real framework on prepared data; truth is used only for scoring."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .alignment import interpolate
from .common import write_json
from .evaluate import ground_intersection, metrics
from .geolocation_experiment import associate
from .prepare_framework import prepare
from .scene import project
from .validation import read_jsonl
from uav_monitoring.config import PipelineConfig
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.synchronization import quaternion_matrix
from uav_monitoring.telemetry import TelemetrySeries


def to_enu(latitude, longitude, origin):
    """Inverse of the framework's documented local WGS84 offset convention."""
    lat = math.radians(origin['latitude'])
    e2 = 6.69437999014e-3
    denominator = math.sqrt(1-e2*math.sin(lat)**2)
    prime = 6378137.0/denominator
    meridian = 6378137.0*(1-e2)/denominator**3
    return np.array([math.radians((longitude-origin['longitude']+180)%360-180)*prime*math.cos(lat),
                     math.radians(latitude-origin['latitude'])*meridian, 0.])


def range_metrics(errors, expected_count):
    """Summarize signed residuals and the distribution of their magnitudes."""
    absolute = np.abs(errors)
    return {
        'rmse_m': float(np.sqrt(np.mean(np.square(absolute)))) if errors else None,
        'bias_m': float(np.mean(errors)) if errors else None,
        'median_absolute_error_m': float(np.median(absolute)) if errors else None,
        'p90_absolute_error_m': float(np.percentile(absolute, 90)) if errors else None,
        'max_absolute_error_m': float(np.max(absolute)) if errors else None,
        'valid_count': len(errors),
        'expected_count': expected_count,
        'coverage': len(errors) / expected_count if expected_count else None,
    }


def score(folder, prepared, predictions):
    """Score ground position and optical slant range from completed predictions."""
    cal = json.loads((folder/'calibration.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    mapping = read_jsonl(prepared/'frame_mapping.jsonl')
    records = read_jsonl(predictions)
    if len(records) != len(mapping):
        raise ValueError('Framework did not process every prepared frame')
    if not mapping:
        raise ValueError('Prepared frame mapping is empty')
    histories = {}
    for row in read_jsonl(folder/'ground_truth.jsonl'):
        for pose in row['poses']:
            h = histories.setdefault(pose['name'], {'position': [], 'quaternion': []})
            for key in h:
                h[key].append((row['timestamp'], pose[key]))
    cameras = [name for name in histories if name.startswith('camera/')]
    if len(cameras) != 1:
        raise ValueError('Exactly one ground truth camera required')
    targets = sorted(name for name in histories if name.startswith('car_'))
    if not targets:
        raise ValueError('No ground truth cars found')
    mesh = ET.parse(folder/'assets/car.dae')
    ns = {'c':'http://www.collada.org/2005/11/COLLADASchema'}
    vertices = np.unique(np.fromstring(mesh.find(".//c:source[@id='positions']/c:float_array",ns).text,
                                     sep=' ').reshape(-1,3), axis=0)
    K = cal['K']
    geo = FlatGroundGeolocator(CameraModel(cal['width'],cal['height'],K[0][0],K[1][1],K[0][2],K[1][2]))
    telemetry = TelemetrySeries.from_csv(prepared/'telemetry.csv')
    modes = ('oracle_pixel_oracle_pose', 'oracle_pixel_px4_pose',
             'detector_pixel_oracle_pose', 'detector_pixel_px4_pose')
    errors = {m: {target: [] for target in targets} for m in modes}
    valid = {m: {target: set() for target in targets} for m in modes}
    range_errors = {name: {mode: [] for mode in modes} for name in targets}
    paired_range_errors = {mode: [] for mode in modes}
    times = [f['video_timestamp_s'] for f in mapping]
    unavailable = detections = matched = 0
    previous_ids = {}; id_switches = {target: 0 for target in targets}
    seen_ids = set()
    match_gaps = {target: [] for target in targets}
    details = []
    for index, (frame, record) in enumerate(zip(mapping, records, strict=True)):
        t, pts = frame['capture_sim_s'], frame['video_timestamp_s']
        if record['frame_id'] != frame['frame_id'] or not math.isclose(record['timestamp'], pts, rel_tol=0, abs_tol=1e-8):
            raise ValueError('Framework output frame/time differs from prepared mapping')
        if record['synchronization']['status'] != 'interpolated':
            unavailable += 1
            sample = None
        else:
            sample = telemetry.interpolate(pts)

        def pose(name):
            h = histories[name]
            p, _ = interpolate(h['position'],t,manifest['max_gap_s'])
            q, _ = interpolate(h['quaternion'],t,manifest['max_gap_s'],True)
            return p, quaternion_matrix(q)

        camera, rotation = pose(cameras[0])
        truths, rectangles = {}, {}
        for name in targets:
            position, orientation = pose(name)
            truths[name] = position.copy(); truths[name][2] = 0
            pixels = np.array([project(position+orientation@v,camera,rotation,K) for v in vertices])
            lo, hi = pixels.min(axis=0), pixels.max(axis=0)
            rectangles[name] = [max(0,lo[0]),max(0,lo[1]),min(cal['width'],hi[0]),min(cal['height'],hi[1])]
        cars = [d for d in record['targets'] if d['class']=='car']
        boxes = [[d['bbox'][k] for k in ('x1','y1','x2','y2')] for d in cars]
        associations = associate(boxes,rectangles)
        detections += len(cars); matched += len(associations)
        active_ids = {car['tracking_id'] for car in cars if car['tracking_id'] is not None}
        detail = {'frame_id': frame['frame_id'], 'targets': {}, 'car_tracks': {
            'active_ids': len(active_ids), 'new_ids': len(active_ids - seen_ids),
        }}
        seen_ids.update(active_ids)
        for name, truth in truths.items():
            detail['targets'][name] = {'slant_range': {
                'reference_m': float(np.linalg.norm(truth - camera)), 'modes': {},
            }}

        def add(mode, name, estimate):
            error = float(np.linalg.norm((estimate-truths[name])[:2]))
            errors[mode][name].append(error); valid[mode][name].add(pts)
            detail['targets'][name][mode+'_error_m'] = error

        def add_range(mode, name, estimate):
            observation = detail['targets'][name]['slant_range']
            residual = estimate - observation['reference_m']
            range_errors[name][mode].append(residual)
            observation['modes'][mode] = {'estimate_m': estimate, 'error_m': residual}

        def intersect(u, v):
            try:
                return ground_intersection(u, v, camera, rotation, K)
            except ValueError:  # The ray can miss the ground at oblique angles.
                return None

        for name, truth in truths.items():
            u,v = project(truth,camera,rotation,K)
            oracle_point = intersect(u, v)
            if oracle_point is not None:
                add('oracle_pixel_oracle_pose', name, oracle_point)
                add_range('oracle_pixel_oracle_pose', name, float(np.linalg.norm(oracle_point - camera)))
            if sample is not None:
                try:
                    location = geo.locate(u, v, sample)
                except ValueError:
                    continue
                add('oracle_pixel_px4_pose', name, to_enu(location.latitude,location.longitude,cal['origin']))
                add_range('oracle_pixel_px4_pose', name, location.slant_range_m)
        for detection_index, name in associations.items():
            detection = cars[detection_index]; x1,y1,x2,y2 = boxes[detection_index]
            center = ((x1+x2)/2, (y1+y2)/2)
            ground_point = intersect(*center)
            if ground_point is not None:
                add('detector_pixel_oracle_pose', name, ground_point)
            pixel = detection.get('geolocation_pixel')
            anchor = (pixel['u'], pixel['v']) if pixel else center
            anchor_point = ground_point if anchor == center else intersect(*anchor)
            if anchor_point is not None:
                add_range('detector_pixel_oracle_pose', name, float(np.linalg.norm(anchor_point - camera)))
            if detection['latitude'] is not None:
                add('detector_pixel_px4_pose',name,
                    to_enu(detection['latitude'],detection['longitude'],cal['origin']))
            slant_range = detection.get('slant_range_m')
            if sample is not None and type(slant_range) in (int, float) and math.isfinite(slant_range) and slant_range > 0:
                add_range('detector_pixel_px4_pose', name, slant_range)
            track_id = detection['tracking_id']
            if track_id is not None:
                if name in previous_ids:
                    previous_id, previous_index = previous_ids[name]
                    if previous_id != track_id:
                        id_switches[name] += 1
                    if index - previous_index > 1:
                        previous_frame = mapping[previous_index]
                        match_gaps[name].append({
                            'before_frame_id': previous_frame['frame_id'],
                            'after_frame_id': frame['frame_id'],
                            'missing_frames': index - previous_index - 1,
                            'elapsed_s': pts - previous_frame['video_timestamp_s'],
                            'before_tracking_id': previous_id,
                            'after_tracking_id': track_id,
                            'same_id': previous_id == track_id,
                        })
                previous_ids[name] = track_id, index
            detail['targets'][name]['tracking_id'] = track_id
        for target_detail in detail['targets'].values():
            estimates = target_detail['slant_range']['modes']
            if len(estimates) == len(modes):
                for mode, estimate in estimates.items():
                    paired_range_errors[mode].append(estimate['error_m'])
        details.append(detail)
    aggregate = {}
    for mode in modes:
        values = [e for name in targets for e in errors[mode][name]]
        aggregate[mode] = {
            'rmse_m':float(np.sqrt(np.mean(np.square(values)))) if values else None,
            'median_m':float(np.median(values)) if values else None,
            'p90_m':float(np.percentile(values,90)) if values else None,
            'max_m':max(values) if values else None,
            'valid_count':len(values), 'expected_count':len(times)*len(targets),
            'coverage':len(values)/(len(times)*len(targets))}
    per_target = {name:{mode:metrics(errors[mode][name],len(times),times,valid[mode][name])
                       for mode in modes} for name in targets}
    expected_ranges = len(times) * len(targets)
    slant_range = {
        'reference': 'Euclidean distance from true Gazebo optical centre to car model ground-centre at z=0',
        'error_definition': 'estimate minus reference; positive bias means overestimated range',
        'aggregate': {
            mode: range_metrics([e for name in targets for e in range_errors[name][mode]], expected_ranges)
            for mode in modes
        },
        'paired_aggregate': {
            mode: range_metrics(paired_range_errors[mode], expected_ranges) for mode in modes
        },
        'per_target': {
            name: {mode: range_metrics(range_errors[name][mode], len(times)) for mode in modes}
            for name in targets
        },
    }
    return {'aggregate':aggregate, 'per_target':per_target, 'frames':len(times),
            'slant_range': slant_range,
            'car_tracking': {
                'unique_ids': len(seen_ids),
                'max_active_ids_per_frame': max(row['car_tracks']['active_ids'] for row in details),
                'max_new_ids_per_frame': max(row['car_tracks']['new_ids'] for row in details),
                'gaps_between_unambiguous_matches': match_gaps,
            },
            'unavailable_telemetry_frames':unavailable, 'detected_cars':detections,
            'matched_cars':matched, 'id_changes_between_unambiguous_matches':id_switches,
            'association':'mutually unique full-mesh projected bbox IoU >= .25; ambiguous overlap excluded',
            'reference':'Gazebo model ground-centre z=0; detector uses bbox centre proxy',
            'samples':details}


def benchmark(datasets, output, model, repeats=3):
    if repeats < 2:
        raise ValueError('At least two repeated runs required')
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    model = Path(model).resolve()
    results = []
    for dataset in datasets:
        dataset = Path(dataset).resolve()
        label = dataset.parent.parent.name+'_'+dataset.parent.name
        work = output/label; work.mkdir()
        print('Preparing '+label,flush=True)
        prepared = work/'prepared'
        preparation = prepare(dataset,prepared)
        runs = []
        for repeat in range(1,repeats+1):
            run = work/f'repeat_{repeat:02d}'; run.mkdir()
            config = PipelineConfig(video_path=prepared/'video.avi',telemetry_path=prepared/'telemetry.csv',
                                    model=str(model), classes=(3,5,8), device='cpu',
                                    horizontal_fov_deg=preparation['horizontal_fov_deg'],
                                    vertical_fov_deg=preparation['vertical_fov_deg'],
                                    max_sync_gap_s=preparation['max_sync_gap_s'],
                                    output_jsonl=run/'targets.jsonl',
                                    output_video=run/'annotated.mp4' if repeat==1 else None)
            # Fresh YOLO + BoT-SORT state on each repetition. No cached detections.
            summary = VideoPipeline(config).run()
            evaluation = score(dataset,prepared,run/'targets.jsonl')
            write_json(run/'evaluation.json',evaluation)
            stable = [{k:r[k] for k in ('frame_id','timestamp','uav','targets','synchronization')}
                      for r in read_jsonl(run/'targets.jsonl')]
            result = {'repeat':repeat,'pipeline':summary.as_dict(),
                      'prediction_sha256':hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest(),
                      'aggregate':evaluation['aggregate'],'per_target':evaluation['per_target'],
                      'slant_range':evaluation['slant_range'],
                      'car_tracking':evaluation['car_tracking'],
                      'unavailable_telemetry_frames':evaluation['unavailable_telemetry_frames'],
                      'id_changes':evaluation['id_changes_between_unambiguous_matches']}
            runs.append(result)
            write_json(run/'summary.json',result)
            print(label+' repeat '+str(repeat)+': '+json.dumps(evaluation['aggregate']['detector_pixel_px4_pose']),flush=True)
        results.append({'dataset':str(dataset),'preparation':preparation,'runs':runs,
                        'identical_predictions_across_repeats':len({r['prediction_sha256'] for r in runs})==1})
        write_json(output/'report.json',{'datasets':results,'model':str(model),
                   'weights_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),
                   'repeats':repeats,'framework':'unmodified VideoPipeline + YOLO + BoT-SORT',
                   'limitations':['Repeated processing of fixed recordings is not repeated simulation capture.',
                                  'Error is conditional on conservative image association; read coverage and gaps.',
                                  'Oracle inputs are diagnostic scores only, never detector pipeline inputs.',
                                  'No clock offset fitted to ground truth; no detector or EKF retraining.']})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    benchmark(args.dataset,args.output,args.model,args.repeats)
