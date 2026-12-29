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
from .geolocation_experiment import associate, iou
from .prepare_framework import prepare
from .scene import project
from .stages import stage_metrics
from .validation import read_jsonl
from uav_monitoring.config import PipelineConfig
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.synchronization import quaternion_matrix
from uav_monitoring.telemetry import TelemetrySeries
from uav_monitoring.uncertainty import CHI2_95


def to_enu(latitude, longitude, origin):
    """Inverse of the framework's documented local WGS84 offset convention."""
    lat = math.radians(origin['latitude'])
    e2 = 6.69437999014e-3
    denominator = math.sqrt(1-e2*math.sin(lat)**2)
    prime = 6378137.0/denominator
    meridian = 6378137.0*(1-e2)/denominator**3
    return np.array([math.radians((longitude-origin['longitude']+180)%360-180)*prime*math.cos(lat),
                     math.radians(latitude-origin['latitude'])*meridian, 0.])


def observation_status(name, rectangles, boxes, associations, cars):
    for index, target in associations.items():
        if target == name:
            return 'located' if cars[index].get('latitude') is not None else 'no_coordinate'
    if not boxes:
        return 'no_car_prediction'
    if any(iou(box, rectangles[name]) >= .25 for box in boxes):
        return 'ambiguous_match'
    return 'no_overlapping_car'


def score(folder, prepared, predictions, *, tracking_inputs=None):
    """Consume completed predictions; never feed reference poses to inference."""
    cal = json.loads((folder/'calibration.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    mapping = read_jsonl(prepared/'frame_mapping.jsonl')
    records = read_jsonl(predictions)
    if len(records) != len(mapping):
        raise ValueError('Framework did not process every prepared frame')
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
    times = [f['video_timestamp_s'] for f in mapping]
    unavailable = detections = matched = 0
    previous_ids = {}; id_switches = {target: 0 for target in targets}
    details = []
    counts = {}
    mahalanobis_sq = []
    for frame, record in zip(mapping, records, strict=True):
        t, pts = frame['capture_sim_s'], frame['video_timestamp_s']
        if record['frame_id'] != frame['frame_id'] or abs(record['timestamp']-pts)>1e-8:
            raise ValueError('Framework output frame/time differs from prepared mapping')
        if record['synchronization']['status'] != 'interpolated':
            unavailable += 1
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
        if tracking_inputs is not None:
            # TrackEval needs all tracked boxes, including false positives.
            tracked = {}
            for car, box in zip(cars, boxes, strict=True):
                tid = car['tracking_id']
                if tid is not None:
                    if tid in tracked:
                        raise ValueError('Duplicate car track ID in a frame')
                    tracked[tid] = box
            visible = {k: b for k, b in rectangles.items() if b[2] > b[0] and b[3] > b[1]}
            tracking_inputs.append((visible, tracked))
        associations = associate(boxes,rectangles)
        raw_matches = None
        if record.get('detector_boxes') is not None:
            raw_boxes = [d['bbox'] for d in record['detector_boxes'] if d['category']=='car']
            raw_matches = set(associate(raw_boxes, rectangles).values())
        detections += len(cars); matched += len(associations)
        detail = {'frame_id':frame['frame_id'], 'targets':{}}

        def add(mode, name, estimate):
            error = float(np.linalg.norm((estimate-truths[name])[:2]))
            errors[mode][name].append(error); valid[mode][name].add(pts)
            detail['targets'].setdefault(name,{})[mode+'_error_m'] = error
            detail['targets'][name][mode+'_en_m'] = (estimate-truths[name])[:2].tolist()

        for name, truth in truths.items():
            status = observation_status(name, rectangles, boxes, associations, cars)
            counts[status] = counts.get(status, 0) + 1
            detail['targets'][name] = {'status': status,
                'raw_match': None if raw_matches is None else name in raw_matches}
            u,v = project(truth,camera,rotation,K)
            add('oracle_pixel_oracle_pose', name, ground_intersection(u,v,camera,rotation,K))
            location = geo.locate(u,v,sample)
            add('oracle_pixel_px4_pose', name, to_enu(location.latitude,location.longitude,cal['origin']))
        for index,name in associations.items():
            detection = cars[index]; x1,y1,x2,y2 = boxes[index]
            pixel = detection.get('geolocation_pixel', {})
            add('detector_pixel_oracle_pose',name,
                ground_intersection(pixel.get('u', (x1+x2)/2),pixel.get('v', (y1+y2)/2),
                                    camera,rotation,K))
            if detection['latitude'] is not None and detection['longitude'] is not None:
                add('detector_pixel_px4_pose',name,
                    to_enu(detection['latitude'],detection['longitude'],cal['origin']))
                if detection.get('uncertainty'):
                    cov = np.asarray(detection['uncertainty']['covariance_ne_m2'])
                    target = detail['targets'][name]
                    ne = np.array(target['detector_pixel_px4_pose_en_m'][::-1])
                    d2 = float(ne @ np.linalg.solve(cov, ne))
                    target['mahalanobis_sq'] = d2
                    target['ellipse_area_factor_m2'] = math.pi * math.sqrt(float(np.linalg.det(cov)))
                    mahalanobis_sq.append(d2)
            track_id = detection['tracking_id']
            if track_id is not None:
                if name in previous_ids and previous_ids[name] != track_id:
                    id_switches[name] += 1
                previous_ids[name] = track_id
            detail['targets'].setdefault(name,{})['tracking_id'] = track_id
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
    return {'aggregate':aggregate, 'per_target':per_target, 'frames':len(times),
            'stage_metrics':stage_metrics(details),
            'uncertainty_check':dict(evaluated=len(mahalanobis_sq),
                located=counts.get('located',0),
                inside_95=sum(x <= CHI2_95 for x in mahalanobis_sq),
                fraction_95=float(np.mean(np.array(mahalanobis_sq) <= CHI2_95)) if mahalanobis_sq else None),
            'observation_counts':counts, 'unmatched_car_predictions':detections-matched,
            'unavailable_telemetry_frames':unavailable, 'detected_cars':detections,
            'matched_cars':matched, 'id_changes_between_unambiguous_matches':id_switches,
            'association':'mutually unique full-mesh projected bbox IoU >= .25; ambiguous overlap excluded',
            'reference':'Gazebo model ground-centre z=0; use recorded detector anchor, default box centre',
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
            config = PipelineConfig(video_path=prepared/'video.avi',telemetry_path=prepared/'telemetry.csv',strict=True,
                                    model=str(model), classes=(3,5,8), device='cpu',
                                    horizontal_fov_deg=preparation['horizontal_fov_deg'],
                                    vertical_fov_deg=preparation['vertical_fov_deg'],
                                    max_sync_gap_s=preparation['max_sync_gap_s'],
                                    output_jsonl=run/'targets.jsonl',
                                    output_video=run/'annotated.mp4' if repeat==1 else None)
            # Fresh YOLO + BoT-SORT state on each repetition. No cached detections.
            summary = VideoPipeline(config).run()
            summary.require_complete()
            evaluation = score(dataset,prepared,run/'targets.jsonl')
            write_json(run/'evaluation.json',evaluation)
            stable = [{k:r[k] for k in ('frame_id','timestamp','uav','targets','synchronization')}
                      for r in read_jsonl(run/'targets.jsonl')]
            result = {'repeat':repeat,'pipeline':summary.as_dict(),
                      'prediction_sha256':hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest(),
                      'aggregate':evaluation['aggregate'],'per_target':evaluation['per_target'],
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
