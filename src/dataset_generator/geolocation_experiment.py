"""Evaluate cached aerial detections without using truth in coordinate prediction."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from detection_lab.core import iou
from .alignment import align, interpolate
from .common import write_json
from .evaluate import ground_intersection, metrics
from .scene import project
from .validation import read_jsonl
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.synchronization import quaternion_matrix, quaternion_euler
from uav_monitoring.telemetry import TelemetrySample


def associate(boxes, projected_boxes, threshold=.25):
    """Conservative image-space matching; reject competing detections/targets."""
    candidates = {i: [name for name, box in projected_boxes.items()
                      if iou(pred, box) >= threshold] for i, pred in enumerate(boxes)}
    counts = {name: sum(name in choices for choices in candidates.values())
              for name in projected_boxes}
    return {i: choices[0] for i, choices in candidates.items()
            if len(choices) == 1 and counts[choices[0]] == 1}


def estimated_pose(row, calibration):
    ned_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    body = ned_enu @ quaternion_matrix([row[k] for k in ('qw','qx','qy','qz')]) @ np.diag([1,-1,-1])
    pitch = calibration['camera_pitch_body_flu_rad']
    mount = np.array([[math.cos(pitch),0,math.sin(pitch)],[0,1,0],[-math.sin(pitch),0,math.cos(pitch)]])
    position = ned_enu @ np.array([row[k] for k in ('north_m','east_m','down_m')]) + body @ calibration['camera_translation_body_flu_m']
    return position, body @ mount


def estimate_pixel(u, v, row, calibration, geolocator):
    """Only calibrated imagery and estimated PX4 pose enter this function."""
    position, rotation = estimated_pose(row, calibration)
    if abs(calibration['camera_pitch_body_flu_rad'] - math.pi/2) < 1e-8:
        angles = quaternion_euler([row[k] for k in ('qw','qx','qy','qz')])
        origin = calibration['origin']
        sample = TelemetrySample(row['timestamp'], origin['latitude'], origin['longitude'], position[2], *angles)
        result = geolocator.locate(u, v, sample)
        return position + np.array([result.east_m, result.north_m, -position[2]])
    return ground_intersection(u, v, position, rotation, calibration['K'])


def run_scenario(folder, predictions_folder, output):
    output.mkdir()
    calibration = json.loads((folder/'calibration.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    cache_report = json.loads((predictions_folder/'report.json').read_text())
    config = json.loads((predictions_folder/'config.json').read_text())
    weight_hash = hashlib.sha256(Path(config['weights']).read_bytes()).hexdigest()
    if weight_hash != cache_report['weights_sha256']:
        raise ValueError('Cached detection checkpoint hash mismatch')
    with (folder/'frame_index.csv').open() as stream:
        frames = list(csv.DictReader(stream))
    predictions = read_jsonl(predictions_folder/'predictions.jsonl')
    if len(predictions) != len(frames):
        raise ValueError('Cached detection/frame count mismatch')
    aligned = align(frames, read_jsonl(folder/'telemetry_raw.jsonl'), manifest['max_gap_s'])
    histories = {}
    for row in read_jsonl(folder/'ground_truth.jsonl'):
        for pose in row['poses']:
            history = histories.setdefault(pose['name'], {'position':[], 'quaternion':[]})
            for key in history:
                history[key].append((row['timestamp'], pose[key]))
    camera_names = [name for name in histories if name.startswith('camera/')]
    if len(camera_names) != 1:
        raise ValueError('Exactly one camera truth stream is required')
    targets = sorted(name for name in histories if name.startswith('car_'))
    mesh = ET.parse(folder/'assets/car.dae')
    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
    vertices = np.fromstring(mesh.find(".//c:source[@id='positions']/c:float_array", ns).text, sep=' ').reshape(-1,3)
    vertices = np.unique(vertices, axis=0)
    K = calibration['K']
    geolocator = FlatGroundGeolocator(CameraModel(calibration['width'], calibration['height'], K[0][0], K[1][1], K[0][2], K[1][2]))
    mode_names = ('oracle_pixel_oracle_pose', 'oracle_pixel_px4_pose',
                  'oracle_pixel_px4_pose_matched', 'detector_pixel_oracle_pose', 'detector_pixel_px4_pose')
    errors = {name: {target: [] for target in targets} for name in mode_names}
    valid_times = {name: {target: set() for target in targets} for name in mode_names}
    times = [float(frame['capture_sim_s']) for frame in frames]
    digest = hashlib.sha256()
    writer = cv2.VideoWriter(str(output/'geolocation.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                            1/float(np.median(np.diff(times))), (calibration['width'],calibration['height']))
    if not writer.isOpened():
        raise RuntimeError('Cannot create geolocation video')
    total_detections = total_estimates = total_matched = 0
    crosscheck = []
    try:
        with (output/'predicted_coordinates.jsonl').open('w') as prediction_log, (output/'evaluation_samples.jsonl').open('w') as evaluation_log:
            for index, (frame, cached, telemetry, t) in enumerate(zip(frames, predictions, aligned, times, strict=True)):
                filename = Path(frame['filename']).name
                if cached['frame'] != filename:
                    raise ValueError('Cached detection filename mismatch')
                image = cv2.imread(str(folder/frame['filename']))
                if image is None:
                    raise ValueError('Cannot decode source image')
                digest.update(filename.encode()); digest.update(str(image.shape).encode()); digest.update(image.tobytes())
                detections = [p for p in cached['detections'] if cache_report['class_names'][str(p['class_id'])] == 'car']
                total_detections += len(detections)
                estimates = []
                # Compute and save predictions BEFORE any ground-truth association.
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']; u, v = (x1+x2)/2, (y1+y2)/2
                    prediction = dict(det, pixel=[u,v], enu_m=None, latitude=None, longitude=None)
                    try:
                        if not telemetry['valid']:
                            raise ValueError(telemetry['reason'])
                        enu = estimate_pixel(u, v, telemetry, calibration, geolocator)
                        lat, lon = geolocator._offset_wgs84(calibration['origin']['latitude'], calibration['origin']['longitude'], enu[1], enu[0])
                        prediction.update(enu_m=enu.tolist(), latitude=lat, longitude=lon)
                        total_estimates += 1
                        position, rotation = estimated_pose(telemetry, calibration)
                        if abs(calibration['camera_pitch_body_flu_rad']-math.pi/2) < 1e-8:
                            crosscheck.append(float(np.linalg.norm(enu-ground_intersection(u,v,position,rotation,K))))
                    except ValueError as exc:
                        prediction['unavailable'] = str(exc)
                    estimates.append(prediction)
                prediction_log.write(json.dumps({'frame_id':frame['frame_id'], 'timestamp':t, 'detections':estimates})+'\n')

                def pose(name):
                    history = histories[name]
                    position, _ = interpolate(history['position'], t, manifest['max_gap_s'])
                    q, _ = interpolate(history['quaternion'], t, manifest['max_gap_s'], True)
                    return position, quaternion_matrix(q)

                evaluation = {'frame_id': frame['frame_id'], 'timestamp': t, 'targets': {}, 'associations': {}}
                try:
                    camera, rotation = pose(camera_names[0])
                    truths, rectangles = {}, {}
                    for target in targets:
                        target_position, target_rotation = pose(target)
                        ground_point = target_position.copy(); ground_point[2] = 0
                        truths[target] = ground_point
                        pixels = np.asarray([project(target_position+target_rotation@vertex, camera, rotation, K) for vertex in vertices])
                        lo, hi = pixels.min(axis=0), pixels.max(axis=0)
                        rectangles[target] = [max(0,lo[0]),max(0,lo[1]),min(calibration['width'],hi[0]),min(calibration['height'],hi[1])]
                        evaluation['targets'][target] = {'ground_truth_enu_m': ground_point.tolist(), 'projected_full_mesh_box': rectangles[target]}
                    associations = associate([d['bbox'] for d in detections], rectangles)
                    evaluation['associations'] = associations
                    total_matched += len(associations)

                    def record(mode, target, estimate):
                        error = float(np.linalg.norm((estimate-truths[target])[:2]))
                        errors[mode][target].append(error); valid_times[mode][target].add(t)
                        evaluation['targets'][target][mode+'_error_m'] = error
                        return error

                    for target, point in truths.items():
                        u, v = project(point, camera, rotation, K)
                        record('oracle_pixel_oracle_pose', target, ground_intersection(u,v,camera,rotation,K))
                        if telemetry['valid']:
                            record('oracle_pixel_px4_pose', target, estimate_pixel(u,v,telemetry,calibration,geolocator))
                    for detection_index, target in associations.items():
                        pred = estimates[detection_index]; u, v = pred['pixel']
                        record('detector_pixel_oracle_pose', target, ground_intersection(u,v,camera,rotation,K))
                        if pred['enu_m'] is not None:
                            error = record('detector_pixel_px4_pose', target, np.array(pred['enu_m']))
                            uo, vo = project(truths[target], camera, rotation, K)
                            record('oracle_pixel_px4_pose_matched', target, estimate_pixel(uo,vo,telemetry,calibration,geolocator))
                            x1,y1,x2,y2 = map(int,pred['bbox'])
                            cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2)
                            cv2.putText(image,f'{target} error {error:.2f}m',(max(0,x1),max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
                    for target, rect in rectangles.items():
                        x1,y1,x2,y2 = map(int,rect)
                        cv2.rectangle(image,(x1,y1),(x2,y2),(0,0,255),1)
                    evaluation['unassociated_detections'] = len(detections)-len(associations)
                except (ValueError, LookupError) as exc:
                    evaluation['unavailable'] = str(exc)
                evaluation_log.write(json.dumps(evaluation)+'\n')
                cv2.putText(image,f't={t:.1f}s red=GT footprint green=matched prediction',(8,calibration['height']-10),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1)
                writer.write(image)
                if index in (0,len(frames)//2,len(frames)-1):
                    cv2.imwrite(str(output/f'preview_{index:06d}.jpg'),image)
    finally:
        writer.release()
    if digest.hexdigest() != cache_report['decoded_dataset_sha256']:
        raise ValueError('Source imagery hash differs from cached detector input')
    per_target = {target: {mode: metrics(errors[mode][target],len(frames),times,valid_times[mode][target])
                           for mode in mode_names} for target in targets}
    aggregate = {}
    for mode in mode_names:
        values = [e for target in targets for e in errors[mode][target]]
        aggregate[mode] = {'rmse_m': float(np.sqrt(np.mean(np.square(values)))) if values else None,
                           'median_m': float(np.median(values)) if values else None,
                           'p90_m': float(np.percentile(values,90)) if values else None,
                           'valid_count':len(values), 'expected_target_observations':len(frames)*len(targets),
                           'coverage':len(values)/(len(frames)*len(targets))}
    report = {'frames':len(frames), 'targets':targets, 'aggregate':aggregate, 'per_target':per_target,
              'detected_cars':total_detections, 'predicted_coordinates':total_estimates,
              'image_associated_detections':total_matched,
              'geolocator': 'existing FlatGroundGeolocator' if abs(calibration['camera_pitch_body_flu_rad']-math.pi/2)<1e-8 else 'calibrated simulator evaluator (oblique camera)',
              'nadir_crosscheck_max_m':max(crosscheck) if crosscheck else None,
              'source_image_sha256':digest.hexdigest(), 'weights_sha256':weight_hash,
              'prediction_config':config, 'source_dataset':str(folder), 'cached_predictions':str(predictions_folder),
              'reference':'model ground-centre z=0; bbox centre is a biased proxy for this point',
              'association':'project full recorded car mesh using measured GT camera/object poses, IoU >= .25, mutual unique candidates only; no predicted geolocation used',
              'limitations':['Full-mesh projected boxes are not visible/occlusion segmentation labels.',
                             'Detector errors include roof/ground anchor bias and PX4 pose error.',
                             'Conditional error statistics must be read alongside coverage and per-target gaps.',
                             'No new training, tracker or ID-retention test; verified cached YOLO11n-VisDrone outputs reused.',
                             'Oblique-camera adapter is not integrated into the recorded-video application CLI.',
                             'Latitude/longitude use the saved nominal simulation origin; metre errors use local ENU.'],
              'clock_verification':manifest.get('clock_verification')}
    write_json(output/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--detections',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    summary={}
    for sid in ('01','02','03','04','05','06'):
        report=run_scenario(args.dataset/sid/'attempt_001',args.detections/sid,args.output/sid)
        summary[sid]=report
        write_json(args.output/'summary.json',summary)
        print(sid,json.dumps(report['aggregate']['detector_pixel_px4_pose']),flush=True)
    print('COMPLETE='+str(args.output),flush=True)


if __name__=='__main__':
    main()
