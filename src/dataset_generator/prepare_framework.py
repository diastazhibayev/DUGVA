"""Prepare and verify recorded inputs BEFORE running the monitoring framework."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .common import write_json
from .geolocation_experiment import estimated_pose
from .validation import validate
from uav_monitoring.geolocation import FlatGroundGeolocator
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.synchronization import matrix_euler
from uav_monitoring.telemetry import TelemetrySample


def camera_sample(timestamp, position_enu, camera_flu_to_enu, origin):
    """Encode calibrated camera pose as the framework's equivalent nadir platform.

    This is a virtual platform, NOT raw aircraft attitude. Camera lever arm and
    fixed mount rotation are applied here, outside the framework.
    """
    enu_ned = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    # Framework optical -> body FRD: optical right=right, down=-forward.
    optical_body = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    optical_sensor = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rotation = enu_ned @ camera_flu_to_enu @ optical_sensor @ optical_body.T
    angles = matrix_euler(rotation)
    lat, lon = FlatGroundGeolocator._offset_wgs84(
        origin['latitude'], origin['longitude'], position_enu[1], position_enu[0])
    return TelemetrySample(timestamp, lat, lon, float(position_enu[2]), *angles)


def check_frame_times(frames, fps):
    times = np.array([float(f['capture_sim_s']) for f in frames])
    if len(times) < 2 or not np.all(np.isfinite(times)):
        raise ValueError('At least two finite frame timestamps required')
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame rate')
    residual = times-times[0]-np.arange(len(times))/fps
    if np.max(np.abs(residual)) > 1e-6:
        raise ValueError('Nonuniform capture times: cannot export as CFR video')
    return times, float(np.max(np.abs(residual)))


def audit_preview(folder):
    """Check the original lossy MP4 against corresponding authoritative PNGs."""
    folder = Path(folder)
    with (folder/'frame_index.csv').open() as handle:
        frames = list(csv.DictReader(handle))
    fps = json.loads((folder/'manifest.json').read_text())['profile']['fps']
    times, _ = check_frame_times(frames, fps)
    capture = cv2.VideoCapture(str(folder/'video.mp4'))
    psnr, residuals = [], []
    errors = []
    try:
        for index, frame in enumerate(frames):
            ok, image = capture.read()
            source = cv2.imread(str(folder/frame['filename']))
            if not ok or source is None or image.shape != source.shape:
                errors.append('Missing or malformed frame'); break
            pts = VideoPipeline._video_timestamp(capture,cv2,index,fps)
            residuals.append(abs(pts-(times[index]-times[0])))
            mse = float(np.mean((image.astype(float)-source.astype(float))**2))
            psnr.append(10*math.log10(255**2/max(mse,1e-12)))
        if capture.read()[0]:
            errors.append('Extra MP4 frames')
    finally:
        capture.release()
    if residuals and max(residuals)>1e-6:
        errors.append('MP4 timestamps do not preserve source frame spacing')
    if psnr and min(psnr)<25:
        errors.append('MP4 differs excessively from corresponding PNGs (PSNR < 25 dB)')
    return {'valid':not errors,'errors':errors,'frames':len(psnr),
            'max_timestamp_residual_s':max(residuals) if residuals else None,
            'minimum_psnr_db':min(psnr) if psnr else None,
            'median_psnr_db':float(np.median(psnr)) if psnr else None,
            'note':'Lossy MP4 consistency check; render CRC evidence applies to original PNGs.'}


def prepare(folder, output):
    folder, output = Path(folder).resolve(), Path(output).resolve()
    manifest = json.loads((folder/'manifest.json').read_text())
    if not manifest.get('timing_required'):
        raise ValueError('Legacy capture lacks render/sample-time evidence; recapture required')
    if manifest.get('status') != 'complete':
        raise ValueError('Capture is not complete')
    # Read-only revalidation, including CRCs, raw pose recomputation and ULog.
    validation = validate(folder, write=False)
    if not validation['valid']:
        raise ValueError('Dataset validation failed: '+str(validation['errors']))
    preview = audit_preview(folder)
    if not preview['valid']:
        raise ValueError('Original video validation failed: '+str(preview['errors']))
    cal = json.loads((folder/'calibration.json').read_text())
    with (folder/'frame_index.csv').open() as handle:
        frames = list(csv.DictReader(handle))
    with (folder/'telemetry_aligned.csv').open() as handle:
        aligned = list(csv.DictReader(handle))
    fps = manifest['profile']['fps']
    times, residual = check_frame_times(frames, fps)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'source_validation.json', validation)
    write_json(output/'source_video_validation.json', preview)
    # Lossless video keeps the verified PNG pixels, order and sample spacing.
    video = output/'video.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), fps,
                            (cal['width'], cal['height']))
    if not writer.isOpened():
        raise RuntimeError('FFV1 lossless video encoder unavailable')
    digest = hashlib.sha256()
    try:
        for frame in frames:
            image = cv2.imread(str(folder/frame['filename']))
            digest.update(image.tobytes())
            writer.write(image)
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(video))
    decoded_hash = hashlib.sha256()
    mapping, samples = [], []
    try:
        for index, (frame, row, t) in enumerate(zip(frames, aligned, times, strict=True)):
            ok, image = capture.read()
            if not ok:
                raise ValueError('Exported video missing frame')
            decoded_hash.update(image.tobytes())
            pts = VideoPipeline._video_timestamp(capture, cv2, index, fps)
            if abs(pts-(t-times[0])) > 1e-6:
                raise ValueError('Decoded video timestamps differ from source time mapping')
            numeric = {k: float(row[k]) for k in
                       ('timestamp','north_m','east_m','down_m','qw','qx','qy','qz')}
            position, rotation = estimated_pose(numeric, cal)
            samples.append(camera_sample(pts, position, rotation, cal['origin']).as_dict())
            mapping.append({'frame_id': int(frame['frame_id']), 'filename': frame['filename'],
                            'capture_sim_s': float(t), 'video_timestamp_s': pts})
        if capture.read()[0]:
            raise ValueError('Extra frames in exported video')
    finally:
        capture.release()
    if decoded_hash.hexdigest() != digest.hexdigest():
        raise ValueError('Lossless exported pixels do not match verified source PNGs')
    with (output/'telemetry.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader(); writer.writerows(samples)
    with (output/'frame_mapping.jsonl').open('w') as handle:
        for row in mapping:
            handle.write(json.dumps(row)+'\n')
    report = {'valid': True, 'source_dataset': str(folder), 'frames': len(frames),
              'time_origin_sim_s': float(times[0]), 'cfr_residual_max_s': residual,
              'decoded_pixels_sha256': digest.hexdigest(),
              'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
              'telemetry_sha256': hashlib.sha256((output/'telemetry.csv').read_bytes()).hexdigest(),
              'telemetry_semantics': 'calibrated camera-equivalent virtual nadir platform; not raw UAV attitude',
              'pose_source': 'PX4 ODOMETRY timestamp_sample, interpolated offline; no ground truth correction',
              'horizontal_fov_deg': math.degrees(2*math.atan(cal['width']/(2*cal['K'][0][0]))),
              'vertical_fov_deg': math.degrees(2*math.atan(cal['height']/(2*cal['K'][1][1]))),
              'max_sync_gap_s': 1/fps+1e-6}
    write_json(output/'prepared.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.output), indent=2))
