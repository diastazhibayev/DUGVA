"""Evaluate camera orientation for one Gazebo recording."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from dataset_generator.alignment import interpolate
from dataset_generator.geolocation_experiment import estimated_pose
from dataset_generator.evaluate import ground_intersection
from dataset_generator.scene import project
from dataset_generator.validation import read_jsonl
from uav_monitoring.synchronization import quaternion_matrix


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2, -1, 1))))


def euler(r):
    return np.degrees([math.atan2(r[2, 1], r[2, 2]),
                       math.asin(float(np.clip(-r[2, 0], -1, 1))),
                       math.atan2(r[1, 0], r[0, 0])])


def analyze(folder, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=False)
    cal = json.loads((folder/'calibration.json').read_text())
    histories = {}
    for record in read_jsonl(folder/'ground_truth.jsonl'):
        for pose in record['poses']:
            h = histories.setdefault(pose['name'], {'position': [], 'quaternion': []})
            for key in h:
                h[key].append((record['timestamp'], pose[key]))
    camera = next(k for k in histories if k.startswith('camera/'))
    body = histories['dataset_uav']
    p = cal['camera_pitch_body_flu_rad']
    mount = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0],
                      [-math.sin(p), 0, math.cos(p)]])
    ned_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    samples = []
    geometry_samples = []
    with (folder/'telemetry_aligned.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for raw in rows:
        row = {k: float(raw[k]) for k in
               ('timestamp', 'north_m', 'east_m', 'down_m', 'qw', 'qx', 'qy', 'qz')}
        t = row['timestamp']
        tq, _ = interpolate(histories[camera]['quaternion'], t, .04, True)
        bq, _ = interpolate(body['quaternion'], t, .04, True)
        true = quaternion_matrix(tq)
        true_body = quaternion_matrix(bq)
        estimated_position, estimated = estimated_pose(row, cal)
        true_position, _ = interpolate(histories[camera]['position'], t, .04)
        for target in (name for name in histories if name.startswith('car_')):
            point, _ = interpolate(histories[target]['position'], t, .04)
            point = np.array(point, copy=True); point[2] = 0
            u, v = project(point, true_position, true, cal['K'])
            if not (0 <= u < cal['width'] and 0 <= v < cal['height']): continue
            predicted = ground_intersection(u, v, estimated_position, estimated, cal['K'])
            geometry_samples.append(dict(timestamp=t, target=target, u=u, v=v,
                     oracle_pixel_px4_pose_error_m=float(np.linalg.norm((predicted-point)[:2]))))
        estimated_body = estimated @ mount.T
        delta_world = estimated_body @ true_body.T
        err = euler(delta_world)
        true_ned = euler(ned_enu @ true_body @ np.diag([1, -1, -1]))
        est_ned = euler(quaternion_matrix([row[k] for k in ('qw', 'qx', 'qy', 'qz')]))
        samples.append(dict(timestamp=t, orientation_error_deg=angle(true.T @ estimated),
                            mount_error_deg=angle((true_body @ mount).T @ true),
                            world_roll_error_deg=err[0], world_pitch_error_deg=err[1],
                            world_yaw_error_deg=err[2],
                            **{f'true_{k}_deg': float(v) for k, v in zip(('roll','pitch','yaw'), true_ned)},
                            **{f'px4_{k}_deg': float(v) for k, v in zip(('roll','pitch','yaw'), est_ned)}))
    with (output/'samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader(); writer.writerows(samples)
    summary = {'dataset': str(folder), 'frames': len(samples), 'statistics': {}}
    if geometry_samples:
        with (output/'oracle_geometry_samples.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(geometry_samples[0]))
            writer.writeheader(); writer.writerows(geometry_samples)
        errors = np.array([r['oracle_pixel_px4_pose_error_m'] for r in geometry_samples])
        summary['oracle_pixel_px4_pose'] = dict(observations=len(errors),
                  rmse_m=float(np.sqrt(np.mean(errors**2))), median_m=float(np.median(errors)),
                  p90_m=float(np.percentile(errors,90)), max_m=float(errors.max()),
                  note='Ideal ground-centre pixels and visible targets only; not detector/end-to-end accuracy.')
    for key in samples[0]:
        if key == 'timestamp': continue
        a = np.array([r[key] for r in samples])
        summary['statistics'][key] = dict(mean=float(a.mean()), median=float(np.median(a)),
                                          min=float(a.min()), max=float(a.max()),
                                          p90_abs=float(np.percentile(abs(a), 90)))
    summary['source_hashes'] = {name: hashlib.sha256((folder/name).read_bytes()).hexdigest()
                               for name in ('calibration.json','telemetry_aligned.csv','manifest.json',
                                            'ground_truth.jsonl','frame_index.csv','camera_timing.jsonl')}
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    times = np.array([r['timestamp'] for r in samples]); times -= times[0]
    for ax, key in zip(axes[:3], ('roll','pitch','yaw')):
        for prefix in ('true','px4'):
            values = np.unwrap(np.radians([r[f'{prefix}_{key}_deg'] for r in samples]))
            ax.plot(times, np.degrees(values), label=prefix)
        ax.set_ylabel(key+' (deg)'); ax.legend(); ax.grid()
    for key in ('orientation_error_deg','mount_error_deg','world_yaw_error_deg'):
        axes[3].plot(times, [r[key] for r in samples], label=key)
    axes[3].legend(); axes[3].grid(); axes[3].set_xlabel('Time from first frame (s)')
    fig.tight_layout(); fig.savefig(output/'orientation.png'); plt.close(fig)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.dataset, args.output)
