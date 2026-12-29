"""Prepare matched Gazebo render poses and independent PX4 camera telemetry."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from simulation.blender_v2.replay import ROOT, digest, intrinsic, project, write_json
from dataset_generator.alignment import interpolate
from dataset_generator.geolocation_experiment import estimated_pose
from dataset_generator.prepare_framework import camera_sample, check_frame_times
from uav_monitoring.synchronization import quaternion_matrix


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def local_pitch(delta_deg):
    """Right-multiply the sensor FLU basis, preserving its optical centre."""
    a = math.radians(delta_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def truth_at_frames(path, times, gap, names):
    streams = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            sample = json.loads(line)
            for body in sample['poses']:
                name = body['name']
                if name.startswith(('camera/', 'car_')):
                    fields = streams.setdefault(name, {'position': [], 'quaternion': []})
                    for key in fields:
                        fields[key].append((sample['timestamp'], body[key]))
    camera, = [name for name in streams if name.startswith('camera/')]
    if set(streams) != {camera, *names}:
        raise ValueError('Unexpected vehicle IDs')

    def pose(name, t):
        p = interpolate(streams[name]['position'], t, gap)[0]
        q = interpolate(streams[name]['quaternion'], t, gap, True)[0]
        return p, quaternion_matrix(q)

    return [(pose(camera, t), {name: pose(name, t) for name in names}) for t in times]


def archive(plan, run):
    seed, sid = run['seed'], run['scenario']
    folder = ROOT/'datasets/maneuvers'/str(seed)/sid/'attempt_001'
    prepared = ROOT/'runs/maneuvers'/str(seed)/'prepared'
    files = [folder/name for name in ('manifest.json', 'calibration.json', 'frame_index.csv',
             'validation_report.json', 'ground_truth.jsonl', 'telemetry_aligned.csv')]
    telemetry = prepared/'telemetry.csv'
    files.extend([prepared/'prepared.json', telemetry])
    hashes = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    manifest = read(folder/'manifest.json')
    cal = read(folder/'calibration.json')
    report = read(prepared/'prepared.json')
    scenario = manifest['scenario']
    if (manifest['status'] != 'complete' or not read(folder/'validation_report.json')['valid']
            or manifest['seed'] != seed or scenario['id'] != sid
            or not report['valid'] or report['telemetry_sha256'] != hashes[telemetry.relative_to(ROOT).as_posix()]
            or manifest['profile']['fps'] != plan['fps']
            or not math.isclose(cal['camera_pitch_body_flu_rad'],
                                math.radians(90 - scenario['camera_tilt_deg']))):
        raise ValueError(f'Invalid source capture for {seed}')
    frames = rows(folder/'frame_index.csv')
    aligned = rows(folder/'telemetry_aligned.csv')
    reference = rows(telemetry)
    times, _ = check_frame_times(frames, plan['fps'])
    first, n = plan['first_frame'], plan['frames']
    if first < 0 or n <= 0 or first+n > len(times) or len(times) != manifest['frame_count']:
        raise ValueError('Frame range outside capture')
    px4 = []
    for j, (frame, row, ref) in enumerate(zip(frames, aligned, reference, strict=True)):
        if (int(frame['frame_id']) != j or int(row['frame_id']) != j or row['valid'] != 'True'
                or not math.isclose(float(row['timestamp']), times[j], rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f'Frame/telemetry mismatch for {seed} at frame {j}')
        pose = estimated_pose({k: float(row[k]) for k in
                              ('north_m', 'east_m', 'down_m', 'qw', 'qx', 'qy', 'qz')}, cal)
        sample = camera_sample(j / plan['fps'], *pose, cal['origin']).as_dict()
        if not np.allclose(list(sample.values()), [float(ref[k]) for k in sample], atol=1e-9, rtol=0):
            raise ValueError(f'Archived PX4 camera calibration mismatch for {seed} at frame {j}')
        px4.append(pose)
    names = ('car_01', 'car_02') if sid == '06' else ('car_01',)
    times = times[first:first+n]
    truth = truth_at_frames(folder/'ground_truth.jsonl', times, manifest['max_gap_s'], names)
    return scenario, cal, hashes, times, truth, px4[first:first+n]


def changes(run, scenario):
    sid = scenario['id']
    uav_speed = scenario['speed_m_s'] if sid == '02' else 0
    car_speed = {'02': 0, '04': scenario.get('speed_m_s'), '06': .65}[sid]
    delta = scenario['camera_tilt_deg'] - run['mount_deg']
    if (scenario['altitude_m'] != run['altitude_m'] or uav_speed != run['uav_speed_m_s']
            or not 0 <= run['car_speed_m_s'] < math.inf or not 0 <= run['mount_deg'] <= 90
            or (sid != '06' and (delta or run['car_speed_m_s'] != car_speed))):
        raise ValueError(f'Condition inconsistent with source for {run["id"]}')
    return delta, run['car_speed_m_s'] / car_speed if sid == '06' else 1.


def make_inputs(plan, run, source, out):
    scenario, cal, hashes, times, truth, px4 = source
    delta, scale = changes(run, scenario)
    K = intrinsic(cal, plan['width'], plan['height'])
    adjustment = local_pitch(delta)
    poses, samples = [], []
    for i, (t, ((camera, R), cars), (position, estimate)) in enumerate(zip(times, truth, px4, strict=True)):
        if delta:
            R, estimate = R @ adjustment, estimate @ adjustment
        samples.append(camera_sample(i / plan['fps'], position, estimate, cal['origin']).as_dict())
        objects = {}
        for name, (original, rotation) in cars.items():
            p = original.copy()
            p[0] *= scale
            uv = project(p, camera, R, K)
            if not np.all((uv > 0) & (uv < [plan['width'], plan['height']])):
                raise ValueError(f'{name} outside frame {i} in {run["id"]}')
            distance = 0.
            if poses:
                prev, _, distance = poses[-1]['cars'][name]
                distance += float(np.linalg.norm(p - prev))
            objects[name] = [p.tolist(), rotation.tolist(), distance]
        poses.append(dict(frame_id=i, source_frame_id=plan['first_frame']+i,
                          capture_sim_s=float(t), camera=camera.tolist(), R=R.tolist(), cars=objects))

    out.mkdir(parents=True, exist_ok=True)
    with (out/'telemetry.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    with (out/'poses.jsonl').open('w', newline='\n', encoding='utf-8') as stream:
        for pose in poses:
            stream.write(json.dumps(pose, allow_nan=False)+'\n')
    write_json(out/'input.json', dict(condition=run, K=K.tolist(), origin=cal['origin'],
               source_sha256=hashes, telemetry_sha256=digest(out/'telemetry.csv'),
               poses_sha256=digest(out/'poses.jsonl'), recorded_scenario=scenario,
               local_camera_pitch_delta_deg=delta, vehicle_x_scale=scale,
               first_frame=plan['first_frame'], frames=plan['frames'], fps=plan['fps']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/blender_sweep.json')
    parser.add_argument('--root', type=Path, default=ROOT/'runs/blender_sweep')
    args = parser.parse_args()
    plan = read(args.config)
    sources = {}
    ids = set()
    for run in plan['runs']:
        key = run['seed'], run['scenario']
        if (run['id'] in ids or not run['id'].isidentifier() or not isinstance(run['seed'], int)
                or run['light'] not in plan['lights']
                or run['scenario'] not in ('02', '04', '06')):
            raise ValueError(f'Invalid condition {run["id"]}')
        ids.add(run['id'])
        if key not in sources:
            sources[key] = archive(plan, run)
        make_inputs(plan, run, sources[key], args.root/run['id'])
        print(run['id'], flush=True)


if __name__ == '__main__':
    main()
