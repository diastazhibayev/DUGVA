"""Cross-check Blender V2 inputs against Gazebo and PX4 ULog, then read back RGB and IDs."""
import argparse
import csv
import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy.spatial.transform import Rotation, Slerp

from scripts.pose_crosscheck import (ENU_TO_NED, FRD_TO_FLU, angles, digest, read,
                                     read_rows, rotation, span, vector)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'configs/blender_sweep.json'
MODULES = ('sweep.py', 'render.py', 'replay.py', 'street.py', 'vehicles.py')


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check(actual, expected, tol, label):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label)
    delta = float(np.max(np.abs(a-b)))
    require(delta <= tol, f'{label}: {delta} > {tol}')
    return delta


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def interpolate(clock, times, positions, quaternions, gap):
    query = span(clock, times, gap)
    xyz = np.column_stack([np.interp(query, clock, x) for x in np.asarray(positions).T])
    return xyz, Slerp(clock, rotation(quaternions))(query).as_matrix()


def speed(xyz, times):
    """Horizontal path length divided by elapsed time between first and last exposure."""
    return float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum() / (times[-1]-times[0]))


def load_source(plan, run):
    seed, sid = str(run['seed']), run['scenario']
    src = ROOT/'datasets/maneuvers'/seed/sid/'attempt_001'
    prep = ROOT/'runs/maneuvers'/seed/'prepared'
    files = [src/file for file in ('manifest.json', 'calibration.json', 'validation_report.json',
                                   'frame_index.csv', 'ground_truth.jsonl', 'telemetry_aligned.csv')]
    files.extend([prep/'prepared.json', prep/'telemetry.csv'])
    hashes = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    manifest, cal = read(src/'manifest.json'), read(src/'calibration.json')
    scenario, gap = manifest['scenario'], manifest['max_gap_s']
    require(manifest['status'] == 'complete' and manifest['seed'] == run['seed']
            and scenario['id'] == sid and manifest['profile']['fps'] == plan['fps']
            and read(src/'validation_report.json')['valid'] and manifest['timing_required']
            and cal['quaternion_order'] == 'wxyz' and cal['distortion_model'] == 'none'
            and cal['hfov_deg'] == 100 and 0 < gap <= .04, 'Source or calibration mismatch')
    check(cal['camera_pitch_body_flu_rad'], np.deg2rad(90-scenario['camera_tilt_deg']), 1e-12, 'Mount')
    check(cal['camera_translation_body_flu_m'], [0, 0, .1], 1e-12, 'Camera lever arm')

    first, count = plan['first_frame'], plan['frames']
    frames = csv_rows(src/'frame_index.csv')[first:first+count]
    times = np.array([float(row['capture_sim_s']) for row in frames])
    require(len(frames) == count and count >= 2, 'Incomplete exposure range')
    check(times-times[0], np.arange(count)/plan['fps'], 1e-8, 'Exposure spacing')
    probes = {(p['scene_sim_ns'], p['pixel_crc32']) for p in read_rows(src/'camera_timing.jsonl')}
    for i, row in enumerate(frames):
        require(int(row['frame_id']) == first+i
                and (round(times[i]*1e9), int(row['pixel_crc32'])) in probes, 'Render clock or CRC')

    truth = read_rows(src/'ground_truth.jsonl')
    clock = np.array([r['timestamp'] for r in truth])
    entities = [{p['name']: p for p in r['poses']} for r in truth]
    sensor, = [name for name in entities[0] if name.startswith('camera/')]

    def gazebo(name):
        return interpolate(clock, times, [e[name]['position'] for e in entities],
                           [e[name]['quaternion'] for e in entities], gap)

    xyz, body = gazebo('dataset_uav')
    camera, basis = gazebo(sensor)
    mount = Rotation.from_euler('y', cal['camera_pitch_body_flu_rad']).as_matrix()
    mount_m = check(camera, xyz + body @ cal['camera_translation_body_flu_m'], 2e-6, 'Gazebo lever')
    mount_R = check(basis, body @ mount, 1e-7, 'Gazebo mount')
    names = ('car_01', 'car_02') if sid == '06' else ('car_01',)
    cars = {name: gazebo(name) for name in names}

    # Independent of the aligned MAVLink CSV used to prepare the inputs.
    log, = (src/'px4').rglob('*.ulg')
    data = ULog(str(log), message_name_filter_list=['vehicle_odometry']).get_dataset('vehicle_odometry').data
    odom = data['timestamp_sample'].astype(float)*1e-6
    window = slice(max(0, odom.searchsorted(times[0])-1), odom.searchsorted(times[-1], 'right')+1)
    require(np.all(data['pose_frame'][window] == 1)
            and len(np.unique(data['reset_counter'][window])) == 1, 'PX4 frame change or reset')
    ned, frd = interpolate(odom, times, vector(data, 'position'), vector(data, 'q', 4), gap)
    body_px4 = ENU_TO_NED.T @ frd @ FRD_TO_FLU
    cam_px4 = ned @ ENU_TO_NED + body_px4 @ cal['camera_translation_body_flu_m']
    rpy = angles(Rotation.from_matrix(frd)) - angles(Rotation.from_matrix(ENU_TO_NED @ body @ FRD_TO_FLU))
    stats = dict(ulog_sha256=digest(log), camera_timing_sha256=digest(src/'camera_timing.jsonl'),
                 max_odom_interval_s=float(np.diff(odom[window]).max()),
                 max_gazebo_interval_s=float(np.diff(clock[(clock >= times[0]-gap) &
                                                        (clock <= times[-1]+gap)]).max()),
                 max_mount_position_component_m=mount_m, max_mount_matrix_delta=mount_R,
                 mean_px4_minus_gazebo_rpy_deg=(((rpy+180) % 360)-180).mean(axis=0).tolist())
    return dict(times=times, scenario=scenario, cal=cal, hashes=hashes, xyz=xyz, camera=camera,
                basis=basis, cars=cars, cam_px4=cam_px4, body_px4=body_px4, stats=stats)


def decode_telemetry(rows, origin):
    """Invert the tangent-plane WGS84 offsets and virtual nadir mounting of telemetry.csv."""
    def column(name):
        return np.array([float(r[name]) for r in rows])

    lat = np.deg2rad(origin['latitude'])
    e2 = 6.69437999014e-3
    d = 1-e2*np.sin(lat)**2
    east = np.deg2rad(column('longitude')-origin['longitude'])*6378137*np.cos(lat)/np.sqrt(d)
    north = np.deg2rad(column('latitude')-origin['latitude'])*6378137*(1-e2)/d**1.5
    ypr = np.column_stack([column(k) for k in ('yaw', 'pitch', 'roll')])
    virtual = Rotation.from_euler('ZYX', ypr, degrees=True).as_matrix()
    # Gazebo camera +X forward = virtual down, +Y left = -right, +Z up = forward.
    basis = ENU_TO_NED.T @ virtual @ np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    return np.column_stack([east, north, column('altitude')]), basis


def verify_inputs(folder, plan, run, src):
    meta = read(folder/'input.json')
    times, cal, scenario = src['times'], src['cal'], src['scenario']
    sid, tilt = run['scenario'], run['mount_deg']
    speed_uav = scenario['speed_m_s'] if sid == '02' else 0
    scale = run['car_speed_m_s']/.65 if sid == '06' else 1
    delta = scenario['camera_tilt_deg']-tilt
    require(scenario['altitude_m'] == run['altitude_m'] and speed_uav == run['uav_speed_m_s']
            and (sid == '06' or delta == 0) and run['light'] in plan['lights']
            and meta['condition'] == run and meta['source_sha256'] == src['hashes']
            and meta['recorded_scenario'] == scenario and meta['origin'] == cal['origin']
            and meta['vehicle_x_scale'] == scale and meta['local_camera_pitch_delta_deg'] == delta
            and all(plan[k] == meta[k] for k in ('fps', 'first_frame', 'frames')), 'Input provenance')
    hashes = dict(poses_sha256=digest(folder/'poses.jsonl'), telemetry_sha256=digest(folder/'telemetry.csv'))
    require(all(meta[key] == val for key, val in hashes.items()), 'Input digest')
    w, h = plan['width'], plan['height']
    f = w/(2*np.tan(np.deg2rad(cal['hfov_deg']/2)))
    check(meta['K'], [[f, 0, w/2], [0, f, h/2], [0, 0, 1]], 1e-9, 'Intrinsics')
    check(meta['K'], np.diag([w/cal['width'], h/cal['height'], 1]) @ cal['K'], 1e-9, 'Scale')

    poses = read_rows(folder/'poses.jsonl')
    telemetry = csv_rows(folder/'telemetry.csv')
    check([p['capture_sim_s'] for p in poses], times, 1e-9, 'Wrong simulation time')
    check([r['timestamp'] for r in telemetry], times-times[0], 1e-9, 'Wrong telemetry time')
    for i, pose in enumerate(poses):
        require(pose['frame_id'] == i and pose['source_frame_id'] == i+plan['first_frame']
                and pose['cars'].keys() == src['cars'].keys(), 'Frame index or actor mismatch')
    basis = src['basis'] @ Rotation.from_euler('y', delta, degrees=True).as_matrix()
    expected = src['body_px4'] @ Rotation.from_euler('y', 90-tilt, degrees=True).as_matrix()
    px4, estimate = decode_telemetry(telemetry, cal['origin'])
    residual = dict(camera_m=check([p['camera'] for p in poses], src['camera'], 1e-8, 'Camera position'),
                    camera_matrix=check([p['R'] for p in poses], basis, 1e-8, 'Camera attitude'),
                    telemetry_m=check(px4, src['cam_px4'], 1e-7, 'ULog position'),
                    telemetry_matrix=check(estimate, expected, 1e-8, 'ULog orientation'))
    speeds = []
    for name, (xyz, rotation_gt) in src['cars'].items():
        pos = xyz * [scale, 1, 1]
        p, r, distance = zip(*(row['cars'][name] for row in poses))
        check(p, pos, 1e-9, f'{name} path')
        check(r, rotation_gt, 1e-9, f'{name} heading')
        check(distance, np.linalg.norm(pos-pos[0], axis=1), 1e-8, f'{name} wheel travel')
        speeds.append(speed(pos, times))
        check(speeds[-1], run['car_speed_m_s'], 1e-8, f'{name} speed')
    actual = dict(camera_altitude_m=float(src['camera'][:, 2].mean()),
                  uav_altitude_m=float(src['xyz'][:, 2].mean()),
                  off_nadir_deg=float(np.rad2deg(np.arccos(np.clip(-basis[:, 2, 0], -1, 1))).mean()),
                  uav_speed_m_s=speed(src['xyz'], times), camera_speed_m_s=speed(src['camera'], times),
                  car_speed_m_s=float(np.mean(speeds)))
    return dict(**hashes, input_sha256=digest(folder/'input.json'), actual=actual,
                max_abs_component_delta=residual, source=src['stats'], frames=len(poses),
                capture_sim_s=times[[0, -1]].tolist(), render=None), poses


def check_projection(pose, name, box, K):
    """Independently bound full mesh boxes using vehicle dimensions and known mesh vertices."""
    position, rotation_gt, _ = pose['cars'][name]
    # Both models share the number plate corners and side mirror tips in vehicles.py.
    envelope = list(product((-2.24, 2.24), (-.99, .99), (0, 1.55)))
    anchors = [(x, y, z+dz) for x, z in [(-2.231, .646), (2.231, .477)]
               for y in (-.216, .216) for dz in (-.053, .053)]
    anchors.extend((.730, s*(.909+.077), .992) for s in (-1, 1))
    world = np.asarray(envelope+anchors) @ np.asarray(rotation_gt).T + position
    flu = (world - pose['camera']) @ pose['R']
    image = np.column_stack((-flu[:, 1], -flu[:, 2], flu[:, 0])) @ np.asarray(K).T
    require(np.all(image[:, 2] > 0), 'Vehicle behind camera')
    uv = image[:, :2]/image[:, 2:]
    # Permit subpixel roundoff from the evaluated float32 Blender transforms.
    require(np.all(box[:2] >= uv[:8].min(axis=0)-.005) and np.all(box[2:] <= uv[:8].max(axis=0)+.005)
            and np.all(box[:2] <= uv[8:].min(axis=0)+.005) and np.all(box[2:] >= uv[8:].max(axis=0)-.005),
            f'{name} mesh box inconsistent with world pose')


def visible(ids, boxes, instances, names):
    import cv2
    require(ids.ndim == 2 and set(boxes) == set(instances) == set(names), 'Wrong mask labels')
    counts, overflow = [], []
    remaining = cv2.countNonZero(ids)
    for index, name in enumerate(names, 1):
        mask = cv2.compare(ids, index, cv2.CMP_EQ)
        count = cv2.countNonZero(mask)
        remaining -= count
        x, y, w, h = cv2.boundingRect(mask)
        rect = [x, y, x+w, y+h]
        require(count and instances[name] == dict(visible_pixels=count, visible_box=rect),
                f'{name} visible box or mask area mismatch')
        b = np.asarray(boxes[name], float)
        require(b.shape == (4,) and np.all(b[:2] >= 0) and np.all(b[2:] <= ids.shape[::-1])
                and np.all(b[:2] < b[2:]), 'Invalid full mesh box')
        excess = float(np.max((rect-b)*[-1, -1, 1, 1]))
        require(excess <= 2, f'{name} silhouette outside full mesh')
        counts.append(count)
        overflow.append(excess)
    require(remaining == 0, 'Unexpected object ID in mask')
    return counts, max(overflow)


def verify_render(folder, plan, plan_hash, run, inputs, poses):
    import cv2
    cfg = read(folder/'render_config.json')
    w, h = plan['width'], plan['height']
    require(cfg['condition'] == run and cfg['plan_sha256'] == plan_hash
            and cfg['code'] == {f: digest(ROOT/'simulation/blender_v2'/f) for f in MODULES}
            and cfg['resolution'] == [w, h] and cfg['K'] == read(folder/'input.json')['K']
            and all(cfg[k] == inputs[k] for k in ('input_sha256', 'poses_sha256', 'telemetry_sha256'))
            and cfg['light'] == plan['lights'][run['light']] and cfg['seed'] == plan['scene_seed']
            and cfg['samples'] == plan['samples'] and cfg['fps'] == plan['fps'], 'Renderer configuration')
    rows = read_rows(folder/'truth.jsonl')
    require(len(rows) == len(poses) == len(list((folder/'frames').glob('*.png')))
            == len(list((folder/'masks').glob('*.exr'))), 'Incomplete or extra render files')
    pixels, masks, boxes = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    counts, overflow, widths = [], [], []
    for i, (row, pose) in enumerate(zip(rows, poses, strict=True)):
        require(all(row[key] == pose[key] for key in ('frame_id', 'source_frame_id', 'capture_sim_s'))
                and 0 <= row['projection_max_px'] <= .005, f'Incorrect exposure or projection {i}')
        png = (folder/'frames'/f'{i:06d}.png').read_bytes()
        exr = (folder/'masks'/f'id_{i:06d}.exr').read_bytes()
        require(hashlib.sha256(png).hexdigest() == row['rgb_sha256']
                and hashlib.sha256(exr).hexdigest() == row['mask_sha256'], f'Image digest {i}')
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        ids = cv2.imdecode(np.frombuffer(exr, np.uint8), cv2.IMREAD_UNCHANGED)
        require(image is not None and image.shape == (h, w, 3) and image.dtype == np.uint8
                and ids is not None and ids.shape == image.shape and ids.dtype == np.float32
                and np.array_equal(ids[:, :, 0], ids[:, :, 1])
                and np.array_equal(ids[:, :, 0], ids[:, :, 2]), f'Image shape or channels {i}')
        names = sorted(pose['cars'])
        plane = np.ascontiguousarray(ids[:, :, 0])
        areas, excess = visible(plane, row['boxes'], row['instances'], names)
        counts.extend(areas)
        overflow.append(excess)
        for name in names:
            b = np.asarray(row['boxes'][name], dtype='<f8')
            check_projection(pose, name, b, cfg['K'])
            widths.append(b[2]-b[0])
            boxes.update(b)
        pixels.update(image)
        masks.update(plane.astype(np.uint8))
    return dict(truth_sha256=digest(folder/'truth.jsonl'), render_config_sha256=digest(folder/'render_config.json'),
                pixels_sha256=pixels.hexdigest(), id_pixels_sha256=masks.hexdigest(), boxes_sha256=boxes.hexdigest(),
                version=cfg['version'], device=cfg['device'], frames=len(rows), masks=len(counts),
                min_visible_pixels=min(counts), mean_box_width_px=float(np.mean(widths)),
                max_mask_overflow_px=max(0., max(overflow)),
                max_projected_vertex_delta_px=max(r['projection_max_px'] for r in rows))


def check_contrasts(plan, results):
    """Match only the rerendered conditions from the same flight. Other flights are independent."""
    grouped = {}
    for row in plan['runs']:
        if row['scenario'] == '06':
            grouped.setdefault(row['seed'], {})[row['id'].rsplit('_', 1)[0]] = row
    pairs = []
    for group in grouped.values():
        for effect, field in [('light', 'light'), ('car_speed', 'car_speed_m_s'), ('tilt', 'mount_deg')]:
            baseline, *others = plan['contrasts'][effect]
            a = group[baseline]
            for variant in others:
                b = group[variant]
                require({k for k in a if a[k] != b[k]} == {'id', field}, f'Confounded {effect} contrast')
                left, right = results[a['id']], results[b['id']]
                require((left['telemetry_sha256'] == right['telemetry_sha256']) == (effect != 'tilt')
                        and (left['poses_sha256'] == right['poses_sha256']) == (effect == 'light'),
                        f'Incorrect {effect} inputs')
                r, s = left['render'], right['render']
                if r and s:
                    require(r['pixels_sha256'] != s['pixels_sha256'], 'Unchanged RGB')
                    for key in ('boxes_sha256', 'id_pixels_sha256'):
                        require((r[key] == s[key]) == (effect == 'light'), f'Incorrect {effect} {key}')
                pairs.append(dict(effect=effect, runs=[a['id'], b['id']], renders_checked=bool(r and s)))
    return pairs


def ready_renders(root, runs, watch):
    """The renderer publishes truth.jsonl by atomic rename after the final exposure."""
    pending = list(runs)
    while pending:
        ready = [run for run in pending if not watch or (root/run['id']/'truth.jsonl').is_file()]
        if not ready:
            time.sleep(2)
            continue
        for run in ready:
            pending.remove(run)
            yield run


def verify(root, plan_path=PLAN, *, inputs_only=False, available=False, watch=False):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')  # Locally rendered ID passes.
    plan, plan_hash = read(plan_path), digest(plan_path)
    sources, results, missing = {}, {}, []
    renderer = set()
    for run in ready_renders(root, plan['runs'], watch):
        name, seed = run['id'], run['seed']
        require(name.isidentifier() and name not in results, 'Invalid or duplicate run')
        folder = root/name
        try:
            if seed not in sources:
                sources[seed] = load_source(plan, run)
            result, poses = verify_inputs(folder, plan, run, sources[seed])
            if inputs_only or (available and not (folder/'truth.jsonl').exists()):
                missing.append(name)
            else:
                render = verify_render(folder, plan, plan_hash, run, result, poses)
                result['render'] = render
                renderer.add((render['version'], render['device']))
            results[name] = result
        except (ValueError, KeyError, OSError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
        print(name, 'inputs + render' if result['render'] else 'inputs', flush=True)
    require(len(renderer) <= 1, 'Different Blender versions or devices')
    return dict(complete=not missing, unchecked_renders=missing, plan_sha256=plan_hash,
                flights=len(sources), runs=results, paired_contrasts=check_contrasts(plan, results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--root', type=Path, default=ROOT/'runs/blender_sweep')
    parser.add_argument('--output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inputs-only', action='store_true', help='Verify only inputs for all planned runs')
    mode.add_argument('--available', action='store_true', help='Verify all inputs and each completed render')
    mode.add_argument('--watch', action='store_true', help='Wait for each truth.jsonl and verify all runs')
    args = parser.parse_args()
    print('Verifier PID', os.getpid(), flush=True)
    summary = verify(args.root, args.plan, inputs_only=args.inputs_only, available=args.available,
                     watch=args.watch)
    dest = args.output or args.root/'validation.json'
    dest.write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print(dest, 'complete' if summary['complete'] else 'partial')


if __name__ == '__main__':
    main()
