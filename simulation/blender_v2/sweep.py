"""Offline 1080p factorial contrasts. Shares the unmodified flight 707 render path."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render
from replay import ROOT, digest, write_json

PLAN = ROOT/'configs/blender_sweep.json'
SOURCES = ('sweep.py', 'render.py', 'replay.py', 'street.py', 'vehicles.py')


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def lighting(scene, config):
    sun, = [obj for obj in scene.objects if obj.type == 'LIGHT' and obj.data.type == 'SUN']
    sun.data.energy, sun.data.angle, sun.data.color = config['sun'], config['angle'], config['color']
    sun.rotation_euler = Vector(config['ray']).to_track_quat('-Z', 'Y').to_euler()
    background = scene.world.node_tree.nodes.get('Background')
    background.inputs[0].default_value = (*config['sky'], 1.)
    background.inputs[1].default_value = config['strength']


def render_condition(plan, condition, opts, scene, camera, all_cars, wheels):
    folder = opts.root / condition['id']
    meta = read(folder/'input.json')
    if (meta['condition'] != condition or meta['poses_sha256'] != digest(folder/'poses.jsonl')
            or meta['telemetry_sha256'] != digest(folder/'telemetry.csv')):
        raise ValueError(f'Input manifest mismatch in {folder}')
    poses = [json.loads(s) for s in (folder/'poses.jsonl').read_text().splitlines()]
    if len(poses) != plan['frames']:
        raise ValueError('Incomplete input series')
    light = plan['lights'][condition['light']]
    info = dict(condition=condition, plan_sha256=digest(PLAN), input_sha256=digest(folder/'input.json'),
                poses_sha256=meta['poses_sha256'], telemetry_sha256=meta['telemetry_sha256'],
                code={f: digest(HERE/f) for f in SOURCES}, version=bpy.app.version_string,
                device=opts.device, resolution=[plan['width'], plan['height']], K=meta['K'],
                fps=plan['fps'], samples=plan['samples'], seed=plan['scene_seed'], light=light)
    manifest, truth = folder/'render_config.json', folder/'truth.jsonl'
    if manifest.exists():
        if not opts.resume or read(manifest) != info:
            raise ValueError(f'Existing {folder}, use --resume with the same inputs and code')
    else:
        for path in ['checks', 'masks', 'frames']:
            (folder/path).mkdir()
        write_json(manifest, info)
    lighting(scene, light)
    output, = [n for n in scene.node_tree.nodes if n.type == 'OUTPUT_FILE']
    output.base_path = str(folder/'masks')
    K = np.asarray(meta['K'], dtype=float)
    camera.data.lens = float(K[0, 0]*camera.data.sensor_width / plan['width'])
    names = ('car_01', 'car_02') if condition['scenario'] == '06' else ('car_01',)
    # The 707 helpers iterate a fixed tuple. Limit both projection and ID checks to active actors.
    render.CARS = names
    cars = {name: all_cars[name] for name in names}
    for name, car in all_cars.items():
        for part in [car, *car.children_recursive]:
            part.hide_render = name not in names
    rows = []
    for i, pose in enumerate(poses):
        if (pose['frame_id'] != i or pose['source_frame_id'] != plan['first_frame']+i
                or set(pose['cars']) != set(names)):
            raise ValueError('Invalid frame ordering or actor list')
        png = folder/'frames'/f'{i:06}.png'
        mask = folder/'masks'/f'id_{i:06}.exr'
        check = folder/'checks'/f'{i:06}.json'
        if opts.resume and check.is_file():
            row = read(check)
            if (row['frame_id'] != i or row['capture_sim_s'] != pose['capture_sim_s']
                    or row['rgb_sha256'] != digest(png) or row['mask_sha256'] != digest(mask)):
                raise ValueError(f'Invalid stored frame {check}')
        else:
            pose['R'] = np.asarray(pose['R'])
            pose['camera'] = np.asarray(pose['camera'])
            scene.frame_set(i)
            render.place(pose, camera, cars, wheels)
            boxes, residual = render.geometry(pose, camera, cars, K)
            scene.render.filepath = str(png)
            bpy.ops.render.render(write_still=True)
            instances = render.check_mask(mask, boxes)
            row = dict(frame_id=i, source_frame_id=pose['source_frame_id'], capture_sim_s=pose['capture_sim_s'],
                       boxes=boxes, projection_max_px=residual, instances=instances,
                       rgb_sha256=digest(png), mask_sha256=digest(mask))
            write_json(check, row)
        rows.append(row)
    if truth.exists():
        if [json.loads(s) for s in truth.read_text().splitlines()] != rows:
            raise ValueError('Stored truth differs from checks')
    else:
        tmp = truth.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf8')
        tmp.replace(truth)
    print(f"Completed {condition['id']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'runs/blender_sweep')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--device', choices=('OPTIX', 'CUDA', 'CPU'), default='OPTIX')
    parser.add_argument('--resume', action='store_true')
    opts = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    opts.root = opts.root.resolve()
    plan = read(PLAN)
    if (plan['width'], plan['height'], plan['fps'], plan['scene_seed']) != (1920, 1080, 10, 707):
        raise ValueError('This experiment uses the frozen V2 camera raster and scene seed')
    by_id = {row['id']: row for row in plan['runs']}
    selected = [by_id[key] for key in opts.ids] if opts.ids else plan['runs']
    settings = SimpleNamespace(device=opts.device, samples=plan['samples'], out=opts.root)
    scene, camera = render.setup(settings)
    scene.frame_end = plan['frames'] - 1
    cars, wheels = render.create_assets('new')
    for condition in selected:
        render_condition(plan, condition, opts, scene, camera, cars, wheels)


if __name__ == '__main__':
    main()
