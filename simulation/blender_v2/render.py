"""Run with Blender 4.5 LTS in background mode. See docs/BLENDER_V2_RU.md."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import (BLENDER_TO_FLU, CARS, DATA, ROOT, bounds, digest, intrinsic,
                    poses_707, project, write_json)

WIDTH, HEIGHT = 1920, 1080


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["old", "new"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["OPTIX", "CUDA", "CPU"], default="OPTIX")
    parser.add_argument("--width", type=int, choices=(640, 1920), default=1920)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--frames", type=int, nargs="+", help="Subset for preview only")
    parser.add_argument("--save-blend", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if args.samples < 1 or (args.frames and not set(args.frames) <= set(range(300))):
        parser.error("Invalid sample count or frame index")
    return args


def setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    if args.device != 'CPU':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = args.device
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == args.device
        if not any(d.use for d in prefs.devices):
            raise RuntimeError("Requested device not available. Try --device CPU")
        print("GPU", [d.name for d in prefs.devices if d.use])
        scene.cycles.device = 'GPU'
        scene.cycles.denoiser = 'OPTIX'
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 707
    scene.render.use_persistent_data = True
    scene.render.use_motion_blur = False
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps, scene.render.fps_base = 10, 1.
    scene.frame_start, scene.frame_end = 0, 299
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = .25
    scene.world = bpy.data.worlds.new("Morning sky")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (.66, .80, 1., 1.)
    bg.inputs[1].default_value = .48
    bpy.ops.object.light_add(type='SUN', location=(-20,-30,50))
    sun = bpy.context.object
    sun.data.energy, sun.data.angle, sun.data.color = 3.3, .035, (1., .93, .82)
    sun.rotation_euler = Vector((.4,.6,-1.)).to_track_quat('-Z','Y').to_euler()
    bpy.ops.object.camera_add()
    camera = scene.camera = bpy.context.object
    camera.name = "Gazebo exposure"
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.sensor_width = 36.
    camera.data.clip_start, camera.data.clip_end = .1, 300.
    camera.rotation_mode = 'QUATERNION'
    # Unfiltered instance IDs are rendered from the RGB view layer in the same call.
    scene.view_layers[0].use_pass_object_index = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layer = tree.nodes.new('CompositorNodeRLayers')
    comp = tree.nodes.new('CompositorNodeComposite')
    tree.links.new(layer.outputs['Image'], comp.inputs['Image'])
    mask = tree.nodes.new('CompositorNodeOutputFile')
    mask.base_path = str((args.out / 'masks').resolve())
    mask.format.file_format = 'OPEN_EXR'
    mask.format.color_depth = '16'
    mask.format.color_mode = 'RGB'
    mask.file_slots[0].path = 'id_######'
    tree.links.new(layer.outputs['IndexOB'], mask.inputs[0])
    return scene, camera


def place(pose, camera, cars, wheel):
    camera.location = pose["camera"]
    camera.rotation_quaternion = Matrix(pose["R"] @ BLENDER_TO_FLU).to_quaternion()
    for name, car in cars.items():
        p, R, distance = pose["cars"][name]
        car.location = p
        car.rotation_mode = 'QUATERNION'
        car.rotation_quaternion = Matrix(R).to_quaternion()
        if wheel:
            wheel(car, distance)
    bpy.context.view_layer.update()


def evaluated_vertices(root):
    """Use the actual evaluated geometry including local wheel and body transforms."""
    parts = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for child in [root, *root.children_recursive]:
        if child.type != "MESH" or child.hide_render:
            continue
        obj = child.evaluated_get(depsgraph)
        if obj.pass_index != root.pass_index:
            raise ValueError("Wrong instance ID on " + child.name)
        xyz = np.empty(len(obj.data.vertices)*3, dtype=np.float32)
        obj.data.vertices.foreach_get('co', xyz)
        T = np.asarray(obj.matrix_world)
        parts.append(xyz.reshape(-1,3) @ T[:3,:3].T + T[:3,3])
    return np.concatenate(parts)


def geometry(pose, camera, cars, K):
    dep = bpy.context.evaluated_depsgraph_get()
    proj = camera.calc_matrix_camera(dep, x=WIDTH, y=HEIGHT)
    VP = np.asarray(proj @ camera.matrix_world.inverted())
    out, residual = {}, 0.
    for name in CARS:
        xyz = evaluated_vertices(cars[name])
        px = project(xyz, pose["camera"], pose["R"], K)
        clip = xyz @ VP[:, :3].T + VP[:, 3]
        ndc = clip[:, :2] / clip[:, 3:4]
        check = (1 + ndc * (1, -1)) * (.5*WIDTH, .5*HEIGHT)
        residual = max(residual, float(np.abs(px-check).max()))
        out[name] = bounds(px, WIDTH, HEIGHT)
    if residual > .005:
        raise ValueError(f"Camera rays differ from Blender by {residual:.6f} pixels")
    return out, residual


def check_mask(path, boxes):
    im = bpy.data.images.load(str(path), check_existing=False)
    try:
        if tuple(im.size) != (WIDTH, HEIGHT):
            raise ValueError("Invalid instance image dimensions")
        pixels = np.empty(HEIGHT * WIDTH * 4, dtype=np.float32)
        im.pixels.foreach_get(pixels)
        ids = pixels.reshape(HEIGHT, WIDTH, 4)[::-1, :, 0]
        if not np.all((ids == 0) | (ids == 1) | (ids == 2)):
            raise ValueError(f"Unexpected ID values {ids.min()} .. {ids.max()}")
        masks = {}
        for index, name in enumerate(CARS, 1):
            y, x = np.where(ids == index)
            if not x.size:
                raise ValueError(f"Vehicle {name} invisible in {path}")
            xyxy = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
            b = boxes[name]
            if max(b[0]-xyxy[0], b[1]-xyxy[1], xyxy[2]-b[2], xyxy[3]-b[3]) > 2.:
                raise ValueError(f"ID outside mesh projection for {name} in {path}")
            masks[name] = {"visible_pixels": int(x.size), "visible_box": xyxy}
        return masks
    finally:
        bpy.data.images.remove(im)


def create_assets(which):
    if which == 'new':
        from street import build_street
        from vehicles import make_vehicle, set_distance
        build_street(707)
        return {name: make_vehicle(name, i) for i, name in enumerate(CARS)}, set_distance
    from legacy import build_legacy
    return build_legacy(DATA), None


def save_replay(args, scene, poses, camera, cars, wheel):
    """Save an editable replay without interpolating new exposure times."""
    for p in poses:
        i = p['frame_id']
        place(p, camera, cars, wheel)
        for obj in [camera, *cars.values()]:
            obj.keyframe_insert(data_path='location', frame=i)
            obj.keyframe_insert(data_path='rotation_quaternion', frame=i)
        for root in cars.values():
            for child in root.children_recursive:
                if 'rolling_radius_m' in child:
                    child.keyframe_insert(data_path='rotation_euler', frame=i)
    scene.frame_set(0)
    scene.render.filepath = "//preview/scene_"
    for node in scene.node_tree.nodes:
        if node.type == "OUTPUT_FILE":
            node.base_path = "//preview/masks"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out / 'flight_707.blend'), compress=True)


def main():
    global WIDTH, HEIGHT
    args = cli()
    WIDTH, HEIGHT = args.width, args.width * 9 // 16
    args.out = args.out.resolve()
    cal, poses = poses_707()
    K = intrinsic(cal, WIDTH, HEIGHT)
    modules = ['render.py', 'replay.py'] + (['vehicles.py', 'street.py'] if args.scene == "new" else ["legacy.py"])
    meta = dict(scene=args.scene, source="transfer_707/06/attempt_001", seed=707,
                version=bpy.app.version_string, device=args.device, resolution=[WIDTH, HEIGHT],
                fps=10, K=K.tolist(), samples=args.samples, camera="measured Gazebo imager pose",
                code={p: digest(HERE/p) for p in modules})
    settings = args.out / 'render_config.json'
    if settings.exists():
        if not args.resume or json.loads(settings.read_text()) != meta:
            raise ValueError("Existing run. Use another directory or --resume with matching configuration")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for sub in ["frames", "masks", "checks"]:
            (args.out / sub).mkdir()
        write_json(settings, meta)
    scene, camera = setup(args)
    camera.data.lens = float(K[0,0] * camera.data.sensor_width / WIDTH)
    cars, wheel = create_assets(args.scene)
    if args.save_blend:
        save_replay(args, scene, poses, camera, cars, wheel)
        for node in scene.node_tree.nodes:
            if node.type == "OUTPUT_FILE":
                node.base_path = str(args.out / "masks")
    start = time.monotonic()
    rows = []
    for i in (args.frames or range(len(poses))):
        p = poses[i]
        png = args.out / "frames" / f"{i:06}.png"
        mask = args.out / "masks" / f"id_{i:06}.exr"
        report = args.out / "checks" / f"{i:06}.json"
        if args.resume and report.exists():
            row = json.loads(report.read_text())
            if (row["frame_id"] != i or row['capture_sim_s'] != p['capture_sim_s']
                    or digest(png) != row["rgb_sha256"] or digest(mask) != row["mask_sha256"]):
                raise ValueError("Invalid stored frame")
        else:
            scene.frame_set(i)
            place(p, camera, cars, wheel)
            boxes, residual = geometry(p, camera, cars, K)
            scene.render.filepath = str(png)
            bpy.ops.render.render(write_still=True)
            row = dict(frame_id=i, capture_sim_s=p['capture_sim_s'], boxes=boxes,
                       projection_max_px=residual, instances=check_mask(mask, boxes),
                       rgb_sha256=digest(png), mask_sha256=digest(mask))
            write_json(report, row)
        rows.append(row)
        print(f"Verified 707 frame {i} in {time.monotonic()-start:.1f}s total", flush=True)
    dest = 'truth.jsonl' if not args.frames else 'preview.jsonl'
    (args.out / dest).write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows),encoding='utf-8')


if __name__ == '__main__':
    main()
