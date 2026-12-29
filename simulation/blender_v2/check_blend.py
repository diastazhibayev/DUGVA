"""Inspect the saved scene without placing objects, saving a blend or rendering.

Run from the repository root with Blender 4.5 LTS:
blender -b runs/blender_v2/new_1080/flight_707.blend --python-exit-code 1 -P simulation/blender_v2/check_blend.py
Opening deliverables/Simulation_V2/Flight_707.blend instead also checks its saved Layout viewport.
"""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import CARS, DATA, REFERENCE, ROOT, digest, intrinsic, poses_707, project, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_keys(obj, count, wheel=False):
    paths = {"rotation_euler": 3} if wheel else {"location": 3, "rotation_quaternion": 4}
    expected = {(k, i) for k, n in paths.items() for i in range(n)}
    curves = obj.animation_data.action.fcurves
    require({(c.data_path, c.array_index) for c in curves} == expected, obj.name)
    for curve in curves:
        frames = [key.co.x for key in curve.keyframe_points]
        require(frames == list(range(count)) and not curve.mute, f"Incomplete keys on {obj.name}")
    return len(curves)


def check_assets(scene):
    images = {im.name: {"size": list(im.size), "packed_bytes": im.packed_file.size if im.packed_file else 0}
              for im in bpy.data.images if im.source not in {"VIEWER", "GENERATED"} or im.packed_file}
    paths = list(bpy.utils.blend_paths(absolute=False, packed=False))
    require(not paths and not bpy.data.libraries, f"External assets: {paths}")
    require(images.get("Worn asphalt", {}).get("packed_bytes") and
            images["Worn asphalt"]["size"] == [4096, 256], "Missing road texture")
    outputs = [scene.render.filepath] + [n.base_path for n in scene.node_tree.nodes if n.type == "OUTPUT_FILE"]
    require(len(outputs) == 2 and all(p.startswith("//") for p in outputs), "Nonportable outputs")
    return dict(images=images, external_inputs=paths, output_paths=outputs)


def pose_error(obj, position, rotation):
    world = np.asarray(obj.matrix_world)
    delta = rotation.T @ world[:3, :3]
    require(np.allclose(delta.T @ delta, np.eye(3), rtol=0, atol=1e-6)
            and np.linalg.det(delta) > 0, f"Nonrigid transform on {obj.name}")
    # The skew part keeps small angle errors measurable with float32 matrices.
    sine = np.linalg.norm(delta - delta.T) / np.sqrt(8)
    angle = np.arctan2(sine, (np.trace(delta) - 1) / 2)
    return [np.linalg.norm(world[:3, 3] - position), angle]


def vertices(parts, depsgraph):
    points = []
    for part in parts:
        evaluated = part.evaluated_get(depsgraph)
        local = np.empty((len(evaluated.data.vertices), 3), dtype=np.float32)
        evaluated.data.vertices.foreach_get("co", local.ravel())
        world = np.asarray(evaluated.matrix_world)
        points.append(local @ world[:3, :3].T + world[:3, 3])
    return np.concatenate(points)


def main():
    scene = bpy.context.scene
    render = scene.render
    presentation = Path(bpy.data.filepath).resolve() == ROOT / "deliverables/Simulation_V2/Flight_707.blend"
    destination = ROOT / "runs/blender_v2" / ("presentation_check.json" if presentation else "blend_check.json")
    if presentation:
        window = bpy.context.window_manager.windows[0]
        require(window.workspace.name == "Layout" and scene.frame_current == 0, "Unexpected startup state")
        area, = [a for a in window.screen.areas if a.type == "VIEW_3D"]
        view = area.spaces.active
        startup = dict(perspective=view.region_3d.view_perspective, shading=view.shading.type,
                       camera=view.camera.name, overlays=view.overlay.show_overlays,
                       gizmos=view.show_gizmo, scene_lights=view.shading.use_scene_lights,
                       scene_world=view.shading.use_scene_world)
        require(startup == dict(perspective="CAMERA", shading="MATERIAL", camera=scene.camera.name,
                                overlays=False, gizmos=False, scene_lights=True, scene_world=True),
                f"Unexpected presentation viewport: {startup}")
    cal, poses = poses_707()
    count = len(poses)
    require((scene.frame_start, scene.frame_end, scene.frame_step) == (0, count-1, 1)
            and render.fps / render.fps_base == 10, "Unexpected playback range or speed")
    require(scene.unit_settings.scale_length == 1, "Expected metre units")
    width, height = render.resolution_x, render.resolution_y
    require((width, height, render.resolution_percentage) == (1920, 1080, 100)
            and render.pixel_aspect_x == render.pixel_aspect_y and not render.use_border,
            "Unexpected image dimensions")
    K = intrinsic(cal, width, height)
    assets = check_assets(scene)
    camera = scene.camera
    cars = {name: scene.objects[name] for name in CARS}
    parts = {name: [o for o in car.children_recursive if o.type == "MESH"] for name, car in cars.items()}
    wheels = {name: [o for o in meshes if "rolling_radius_m" in o] for name, meshes in parts.items()}
    curves = {o.name: check_keys(o, count) for o in [camera, *cars.values()]}
    for index, name in enumerate(CARS, 1):
        require(len(wheels[name]) == 4 and len(parts[name]) == 5
                and all(m.pass_index == index and not m.hide_render for m in parts[name]),
                f"Missing or misidentified vehicle parts on {name}")
        curves.update({o.name: check_keys(o, count, wheel=True) for o in wheels[name]})

    errors = {name: [] for name in [camera.name, *CARS]}
    wheel_errors, projection_errors, separations = [], [], []
    for pose in poses:
        frame = pose["frame_id"]
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        require(scene.camera == camera, f"Camera changed at {frame}")
        cam = camera.evaluated_get(depsgraph)
        # Blender camera axes in world coordinates are right, up, backward.
        forward, left, up = pose["R"].T
        errors[camera.name].append(pose_error(cam, pose["camera"], np.column_stack((-left, up, -forward))))
        data = cam.data
        require(data.type == "PERSP" and np.allclose([data.clip_start, data.clip_end],
                [cal["near_m"], cal["far_m"]], rtol=0, atol=1e-6), f"Unexpected clipping at {frame}")
        frustum = np.asarray(cam.calc_matrix_camera(depsgraph, x=width, y=height))
        actual_K = np.array([[width*frustum[0, 0]/2, 0, width*(1-frustum[0, 2])/2],
                             [0, height*frustum[1, 1]/2, height*(1+frustum[1, 2])/2], [0, 0, 1]])
        require(np.allclose(actual_K, K, rtol=0, atol=.001), f"Calibration mismatch at {frame}")
        view = frustum @ np.linalg.inv(np.asarray(cam.matrix_world))
        xyz = {}
        for name, car in cars.items():
            p, rotation, travel = pose["cars"][name]
            errors[name].append(pose_error(car.evaluated_get(depsgraph), p, rotation))
            for wheel in wheels[name]:
                angles = np.asarray(wheel.evaluated_get(depsgraph).rotation_euler)
                wheel_errors.append(np.linalg.norm(angles - [0, travel / wheel["rolling_radius_m"], 0]))
            xyz[name] = points = vertices(parts[name], depsgraph)
            clip = points @ view[:, :3].T + view[:, 3]
            require(np.all(np.abs(clip[:, :3]) < clip[:, 3:]), f"{name} clipped at {frame}")
            pixels = (1 + clip[:, :2] / clip[:, 3:] * (1, -1)) * (width/2, height/2)
            ref = project(points, pose["camera"], pose["R"], K)
            projection_errors.append(np.abs(pixels - ref).max())
        separations.append(xyz[CARS[1]][:, 1].min() - xyz[CARS[0]][:, 1].max())

    maxima = {name: dict(zip(("position_m", "orientation_rad"), np.max(values, axis=0).tolist()))
              for name, values in errors.items()}
    require(all(e["position_m"] <= 1e-5 and e["orientation_rad"] <= 1e-6 for e in maxima.values()),
            f"Playback differs from archive: {maxima}")
    require(max(wheel_errors) <= 1e-5 and min(separations) > 0, "Wheel motion or lane separation")
    require(max(projection_errors) <= .005, "Reprojection mismatch")
    report = dict(
        blend_sha256=digest(bpy.data.filepath), blender=bpy.app.version_string,
        archive=DATA.relative_to(ROOT).as_posix(), reference_sha256=digest(REFERENCE),
        assets=assets, render_device=scene.cycles.device, denoiser=scene.cycles.denoiser,
        frames_checked=count, fps=render.fps/render.fps_base, keyed_channels=curves,
        capture_sim_s=[poses[0]["capture_sim_s"], poses[-1]["capture_sim_s"]],
        resolution=[width, height], K_blender=actual_K.tolist(), K_archive_scaled=K.tolist(),
        max_pose_errors=maxima, wheel_max_rad=float(max(wheel_errors)),
        min_lateral_clearance_m=float(min(separations)), projection_max_px=float(max(projection_errors)),
    )
    if presentation:
        report["startup_view"] = startup
    write_json(destination, report)
    print("Checked saved replay", report)


if __name__ == "__main__":
    main()
