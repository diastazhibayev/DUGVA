"""Make an editable copy of flight 707 with the Layout viewport ready for playback.

Run from the repository root with Blender 4.5 LTS:
blender -b runs/blender_v2/new_1080/flight_707.blend --python-exit-code 1 -P simulation/blender_v2/present_blend.py
"""
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import bpy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/blender_v2/new_1080/flight_707.blend"
TARGET = ROOT / "deliverables/Simulation_V2/Flight_707.blend"


def main():
    if Path(bpy.data.filepath).resolve() != SOURCE:
        raise ValueError(f"Open {SOURCE} before running this script")
    if TARGET.exists():
        raise FileExistsError(f"Refusing to overwrite {TARGET}")
    screen = bpy.data.screens["Layout"]
    viewport, = [area.spaces.active for area in screen.areas if area.type == "VIEW_3D"]
    viewport.camera = bpy.context.scene.camera
    viewport.region_3d.view_perspective = "CAMERA"
    viewport.region_3d.view_camera_zoom = 20
    viewport.shading.type = "MATERIAL"
    viewport.shading.use_scene_lights = True
    viewport.shading.use_scene_world = True
    viewport.overlay.show_overlays = False
    viewport.show_gizmo = False

    TARGET.parent.mkdir(exist_ok=True, parents=True)
    # Blender's background save has no interactive overwrite prompt. Use exclusive
    # creation even if another process creates the destination during compression.
    with TemporaryDirectory(dir=TARGET.parent) as staging:
        copy = Path(staging) / TARGET.name
        result = bpy.ops.wm.save_as_mainfile(filepath=str(copy), compress=True,
                                             relative_remap=False, copy=True)
        if "FINISHED" not in result:
            raise RuntimeError("Blender could not save the presentation copy")
        with copy.open("rb") as source, TARGET.open("xb") as output:
            copyfileobj(source, output)
    print("Saved presentation copy", TARGET)


if __name__ == "__main__":
    main()
