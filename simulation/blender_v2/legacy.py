"""Flight 707 control scene. Use the archived SDF boxes and COLLADA car mesh."""
from pathlib import Path
from xml.etree import ElementTree as ET
import bpy
from replay import CARS, old_geometry


def material(name, color, texture=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = .91
    shader.inputs['Base Color'].default_value = color
    if texture:
        tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(str(texture), check_existing=True)
        mat.node_tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
    return mat


def body(mesh, name, idx):
    car = bpy.data.objects.new(name, mesh)
    car.pass_index = idx + 1
    bpy.context.collection.objects.link(car)
    return car


def build_legacy(folder):
    assets = folder / 'assets'
    world = ET.parse(folder / 'world.sdf').find('world')
    for model in world.findall('model'):
        if model.findtext('static') != 'true':
            continue
        visual = model.find('link/visual')
        xyz = list(map(float, model.findtext('pose').split()))
        if any(xyz[3:]) or visual.find('geometry/box') is None:
            raise ValueError('Expected axis-aligned static box')
        dimensions = list(map(float, visual.findtext('geometry/box/size').split()))
        colour = list(map(float, visual.findtext('material/diffuse').split()))
        albedo = visual.findtext('material/pbr/metal/albedo_map')
        texture = assets / Path(albedo).name if albedo else None
        bpy.ops.mesh.primitive_cube_add(size=1, location=xyz[:3])
        block = bpy.context.object
        block.name = model.get('name')
        block.dimensions = dimensions
        if texture:
            uv = block.data.uv_layers.active.data
            for face in block.data.polygons:
                axes = [i for i, x in enumerate(face.normal) if abs(x) < .5]
                for li in face.loop_indices:
                    co = block.data.vertices[block.data.loops[li].vertex_index].co
                    uv[li].uv = [co[j]+.5 for j in axes]
        block.data.materials.append(material(block.name, colour, texture))

    verts, uvs, triangles = old_geometry(folder)
    mesh = bpy.data.meshes.new("Gazebo 707 legacy car")
    mesh.from_pydata(verts.tolist(), [], triangles.tolist())
    mesh.update()
    uv = mesh.uv_layers.new()
    for loop in mesh.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.materials.append(material('legacy car', (1, 1, 1, 1), assets / 'car.png'))
    return {name: body(mesh, name, i) for i, name in enumerate(CARS)}
