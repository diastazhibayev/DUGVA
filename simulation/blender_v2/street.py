"""Seeded streetscape for the two-car Gazebo replay, in metres and ENU axes."""

from functools import lru_cache
from math import cos, pi, sin
from random import Random

import bpy
import numpy as np
from mathutils import Vector


@lru_cache(maxsize=None)
def _colour(hex_value):
    return tuple((c / 255.0) ** 2.2 for c in bytes.fromhex(hex_value))


def _tint(rgb, factor):
    return tuple(c * factor for c in rgb)


def _shader(name, roughness, variation=0, scale=1, image=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = roughness
    if image is not None:
        colour = nodes.new('ShaderNodeTexImage')
        colour.image = image
        colour.extension = 'EXTEND'
    else:
        colour = nodes.new('ShaderNodeVertexColor')
        colour.layer_name = 'Albedo'
    if variation:
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = scale
        noise.inputs['Detail'].default_value = 5
        noise.inputs['Roughness'].default_value = 0.72
        noise.inputs['Distortion'].default_value = 0.21
        links.new(nodes.new('ShaderNodeNewGeometry').outputs['Position'], noise.inputs['Vector'])
        ramp = nodes.new('ShaderNodeValToRGB')
        for e, level, val in zip(ramp.color_ramp.elements, [0.22, 0.78],
                                 [1 - variation, 1 + variation]):
            e.position = level
            e.color = (val, val, val, 1)
        links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
        mix = nodes.new('ShaderNodeMixRGB')
        mix.blend_type = 'MULTIPLY'
        mix.inputs[0].default_value = 1
        links.new(colour.outputs['Color'], mix.inputs[1])
        links.new(ramp.outputs['Color'], mix.inputs[2])
        colour = mix
    links.new(colour.outputs['Color'], bsdf.inputs['Base Color'])
    return mat


def _mesh(name, verts, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return mesh


class _Batch:
    """Bake static geometry into a few meshes, with independent colours per face."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.colours = []

    def face(self, verts, colour):
        start = len(self.vertices)
        self.vertices.extend(verts)
        self.faces.append(tuple(range(start, start + len(verts))))
        self.colours.append(colour)

    def box(self, x, y, z, width, depth, height, colour):
        """Boxes use their footprint centre at the base."""
        i = len(self.vertices)
        for elev in (z, z + height):
            self.vertices.extend((x + a * width / 2, y + b * depth / 2, elev)
                                 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
        for seq in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                    (2, 3, 7, 6), (3, 0, 4, 7)):
            self.faces.append(tuple(i + n for n in seq))
        self.colours.extend([colour] * 6)

    def pipe(self, base, end, radius, colour, tip=None, sides=7):
        origin, target = Vector(base), Vector(end)
        axis = (target - origin).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        start = len(self.vertices)
        for centre, r in ((origin, radius), (target, tip if tip is not None else radius)):
            for j in range(sides):
                angle = j * 2 * pi / sides
                self.vertices.append(tuple(centre + (u * cos(angle) + v * sin(angle)) * r))
        for j in range(sides):
            a, b = start + j, start + (j + 1) % sides
            self.faces.append((a, b, b + sides, a + sides))
        self.faces.append(tuple(range(start + sides, start + 2 * sides)))
        self.colours.extend([colour] * (sides + 1))

    def finish(self, name, *args):
        mesh = _mesh(name, self.vertices, self.faces, _shader(name, *args))
        attr = mesh.color_attributes.new(name='Albedo', type='FLOAT_COLOR', domain='CORNER')
        rgba = np.ones((len(self.colours), 4), np.float32)
        rgba[:, :3] = self.colours
        data = np.repeat(rgba, [len(face) for face in self.faces], axis=0)
        attr.data.foreach_set('color', data.ravel())
        mesh.update()
        self.vertices.clear()
        self.faces.clear()
        self.colours.clear()


def _asphalt(seed):
    """Paint a continuous, flat survey surface. One texel covers 5 cm."""
    rng = np.random.default_rng(seed)
    w, h = 4096, 256
    x = (np.arange(w)[None, :] + .5 - w / 2) * .05
    y = (np.arange(h)[:, None] + .5 - h / 2) * .05

    def field(dx, dy):
        u, v = np.arange(w) / dx, np.arange(h) / dy
        src = rng.standard_normal((int(v[-1]) + 2, int(u[-1]) + 2))
        i, j = u.astype(int), v.astype(int)
        rows = src[:, i] * (1 - u % 1) + src[:, i + 1] * (u % 1)
        return rows[j] * (1 - v % 1)[:, None] + rows[j + 1] * (v % 1)[:, None]

    fine = field(1, 1)
    value = .117 + .019 * field(93, 63) + .011 * field(25, 13)
    value += .011 * field(8, 6) + .012 * field(3, 2) + .015 * fine
    for path in (-2.22, -.70, .70, 2.22):
        drift = .07 * np.sin(.3 * x + path) + .04 * np.sin(.8 * x)
        value -= .022 * np.exp(-((y - path + drift) / .27) ** 2)
    value += .009 * field(135, 3)
    value -= .044 * np.exp(-((abs(y) - 3.18) / .33) ** 2)
    for _ in range(65):
        k = rng.integers(90, w - 90)
        j = rng.integers(66, h - 80)
        length = rng.integers(6, 82)
        offset = np.cumsum(rng.normal(.05, .6, length)).astype(int)
        value[j + offset, k + np.arange(length)] *= rng.uniform(.35, .78)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = np.clip(value, .025, .28)[:, :, None] * np.array([.95, .985, 1.045])
    wear = np.clip(.81 + .14 * fine + .12 * field(7, 4), 0, 1)

    def stripe(indices, rgb):
        a = wear[indices, None]
        rgba[indices, :3] = a * rgb + (1 - a) * rgba[indices, :3]

    crossing = (abs(x + 19) < 1.65) | (abs(x - 29) < 1.65)
    clear = (abs(x + 19) > 2.55) & (abs(x - 29) > 2.55) & (abs(x - 23) > 3.2)
    stripe((abs(y) < .06) & ((x + 1.2) % 5.9 < 2.45) & clear, [.74, .43, .053])
    stripe((abs(abs(y) - 2.8) < .055) & ~crossing &
           ((y < 0) | (abs(x - 23) > 3.08)), [.65, .65, .57])
    stripe(crossing & (abs(y) <= 2.83) & ((y + .21) % .80 < .40), [.72, .71, .63])
    for cx in (-19, 29):
        stripe(((abs(x - cx + 2.8) < .12) & (y < -.09) & (y > -2.81)) |
               ((abs(x - cx - 2.8) < .12) & (y > .09) & (y < 2.81)), [.73, .71, .64])
    image = bpy.data.images.new('Worn asphalt', width=w, height=h, float_buffer=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    verts = [(-100, -3.3, 0), (100, -3.3, 0), (100, 3.3, 0), (-100, 3.3, 0)]
    mesh = _mesh('Main carriageway', verts, [(0, 1, 2, 3)], _shader('Asphalt', .88, image=image))
    uv = mesh.uv_layers.new(name='Survey')
    for i, (xx, yy, _) in enumerate(verts):
        uv.data[i].uv = (.5 + xx / (w * .05), .5 + yy / (h * .05))
    mesh.update()


def _tree(rng, wood, leaves, x, y, height, radius):
    tint = _colour(rng.choice(['60773d', '426032', '4e6937', '465c35', '738451', '7c8743']))
    bark = _colour('594f40')
    trunk = height * .57
    wood.pipe((x, y, -.09), (x + .07, y, trunk), radius * .077, bark, radius * .037)
    for j in range(7):
        angle = j * 2.399
        p = (x + cos(angle) * radius * .67, y + sin(angle) * radius * .67,
             height * rng.uniform(.61, .85))
        wood.pipe((x, y, trunk * .72), p, radius * .04, bark, .025, 5)
    # Small overlapping lobes with ragged edges keep a legible silhouette from above.
    for j in range(65 if height > 2 else 30):
        angle = j * 2.399 + rng.uniform(-.25, .25)
        t = rng.uniform(.08, .90) ** .5
        ax = x + radius * t * cos(angle)
        ay = y + radius * .94 * t * sin(angle)
        az = height * (.92 - .20 * t * t + rng.uniform(-.17, .08))
        r = radius * rng.uniform(.17, .38)
        hue = _tint(tint, rng.uniform(.54, 1.28) * (az / height) ** .6)
        last = len(leaves.vertices)
        leaves.vertices.extend([(ax, ay, az + r * .65), (ax, ay, az - r * .78)])
        for k in range(6):
            d, a = rng.uniform(.55, .83) * r, angle + k * pi / 3
            leaves.vertices.append((ax + d * cos(a), ay + d * sin(a), az + rng.uniform(-.4, .4) * r))
        for k in range(6):
            v, w = last + k + 2, last + (k + 1) % 6 + 2
            leaves.faces.extend(((last, v, w), (last + 1, w, v)))
            leaves.colours.extend((_tint(hue, rng.uniform(.53, .89)), _tint(hue, .47)))
        # Sample the spherical crown in three dimensions. Each blade has its own
        # yaw, elevation, size, and tone, independent of the observer.
        for j in range(58 if height > 2 else 35):
            a = j * 2.399 + rng.uniform(-.35, .35)
            z = rng.uniform(-.63, 1.)
            radial = r * rng.uniform(.77, 1.15) * (1 - z*z) ** .5
            ox, oy = ax + cos(a) * radial, ay + sin(a) * radial
            oz = az + z * r
            d = min(.18, r * rng.uniform(.11, .29))
            a += rng.uniform(-1.3, 1.3)
            dx, dy = d*cos(a), d*sin(a)
            dz = d*rng.uniform(-.98, .84)
            leaves.face(((ox-dx, oy-dy, oz-dz), (ox+.52*dy, oy-.52*dx, oz+.22*d),
                         (ox+dx, oy+dy, oz+dz), (ox-.46*dy, oy+.46*dx, oz+.15*d)),
                        _tint(hue, rng.uniform(.67, 1.71)))


def _pavement(rng, stone, metal):
    paving = _colour('bbb6aa')
    curb = _colour('bebab2')
    iron = _colour('47494a')
    pole = _colour('9ba4aa')
    for side in (-1, 1):
        ranges = [(-90, 90)] if side < 0 else [(-90, 19.9), (26.1, 90)]
        for a, b in ranges:
            stone.box((a + b) / 2, side * 4.46, -.08, b - a, 2.32, .20, _colour('766f67'))
            n = round((b - a) / 1.55)
            width = (b - a) / n
            for i in range(n):
                x = a + (i + .5) * width
                stone.box(x, side * 3.395, 0, width - .018, .19, .153, _tint(curb, rng.uniform(.75, 1.12)))
                for row in range(2):
                    stone.box(x, side * (4.025 + row * 1.05), .115, width - .015,
                              1.035, .022, _tint(paving, rng.uniform(.85, 1.1)))
                if i % 7 == 0:
                    metal.box(x, side * 3.115, -.001, .69, .32, .011, iron)
                    for nbar in range(9):
                        metal.box(x - .28 + nbar * .07, side * 3.115, .01, .026, .277, .006, pole)
        for x in range(-85 + 8 * side, 85, 19):
            # A lamp outside the lane can still occlude a car in the oblique view.
            if abs(x) < 14 or abs(x - 23) < 4 or abs(x + 19) < 2:
                continue
            y = side * 3.82
            metal.pipe((x, y, -.09), (x, y, 5.2), .077, pole, .042)
            metal.pipe((x, y, 4.9), (x, y - side * 1.16, 5.27), .04, pole)
            metal.box(x, y - side * 1.4, 5.18, .28, .65, .13, _colour('78848d'))
        for x in ((-62, -35, -12, 14, 34, 53) if side > 0 else (-56, -29, -7, 26, 42)):
            y = side * 5.25
            x += rng.uniform(-2.3, 2.3)
            for t in (-.66, .66):
                metal.box(x + t, y, .13, .075, .42, .43, iron)
            for j in range(4):
                stone.box(x, y + (j - 1.5) * .123, .56, 1.83, .102, .055, _colour('97643e'))
            stone.box(x, y + side * .24, .55, 1.83, .05, .45, _colour('71442b'))
            if rng.random() < .58:
                metal.pipe((x+1.46, y, .13), (x+1.46, y, .94), .22, _colour('364d46'), sides=10)
                metal.pipe((x+1.46, y, .94), (x+1.46, y, .98), .25, iron, sides=10)
    for x in (-38, -14, 8, 38):
        y = rng.choice((-2.43, 2.43))
        metal.pipe((x, y, .001), (x, y, .004), .29, _colour('696865'), sides=20)
        metal.pipe((x, y, .004), (x, y, .005), .255, iron, sides=20)
    # A narrower access road joins the northern curb.
    stone.box(23, 40.3, -.1, 6.2, 74, .10, _colour('646468'))
    for x in (19.3, 26.7):
        stone.box(x, 41, -.1, 1.2, 71, .24, paving)
    stone.box(21.62, 4.1, .001, 2.5, .22, .008, _colour('deddd1'))
    for y in range(6, 72, 6):
        stone.box(23, y + 1, .001, .1, 2.35, .006, _colour('d7b25c'))


def _building(rng, stone, metal, glass, x, y, width, depth, floors, pitched):
    height = floors * 3.16
    wall = _colour(rng.choice(['c8bca4', 'ac886e', 'd3cfc1', 'b5ada1', 'd4c2ae', 'a39887']))
    roof = _colour(rng.choice(['a29e94', '9ca0a0', 'bab9b0', 'a4a598']))
    trim = _colour('e3dfd5')
    steel = _colour('766f67')
    stone.box(x, y, -.16, width, depth, height + .16, wall)
    n = max(3, round(width / 3.05))
    module = width / n
    win = _colour(rng.choice(['31454f', '445963', '485756', '303b47']))
    decor = Random(int(x * 10000 + 29*y))
    awnings = [_colour(c) for c in ('335665','395851','70544c','b28458','b5aa91','794e47')]
    awning = decor.choice(awnings)
    for side in (-1, 1):
        front = y + side * depth / 2
        for level in range(floors):
            z = level * 3.16
            stone.box(x, front + side * .045, z + 2.92, width + .10, .16, .14, trim)
            for i in range(n):
                u = x + (i - (n - 1) / 2) * module
                ground = level == 0
                w, h = module * (.85 if ground else .63), 2.55 if ground else 1.52
                base = z + (.12 if ground else .92)
                stone.box(u, front + side * .045, base - .08, w + .2, .14, h + .18, trim)
                glass.box(u, front + side * .126, base, w, .031, h, _tint(win, rng.uniform(.65, 1.55)))
                metal.box(u, front + side * .16, base, .065, .043, h, steel)
                stone.box(u, front + side * .15, base - .10, w + .27, .34, .08, trim)
                if ground:
                    if i % 3 == 0:
                        awning = decor.choice(awnings)
                    if decor.random() < .73:
                        metal.box(u, front + side * .55, z + 2.6, module - .045, 1.1, .15, awning)
                        metal.box(u, front + side * 1.07, z + 2.42, module - .045, .055, .2, awning)
                else:
                    metal.box(u, front + side * .17, base + .98, w, .055, .05, steel)
                    if decor.random() < .58:
                        blind = decor.uniform(.24, 1.14)
                        stone.box(u + .25*w, front + side * .15, base + h - blind, .463*w,
                                  .017, blind, _colour(decor.choice(['b2b4aa','949689','a89b8e'])))
                    if decor.random() < .28:
                        metal.box(u - .53, front + side*.26, z + .22, .86, .53, .52, _colour('b4ae99'))
                        metal.pipe((u-.53, front+side*.51, z+.48), (u-.53, front+side*.54, z+.48),
                                   .217, _colour('676966'), sides=10)
        for t in (-1,1):
            sx = x + t * width / 2
            metal.pipe((sx, front+side*.16, .04), (sx, front+side*.16, height), .075, steel)
            if side < 0:
                continue
            for i in range(floors):
                z = i * 3.16
                stone.box(sx+t*.045, y, z+2.92, .15, depth, .14, trim)
                for cy in (-.28, 0, .28):
                    glass.box(sx + t*.04, y+cy*depth, z+.91, .09, 1.36, 1.46, win)
                    metal.box(sx + t*.1, y+cy*depth, z+.91, .04, .065, 1.46, steel)
                    stone.box(sx + t*.12, y+cy*depth, z+.81, .28, 1.65, .1, trim)
    if pitched:
        ridge = height + min(2.55, depth * .22)
        w = width / 2 + .32
        d = depth / 2 + .45
        tile = _colour(rng.choice(['8c4d39', '8e5e4c', '475a64', '625955']))
        for side in (-1, 1):
            edge = y + side * d
            stone.face(((x - side*w, y, ridge), (x + side*w, y, ridge),
                        (x + side*w, edge, height), (x - side*w, edge, height)), tile)
            end = x + side * width / 2
            stone.face(((end, y - side*d, height), (end, y + side*d, height),
                        (end, y, ridge)), wall)
            for i in range(1, 19):
                f = i / 19
                stone.box(x, y + side * d * f, ridge - f*(ridge-height) - .03,
                          w * 2, .064, .046, _tint(tile, .7))
                for t in range(-int(w)+1, int(w), 2):
                    cx = x + t + (i % 2) * .54
                    stone.box(cx, y + side * d * f, ridge - f*(ridge-height) - .04,
                              1.81, .083, .076, _tint(tile, decor.uniform(.48, 1.12)))
            for i in range(1, n):
                cx = x - width/2 + module*i
                metal.pipe((cx, y, ridge+.026), (cx, edge, height+.026), .037, _tint(tile, .63), sides=5)
                if decor.random() < .43:
                    for span, tint, dz in ((.70, steel, .09), (.58, _colour('425562'), .107)):
                        corners = []
                        for dx, dy in ((-1,-1),(1,-1),(1,1),(-1,1)):
                            along = side*.52*d + dy*span
                            corners.append((cx+dx*span, y+along, ridge-(ridge-height)*abs(along)/d+dz))
                        glass.face(corners, tint)
            metal.box(x, edge, height - .095, 2*w, .158, .16, steel)
        stone.box(x, y, ridge, 2*w, .22, .073, tile)
        for dx in (-.29, .29):
            stone.box(x + width*dx, y + .33, ridge - .4, .74, .6, .98, wall)
            metal.box(x + width*dx, y + .33, ridge + .58, .86, .7, .07, steel)
            metal.pipe((x + width*dx, y + .33, ridge+.65), (x + width*dx, y+.33, ridge+.97),
                       .20, _colour('454440'), sides=12)
        return
    stone.box(x, y, height, width, depth, .10, roof)
    for side in (-1, 1):
        stone.box(x, y + side*(depth-.18)/2, height, width, .18, .54, trim)
        stone.box(x + side*(width-.18)/2, y, height, .18, depth-.36, .54, trim)
    for i in range(1, n):
        stone.box(x - width/2 + i*module, y, height + .10, .048, depth - .38, .011, _tint(roof, .69))
    stone.box(x - .32*width, y + .23*depth, height + .10, 3.4, 3.3, 2.35, wall)
    metal.box(x - .32*width, y + .23*depth, height + 2.45, 3.66, 3.56, .13, steel)
    for i in range(rng.randint(2, 4)):
        cx, cy = x + .24*width, y + (i - 1.5)*1.77
        stone.box(cx, cy, height + .10, 1.23, 1.46, .72, trim)
        metal.pipe((cx, cy, height + .82), (cx, cy, height + .86), .47, _colour('42474c'), sides=16)
        metal.pipe((cx, cy, height + .86), (cx, cy, height + .89), .115, trim)
        for t in (-.21, 0, .21):
            metal.box(cx+t, cy, height + .895, .028, .86, .022, steel)
    metal.box(x - .05*width, y + .25*depth, height + .11, width*.54, .40, .25, steel)
    metal.box(x + .17*width, y, height + .11, .41, .5*depth, .31, steel)
    for i in range(decor.randint(3,7)):
        px, py = x+width*decor.uniform(-.38,.06), y+depth*decor.uniform(-.015,.17)
        metal.pipe((px, py, height+.09), (px, py, height+.68), .115, steel)
        metal.pipe((px, py, height+.68), (px, py, height+.73), .175, trim)
    if rng.random() < .63:
        for i in range(5):
            for j in range(3):
                px, py = x + i*1.04 - 4.6, y + j*1.56 - 3.95
                metal.box(px+.5, py+1.37, height+.1, .94, .077, .42, steel)
                glass.face(((px, py, height+.2), (px+1, py, height+.2),
                            (px+1, py+1.49, height+.57), (px, py+1.49, height+.57)), _colour('283b52'))


def build_street(seed: int = 707):
    """Build the static backdrop only. All scenery keeps object pass index zero."""
    rng = Random(seed)
    _asphalt(seed)
    stone, metal, glass, ground, foliage = (_Batch() for _ in range(5))
    ground.box(0, 0, -.21, 240, 190, .135, _colour('74824d'))
    _pavement(rng, stone, metal)
    # Mixed frontage with a small landscaped setback, in front of a second block.
    rows = (
        (19, [(-69, 23, 3, False), (-47, 16, 2, True), (-24, 20, 3, False),
              (2, 24, 3, True), (38, 17, 2, False), (57, 17, 3, True), (78, 19, 2, False)]),
        (43, [(-70, 22, 3, True), (-44, 20, 4, False), (-16, 25, 3, True),
              (8, 16, 3, False), (42, 24, 4, True), (71, 23, 3, False)]),
        (-20, [(-55, 17, 2, False), (-30, 21, 3, True), (-7, 20, 2, False),
               (19, 21, 2, True), (43, 18, 3, False), (66, 19, 2, True)]))
    for y, row in rows:
        for x, width, floors, pitched in row:
            yg = y + rng.uniform(-1, 1)
            depth = rng.uniform(10.8, 13.3)
            _building(rng, stone, metal, glass, x, yg, width, depth, floors, pitched)
            stone.box(x, yg, -.11, width+1.89, depth+3.28, .15, _colour('afa898'))
            if abs(y) < 30:
                side = 1 if y > 0 else -1
                for offset in (-.29, .22):
                    stone.box(x + width*offset, side*9.2, -.095, 2.6, 7.24, .17, _colour('c2bfb5'))
    stone.box(0, 30, -.14, 181, 4, .112, _colour('777677'))
    for y in (7.9, -7.5, 27.4, 34.4):
        x = -82
        while x < 83:
            x += rng.uniform(5.15, 9.3)
            if (y > 0 and abs(x-23) < 5.0) or abs(x+19) < 2.0:
                continue
            r = rng.uniform(1.65, 3.04)
            _tree(rng, stone, foliage, x, y + rng.uniform(-.7, .7), rng.uniform(4.3, 7.4), r)
    for x, y in [(-35, 9.7), (-9, 9.9), (13.4, 9.2), (36, -9), (-14, -8.9), (3, -8.9)]:
        for dx in (-1, .3, 1.7):
            _tree(rng, stone, foliage, x + dx, y, rng.uniform(.8, 1.75), rng.uniform(.58, 1.27))
    ground.finish('Grass and verges', .95, .85, .66)
    stone.finish('Masonry and wood', .87, .36, 1.1)
    metal.finish('Street and rooftop fittings', .43)
    glass.finish('Windows and solar panels', .19)
    foliage.finish('Tree canopies', .91, .80, 3.5)
