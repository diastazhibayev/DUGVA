"""Original metre-scale vehicles for Blender. Local +X is forward, +Z is up."""
from __future__ import annotations

from math import cos, pi, sin, sqrt

import bpy
from mathutils import Vector


_TYRE = 0.322
_AXLES = (-1.34, 1.34)


def _finish(name, rgb, metal, rough, coat=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = .17
    return mat


def _palette(name, hatch):
    paint = (.53, .022, .012) if hatch else (.69, .74, .76)
    specs = {
        "paint": (paint, .26, .29, .4),
        "screen": ((.018, .036, .054), .14, .20, .22),
        "glass": ((.009, .018, .029), .18, .19, .20),
        "trim": ((.009, .012, .015), .08, .32),
        "rubber": ((.016, .017, .018), .01, .78),
        "alloy": ((.44, .47, .49), .69, .24),
        "steel": ((.086, .093, .102), .62, .34),
        "lamp": ((.76, .84, .91), .38, .17, .4),
        "brake": ((.62, .007, .005), .1, .22, .58),
        "amber": ((.90, .22, .025), .15, .21, .4),
        "plate": ((.77, .78, .71), .02, .42),
    }
    return {k: _finish(f"{name} {k}", *spec) for k, spec in specs.items()}


class _Part:
    """Merge surfaces by rigid part so replay only updates five meshes per car."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.styles = []

    def loft(self, rings, material):
        # The first ring faces out of the starting end and the last is reversed.
        start = len(self.vertices)
        n = len(rings[0])
        for i, section in enumerate(rings):
            if len(section) != n:
                raise ValueError("Inconsistent loft section")
            self.vertices.extend(section)
            if i == 0:
                continue
            a = start + (i - 1) * n
            for j in range(n):
                b, c = a + j, a + (j + 1) % n
                self.faces.append((b, b + n, c + n, c))
                self.styles.append((material(i - 1, j) if callable(material) else material, True))
        end = len(self.vertices)
        self.faces.extend((tuple(range(start, start + n)), tuple(range(end - 1, end - n - 1, -1))))
        self.styles.extend([(material(0, 0) if callable(material) else material, False)] * 2)

    def oval(self, centre, radii, material):
        rings = []
        x, y, z = centre
        a, b, c = radii
        for i in range(-4, 5):
            u = i * pi / 9
            ring = []
            for j in range(16):
                v = j * pi / 8
                dx, dy = a * sin(u), b * cos(u) * sin(v)
                ring.append((x+dx, y+dy, z + c*cos(u)*cos(v)))
            rings.append(ring)
        self.loft(rings, material)

    def strip(self, points, radius, material):
        pts = [Vector(p) for p in points]
        rings = []
        up = Vector((0, 0, 1))
        for i, p in enumerate(pts):
            t = (pts[min(i + 1, len(pts) - 1)] - pts[max(0, i - 1)]).normalized()
            a = t.cross(up)
            if a.length < .001:
                a = t.cross(Vector((0, 1, 0)))
            a.normalize()
            up = a.cross(t)
            rings.append([tuple(p + radius*(a*cos(j*pi/4) + up*sin(j*pi/4))) for j in range(8)])
        self.loft(rings, material)

    def object(self, root, suffix, paints):
        name = f"{root.name} {suffix}"
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        slots = {}
        for face, (paint, smooth) in zip(mesh.polygons, self.styles, strict=True):
            if paint not in slots:
                slots[paint] = len(mesh.materials)
                mesh.materials.append(paints[paint])
            face.material_index = slots[paint]
            face.use_smooth = smooth
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.parent = root
        obj.pass_index = root.pass_index
        return obj


def _sample(stations, x):
    for (a, *first), (b, *last) in zip(stations, stations[1:]):
        if x <= b:
            return tuple(u + (v-u)*(x-a)/(b-a) for u, v in zip(first, last))
    return stations[-1][1:]


def _body(part, hatch):
    # Longitudinal station, half-width, upper surface and lower sill height.
    stations = [
        (-2.20, .54, .83, .34), (-2.18, .69, .88, .29), (-2.12, .79, .93, .25),
        (-2.00, .86, .97, .22), (-1.78, .887, .98, .20), (-1.36, .901, .97, .18),
        (-.91, .89, .96, .175), (-.12, .884, .934, .175), (.88, .889, .895, .175),
        (1.32, .90, .87, .18), (1.70, .885, .816, .19), (1.95, .839, .762, .208),
        (2.10, .765, .705, .223), (2.17, .631, .659, .234), (2.20, .46, .60, .25),
    ]
    xs = {t[0] for t in stations}
    for xc in _AXLES:
        xs.update(xc + .356 * cos(pi*j/28) for j in range(29))
        xs.update((xc - .393, xc + .393))
    sections = []
    for x in sorted(xs):
        w, h, sill = _sample(stations, x)
        d = abs(abs(x) - _AXLES[1])
        z = _TYRE + sqrt(max(0, .356**2-d**2)) if d <= .35601 else sill
        shoulder = h - min(.13, (h-z)*.54)
        flank = [
            (.52*w, h-.004), (.73*w, h-.018), (.805*w, h-.015),
            (.91*w, h-.033), (.971*w, h-.067), (.99*w, shoulder),
            (.998*w, shoulder-.014), (w, .56*shoulder+.44*z),
            (.987*w, z+.042), (.995*w, z+.016), (.982*w, z), (.74*w, z),
            (.724*w, sill-.005),
        ]
        sections.append([(x, 0, h)] + [(x, y, z) for y, z in flank] +
                        [(x, -y, z) for y, z in reversed(flank)])

    def panel(i, j):
        return "trim" if 11 <= j <= 15 else "paint"

    part.loft(sections, panel)
    for s in (-1, 1):
        for x in (-.94, -.31 if hatch else -.23, .91):
            y, z, _ = _sample(stations, x)
            part.strip([(x, s*y*.99, .212), (x+.014, s*y, .56), (x, s*y*.995, z-.135),
                        (x-.022, s*y*.972, z-.063)], .005, "trim")
        for x in (-.80, -.136):
            y, z, _ = _sample(stations, x)
            part.oval((x, s*y, z-.155), (.113, .015, .022), "steel")
            part.oval((x, s*(y+.011), z-.15), (.095, .014, .015), "alloy")
        part.strip([(-.93, s*.86, .192), (0, s*.86, .185), (.93, s*.86, .192)], .026, "trim")
        for xs in ([1.04, 1.34, 1.7, 1.95, 2.10], [-2.09, -1.99, -1.80, -1.68]):
            line = []
            for x in xs:
                w, z, _ = _sample(stations, x)
                line.append((x, s*w*.73, z-.018))
            part.strip(line, .006, "trim")


def _cabin(part, hatch):
    # The glass, pillars and roof share edges, even around the windscreen corners.
    section = [
        (-1.97, 1.01), (-1.91, 1.086), (-1.80, 1.20), (-1.61, 1.38),
        (-1.52, 1.435), (-1.42, 1.458), (-1.27, 1.476), (-.86, 1.485),
    ] if hatch else [
        (-1.74, 1.003), (-1.63, 1.056), (-1.48, 1.146), (-1.18, 1.32),
        (-1.01, 1.398), (-.90, 1.427), (-.78, 1.441),
    ]
    rear_screen = (section[1][0], section[4][0])
    base = -.31 if hatch else -.23
    section += [(base-.055, 1.48 if hatch else 1.46), (base+.055, 1.48 if hatch else 1.46),
                (.104, 1.461 if hatch else 1.442), (.22, 1.419), (.29, 1.389),
                (.405, 1.321), (.67, 1.165), (.905, 1.019), (1.044, .943), (1.09, .91)]
    rings = []
    for x, z in section:
        belt = .923 - x*.033
        roof = .633 + .235*(1.46-z)
        edge = min(.067, max(.011, .45*(z-belt)))
        dx = -.076 if x > .10 else .076 if x < -.74 else 0
        flank = [
            (x+.16*dx, .40*roof, z-.12*edge), (x+.45*dx, .70*roof, z-.31*edge),
            (x+.72*dx, .88*roof, z-.51*edge), (x+.85*dx, .95*roof, z-.62*edge),
            (x+dx, roof, z-.76*edge), (x+dx, roof+.022, z-edge),
            (x+dx, roof+.030, z-edge-.012), (x+.65*dx, (roof+.855)/2, (z-edge+belt)/2),
            (x, .805, belt), (x, .822, belt-.024), (x, .817, belt-.12),
        ]
        rings.append([(x, 0, z)] + flank + [(u, -v, a) for u, v, a in reversed(flank)])

    def panel(i, j):
        x = (section[i][0]+section[i+1][0])/2
        j = min(j, len(rings[0])-1-j)
        if j < 4 and (rear_screen[0] < x < rear_screen[1] or .29 < x < 1.044):
            return "screen" if x > 0 else "glass"
        if 6 <= j <= 9 and (-1.61 if hatch else -1.18) < x < .905:
            if j == 9:
                return "trim" if hatch else "alloy"
            return "trim" if j == 6 or abs(x-base) < .05 else "glass"
        return "paint"

    part.loft(rings, panel)
    for s in (-1, 1):
        part.strip([(.755, s*.797, .932), (.737, s*.872, .951),
                    (.735, s*.912, .977)], .021, "trim")
        part.oval((.730, s*.909, .992), (.094, .077, .051), "trim")
        part.oval((.74, s*.909, 1.014), (.089, .077, .038), "paint")
        part.oval((.657, s*.91, .993), (.014, .062, .035), "alloy")
        line = [r[4] for r in rings[5:-6]]
        part.strip([(x, s*y, z+.003) for x, y, z in line], .008, "trim")
        if hatch:
            part.strip([(x, s*(y-.06), z+.025) for x, y, z in line], .021, "steel")
    if hatch:
        part.oval((-1.55, 0, 1.441), (.132, .664, .031), "paint")
        part.strip([(-1.666, -.24, 1.443), (-1.666, .24, 1.443)], .014, "brake")
    part.oval((-.65, 0, 1.49 if hatch else 1.458), (.115, .032, .044), "paint")


def _lights(part, hatch):
    # Light housings follow the change in bumper depth around each corner.
    def lamp(sign, sections, tint):
        rings = []
        for y, x1, z1, x2, z2 in sections:
            rings.append([(x1, sign*y, z1), (x1, sign*y, z2-.010),
                          (x2, sign*y, z2-.010), (x2, sign*y, z2),
                          (x2-.003, sign*y, z1-.032)])
        part.loft(rings if sign > 0 else rings[::-1],
                  lambda i, j: tint if j >= 3 or (j == 0 and tint == "brake") else "trim")

    for s in (-1, 1):
        lamp(s, [(.354, 2.153, .642, 2.207, .584), (.50, 2.09, .693, 2.198, .563),
                 (.615, 2.015, .734, 2.173, .558), (.724, 1.91, .754, 2.132, .579),
                 (.786, 1.855, .75, 2.07, .617), (.82, 1.89, .70, 1.98, .64)], "lamp")
        part.strip([(2.199, s*.454, .589), (2.175, s*.611, .586),
                    (2.133, s*.725, .615)], .011, "alloy")
        part.oval((2.125, s*.737, .641), (.021, .027, .023), "amber")
        lamp(s, [(.35, -2.209, .862, -2.072, .787), (.53, -2.209, .899, -2.066, .744),
                 (.683, -2.179, .921, -2.009, .738), (.775, -2.132, .931, -1.941, .756),
                 (.84, -2.054, .906, -1.923, .814)], "brake")
        part.strip([(-2.205, s*.426, .821), (-2.205, s*.549, .820),
                    (-2.185, s*.673, .812)], .013, "lamp")
        part.strip([(-2.200, s*.455, .45), (-2.19, s*.619, .45)], .020, "brake")
        part.strip([(-2.207, s*.35, .806), (-2.207, s*.35, .567),
                    (-2.207, s*.29, .544)], .005, "trim")
        part.oval((2.142, s*.678, .386), (.036, .069, .080), "trim")
    for contour in [
        [(.395, .516), (.532, .345), (.477, .298)],
        [(.389, .634), (.365, .561), (.291, .539)],
    ]:
        profile = contour + [(-y, z) for y, z in reversed(contour)]
        part.loft([[(x, y, z) for y, z in profile] for x in (2.166, 2.208)], "trim")
    for i in range(5):
        w = .488-i*.024
        part.strip([(2.208, -w, .337+.04*i), (2.208, w, .337+.04*i)], .008, "steel")
    part.strip([(-2.204, -.30, .544), (-2.204, .30, .544)], .005, "trim")
    part.strip([(-2.185, -.477, .339), (-2.188, 0, .331), (-2.185, .477, .339)], .037, "trim")
    for s, z in [(-1, .646), (1, .477)]:
        for x, thickness, w, h, mat in [(2.19, .034, .228, .064, "trim"),
                                          (2.222, .009, .216, .053, "plate")]:
            rect = ((w, h), (w, -h), (-w, -h), (-w, h))
            part.loft([[(u, y, z+dz) for y, dz in rect]
                       for u in sorted((s*x, s*(x+thickness)))], mat)
    if not hatch:
        part.strip([(-2.178, -.48, .894), (-2.185, 0, .902), (-2.178, .48, .894)], .013, "alloy")


def _wheel(s):
    part = _Part()

    def rim(y, radius):
        return [(radius*sin(a), s*y, radius*cos(a)) for a in (i*pi/24 for i in range(48))]

    profile = [(-.102, .225), (-.107, .29), (-.09, .312), (-.07, _TYRE), (.07, _TYRE),
               (.09, .312), (.104, .284), (.106, .252), (.098, .222), (.068, .219)]
    rings = [rim(y, r) for y, r in profile]
    part.loft(rings if s < 0 else rings[::-1], "rubber")
    rings = [rim(.069, .220), rim(.083, .224), rim(.109, .224), rim(.11, .205),
             rim(.08, .198), rim(.078, .189)]
    part.loft(rings if s < 0 else rings[::-1], "alloy")
    part.oval((0, s*.079, 0), (.196, .010, .196), "steel")
    for j in range(7):
        a = j*2*pi/7
        part.strip([(.047*sin(a), s*.112, .047*cos(a)),
                    (.206*sin(a+.16), s*.099, .206*cos(a+.16))], .019, "alloy")
    part.oval((0, s*.107, 0), (.063, .025, .063), "alloy")
    part.oval((0, s*.126, 0), (.032, .009, .032), "trim")
    return part


def make_vehicle(name: str, variant: int) -> bpy.types.Object:
    """Return an unbranded saloon (0) or compact hatch (1) centred at road level."""
    if variant not in (0, 1):
        raise ValueError("Expected vehicle variant 0 or 1")
    root = bpy.data.objects.new(name, None)
    root.pass_index = variant + 1
    root.empty_display_size = .20
    bpy.context.collection.objects.link(root)
    paints = _palette(name, variant)
    body = _Part()
    _body(body, variant)
    _cabin(body, variant)
    _lights(body, variant)
    body.object(root, "body", paints)
    for side in (-1, 1):
        wheel = _wheel(side)
        for i, x in enumerate(_AXLES):
            obj = wheel.object(root, f"wheel {side} {i}", paints)
            obj.location = (x, .771*side, _TYRE)
            obj["rolling_radius_m"] = _TYRE
    return root


def set_distance(root: bpy.types.Object, distance_m: float) -> None:
    """Set tyre rotation from signed distance along local +X."""
    for obj in root.children:
        radius = obj.get("rolling_radius_m")
        if radius:
            obj.rotation_euler.y = distance_m / radius
