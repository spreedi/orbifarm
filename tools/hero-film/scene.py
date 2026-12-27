"""OrbiFarm hero film: a hall of OrbiPlant modules, path traced with Blender/Cycles.

Dimensions, belt path, growth and robot cycle follow assets/loop-3d-module.js;
the module is raised to industrial scale (HEIGHT) and the outlet table is longer.
One harvest robot per side travels on rails from module to module.

  python scene.py --out DIR --frames 0-383 [--shot film] [--size 1920x1080] [--spp 48]

The film loops because the hall is periodic along the aisle: the camera travels
exactly one module pitch, belts advance whole rows and each robot harvests one
module and drives on to the next.
Writes linear EXR frames (beauty + mist); finish.py turns them into the film.
"""
import argparse, math, os, sys, time
import numpy as np
import bpy
from mathutils import Matrix, Vector

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--frames', default='0')
ap.add_argument('--shot', default='film')
ap.add_argument('--size', default='1920x1080')
ap.add_argument('--spp', type=int, default=48)
ap.add_argument('--threads', type=int, default=0)
ap.add_argument('--mood', default='night', choices=('night', 'day', 'dusk'))
ap.add_argument('--close', action='store_true')      # robot and belts close up: portrait film
ap.add_argument('--wide', action='store_true')       # with --close: 16:9 framing for the desktop film, travels with the robot
A = ap.parse_args(sys.argv[1:])

FPS, SECONDS = 24, 16
N_FRAMES = FPS * SECONDS
BELT_ROWS = 6 if A.shot == 'film' else 26      # belt rows per 16 s; the module shot is about the moving belt

# ---- module (metres, x along the belt, y up, z across) ----------------------
LOOPS, HEIGHT, DEPTH, R_TOP, LOOP_W = 6, 8.0, 1.25, 0.255, 0.92
R_BOT = LOOP_W / 2 - R_TOP
WIDTH = LOOPS * LOOP_W
Y_BELT = 0.03
Y_BOT, Y_TOP, Y_FLOOR = Y_BELT + R_BOT, HEIGHT - R_TOP, -0.5
X_IN, X_OUT = -WIDTH / 2 - 0.85, WIDTH / 2 + 1.65
BELT_W, BELT_T, LANES = 1.2, 0.012, 7
LANE_W = BELT_W / LANES
LED_Y0, LED_Y1 = 0.42, HEIGHT - 0.2
CRATE_X, ROBOT_X, SHOULDER_Y, CRATE_Y, ARM = X_OUT + 0.55, X_OUT + 1.45, 0.62, -0.02, 1.12
loopX = lambda i: (i + 0.5) * LOOP_W - WIDTH / 2
ledX = lambda k: k * LOOP_W - WIDTH / 2

# ---- hall -------------------------------------------------------------------
PITCH_Y = 2.9                      # distance between modules along the aisle
AISLE = 3.75                       # aisle centre to belt end
N_AHEAD = 34

def smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)
mix = lambda a, b, u: a + (b - a) * u
def hsh(n):
    s = np.sin(np.asarray(n, float) * 127.1 + 311.7) * 43758.5453
    return s - np.floor(s)

# module space (x, y up, z) -> Blender (x, -z, y), floor at 0
def B(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1] - Y_FLOOR], -1)

# ---- belt path --------------------------------------------------------------
SEGS = []
def _line(x0, y0, x1, y1): SEGS.append(('l', x0, y0, x1, y1, math.hypot(x1 - x0, y1 - y0)))
def _arc(cx, cy, r, a0, a1): SEGS.append(('a', cx, cy, r, a0, a1, r * abs(a1 - a0)))
_first, _last = loopX(0) - R_TOP, loopX(LOOPS - 1) + R_TOP
_line(X_IN, Y_BELT, _first - R_BOT, Y_BELT)
_arc(_first - R_BOT, Y_BOT, R_BOT, -math.pi / 2, 0)
for i in range(LOOPS):
    cx = loopX(i)
    _line(cx - R_TOP, Y_BOT, cx - R_TOP, Y_TOP)
    _arc(cx, Y_TOP, R_TOP, math.pi, 0)
    _line(cx + R_TOP, Y_TOP, cx + R_TOP, Y_BOT)
    if i < LOOPS - 1: _arc(cx + LOOP_W / 2, Y_BOT, R_BOT, math.pi, 2 * math.pi)
_arc(_last + R_BOT, Y_BOT, R_BOT, math.pi, 1.5 * math.pi)
_line(_last + R_BOT, Y_BELT, X_OUT, Y_BELT)
S0 = np.cumsum([0] + [g[-1] for g in SEGS])
LENGTH = S0[-1]
ROWS = round(LENGTH / 0.125)
PITCH = LENGTH / ROWS

def path(s):
    """positions and unit tangents for an array of distances"""
    s = np.asarray(s, float); out = np.zeros(s.shape + (4,))
    k = np.clip(np.searchsorted(S0, s, side='right') - 1, 0, len(SEGS) - 1)
    for j, g in enumerate(SEGS):
        m = k == j
        if not m.any(): continue
        u = np.clip((s[m] - S0[j]) / g[-1], 0, 1)
        if g[0] == 'l':
            _, x0, y0, x1, y1, L = g
            out[m] = np.stack([mix(x0, x1, u), mix(y0, y1, u), np.full_like(u, (x1 - x0) / L), np.full_like(u, (y1 - y0) / L)], -1)
        else:
            _, cx, cy, r, a0, a1, L = g
            a = mix(a0, a1, u); d = np.sign(a1 - a0)
            out[m] = np.stack([cx + r * np.cos(a), cy + r * np.sin(a), -np.sin(a) * d, np.cos(a) * d], -1)
    return out

# ---- scene ------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection

def material(name, color=(1, 1, 1), metallic=0., rough=.5, emit=None, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; p = nt.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*color, 1)
    p.inputs['Metallic'].default_value = metallic
    p.inputs['Roughness'].default_value = rough
    if emit:
        p.inputs['Emission Color'].default_value = (*emit[0], 1)
        p.inputs['Emission Strength'].default_value = emit[1]
    for k, v in kw.items(): p.inputs[k.replace('_', ' ')].default_value = v
    return m, nt, p

STEEL = material('steel', (.42, .44, .45), .9, .34)[0]
DARK = material('dark', (.03, .034, .036), .5, .42)[0]
WHITE = material('white', (.72, .74, .74), 0, .38)[0]
ACCENT = material('accent', (0, .39, .085), 0, .38)[0]
LED = material('led', (1, 1, 1), emit=((1, .80, .62), 30))[0]
CEIL = material('ceiling', (.55, .56, .54) if A.mood == 'day' else (.022, .026, .025), 0, .8)[0]
SKY = material('sky', emit=((.93, .97, 1), 5.5))[0]                # roof glazing, day only
ROOT = material('root', (.80, .72, .56), 0, .8)[0]

def leaf_material():
    m, nt, p = material('leaf', rough=.42)
    a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'Col'
    nt.links.new(a.outputs['Color'], p.inputs['Base Color'])
    p.inputs['Specular IOR Level'].default_value = .45
    tr = nt.nodes.new('ShaderNodeBsdfTranslucent')
    warm = nt.nodes.new('ShaderNodeMix'); warm.data_type = 'RGBA'; warm.blend_type = 'MULTIPLY'
    warm.inputs['Factor'].default_value = 1
    nt.links.new(a.outputs['Color'], warm.inputs['A']); warm.inputs['B'].default_value = (1.6, 1.25, .60, 1)
    nt.links.new(warm.outputs['Result'], tr.inputs['Color'])
    mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .36
    nt.links.new(p.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], nt.nodes['Material Output'].inputs['Surface'])
    return m
LEAF = leaf_material()

def belt_material():
    m, nt, p = material('belt', rough=.45)
    w = 256; yy, xx = np.mgrid[0:w, 0:w] + .5
    img = np.ones((w, w, 4), np.float32); img[..., :3] = .78
    for a in range(5):
        for b in range(5):
            if a == b == 2: continue
            img[((xx - (a + .5) * w / 5) / 5.5) ** 2 + ((yy - (b + .5) * w / 5) / 8) ** 2 < 1, :3] = .10
    r = np.hypot(xx - w / 2, yy - w / 2)
    img[r < 27, :3] = .30; img[r < 20, :3] = .02
    img[xx < 4, :3] = .28
    im = bpy.data.images.new('belt', w, w); im.pixels.foreach_set(img.ravel()); im.pack()
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = im
    mp = nt.nodes.new('ShaderNodeMapping'); mp.name = 'scroll'; uv = nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(uv.outputs['UV'], mp.inputs[0]); nt.links.new(mp.outputs[0], t.inputs[0])
    nt.links.new(t.outputs[0], p.inputs['Base Color'])
    return m
BELT = belt_material()

def floor_material():
    m, nt, p = material('floor', rough=.3)
    N = nt.nodes.new; L = nt.links.new
    tc = N('ShaderNodeTexCoord')
    # PERIODIC along the aisle (y): noise sampled on a cylinder of circumference PITCH_Y
    sx = N('ShaderNodeSeparateXYZ'); L(tc.outputs['Object'], sx.inputs[0])
    ang = N('ShaderNodeMath'); ang.operation = 'MULTIPLY'; ang.inputs[1].default_value = 2 * math.pi / PITCH_Y
    L(sx.outputs[1], ang.inputs[0])
    cb = N('ShaderNodeCombineXYZ'); L(sx.outputs[0], cb.inputs[0])
    for i, op in enumerate(('COSINE', 'SINE')):
        t = N('ShaderNodeMath'); t.operation = op; L(ang.outputs[0], t.inputs[0])
        s = N('ShaderNodeMath'); s.operation = 'MULTIPLY'; s.inputs[1].default_value = PITCH_Y / 2 / math.pi
        L(t.outputs[0], s.inputs[0]); L(s.outputs[0], cb.inputs[1 + i])
    n = N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.7; n.inputs['Detail'].default_value = 7
    L(cb.outputs[0], n.inputs['Vector'])
    for lo, hi, sock in ((.085, .15, 'Base Color'), (.16, .40, 'Roughness')):
        r = N('ShaderNodeMapRange'); r.inputs['From Min'].default_value = .3; r.inputs['From Max'].default_value = .7
        r.inputs['To Min'].default_value = lo; r.inputs['To Max'].default_value = hi
        L(n.outputs[0], r.inputs[0]); L(r.outputs[0], p.inputs[sock])
    return m
FLOOR = floor_material()

def mesh_obj(name, verts, faces, mat, link=None, uv=None, smooth_=False):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(mat)
    if uv is not None:
        l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    if smooth_: me.shade_smooth()
    me.update(); o = bpy.data.objects.new(name, me)
    (link or col).objects.link(o); return o

class Parts:
    """boxes, rods and extrusions in module space, merged into one mesh"""
    def __init__(s): s.v, s.f, s.n = [], [], 0
    def add(s, v, f):
        s.v.append(B(v)); s.f += [tuple(i + s.n for i in q) for q in f]; s.n += len(v)
    def box(s, w, h, d, x, y, z):
        v = [(x + a * w / 2, y + b * h / 2, z + c * d / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        s.add(v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    def rod(s, r, x0, y0, z0, x1, y1, z1, seg=20, r1=None):
        a, b = np.array((x0, y0, z0), float), np.array((x1, y1, z1), float)
        d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))
        u /= np.linalg.norm(u); w = np.cross(d, u); t = np.arange(seg) * 2 * math.pi / seg
        ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * w
        s.add(np.concatenate([a + ring * r, b + ring * (r if r1 is None else r1)]),
              [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)] + [tuple(range(seg))[::-1], tuple(range(seg, 2 * seg))])
    def obj(s, name, mat, link, bevel=0, parent=None):
        o = mesh_obj(name, np.concatenate(s.v), s.f, mat, link)
        o.data.shade_smooth()
        o.data.set_sharp_from_angle(angle=math.radians(35))
        if bevel:
            b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 2; b.limit_method = 'ANGLE'; b.harden_normals = True
        o.parent = parent; return o

MOD = bpy.data.collections.new('module')            # not linked: only instanced
steel, dark, white, led = (Parts() for _ in range(4))
zF = DEPTH / 2 + .1; zB = -zF; FRAME_H = HEIGHT + .16
cols = [ledX(k) for k in (0, 2, 4, 6)]
for x in cols:
    for z in (zF, zB):
        steel.box(.07, FRAME_H - Y_FLOOR, .07, x, (FRAME_H + Y_FLOOR) / 2, z)
        steel.box(.16, .016, .16, x, Y_FLOOR + .008, z)
    steel.box(.06, .08, 2 * zF, x, FRAME_H, 0)
for z in (zF, zB):
    steel.box(WIDTH + .07, .09, .06, 0, FRAME_H, z)
FL = [.02, HEIGHT / 3, 2 * HEIGHT / 3, FRAME_H - .05]
for y in FL[1:3]: steel.box(WIDTH, .06, .05, 0, y, zB - .02)
for b in range(3):
    for q in range(3):
        up = (b + q) % 2 == 0; y0, y1 = FL[q], FL[q + 1]
        steel.rod(.02, cols[b], y0 if up else y1, zB - .036, cols[b + 1], y1 if up else y0, zB - .036, 10)
TANK_D = DEPTH + .02; tankTop = Y_BELT - .05
white.box(WIDTH - .06, tankTop - Y_FLOOR - .08, TANK_D, 0, (tankTop + Y_FLOOR + .08) / 2, 0)
dark.box(WIDTH - .16, .08, TANK_D - .1, 0, Y_FLOOR + .04, 0)
steel.box(WIDTH, .03, TANK_D + .04, 0, tankTop, 0)
for i in range(1, LOOPS): dark.box(.006, .36, TANK_D + .004, ledX(i), (tankTop + Y_FLOOR + .06) / 2, 0)
for i in range(LOOPS): dark.box(.012, .1, TANK_D + .03, loopX(i) - .33, -.2, 0)
for s in (-1, 1):
    xe, xi = (X_IN if s < 0 else X_OUT), s * WIDTH / 2
    for z in (-1, 1):
        steel.box(abs(xe - xi), .1, .03, (xe + xi) / 2, Y_BELT - .065, z * (BELT_W / 2 + .03))
        steel.box(.05, Y_BELT - .1 - Y_FLOOR, .05, xe - s * .12, (Y_BELT - .1 + Y_FLOOR) / 2, z * (BELT_W / 2 + .03))
    steel.rod(.045, xe, Y_BELT - .055, -BELT_W / 2, xe, Y_BELT - .055, BELT_W / 2)
    dark.rod(.018, xe, Y_BELT - .055, -BELT_W / 2 - .06, xe, Y_BELT - .055, BELT_W / 2 + .06)
nozzle_y = np.arange(.42, HEIGHT - .3, .38)
for i in range(LOOPS):
    cx = loopX(i)
    steel.rod(R_TOP - .02, cx, Y_TOP, -BELT_W / 2 + .03, cx, Y_TOP, BELT_W / 2 - .03, 48)
    for s in (-1, 1):
        dark.rod(R_TOP * .62, cx, Y_TOP, s * (BELT_W / 2 - .04), cx, Y_TOP, s * (BELT_W / 2 - .02), 40)
    steel.rod(.045, cx, Y_TOP, -BELT_W / 2 - .03, cx, Y_TOP, BELT_W / 2 + .03)
    steel.box(.15, .17, .07, cx, Y_TOP, zB + .05)
    for z in (-.4, 0, .4):
        white.rod(.012, cx, Y_BELT, z, cx, HEIGHT - .34, z, 10)
        for y in nozzle_y:
            for d in (-1, 1): dark.rod(.009, cx + d * .010, y, z, cx + d * .030, y, z, 10, r1=.004)
for k in range(LOOPS + 1):
    x = ledX(k)
    for z in (-1, 1): steel.box(.022, LED_Y1 - LED_Y0 + .36, .022, x, (LED_Y1 + LED_Y0) / 2 + .16, z * (BELT_W / 2 - .01))
    for y in np.arange(LED_Y0, LED_Y1 + 1e-6, .38 if k in (0, LOOPS) else .27):
        # the outer ladders only shine inwards, onto the plants
        out = -1 if k == 0 else 1 if k == LOOPS else 0
        if out:
            steel.box(.005, .040, BELT_W - .04, x + out * .010, y - .010, 0); led.box(.012, .018, BELT_W - .1, x - out * .002, y, 0)
        else:
            steel.box(.012, .024, BELT_W - .04, x, y, 0); led.box(.03, .014, BELT_W - .1, x, y, 0)
for z in (-PITCH_Y / 3, 0, PITCH_Y / 3): dark.box(1.5, .03, .16, X_OUT + .9, Y_FLOOR + .015, z)      # rail sleepers
steel.obj('steel', STEEL, MOD, .004); dark.obj('dark', DARK, MOD, .003)
white.obj('white', WHITE, MOD, .004); led.obj('led', LED, MOD)

def belt_mesh():
    st = []
    for g, s0 in zip(SEGS, S0):
        n = 1 if g[0] == 'l' else math.ceil(abs(g[5] - g[4]) / (math.pi / 28))
        st += [s0 + g[-1] * i / n for i in range(n)]
    st = np.array(st + [LENGTH]); p = path(st); nx, ny = -p[:, 3], p[:, 2]
    v, f, uv = [], [], []; h, w = BELT_T / 2, BELT_W / 2; M = len(st)
    for o0, z0, o1, z1 in ((h, -w, h, w), (-h, w, -h, -w), (h, w, -h, w), (-h, -w, h, -w)):
        b = sum(len(a) for a in v)
        for o, z in ((o0, z0), (o1, z1)): v.append(np.stack([p[:, 0] + nx * o, p[:, 1] + ny * o, np.full(M, z)], -1))
        for i in range(1, M):
            f.append((b + i - 1, b + M + i - 1, b + M + i, b + i))
            uv += [(st[i - 1] / PITCH, z0 / LANE_W + .5), (st[i - 1] / PITCH, z1 / LANE_W + .5), (st[i] / PITCH, z1 / LANE_W + .5), (st[i] / PITCH, z0 / LANE_W + .5)]
    mesh_obj('belt', B(np.concatenate(v)), f, BELT, MOD, uv)
belt_mesh()

# ---- plants -----------------------------------------------------------------
def leaf(ln, width, curl, shade, NU=6):
    u = np.linspace(0, 1, NU + 1)
    w = width * np.sin(np.pi * u ** .72).clip(0) ** .8 * .5 + .0006
    w = w * (1 + .13 * np.where(np.arange(NU + 1) % 2, 1, -1) * (u > .1) * (u < .95))   # serrated edge
    y = ln * (.16 * np.sin(np.pi * u) - curl * u * u)
    v, c = [], []
    for i in range(NU + 1):
        for j in (-1, -.5, 0, .5, 1):
            v.append((u[i] * ln * (1 - .18 * curl * u[i]), y[i] + (abs(j) - .5 * j * j) * w[i] * .62, j * w[i]))
            c.append(shade * (.74 + .26 * u[i]) * (1.28 if j == 0 else 1))
    f = [(a, a + 1, a + 6, a + 5) for i in range(NU) for a in range(i * 5, i * 5 + 4)]
    return np.array(v), np.array(c), np.array(f)

def plant(nodes, leaf_len, seed):
    r = [seed * 100]
    def rnd(): r[0] += 1; return float(hsh(r[0] - 1))
    V, C, F, n = [], [], [], 0
    def put(v, c, f):
        nonlocal n
        V.append(v); C.append(c); F.append(f + n); n += len(v)
    t = np.arange(5) * 2 * np.pi / 5
    put(np.concatenate([np.stack([np.full(5, x), np.cos(t) * q, np.sin(t) * q], -1) for x, q in ((0, .024), (.9, .012))]),
        np.full(10, .9), np.array([(i, (i + 1) % 5, 5 + (i + 1) % 5, 5 + i) for i in range(5)]))
    for k in range(nodes):
        h = .8 if nodes == 1 else mix(.16, .95, k / (nodes - 1)); top = k == nodes - 1
        cnt = 2 if nodes == 1 else (4 if top else 3)
        for j in range(cnt):
            az = j / cnt * 2 * np.pi + k * 1.05 + rnd() * .6
            el = mix(.1, .55, h) + (rnd() - .5) * .4 + (.3 if top else 0)
            ln = leaf_len * mix(1.08, .55 if top else .85, h) * (.85 + rnd() * .3)
            d = np.array([math.sin(el), math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)])
            nn = np.array([1., 0, 0]) - d * d[0]; nn /= np.linalg.norm(nn); sd = np.cross(d, nn)
            v, c, f = leaf(ln, ln * (.56 + rnd() * .14), .18 + rnd() * .3, mix(.62, 1.1, h))
            put(v @ np.stack([d, nn, sd]) + np.array([h, 0, 0]) + d * .03, c, f)
    return np.concatenate(V), np.concatenate(C), np.concatenate(F)

VARIANTS = 4
STAGES = [[plant(nd, lf, a * 10 + v + 1) for v in range(VARIANTS)] for a, (nd, lf) in enumerate(((1, .62), (3, .62), (5, .56)))]

def roots(seed):
    V, F = [], []
    for k in range(9):
        az = float(hsh(seed * 50 + k)) * 6.283; sp = .1 + .3 * float(hsh(seed * 70 + k)); ln = .55 + .45 * float(hsh(seed * 90 + k)); wob = float(hsh(seed * 30 + k)) * 6
        for i in range(6):
            u = i / 5; wd = .018 * (1 - .75 * u)
            p = np.array([-u * ln, math.cos(az) * sp * u + .05 * math.sin(u * 5 + wob) * u, math.sin(az) * sp * u + .05 * math.cos(u * 6 + wob) * u])
            o = np.array([0, math.cos(k * 1.3), math.sin(k * 1.3)]) * wd
            V += [p - o, p + o]
            if i: b = len(V) - 4; F.append((b, b + 1, b + 3, b + 2))
    return np.array(V), np.ones(len(V)), np.array(F)
ROOTS = [roots(v + 1) for v in range(3)]

YOUNG, MATURE = np.array((.30, .47, .085)), np.array((.085, .215, .045))

def scatter(batches, name, mat, hold):
    """merge many transformed copies into one mesh (quads) and swap it into `hold`"""
    V, C, F, n = [], [], [], 0
    for (v, c, f), pos, axis, tw, sc, tint, bend, sway in batches:
        if not len(pos): continue
        K = len(pos); X = np.stack([axis[:, 0], axis[:, 1], np.zeros(K)], -1)
        Y = np.stack([-axis[:, 1], axis[:, 0], np.zeros(K)], -1); Z = np.tile([0., 0, 1], (K, 1))
        ct, st = np.cos(tw)[:, None], np.sin(tw)[:, None]
        Yt, Zt = Y * ct + Z * st, -Y * st + Z * ct
        ext = v[:, 0] ** 2
        w = (v[None, :, :1] * X[:, None] + v[None, :, 1:2] * Yt[:, None] + v[None, :, 2:3] * Zt[:, None])
        w[..., 1] += ext * bend                                # leaves reach up, roots droop
        w[..., 0] += ext * sway[:, None]; w[..., 2] += ext * sway[:, None] * .7
        w = w * sc[:, None, None] + pos[:, None]
        V.append(B(w).reshape(-1, 3)); C.append((c[None, :, None] * tint[:, None]).reshape(-1, 3))
        F.append((f[None] + (np.arange(K) * len(v))[:, None, None] + n).reshape(-1, 4)); n += K * len(v)
    V, C, F = np.concatenate(V).astype(np.float32), np.concatenate(C).astype(np.float32), np.concatenate(F).astype(np.int32)
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 4, np.int32))
    a = me.attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set('color', np.concatenate([C, np.ones((len(C), 1), np.float32)], 1).ravel())
    me.update(calc_edges=True); me.shade_smooth(); me.materials.append(mat)
    old = hold.data; hold.data = me
    if old: bpy.data.meshes.remove(old)

def holder(name, link=None):
    o = bpy.data.objects.new(name, bpy.data.meshes.new(name)); (link or col).objects.link(o); return o
plants_o, roots_o = holder('plants', MOD), holder('roots', MOD)

def plant_batches(ids, pos, axis, growth, grow, tsec):
    h1, h2, h3 = hsh(ids), hsh(ids + .37), hsh(ids + .71)
    g = growth + (h3 - .5) * .07; stage = np.where(g < .14, 0, np.where(g < .46, 1, 2)); var = (h1 * VARIANTS).astype(int)
    size = (.030 + .125 * np.clip(growth, 0, 1) ** .85) * (.84 + h1 * .32) * grow
    tint = mix(YOUNG, MATURE, np.minimum(1, growth * 1.2)[:, None]) * (.75 + h2 * .5)[:, None]
    tint[:, 0] *= .8 + .5 * h3
    sway = .035 * np.sin(2 * np.pi * (np.round(5 + h1 * 3) * tsec / SECONDS + h2))
    out = []
    for a in range(3):
        for v in range(VARIANTS):
            m = (stage == a) & (var == v)
            out.append((STAGES[a][v], pos[m], axis[m], h2[m] * 6.283, size[m], tint[m], .22, sway[m]))
    return out

TABLE = 12                             # rows on the outlet table (= one harvest)
R_TABLE = ROWS - TABLE - 1             # rows from here on are drawn per module
BUFFER = ROWS - 4.5                    # tables far ahead of the robot stay filled up to here
GRAB, DROP = (.12, .38), (.25, .53)    # two strokes of six rows, in robot cycles
SIDES = [dict(sign=-1, y0=0., start=1, phase=0.), dict(sign=1, y0=.5, start=1, phase=.5)]
belt_at = lambda t: t / SECONDS * BELT_ROWS

def front(sd, j):
    """time of the harvest of module j and the id of its first row at that time"""
    tj = (j - sd['start'] - sd['phase']) * SECONDS
    return tj, math.floor(ROWS - .5 - belt_at(tj + GRAB[0] * SECONDS))

def row_batches(ids, scale, t):
    """plants of whole rows on the belt; id + belt position = distance in rows"""
    r = np.repeat(ids, LANES); l = np.tile(np.arange(LANES), len(ids)); pos_r = r + belt_at(t)
    p = path(pos_r * PITCH); ax = np.stack([-p[:, 3], p[:, 2]], -1)
    pos = np.stack([p[:, 0] + ax[:, 0] * BELT_T / 2, p[:, 1] + ax[:, 1] * BELT_T / 2, (l + .5) * LANE_W - BELT_W / 2], -1)
    return plant_batches(r * LANES + l, pos, ax, pos_r / ROWS, np.repeat(scale, LANES), t), p, ax, pos_r, l

G2 = -.68 + .0325 * BELT_ROWS          # the belt has moved on by the second stroke
# wrist path over one robot cycle: (cycle, x from the belt end, height)
KEYS = np.array([(0, .95, 1.0), (.08, .12, .45), (.12, .12, .06), (.16, .12, .55), (.21, .95, .60), (.25, .95, .10), (.29, .95, .62),
                 (.34, G2, .50), (.38, G2, .06), (.42, G2, .55), (.49, .95, .62), (.53, .95, .10), (.57, .95, 1.0), (1, .95, 1.0)])
def wrist(u):
    i = min(np.searchsorted(KEYS[:, 0], u, side='right') - 1, len(KEYS) - 2)
    return KEYS[i, 1:] + (KEYS[i + 1, 1:] - KEYS[i, 1:]) * smooth(KEYS[i, 0], KEYS[i + 1, 0], u)

def update_plants(t):
    belt = belt_at(t); shift = math.floor(belt)
    ids = np.arange(-shift, math.ceil(R_TABLE - belt))
    b, p, ax, pos_r, l = row_batches(ids, smooth(0, 1, ids + belt), t)
    scatter(b, 'plants', LEAF, plants_o)
    h = hsh(np.repeat(ids, LANES) * LANES + l + .13); room = np.where(p[:, 1] > Y_TOP, 1, smooth(.75, .1, ax[:, 1]))
    ln = (.03 + .11 * (pos_r / ROWS) ** .6 * mix(.75, 1.1, h)) * mix(.25, 1, room) * smooth(0, 1, pos_r)
    rpos = np.stack([p[:, 0] - ax[:, 0] * BELT_T / 2, p[:, 1] - ax[:, 1] * BELT_T / 2, (l + .5) * LANE_W - BELT_W / 2], -1); v = (h * 3).astype(int)
    scatter([(ROOTS[k], rpos[v == k], ax[v == k], h[v == k] * 6.283, ln[v == k], np.ones(((v == k).sum(), 3)), -.55, np.zeros((v == k).sum())) for k in range(3)], 'roots', ROOT, roots_o)
    BELT.node_tree.nodes['scroll'].inputs['Location'].default_value[0] = .5 - belt % 1
    for sd in SIDES:
        first = math.ceil(R_TABLE - belt)
        for j, o in sd['tables'].items():
            tj, i0 = front(sd, j)
            lim = i0 - 6 * sum(t >= tj + g * SECONDS for g in GRAB)
            ids = np.arange(first, ROWS - shift); scale = np.where(ids <= lim, 1., 0.)
            if tj > 12 / BELT_ROWS * SECONDS: scale = np.maximum(scale, 1 - smooth(0, 1, ids + belt - BUFFER))
            m = (scale > .02) & (ids + belt < ROWS); o.hide_render = not m.any()
            if m.any(): scatter(row_batches(ids[m], scale[m], t)[0], 'table', LEAF, o)
        update_robot(sd, t)

def update_robot(sd, t):
    c = t / SECONDS + sd['phase']; k = math.floor(c); u = c - k; j = sd['start'] + k
    y = (j + sd['y0'] + float(smooth(.56, .97, u))) * PITCH_Y
    sd['root'].location = (sd['sign'] * (AISLE + X_OUT), y, 0)
    wx, wy = wrist(u); wx += X_OUT; dx, dy = wx - ROBOT_X, wy - SHOULDER_Y
    D = min(2 * ARM - 1e-3, math.hypot(dx, dy)); a = math.atan2(dy, dx) % (2 * math.pi)
    up = a - math.acos(D / 2 / ARM); fo = 2 * a - up
    def place(o, x, y, rot):                   # module z axis = -Blender y axis
        o.location = B((x, y, 0)); o.rotation_euler = (0, -rot, 0)
    place(sd['upper'], ROBOT_X, SHOULDER_Y, up)
    place(sd['fore'], ROBOT_X + ARM * math.cos(up), SHOULDER_Y + ARM * math.sin(up), fo)
    place(sd['gripper'], wx, wy, 0)
    sd['grip'].hide_render = True
    tj, i0 = front(sd, j)
    for n in range(2):
        if GRAB[n] <= u < DROP[n]:
            tg = tj + GRAB[n] * SECONDS; ids = np.repeat(np.arange(i0 - 6 * n - 5, i0 - 6 * n + 1), LANES); l = np.tile(np.arange(LANES), 6)
            gx, gy = wrist(GRAB[n])
            x = path((ids + belt_at(tg)) * PITCH)[:, 0] - (gx + X_OUT) + wx
            pos = np.stack([x, np.full(len(ids), Y_BELT + BELT_T / 2 + wy - gy), (l + .5) * LANE_W - BELT_W / 2], -1)
            scatter(plant_batches(ids * LANES + l, pos, np.tile([0., 1], (len(ids), 1)), (ids + belt_at(tg)) / ROWS, np.ones(len(ids)), t), 'grip', LEAF, sd['grip'])
            sd['grip'].hide_render = False
    c = np.repeat(np.arange(6), LANES); l = np.tile(np.arange(LANES), 6)
    pos = np.stack([CRATE_X + (c - 2.5) * .122, np.full(42, CRATE_Y + .02), (l + .5) * LANE_W * .97 - BELT_W * .485], -1)
    scatter(plant_batches(9000 + c * 10 + l, pos, np.tile([0., 1], (42, 1)), np.ones(42), np.ones(42), t), 'crop', LEAF, sd['crop'])

def robot_part(name, parts, parent, at=(0, 0)):
    e = bpy.data.objects.new(name, None); col.objects.link(e); e.parent = parent
    for mat, p in parts.items():
        o = p.obj(name + mat.name, mat, col, .004, e); o.location.z = Y_FLOOR   # undo floor offset of B()
    return e
def link_(r0, r1, j):
    a, b = Parts(), Parts()
    a.rod(r0, 0, 0, 0, ARM, 0, 0, 32, r1=r1); a.rod(r0 * 1.3, 0, 0, -.13, 0, 0, .13, 36); b.rod(j, 0, 0, -.15, 0, 0, .15, 36)
    return {WHITE: a, ACCENT: b}
def grip_():
    g, w = Parts(), Parts(); g.rod(.045, 0, 0, -.1, 0, 0, .1); g.box(.05, .07, BELT_W, -.04, .02, 0)
    for l in range(LANES + 1): g.box(.80, .012, .016, -.45, -.012, l * LANE_W * .98 - BELT_W * .49)
    return {DARK: g}
def carriage():
    s_, d, w, a = Parts(), Parts(), Parts(), Parts()
    d.box(1.75, .10, 1.25, X_OUT + .98, Y_FLOOR + .16, 0)
    for x in (X_OUT + .45, X_OUT + 1.5):
        for z in (-.45, .45): s_.rod(.07, x, Y_FLOOR + .13, z - .001, x + .0, Y_FLOOR + .13, z + .06, 24)
    d.box(.62, CRATE_Y - Y_FLOOR - .22, BELT_W - .2, CRATE_X, (CRATE_Y + Y_FLOOR + .18) / 2, 0)
    a.box(.84, .02, BELT_W + .06, CRATE_X, CRATE_Y, 0)
    for s in (-1, 1):
        a.box(.02, .15, BELT_W + .06, CRATE_X + s * .41, CRATE_Y + .075, 0); a.box(.84, .15, .02, CRATE_X, CRATE_Y + .075, s * (BELT_W / 2 + .03))
    w.rod(.17, ROBOT_X, Y_FLOOR + .2, 0, ROBOT_X, SHOULDER_Y - .12, 0, 40, r1=.13)
    d.rod(.175, ROBOT_X, Y_FLOOR + .2, 0, ROBOT_X, Y_FLOOR + .26, 0, 40)
    w.box(.2, .26, .2, ROBOT_X, SHOULDER_Y - .06, 0)
    return {STEEL: s_, DARK: d, WHITE: w, ACCENT: a}
for sd in SIDES:
    root = bpy.data.objects.new('robot', None); col.objects.link(root); sd['root'] = root
    if sd['sign'] > 0: root.rotation_euler = (0, 0, math.pi)
    robot_part('carriage', carriage(), root).location.z = -Y_FLOOR
    sd['upper'], sd['fore'], sd['gripper'] = (robot_part('upper', link_(.10, .08, .075), root), robot_part('fore', link_(.08, .055, .06), root), robot_part('gripper', grip_(), root))
    sd['grip'], sd['crop'], sd['tables'] = holder('grip'), holder('crop'), {}
    sd['grip'].parent = sd['crop'].parent = root
    for j in range(-3, 14):
        o = holder('table'); o.location = (sd['sign'] * (AISLE + X_OUT), (j + sd['y0']) * PITCH_Y, 0)
        if sd['sign'] > 0: o.rotation_euler = (0, 0, math.pi)
        sd['tables'][j] = o
    # beyond that all tables look the same: share one mesh
    sd['far'] = [bpy.data.objects.new('far', None) for _ in range(14, N_AHEAD)]
    for j, e in zip(range(14, N_AHEAD), sd['far']):
        e.instance_type = 'COLLECTION'; e.instance_collection = bpy.data.collections.get(f"far{sd['sign']}") or bpy.data.collections.new(f"far{sd['sign']}")
        e.location = (sd['sign'] * (AISLE + X_OUT), (j + sd['y0']) * PITCH_Y, 0); col.objects.link(e)
        if sd['sign'] > 0: e.rotation_euler = (0, 0, math.pi)
    sd['tables'][14] = holder('table', bpy.data.collections[f"far{sd['sign']}"])

# ---- hall -------------------------------------------------------------------
def instance(c, loc, rot=0):
    e = bpy.data.objects.new('i', None); e.instance_type = 'COLLECTION'; e.instance_collection = c
    e.location = loc; e.rotation_euler = (0, 0, rot); col.objects.link(e); return e
for n in range(-3, N_AHEAD):
    instance(MOD, (-(AISLE + X_OUT), n * PITCH_Y, 0))
    instance(MOD, (AISLE + X_OUT, (n + .5) * PITCH_Y, 0), math.pi)
HALL = bpy.data.collections.new('hall'); hs, hd, hl = Parts(), Parts(), Parts()
H_CEIL = 10.6                          # module y coordinates, floor is -0.5
hd.box(30, .1, PITCH_Y, 0, H_CEIL + .4, 0)
for y in (H_CEIL - .5, H_CEIL + .2): hs.box(30, .1, .1, 0, y, 0)
for i in range(-10, 10):
    hs.rod(.03, i * 1.5, H_CEIL - .5 if i % 2 else H_CEIL + .2, 0, (i + 1) * 1.5, H_CEIL + .2 if i % 2 else H_CEIL - .5, 0, 8)
if A.mood == 'day':                    # two bands of roof glazing instead of lamps
    for x in (-2.6, 2.6): hl.box(3.2, .02, PITCH_Y * .94, x, H_CEIL + .33, 0)
for x in (-15, 15): hd.box(.1, 13, PITCH_Y, x, 5.5, 0)
hs.obj('truss', material('truss', (.10, .11, .11), .3, .5)[0], HALL); hd.obj('ceil', CEIL, HALL); A.mood == 'day' and hl.obj('sky', SKY, HALL)
for n in range(-3, N_AHEAD + 2): instance(HALL, (0, n * PITCH_Y, 0))
mesh_obj('floor', [(-14, -12, 0), (14, -12, 0), (14, 112, 0), (-14, 112, 0)], [(0, 1, 2, 3)], FLOOR)
LINE = material('line', (.62, .65, .63), 0, .5)[0]
for x in (.45, 1.5):
    for s in (-1, 1):
        q = Parts(); q.box(.05, .06, 124, s * (AISLE - x), Y_FLOOR + .05, -49); q.obj('rail', STEEL, col)
for x in (-1.62, 1.62):
    mesh_obj('line', [(x - .035, -12, .002), (x + .035, -12, .002), (x + .035, 112, .002), (x - .035, 112, .002)], [(0, 1, 2, 3)], LINE)

world = bpy.data.worlds.new('w'); scene.world = world; world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = dict(night=(.065, .06, .05, 1), day=(.5, .6, .7, 1), dusk=(.10, .07, .06, 1))[A.mood]
world.node_tree.nodes['Background'].inputs[1].default_value = dict(night=.9, day=.35, dusk=1.3)[A.mood]
if A.mood == 'dusk':                   # low sun through the glazed far gable
    s = bpy.data.lights.new('sun', 'SUN'); s.energy = 5.5; s.angle = .02; s.color = (1, .55, .25)
    so = bpy.data.objects.new('sun', s); so.rotation_euler = Vector((.05, -1, -.055)).to_track_quat('-Z', 'Y').to_euler(); col.objects.link(so)
    g = mesh_obj('gable', [(-14, 101, 0), (14, 101, 0), (14, 101, 11), (-14, 101, 11)], [(0, 1, 2, 3)], material('gable', emit=((1, .52, .23), 2))[0])
    g.visible_shadow = False
    k = bpy.data.lights.new('fill', 'AREA'); k.shape = 'RECTANGLE'; k.size, k.size_y = 5, 12; k.energy = 420; k.color = (1, .80, .60)
    FILL = bpy.data.objects.new('fill', k); FILL.visible_camera = FILL.visible_glossy = False; col.objects.link(FILL)   # soft light over the robots, follows the camera
    for n in bpy.data.materials['floor'].node_tree.nodes:
        if n.type == 'MAP_RANGE' and n.outputs[0].links[0].to_socket.name == 'Roughness': n.inputs['To Min'].default_value, n.inputs['To Max'].default_value = .36, .62
MIST0 = .2 if A.shot == 'inside' else 2
world.mist_settings.start = MIST0; world.mist_settings.depth = 100; world.mist_settings.falloff = 'LINEAR'

# ---- camera -----------------------------------------------------------------
INSIDE_S, INSIDE_J = 9.5, 4           # length of the second shot, module it shows
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); col.objects.link(cam); scene.camera = cam
def set_camera(t):
    u = t / SECONDS; w = 2 * math.pi * u; y = u * PITCH_Y
    if A.shot == 'film':     pos, tgt, lens, fs = (.55 + .22 * math.sin(w), y - 2.6, 1.95 + .10 * math.cos(w)), (-.55 + .3 * math.sin(w), y + 6, 3.0), 21, 2.8
    if A.close:              pos, tgt, lens, fs = (1.25, y, 2.75), (-3.5, y + 3.15, 2.05), 33, 2.8
    if A.close and A.wide:                   # keeps the robot left of the headline
        y = mix(y, (1 + float(smooth(.56, .97, u))) * PITCH_Y - 1.7, .75)
        pos, tgt, lens = (1.25, y, 2.75), (-3.5, y + 4.7, 1.75), 25
    if A.shot == 'inside':                   # almost still, so that the belt is what moves
        e = smooth(-.25, 1.25, u * SECONDS / INSIDE_S)
        o = np.array([-(AISLE + X_OUT), INSIDE_J * PITCH_Y, 0])
        q, l = (mix(-.72, -.42, e), .74, DEPTH / 2 + 1.05), (mix(.28, .58, e), .56, 0)
        pos, tgt = (tuple(B(np.array(v)) + o) for v in (q, l)); lens, fs = 21, 4
    if A.mood == 'dusk': FILL.location = (0, y + 3, 9.3)
    cam.location = pos; d = Vector(tgt) - Vector(pos); cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens; cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = fs
    cam.data.dof.focus_distance = 1.7 if A.shot == 'inside' else 4.8 if A.close else 6.0

# ---- render -----------------------------------------------------------------
W, H = map(int, A.size.split('x'))
r = scene.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
if A.threads: r.threads_mode = 'FIXED'; r.threads = A.threads
c = scene.cycles; c.samples = A.spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .05
c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 2
c.sample_clamp_indirect = 4; c.caustics_reflective = c.caustics_refractive = False; c.use_light_tree = True; c.seed = 7
r.use_persistent_data = True
vl = scene.view_layers[0]; vl.use_pass_mist = True
s = r.image_settings
if hasattr(s, 'media_type'): s.media_type = 'MULTI_LAYER_IMAGE'
s.file_format = 'OPEN_EXR_MULTILAYER'; s.color_depth = '16'; s.exr_codec = 'DWAA'

os.makedirs(A.out, exist_ok=True)
import json                                      # camera path for the temporal filter in finish.py
cams = []
for f in range(-4, N_FRAMES + 24):
    set_camera(f / FPS); bpy.context.view_layer.update()
    cams.append([list(row) for row in cam.matrix_world])
spray = []                                       # nozzles of the module shown from inside; finish.py draws the mist
if A.shot == 'inside':
    for i in range(LOOPS):
        for z in (-.4, 0, .4):
            for y in nozzle_y[nozzle_y < 3.4]:
                q = B(np.array((loopX(i), y, z))) + np.array([-(AISLE + X_OUT), INSIDE_J * PITCH_Y, 0])
                spray += [[*q, -1], [*q, 1]]
json.dump(dict(spray=spray, belt=[BELT_ROWS * PITCH / SECONDS], fps=FPS, first=-4, lens=cam.data.lens, sensor=cam.data.sensor_width, mist=[MIST0, MIST0 + 100], mood=A.mood, cams=cams), open(os.path.join(A.out, 'camera.json'), 'w'))
frames = []
for part in A.frames.split(','):
    a, _, b = part.partition('-'); b, _, st = (b or a).partition(':'); frames += range(int(a), int(b) + 1, int(st or 1))
for f in frames:
    out = os.path.join(A.out, f'{A.shot}_{f:04d}.exr')
    if os.path.exists(out): continue
    t0 = time.time(); t = f / FPS
    update_plants(t); set_camera(t); t1 = time.time()
    r.filepath = out + '.part.exr'; bpy.ops.render.render(write_still=True)
    os.replace(r.filepath, out)
    print(f'frame {f} build {t1 - t0:.1f}s render {time.time() - t1:.1f}s', flush=True)
