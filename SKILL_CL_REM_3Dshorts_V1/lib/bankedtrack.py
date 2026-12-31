"""A banked concrete race track of the 1930s. Every material and picture starts with bk_.

Metres, y up. The curve is a half circle round (0, 0): its inner edge lies 56.5 m from there, the concrete is 27 m wide and climbs like a bowl to 9 m.
At the top of the picture (z about -75) the riders go to +x, so from the grass inside they pass from left to right, nose to +x.
s = metres along the track: s = 0 at the left, s = 80 straight behind the middle (x = 0), s = 160 at the right; the curve goes on from -38 to 198, then two straights run away to +z.
ride(s, lane) gives the motorbike's place and turn; it needs no built place.
"""
import math

import cv2
import numpy as np

import forge as FG
import groundwork as G
import kit
import highsky as HV
import looks
import racebike as N
import outdoors as O
import skies as SK
import tex as T
import wheels as W
import woods as WD
from kit import Mesh, box, cyl, lathe, many, sheet, sphere, trs, tube
from racebike import disc, hull2, letters, slab
from wheels import crv, rpoly, xlathe, zlathe

PI = math.pi
R_IN, WIDE, HIGH, POW = 56.5, 27.0, 9.0, 2.5                       # inner edge, width on the map, height of the rim, how bowl-like
D0 = 19.0                                                         # lane 0 lies so many metres (on the map) outside the inner edge
R0 = R_IN + D0                                                    # radius of lane 0: 75.5 m
HALF = R0 * PI / 2                                                # half the curve, measured on lane 0
LIFT = .05                                                        # the concrete lies a little above the grass
S_TOP = 80.0
S_BRIDGE, S_STAND, S_BOARD = 7.0, 47.0, 96.0


# ---------------------------------------------------------------- the shape of the track
def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def prof(d):
    """height of the concrete d metres (on the map) outside the inner edge, where the banking is steepest"""
    return HIGH * np.clip(np.asarray(d, float) / WIDE, 0, 1) ** POW


_d = np.linspace(0, WIDE, 2701)
_U = np.r_[0, np.cumsum(np.hypot(np.diff(_d), np.diff(prof(_d))))]     # length along the concrete
_U0 = float(np.interp(D0, _d, _U))


def lane_d(lane):
    """lane = metres along the concrete, 0 = the racing line, + = higher up the wall (about -19 to +9). Returns metres on the map from the inner edge"""
    return np.interp(_U0 + np.asarray(lane, float), _U, _d)


def _fade(t):
    """how much of the banking is left t metres down a straight"""
    return 1 - .93 * _ss(np.asarray(t, float) / 135.0)


def xz(p, d):
    """map point: p = metres on lane 0 from the middle of the curve (s - 80), d = metres outside the inner edge"""
    p, d = np.broadcast_arrays(np.asarray(p, float), np.asarray(d, float))
    a = np.clip(p, -HALF, HALF) / R0
    t = np.maximum(np.abs(p) - HALF, 0)
    r = R_IN + d
    return r * np.sin(a), -r * np.cos(a) + t


def pd(x, z):
    """the way back: map point -> (p, d)"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    arc = z <= 0
    a = np.where(arc, np.arctan2(x, -np.minimum(z, 0) + 1e-9), np.sign(x) * PI / 2)
    d = np.where(arc, np.hypot(x, z), np.abs(x)) - R_IN
    return a * R0 + np.sign(x) * np.maximum(z, 0), d


def _rise(o):
    """the grass hill outside the rim, o = metres beyond the rim"""
    o = np.asarray(o, float)
    return 12.0 * _ss((o - 2.4) / 36.0) * (1 - .97 * _ss((o - 62) / 75.0))


def height(p, d):
    """ground height in track measures"""
    p, d = np.broadcast_arrays(np.asarray(p, float), np.asarray(d, float))
    k = _fade(np.abs(p) - HALF)
    o = d - WIDE
    far = 1 - _ss((o - 62) / 75.0)
    return np.where(d < 0, 0.0, np.where(o <= 0, k * prof(d) + LIFT, k * (HIGH * far + _rise(o))))


def bk_land(x, z):
    """height of the ground at any place (people stand on it)"""
    p, d = pd(x, z)
    return height(p, d)


def on_track(p, d, up=0.0):
    """points on the concrete, lifted square to it by up"""
    x, z = xz(p, d)
    y = height(p, np.clip(d, 0, WIDE))
    if np.any(np.asarray(up) != 0):
        e = .02
        k = _fade(np.abs(np.asarray(p, float)) - HALF)
        g = k * (prof(np.asarray(d) + e) - prof(np.asarray(d) - e)) / (2 * e)
        q = np.sqrt(1 + g * g)
        x2, z2 = xz(p, np.asarray(d) - up * g / q)
        return np.stack(np.broadcast_arrays(x2, y + up / q, z2), -1)
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def ride(s, lane=0.0):
    """the motorbike s metres along the track on a lane: (pos, rot) for its node, both wheels on the concrete, square to it, nose forwards.
    s from -100 to 260; metres are counted on lane 0 (another lane is longer or shorter by its radius: factor (56.5 + lane_d(lane)) / 75.5).
    rot = (lean, heading, pitch) in degrees, applied as Ry*Rx*Rz"""
    p, d = float(s) - S_TOP, float(lane_d(lane))
    f = lambda a, b: on_track(a, b)
    e = .05
    t = f(p + e, d) - f(p - e, d)
    c = f(p, min(d + e, WIDE)) - f(p, max(d - e, 0.0))              # up the wall: to the rider's left
    t, c = t / np.linalg.norm(t), c / np.linalg.norm(c)
    n = np.cross(-c, t)
    n /= np.linalg.norm(n)
    z = np.cross(t, n)
    R = np.stack([t, n, z], 1)
    rx, ry, rz = -math.asin(np.clip(R[1, 2], -1, 1)), math.atan2(R[0, 2], R[2, 2]), math.atan2(R[1, 0], R[1, 1])
    pos = f(p, d)
    return tuple(round(float(q), 5) for q in pos), tuple(round(math.degrees(q), 4) for q in (rx, ry, rz))


def beside(s, lane=0.0, p=(0, 0, 0), level=True):
    """a point given in the motorbike's metres (+x ahead, +y up, +z to its right = towards the grass inside) as a point of the place: for cameras that go with it.
    level=True: up stays upright, only the heading counts"""
    pos, rot = ride(s, lane)
    M = trs(pos, (0, rot[1], 0) if level else rot)
    return tuple(round(float(q), 3) for q in (M @ np.r_[np.asarray(p, float), 1])[:3])


def digit(k):
    """rotation of a lap wheel (lap0, lap1, lap2) that shows the figure k; k may run on past 9 (10 = the next 0): 36 degrees a figure"""
    return [36.0 * k, 0.0, 0.0]


# ---------------------------------------------------------------- painted surfaces
def tex_concrete(n=2048, seed=3, base="#cdc6b6"):
    """6 x 6 m of old concrete: slabs 3 m wide and 3 m long with tarred joints, every slab its own tone, stones, cracks, dark water runs down the slope (v = up the wall)"""
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 3), np.float32) * T.rgb(base)
    h = n // 2
    for j in range(2):
        for i in range(2):
            off = (h // 2) * (j % 2)
            c = T.warm(np.full(3, r.uniform(.92, 1.07), np.float32), r.uniform(-.03, .035))
            idx = (np.arange(i * h, (i + 1) * h) + off) % n
            x[j * h:(j + 1) * h, idx] *= c
    x *= (.90 + .20 * T.noise(n, 7, seed, 5))[..., None]
    x *= (.95 + .10 * T.noise(n, 160, seed + 1, 2))[..., None]
    f = np.clip(T.noise(n, 9, seed + 2, 5) * 2.4 - 1.25, 0, 1) * .30                       # damp and dirt clouds
    x = x * (1 - f[..., None]) + T.rgb("#8d8470") * f[..., None]
    w = np.clip(T.noise(n, 5, seed + 5, 5) * 2.4 - 1.35, 0, 1) * .45                       # washed pale places
    x = x * (1 - w[..., None]) + T.rgb("#e9e3d4") * w[..., None]
    run = np.clip(T.rust_runs(n, 60, seed + 3, 16, 620)[::-1], 0, 1) * .30
    run = run[::-1]
    x = x * (1 - run[..., None]) + T.rgb("#6f6757") * run[..., None]
    for c, k, a in (("#f0ebdf", 2600, 2.6), ("#8f8778", 3000, 2.4), ("#a98f74", 900, 2.6), ("#5e594f", 900, 1.8)):
        px, py, s = r.uniform(0, n, k), r.uniform(0, n, k), r.uniform(.8, a, k)
        for q in range(k):
            cv2.circle(x, (int(px[q]), int(py[q])), max(1, int(round(s[q]))), tuple(float(v) for v in T.rgb(c)), -1, cv2.LINE_AA)
    x = T.cracks(x, n, 26, T.hx("#6b6355"), seed + 7, 46, 2)

    def wavy(a, b, amp, sd, k=40):
        q = np.random.default_rng(sd)
        t = np.linspace(0, 1, k)
        o = np.convolve(q.normal(0, amp, k + 6), np.ones(4) / 4, "same")[3:-3]
        o[0] = o[-1] = 0
        a, b = np.array(a, float), np.array(b, float)
        m = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        return a + (b - a) * t[:, None] + m * o[:, None]
    J = []
    for j in range(2):
        J.append(wavy((0, j * h), (n, j * h), 4, 11 + j))
        off = (h // 2) * (j % 2)
        for i in range(2):
            J.append(wavy((i * h + off, j * h), (i * h + off, (j + 1) * h), 4, 21 + 2 * j + i))
    for q in J:
        for dx, dy in ((0, 0), (0, n), (n, 0)):
            q2 = np.int32(np.round(q + [dx, dy]))
            cv2.polylines(x, [q2 + [0, 0]], False, tuple(float(v) for v in T.rgb("#e4dccb")), 22, cv2.LINE_AA)
    x = cv2.GaussianBlur(x, (0, 0), .8)
    for q in J:
        for dx, dy in ((0, 0), (0, n), (n, 0)):
            q2 = np.int32(np.round(q + [dx, dy]))
            cv2.polylines(x, [q2], False, tuple(float(v) for v in T.rgb("#4b463f")), 9, cv2.LINE_AA)
            cv2.polylines(x, [q2 + [2, 3]], False, tuple(float(v) for v in T.rgb("#2e2b29")), 4, cv2.LINE_AA)
    for _ in range(60):                                            # moss sits in the joints
        q = J[int(r.integers(len(J)))]
        a = q[int(r.integers(2, len(q) - 2))] + r.normal(0, 4, 2)
        cv2.circle(x, tuple(int(v) for v in a), int(r.integers(4, 12)), tuple(float(v) for v in T.rgb(("#7f8b4a", "#66743c", "#93995c")[int(r.integers(3))])), -1, cv2.LINE_AA)
    return T.done(x)


def tex_worn(n=2048, seed=31):
    """what the racing leaves, see-through: u = 24 m along, v = from the inner edge to the rim: long dark tyre lines, an oil haze on the racing line, dust low down"""
    r = np.random.default_rng(seed)
    v = np.linspace(0, 1, n)[:, None]                              # 0 = rim (top of the picture is v = 1)
    v = 1 - v
    lay = np.exp(-((v - .70) / .11) ** 2) * .20 + np.exp(-((v - .46) / .10) ** 2) * .13
    lay = lay * (.55 + .8 * T.noise(n, 6, seed, 4))
    line = np.zeros((n, n), np.float32)
    X = np.arange(0, n + 9, 8)
    for _ in range(64):
        c = r.choice([.70, .70, .62, .46, .80, .30]) + r.normal(0, .045)
        a, k, ph = r.uniform(.002, .016), int(r.integers(1, 3)), r.uniform(0, 6.3)
        y = (1 - (c + a * np.sin(X / n * 2 * PI * k + ph))) * n
        g = r.uniform(.10, .55)
        q = np.zeros((n, n), np.uint8)                              # 8 bit: only then the edges are smooth
        cv2.polylines(q, [np.int32(np.round(np.c_[X, y] * 16))], False, 255, int(r.integers(2, 6)) * n // 1024, cv2.LINE_AA, 4)
        q = cv2.GaussianBlur(q.astype(np.float32) / 255, (0, 0), .7 * n / 1024)
        fade = np.clip(.5 + .8 * np.sin(np.arange(n) / n * 2 * PI * int(r.integers(1, 3)) + r.uniform(0, 6.3)), 0, 1)[None]
        line = np.maximum(line, q * g * fade)
    dust = np.clip(1 - v / .16, 0, 1) * np.clip(T.noise(n, 8, seed + 3, 4) * 1.7 - .3, 0, 1) * .45
    dark = np.clip(lay + line, 0, .72)
    a = np.clip(dark + dust, 0, .8)
    c = (T.rgb("#2e2b30") * dark[..., None] + T.rgb("#b59c70") * dust[..., None]) / np.maximum(dark + dust, 1e-3)[..., None]
    return T.done(np.dstack([c, a * 255]))


def tex_line(n=512, seed=36, col="#f0e9d6"):
    """old white road paint, see-through where the tyres have eaten it; u along the line, v across"""
    r = np.random.default_rng(seed)
    a = np.clip(T.noise(n, 26, seed, 4) * 3.4 - .62, 0, 1) * np.clip(T.noise(n, 5, seed + 1, 3) * 3.0 - .40, .40, 1)
    v = np.abs(np.linspace(-1, 1, n))[:, None]
    a = a * np.clip((1.02 - v) * 7 - 1.3 * T.noise(n, 40, seed + 2, 2), 0, 1)                  # crumbled edges
    c = np.ones((n, n, 3), np.float32) * T.rgb(col) * (.90 + .16 * T.noise(n, 30, seed + 3, 3))[..., None]
    return T.done(np.dstack([c, a * 238]))


def tex_blot(n=512, seed=51, col=(24, 21, 24), amax=.72):
    """spilt oil: an uneven see-through blot with drops round it"""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    a, rr = np.arctan2(yy, xx), np.hypot(xx, yy)
    ph = r.uniform(0, 6.28, 4)
    e = .56 * (1 + .22 * np.sin(2 * a + ph[0]) + .14 * np.sin(3 * a + ph[1]) + .08 * np.sin(5 * a + ph[2]) + .05 * np.sin(9 * a + ph[3]))
    al = (np.clip((e - rr) / .22, 0, 1) * (.5 + .5 * T.noise(n, 6, seed, 3)) * amax * 255).astype(np.float32)
    for _ in range(18):
        q, d = r.uniform(0, 6.28), r.uniform(.6, .92)
        cv2.circle(al, (int((.5 + .5 * d * math.cos(q)) * n), int((.5 + .5 * d * math.sin(q)) * n)), int(r.integers(2, 9)), float(amax * 200), -1, cv2.LINE_AA)
    return np.dstack([np.full((n, n), c, np.float32) for c in col] + [cv2.GaussianBlur(al, (0, 0), 1.5)]).astype(np.uint8)


def tex_hay(n=1024, seed=61, base="#e6ab4e"):
    """pressed hay: thousands of stalks"""
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 3), np.float32) * T.rgb(base) * .72
    for k in range(5200):
        p, a, L = r.uniform(0, n, 2), r.normal(0, .5), r.uniform(20, 90)
        c = T.rgb(("#e9cc78", "#c89a3e", "#f3dd98", "#a87c30", "#d9b553")[int(r.integers(5))]) * r.uniform(.85, 1.1)
        cv2.line(x, tuple(int(v) for v in p), (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), tuple(float(v) for v in c), int(r.integers(1, 4)), cv2.LINE_AA)
    return T.done(x)


def tex_canvas(a="#c8352b", b="#f2e8d4", n=1024, k=4, seed=71):
    """striped canvas: k stripes of each colour across u, soft folds and dirt low down"""
    u = (np.arange(n) + .5) / n * k * 2
    m = (np.floor(u) % 2)[None, :, None]
    x = T.rgb(a) * (1 - m) + T.rgb(b) * m
    x = np.broadcast_to(x, (n, n, 3)).astype(np.float32).copy()
    x *= (.92 + .15 * T.noise(n, 6, seed, 4))[..., None] * (.97 + .06 * T.noise(n, 200, seed + 1, 1))[..., None]
    e = np.abs(u - np.round(u))[None, :, None]
    x *= 1 - .30 * np.exp(-(e / .03) ** 2)
    return T.done(x)


def tex_iron(base="#9aa79c", n=1024, seed=81):
    """corrugated roof sheets with rust under the nails"""
    return T.ribs(base, n, 8, seed, .45)


def mats(S):
    """every material of the place; safe to call more than once"""
    if "bk_conc" in S.mats:
        return
    G.mats(S)
    N.mats(S)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "bk_" + name, fn, *a, **k)
    S.mat("bk_conc", "#ffffff", g("conc", tex_concrete), 6.0, .90, bump=.75)
    S.mat("bk_worn", "#ffffff", g("worn2k", tex_worn), 1.0, .62, alpha=.995)
    S.mat("bk_patch", "#ffffff", g("patch", T.blotch, "#b3ab9c", "#968d7e", "#cfc8b8", 1024, 9, 64, 1000, "#ded7c8"), 1.8, .92, bump=.5)
    S.mat("bk_patch2", "#ffffff", g("patch2", T.blotch, "#cdc5b3", "#b1a896", "#ddd6c6", 1024, 9, 65, 1300, "#a69e8f"), 1.8, .92, bump=.5)
    S.mat("bk_kerb", "#ffffff", g("kerb", T.blotch, "#bfb7a6", "#9d9585", "#d9d2c2", 1024, 7, 66, 700, "#8b8374"), 1.1, .92, bump=.5)
    S.mat("bk_tar", "#443e3b", rough=.6)
    S.mat("bk_line", "#26252a", rough=.60)
    S.mat("bk_skid", "#2c292c", rough=.7, alpha=.42)
    S.mat("bk_skid2", "#29262a", rough=.7, alpha=.50)
    S.mat("bk_paintw", "#f1ecdd", rough=.65)
    S.mat("bk_linew", "#ffffff", g("line", tex_line), 1.0, .75, alpha=.995)
    for k, (sd, col, am) in enumerate(((51, (24, 21, 24), .72), (54, (62, 52, 44), .5))):
        S.mat("bk_blot%d" % k, "#ffffff", g("blot%d" % k, tex_blot, 512, sd, col, am), 1.0, .30 if k == 0 else .8, alpha=.995)
    S.mat("bk_cinder", "#ffffff", g("cinder", T.blotch, "#b8a78c", "#92826a", "#d3c4a6", 1024, 8, 67, 1500, "#cfbf9f"), 1.7, .95, bump=.6)
    S.mat("bk_earth", "#ffffff", g("earth", T.blotch, "#94764f", "#6d563a", "#b59668", 1024, 7, 68, 420, "#ad9166"), 2.0, .95, bump=.5)
    S.mat("bk_hay", "#ffffff", g("hay", tex_hay), .8, .95, bump=.8)
    S.mat("bk_straw", "#e2c063", rough=.95, leafy=True)
    pl, en = g("boards", T.planks, "#dcd8d0", 1024, 6, 7, "#4a3a2c", False), g("paint", N.tex_enamel, "#f1efea", 1024, 91, "#9c8f80", 42, "#a89a84", .34)
    for n, c in (("wood", "#c08f55"), ("wood_old", "#9b8f7e"), ("green", "#2f7a55"), ("cream", "#f6ebcd"), ("white", "#f6f3e8"), ("red", "#c23b2c"), ("blue", "#3f78a5"), ("dkgreen", "#23573f")):
        S.mat("bk_" + n, c, en, .9, .62, bump=.2)                   # smooth painted timber: posts, frames, rails
        S.mat("bk_pl_" + n, c, pl, 1.2, .72, bump=.5)               # walls and floors of boards
    S.mat("bk_iron_r", "#ffffff", g("iron_g", tex_iron, "#8fa196"), 2.4, .6, metal=.25, bump=.6)
    S.mat("bk_iron_red", "#ffffff", g("iron_r", tex_iron, "#a5493a", 1024, 83), 2.4, .62, metal=.15, bump=.6)
    for n, a, b, sd in (("rw", "#cc3a2e", "#f5ecd9", 71), ("bw", "#33689c", "#f5ecd9", 72), ("gw", "#3b8455", "#f5ecd9", 73), ("yw", "#e3a52c", "#f7efdc", 74)):
        S.mat("bk_canvas_" + n, "#ffffff", g("canvas_" + n, tex_canvas, a, b, 1024, 4, sd), 1.0, .92, leafy=True, bump=.3)
    S.mat("bk_canvas", "#ffffff", g("canvas", FG.tex_cloth, "#e3d8bb", 1024, 75), 2.0, .95, leafy=True)
    for n, c in (("red", "#d23b2f"), ("blue", "#2f62a8"), ("yellow", "#f0b92f"), ("green", "#2f8a57"), ("white", "#f6f1e2"), ("orange", "#e87a2a")):
        S.mat("bk_flag_" + n, c, rough=.85, wind=.34, root=True, leafy=True)
    for n, c, r, m in (("steel", "#4c6f63", .5, .25), ("steel_dk", "#37423f", .55, .35), ("rail", "#e9e6da", .5, .1), ("brass", "#e0a83c", .18, .85), ("brass_in", "#8a6428", .4, .6), ("gold", "#ecc25a", .3, .4), ("iron", "#33343b", .5, .4),
                       ("black", "#1f1f25", .35, .05), ("num", "#f7f0dc", .42, 0), ("rope", "#cdb58a", .95, 0), ("tyre", "#2a292e", .9, 0), ("chrome", "#d9dfe6", .16, .85), ("glass", "#3d5a70", .10, .3), ("seat", "#8a4b2a", .55, 0),
                       ("stucco", "#f3ecd8", .85, 0), ("roof", "#5b8a78", .55, .2), ("clock", "#fbf6e6", .4, 0), ("ink", "#201d25", .6, 0), ("tin_red", "#c63b2c", .35, .1), ("tin_green", "#2f7a58", .35, .1), ("tin_yel", "#e0aa2f", .35, .1),
                       ("d_skin", "#f7e6d2", .7, 0), ("d_eye", "#1c1820", .5, 0), ("d_leg", "#3b3640", .9, 0), ("fence", "#f3efe2", .7, 0)):
        S.mat("bk_" + n, c, rough=r, metal=m)
    S.mat("bk_board", "#e2b277", pl, 1.2, .72, bump=.4)
    S.mat("bk_coat", "#ffffff", rough=.88)
    S.mat("bk_hat", "#ffffff", rough=.85)
    S.mat("bk_car", "#ffffff", rough=.20, metal=.05)
    S.mat("bk_shade", "#1b1a22", rough=1)
    S.mat("bk_gorse", "#5f8a35", rough=.9, wind=.01, leafy=True)
    S.mat("bk_bloom", "#f4c62c", rough=.7, wind=.01, leafy=True)
    S.mat("bk_pad", "#376640", rough=1)
    S.mat("bk_pine", "#56913f", rough=.95)
    S.mat("bk_spruce", "#3f7a45", rough=.95)
    S.mat("bk_bark", "#b8734c", rough=.95)
    S.mat("bk_far1", "#6b9a58", rough=1)
    S.mat("bk_far2", "#7ba69a", rough=1)
    S.mat("bk_far3", "#8fb2c4", rough=1)
    S.mat("bk_fartree", "#4d7c3d", rough=1)


# ---------------------------------------------------------------- small helpers
class Put:
    """adds meshes given in the metres of one thing, standing at `at`, turned by yaw; with node=... they belong to a moving part"""

    def __init__(s, S, at, yaw=0.0, node=None, parent=None):
        s.S, s.at, s.yaw, s.node = S, tuple(float(q) for q in at), float(yaw), node
        if node:
            S.node(node, s.at, (0, s.yaw, 0), parent=parent)

    def __call__(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, shadow=True):
        m = m.move(at, rot, scale) if any(np.ravel(at)) or any(np.ravel(rot)) or np.any(np.asarray(scale) != 1.0) else m
        if s.node:
            s.S.add(m, mat, node=s.node, shadow=shadow)
        else:
            s.S.add(m, mat, s.at, (0, s.yaw, 0), shadow=shadow)

    def w(s, p):
        """a point of the thing in the place's metres"""
        return (trs(s.at, (0, s.yaw, 0)) @ np.r_[np.asarray(p, float), 1])[:3]


def lean(m, least=1e-7):
    """the same mesh without its triangles of no size (tips of lathes and balls): invisible, but they cost"""
    a = np.linalg.norm(np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]]), axis=1)
    return Mesh(m.v, m.i[a > least], m.n, m.uv)


def _lin(h):
    return (T.rgb(h).astype(float) / 255) ** 2.2


def beam(a, b, w=.10, h=None, bevel=.012):
    """square timber from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    ry = -math.degrees(math.atan2(d[2], d[0]))
    rz = math.degrees(math.asin(np.clip(d[1] / L, -1, 1)))
    return box(L, h or w, w, bevel, False).move(tuple((a + b) / 2), (0, ry, rz))


def _along(p, d, up=0.0):
    return on_track(p, d, up)


def _strip(p, d, half, up, tile=1.0):
    """a flat band lying on the concrete along points (p, d); half = half width (number or one per point)"""
    p, d = np.asarray(p, float), np.asarray(d, float)
    dp, dd = np.gradient(p) * (R_IN + d) / R0, np.gradient(d)
    L = np.hypot(dp, dd) + 1e-9
    h = np.broadcast_to(np.asarray(half, float), p.shape)
    a = on_track(p - dd / L * h * R0 / (R_IN + d), d + dp / L * h, up)
    b = on_track(p + dd / L * h * R0 / (R_IN + d), d - dp / L * h, up)
    m = G._up(sheet(np.stack([a, b], 1)))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff((a + b) / 2, axis=0), axis=1))]
    m.uv = np.stack([np.repeat(s, 2) / tile, np.tile([1., 0.], len(p))], 1)
    return m


# ---------------------------------------------------------------- the concrete
def _ps():
    """places along the track: every metre in the curve, wider on the straights"""
    a = np.arange(-HALF, HALF + .5, HALF * 2 / round(HALF * 2 / 1.3))
    b = 165 * np.linspace(0, 1, 32)[1:] ** 1.25
    return np.r_[(-HALF - b)[::-1], a, HALF + b]


def _mend(S, p0, d0, a, b, k, e=16, h=0.0):
    """one mended place, 2a long and 2b wide, with its tar seam"""
    th = np.linspace(0, 2 * PI, 27)
    sq = 1 / (np.abs(np.cos(th)) ** e + np.abs(np.sin(th)) ** e) ** (1 / e) * (1 + .015 * np.sin(th * 3 + k))
    rows = [on_track(p0 + np.cos(th) * a * sq * f, d0 + np.sin(th) * b * sq * f, y + h) for f, y in ((1.006, -.006), (1.0, .0125), (.97, .0150), (.5, .0155), (.01, .0155))]
    S.add(G._up(sheet(np.stack(rows))), "bk_patch" if k % 2 else "bk_patch2", shadow=False)
    S.add(_strip(p0 + np.cos(th) * a * sq, d0 + np.sin(th) * b * sq, .012 + .004 * np.sin(np.arange(27) * 1.9), .0165 + h), "bk_tar", shadow=False)


def _marks(S):
    """what lies on the concrete below the riders (s 28 to 116), where the cameras come close: tyre marks that cross, tarred joints, mended corners, oil, chips and tufts. A dice of its own, so nothing else moves"""
    w = np.random.default_rng(77)
    u_ = lambda d: float(np.interp(d, _d, _U))
    d_ = lambda u: float(np.interp(u, _U, _d))
    P0, P1 = 28 - S_TOP, 116 - S_TOP
    # tyre marks: gentle ones, some that slide out and catch again, some of two wheels
    a, b = [], []
    for k in range(64):
        t = np.linspace(0, 1, 26)
        L, d0 = w.uniform(2.2, 8.5), w.uniform(14.4, 18.6)
        go = w.choice([-1, 1]) * w.uniform(.3, 1.7)
        d = d0 + go * (t ** 1.7 if k % 3 else t + .12 * np.sin(t * 2 * PI * w.uniform(.8, 1.7)))
        p = w.uniform(P0, P1) + t * L
        half = w.uniform(.020, .042) * np.clip(np.minimum(t * 5, (1 - t) * 2.6), .04, 1) ** .8
        for o in ((0,) if k % 4 else (0, .19)):
            (a if k % 2 else b).append(_strip(p + o * .4, np.clip(d + o, 13.6, 20.5), half, .0128 + .0003 * (k % 8)))
    S.add(N._join(a), "bk_skid", shadow=False), S.add(N._join(b), "bk_skid2", shadow=False)
    # joints filled with tar: along the slabs (every 3 m up the wall) and across them (every 3 m along, half a slab further in every other row)
    ms = []
    for k in range(40):
        t = np.linspace(0, 1, 15)
        half = w.uniform(.028, .055) * (1 + .35 * np.sin(t * w.uniform(9, 17) + k) * w.uniform(.4, 1)) * np.clip(np.minimum(t, 1 - t) * 9, .12, 1) ** .6
        row = int(w.integers(5, 7))                                      # slabs between 15 and 18, 18 and 21 m up
        if k % 2:
            x = 3 * round(w.uniform(P0, P1) / 3) + (1.5 if row % 2 == 0 else 0)
            g0, g1 = np.sort(w.uniform(row * 3 + .05, row * 3 + 2.95, 2))
            g1 = min(row * 3 + 2.95, max(g1, g0 + .9))
            ms.append(_strip(x + .012 * np.sin(t * 7 + k), [d_(q) for q in g0 + (g1 - g0) * t], half, .0142))
        else:
            x = w.uniform(P0, P1)
            ms.append(_strip(x + t * w.uniform(.8, 2.6), d_(18.0) + .010 * np.sin(t * 9 + k), half, .0140))
    S.add(N._join(ms), "bk_tar", shadow=False)
    # corners and edges of slabs cut out and filled again
    dl = float(lane_d(-3.2))
    for k in range(17):
        p0, d0 = P0 + (k + w.uniform(.1, .9)) * (P1 - P0) / 17, w.uniform(14.6, 18.3)
        a_, b_ = ((.62, .24), (.34, .30), (.95, .17), (.44, .42))[k % 4]
        if abs(d0 - dl) < b_ + .12:
            d0 = dl + (b_ + .16) * (1 if d0 > dl else -1)
        _mend(S, p0, d0, a_ * w.uniform(.85, 1.15), b_ * w.uniform(.85, 1.15), k, 16 if k % 3 else 5, .0006)
    # oil: a few big spots, each with a trail of drops behind it
    for k in range(22):
        p0, d0, R = w.uniform(P0, P1), w.uniform(14.6, 18.5), w.uniform(.16, .46)
        Q = [(p0, d0, R)] + [(p0 - .5 - .42 * i - w.uniform(0, .2), d0 + w.normal(0, .05) + .05 * i, w.uniform(.035, .085)) for i in range(int(w.integers(3, 9)) if k % 2 else 0)]
        for i, (x, y, q) in enumerate(Q):
            n = 4 if i == 0 else 2
            a, b = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
            m = G._up(sheet(on_track(x + a * q * 1.35, y + b * q, .0188)))
            m.uv = np.stack([a.ravel() * .5 + .5, b.ravel() * .5 + .5], 1)
            S.add(m, "bk_blot%d" % (0 if k % 3 else 1), shadow=False)
    # broken chips and tufts along the joints
    n = 260
    p, row = w.uniform(P0, P1, n), w.integers(5, 7, n)
    up = np.where(np.arange(n) % 2 == 0, 18.0 + w.normal(0, .05, n), row * 3 + w.uniform(0, 3, n))
    p = np.where(np.arange(n) % 2 == 0, p, 3 * np.round(p / 3) + np.where(row % 2 == 0, 1.5, 0) + w.normal(0, .05, n))
    at = on_track(p, np.interp(up, _U, _d), .006)
    S.scatter(sphere(1, 5, 3).flat(), "bk_patch", at, np.stack([w.uniform(-20, 20, n), w.uniform(0, 360, n), 0 * p], 1), np.stack([w.uniform(.012, .038, n), w.uniform(.008, .018, n), w.uniform(.010, .030, n)], 1), color=w.uniform(.62, 1.05, (n, 1)) * [[1, .97, .92]])
    k = np.arange(0, n, 3)
    S.scatter(G._clump(305, 4, .22, .020, .03, .9, 2), "blade", at[k], up=G._tilt(w, len(k), .3), spin=w.uniform(0, 360, len(k)), scale=w.uniform(.22, .52, len(k)), color=w.uniform(.7, 1.1, (len(k), 1)) * [[1.05, 1, .8]])


def _track(S, r):
    ps = _ps()
    u = np.linspace(0, _U[-1], 40)
    ds = np.interp(u, _U, _d)
    PP, DD = np.meshgrid(ps, ds, indexing="ij")
    m = G._up(sheet(on_track(PP, DD, -.002)))                       # the flat faces bridge the hollow by up to 4 mm: so the wheels touch, never float
    m.uv = np.stack([PP.ravel(), np.tile(u, len(ps))], 1)
    S.add(m, "bk_conc", shadow=False)
    keep = np.abs(ps) < HALF + 30
    PQ, DQ = np.meshgrid(ps[keep], ds, indexing="ij")
    m = G._up(sheet(on_track(PQ, DQ, .005)))
    m.uv = np.stack([PQ.ravel() / 24.0, np.tile(u / u[-1], int(keep.sum()))], 1)
    S.add(m, "bk_worn", shadow=False)
    # inner lip and the rim
    a = on_track(ps, 0 * ps)
    x, z = xz(ps, -.05)
    b = np.stack([x, 0 * x + .025, z], 1)
    x, z = xz(ps, -.06)
    c = np.stack([x, 0 * x - .08, z], 1)
    S.add(G._up(sheet(np.stack([a, b, c], 1))), "bk_kerb", shadow=False)
    k = _fade(np.abs(ps) - HALF)
    top = k * HIGH + LIFT
    sec = [(0, -.02), (.02, .15), (.06, .19), (.34, .19), (.38, .15), (.40, -.35)]
    rows = []
    for o, dy in sec:
        x, z = xz(ps, WIDE + o)
        rows.append(np.stack([x, top + dy, z], 1))
    m = sheet(np.stack(rows, 1))
    m = m if np.sum(m.n[:, 1]) > 0 else Mesh(m.v, m.i[:, ::-1])
    m.uv = np.stack([np.repeat(ps, len(sec)), np.tile(np.cumsum([0, .17, .06, .28, .06, .5]), len(ps))], 1)
    S.add(m, "bk_kerb")
    # the painted line and the white finishing line
    dl, w = float(lane_d(-3.2)), np.random.default_rng(78)
    ms = []
    for q in np.arange(-HALF - 40, HALF + 40, 6.4):                      # worn dashes, each broken into two or three pieces
        a = q + w.normal(0, .15)
        for L in w.permutation([w.uniform(.9, 1.9), w.uniform(.5, 1.3), w.uniform(.2, .6)])[:int(w.integers(2, 4))]:
            t = np.linspace(0, 1, max(4, int(L / .22)))
            ms.append(_strip(a + t * L, dl + .012 * np.sin(q + t * 5), .058 * (1 - .35 * np.abs(2 * t - 1) ** 6), .011, 1.7))
            a += L + w.uniform(.05, .32)
    S.add(N._join(ms), "bk_linew", shadow=False)
    dd = np.linspace(.4, WIDE - .3, 40)
    S.add(_strip(np.full(40, S_BOARD - S_TOP), dd, .19 + .01 * np.sin(dd * 9), .0115), "bk_paintw", shadow=False)
    for j in (-1, 1):
        S.add(_strip(np.full(40, S_BOARD - S_TOP + j * .34), dd, .035, .0115), "bk_line", shadow=False)
    # skid marks: single dark curved tyre lines that begin and end
    ms = []
    for _ in range(46):
        n = 24
        p0, L = r.uniform(-HALF + 5, HALF - 5), r.uniform(5, 26)
        c = float(lane_d(r.choice([0, 0, 2.4, -5.0, -9.0]) + r.normal(0, 1.1)))
        t = np.linspace(0, 1, n)
        ms.append(_strip(p0 + t * L, np.clip(c + r.normal(0, 1.4) * t ** 2 + .1 * np.sin(t * 9 + p0), .6, WIDE - .6), .030 * np.sin(PI * np.clip(t * .98 + .01, 0, 1)) ** .6, .013 + r.uniform(0, .002)))
    S.add(N._join(ms), "bk_skid", shadow=False)
    # mended places with tar seams
    n = 0
    for k in range(60):
        p0, d0 = r.uniform(-HALF - 20, HALF + 20), float(lane_d(r.uniform(-18, 7)))
        a, b = r.uniform(.5, 1.9), r.uniform(.4, 1.1)
        if abs(d0 - dl) < b + .3 or d0 < b + .4 or d0 > WIDE - b - .4 or abs(p0 - S_BOARD + S_TOP) < a + .6:
            continue
        _mend(S, p0, d0, a, b, k, 16 if k % 3 else 3.2)
        n += 1
    # long tarred cracks
    ms = []
    for _ in range(95):
        n = int(r.integers(12, 34))
        a = r.choice([0, 1.57, 1.57]) + r.normal(0, .3)
        q = np.array([r.uniform(-HALF - 10, HALF + 10), r.uniform(1.5, WIDE - 1)])
        out = [q.copy()]
        for _ in range(n):
            a += r.normal(0, .24)
            q = q + np.array([math.cos(a), math.sin(a)]) * .24
            out.append(q.copy())
        out = np.array(out)
        if out[:, 1].min() < .5 or out[:, 1].max() > WIDE - .3:
            continue
        ms.append(_strip(out[:, 0], out[:, 1], r.uniform(.006, .012) * np.sin(np.linspace(.3, 2.95, len(out))) ** .5 * r.uniform(.7, 1.4, len(out)), .0135))
    S.add(N._join(ms), "bk_tar", shadow=False)
    # oil
    for k in range(34):
        p0, d0, w = r.uniform(-HALF, HALF), float(lane_d(r.choice([0, -2, -6, -12]) + r.normal(0, 1.2))), r.uniform(.25, .75)
        a, b = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4))
        m = G._up(sheet(on_track(p0 + a * w * 1.3, np.clip(d0 + b * w, .3, WIDE - .3), .0185)))
        m.uv = np.stack([a.ravel() * .5 + .5, b.ravel() * .5 + .5], 1)
        S.add(m, "bk_blot%d" % (k % 2), shadow=False)
    _marks(S)
    # weeds and grass in the joints, thick at the inner edge and along the rim
    q, d = r.uniform(-HALF - 30, HALF + 30, 1000), np.abs(r.normal(0, .5, 1000))
    d = np.where(np.arange(1000) % 3 == 0, WIDE - .03 - d * .25, d * .8)
    j = (r.random(1000) < .5)
    q = np.where(j, np.round(q / 3) * 3 + r.normal(0, .03, 1000), q)
    a = r.uniform(.10, .34, 1000)
    S.scatter(G._clump(301, 4, .22, .020, .03, .9, 2), "blade", on_track(q, np.clip(d, .02, WIDE - .02)), up=G._tilt(r, 1000, .25), spin=r.uniform(0, 360, 1000), scale=np.stack([a ** .7, a, a ** .7], 1), color=r.uniform(.6, 1.1, (1000, 1)) * [[1.1, 1, .6]], shadow=False)


# ---------------------------------------------------------------- the land
def _land(S, r):
    # inside: a half round and the strip between the straights
    uv = lambda m: setattr(m, "uv", np.stack([.83 * m.v[:, 0] - .56 * m.v[:, 2] + 2.1 * np.sin(m.v[:, 2] * .19 + 1), .56 * m.v[:, 0] + .83 * m.v[:, 2] + 2.3 * np.sin(m.v[:, 0] * .16 + 2)], 1))
    ps = _ps()
    a = np.clip(ps, -HALF, HALF) / R0
    a = a[np.abs(ps) <= HALF + 1e-6]
    rr = np.r_[.01, np.linspace(4, R_IN - .055, 14)]
    A, Q = np.meshgrid(a, rr, indexing="ij")
    m = G._up(sheet(np.stack([Q * np.sin(A), 0 * Q, -Q * np.cos(A)], 2)))
    uv(m)
    S.add(m, "turf", shadow=False)
    x, z = np.meshgrid(np.linspace(-R_IN + .055, R_IN - .055, 24), np.linspace(0, 165, 32))
    m = G._up(sheet(np.stack([x, 0 * x, z], 2)))
    uv(m)
    S.add(m, "turf", shadow=False)
    # outside: the hill
    o = np.r_[.30, 1.2, 2.4, np.linspace(4, 40, 19), np.linspace(44, 140, 16)]
    q = ps[::2] if len(ps) % 2 else np.r_[ps[::2], ps[-1]]
    PP, OO = np.meshgrid(q, WIDE + o, indexing="ij")
    x, z = xz(PP, OO)
    y = height(PP, OO) + .28 * (G.vn(x, z, 6.5, 5) - .5) * np.clip((OO - WIDE - 3) / 4, 0, 1)
    m = G._up(sheet(np.stack([x, y, z], 2)))
    uv(m)
    S.add(m, "turf", shadow=False)
    # a cinder path behind the rim
    p, w = np.arange(-HALF - 20, HALF + 20, 1.5), 1.05
    x0, z0 = xz(p, WIDE + .55 + .08 * np.sin(p * .8))
    x1, z1 = xz(p, WIDE + 2.25 + .15 * np.sin(p * .63))
    h = height(p, WIDE + 1.0) + .02
    m = G._up(sheet(np.stack([np.stack([x0, h, z0], 1), np.stack([(x0 + x1) / 2, h + .03, (z0 + z1) / 2], 1), np.stack([x1, h, z1], 1)], 1)))
    m.uv = np.stack([np.repeat(p, 3), np.tile([0, .9, 1.8], len(p))], 1)
    S.add(m, "bk_cinder", shadow=False)
    # everything beyond
    m = G._up(kit.ground(1300, 1300, 26, y=-.12))
    uv(m)
    S.add(m, "turf", shadow=False)
    for i, (mat, sd, r0, r1, h, sh) in enumerate((("bk_far1", 12, 250, 330, 20, .8), ("bk_far2", 23, 360, 470, 42, .7), ("bk_far3", 34, 520, 680, 78, .6))):
        O.hills(S, "bk%d" % i, mat, sd, r0, r1, h, (-180, 180), y=-2, sharp=sh, trees=170 if i == 0 else 0, crowns=[(sphere(1, 6, 4, .9), "bk_fartree")])


FREE = []                                                          # places where no grass grows: (x, z, radius)


def _free(x, z, pad=0.0):
    ok = np.ones(np.shape(x), bool)
    for a, b, q in FREE:
        ok &= (np.asarray(x) - a) ** 2 + (np.asarray(z) - b) ** 2 > (q + pad) ** 2
    return ok


PADDOCK = (-3.0, -17.0)
ROAD = np.array([(-34, 40), (-26, 22), (-19, 6), (-15, -6), (-12.5, -17), (-13.5, -28), (-17, -39), (-21.5, -51.8)], float)      # the cinder road from the sheds through the paddock to the track
ROAD2 = np.array([(-15.5, -4), (-4, -1.5), (10, -3.5), (22, -1), (36, 8), (46, 26), (48, 60)], float)


def _dist(x, z, path):
    d = np.full(np.shape(x), 1e9)
    for a, b in zip(path[:-1], path[1:]):
        v = b - a
        t = np.clip(((x - a[0]) * v[0] + (z - a[1]) * v[1]) / (v @ v), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - v[0] * t, z - a[1] - v[1] * t))
    return d


_RD = [crv(q, 8) for q in (ROAD, ROAD2)]


def turf_in(x, z):
    """where grass grows inside the track"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    p, d = pd(x, z)
    return (d < -.10) & (z < 40) & (_dist(x, z, _RD[0]) > 1.45) & (_dist(x, z, _RD[1]) > 1.45) & _free(x, z)


def _grass(S, r):
    for q, w in zip(_RD, (1.7, 1.6)):
        t = np.gradient(q, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        nn = np.c_[-t[:, 1], t[:, 0]]
        e = w + .22 * np.sin(np.arange(len(q)) * .9) + .12 * np.sin(np.arange(len(q)) * 2.3)
        rows = [np.c_[q[:, 0] + nn[:, 0] * e * f, np.full(len(q), h), q[:, 1] + nn[:, 1] * e * f] for f, h in ((-1.12, -.02), (-.9, .022), (-.5, .010), (0, .030), (.5, .010), (.9, .022), (1.12, -.02))]
        m = G._up(sheet(np.stack(rows, 1)))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "bk_cinder", shadow=False)
        n = 200
        k = r.integers(0, len(q), n)
        f = np.sign(r.normal(0, 1, n)) * np.abs(r.normal(.8, .25, n))
        S.scatter(G._lump(9, 5, 2), "gw_pebble", np.c_[q[k, 0] + nn[k, 0] * f * w, np.full(n, .02), q[k, 1] + nn[k, 1] * f * w] + r.normal(0, .2, (n, 3)) * [1, 0, 1], np.stack([0 * f, r.uniform(0, 360, n), 0 * f], 1), r.uniform(.012, .045, n), r.uniform(.7, 1.1, (n, 1)) * [[1, .97, .9]], shadow=False)
    px, pz = PADDOCK
    G.lawn(S, turf_in, None, (px - 13, px + 13, pz - 14, pz + 11), 3900, .20, 3, focus=(px, pz + 3.5), fall=7.0, straw=.02)
    bx, bz = _board_at()[0][0], _board_at()[0][2]
    G.lawn(S, turf_in, None, (bx - 12, bx + 12, bz - 7, bz + 11), 2200, .22, 4, focus=(bx, bz + 4.5), fall=7.0, straw=.03)
    # the strip beside the concrete, long and wild
    edge = lambda x, z: turf_in(x, z) & (pd(x, z)[1] > -3.2) & (z < 4)
    G.meadow(S, edge, None, (-57, 57, -57, 4), 1600, .33, 6, straw=.05, under=False)
    # coarse tufts over the rest and on the hill
    n = 1700
    p, o = r.uniform(-HALF - 10, HALF + 10, n), WIDE + 2.7 + 34 * r.random(n) ** 1.7
    x, z = xz(p, o)
    y = height(p, o)
    a = r.uniform(.7, 1.6, n)
    S.scatter(G._clump(205, 4, .50, .040, .14, .7, 2), "meadow", np.stack([x, y - .02, z], 1), up=G._tilt(r, n, .2), spin=r.uniform(0, 360, n), scale=np.stack([a * 1.3, a, a * 1.3], 1), color=r.uniform(.65, 1.2, (n, 1)) * [[1.12, 1, .62]], shadow=False)
    n = 2600
    x, z = r.uniform(-56, 56, n), r.uniform(-56, 30, n)
    k = turf_in(x, z)
    x, z, a = x[k], z[k], r.uniform(.45, 1.1, int(k.sum()))
    S.scatter(G._clump(206, 4, .30, .034, .16, .7, 2), "blade", np.stack([x, 0 * x - .01, z], 1), up=G._tilt(r, len(x), .2), spin=r.uniform(0, 360, len(x)), scale=np.stack([a * 1.4, a, a * 1.4], 1), color=r.uniform(.6, 1.05, (len(x), 1)) * [[1.05, 1, .7]], shadow=False)
    fl = G.sprinkle(lambda x, z: turf_in(x, z) & (np.hypot(x - px, z - pz) < 13), (px - 13, px + 13, pz - 13, pz + 10), 150, 5)
    G.flowers(S, fl, ("daisy", "poppy", "dandelion", "clover", "blue"), s=1.15, seed=5)
    fl = G.sprinkle(edge, (-57, 57, -57, 3), 210, 6)
    G.flowers(S, fl, ("poppy", "daisy", "blue", "dandelion"), s=1.35, seed=6)
    fl = G.sprinkle(lambda x, z: turf_in(x, z) & (np.hypot(x - bx, z - bz) < 10), (bx - 10, bx + 10, bz - 6, bz + 10), 100, 7)
    G.flowers(S, fl, ("daisy", "poppy", "blue", "dandelion"), s=1.25, seed=7)


# ---------------------------------------------------------------- crowd: small solid dolls, far away only
COATS = ("#2f4a6e", "#7a2f2c", "#3f6b4a", "#8a6a3c", "#4b4652", "#c9b48a", "#a8453a", "#5b7f9a", "#d8c9a4", "#6b4a7a", "#e8e0cc", "#2f2d38", "#c97f3a", "#7f8f4a")
DRESS = ("#e2574a", "#f2c14a", "#6fb0c8", "#f3ead6", "#d9789a", "#7fb072", "#b04a6a", "#f0a868", "#5a7fc0", "#fdf6e4")
HATS = ("#e9d9a8", "#4a4148", "#6b5540", "#8a7a62", "#2f3440", "#b9a27a", "#d6cbb2", "#7a3a34")


def _dolls():
    """meshes of the three kinds of people, 1.7 m tall, facing +z: {kind: [(mesh, material, takes the colour of: None | coat | hat)]}"""
    head = sphere(.255, 7, 4).move((0, 1.335, 0))
    eye = many(W.facing(sheet(np.array([[(-.028, 0, 0), (0, -.050, 0)], [(0, .050, 0), (.028, 0, 0)]])), (0, 0, 9)), [((x, 1.35, .250), (0, x * 170, 0), 1) for x in (-.082, .082)])
    legs = many(box(.115, .52, .13, 0), [((x, 0, 0), (0, 0, 0), 1) for x in (-.078, .078)])
    man = lathe([(.175, .42), (.200, .66), (.150, 1.02), (.050, 1.12)], 6)
    low = tube([(-.150, .98, 0), (-.235, .78, .02), (-.215, .52, .09)], .048, 3, caps=False)
    arms = tube([(.150, .98, 0), (.235, .78, .02), (.215, .52, .09)], .048, 3, caps=False) + low
    up = tube([(.150, .98, 0), (.330, 1.14, .02), (.400, 1.46, .05)], .048, 3, caps=False) + low
    skirt = lathe([(.245, .30), (.140, .78), (.155, .94), (.050, 1.12)], 6)
    cap = lathe([(.262, 1.415), (.300, 1.460), (.270, 1.535), (.0001, 1.575)], 7) + box(.26, .035, .16, 0).move((0, 1.42, .27))
    boater = lathe([(.235, 1.438), (.372, 1.445), (.235, 1.466), (.235, 1.570), (.0001, 1.575)], 8)
    cloche = lathe([(.240, 1.338), (.330, 1.330), (.268, 1.410), (.250, 1.520), (.0001, 1.615)], 7)
    band = cyl(.242, .035, seg=8, cap=False).move((0, 1.468, 0))
    hand = sphere(.060, 4, 2).move((.400, 1.49, .05))
    return dict(man=[(head, "bk_d_skin", None), (eye, "bk_d_eye", None), (legs, "bk_d_leg", None), (man + arms, "bk_coat", "coat"), (cap, "bk_hat", "hat")],
                gent=[(head, "bk_d_skin", None), (eye, "bk_d_eye", None), (legs, "bk_d_leg", None), (man + up, "bk_coat", "coat"), (boater, "bk_hat", "straw"), (band, "bk_ink", None), (hand, "bk_d_skin", None)],
                lady=[(head, "bk_d_skin", None), (eye, "bk_d_eye", None), (legs, "bk_d_leg", None), (skirt + up, "bk_coat", "dress"), (cloche, "bk_hat", "hat"), (hand, "bk_d_skin", None)])


def crowd(S, at, yaw, seed=1, seated=False):
    """solid little spectators at the places at (n x 3), looking along yaw (n degrees): caps, straw hats and cloche hats, coats in many colours, some with one arm up.
    They hang on three parts, crowd0 crowd1 crowd2: let these hop (pos y 0 to .14, each at its own time) and the whole bank is alive. For 25 m away and more"""
    mats(S)
    for k in range(3):
        if "crowd%d" % k not in S.nodes:
            S.node("crowd%d" % k)
    at, r = np.asarray(at, float).reshape(-1, 3), np.random.default_rng(seed)
    n = len(at)
    yaw = np.broadcast_to(np.asarray(yaw, float), n) + r.normal(0, 13, n)
    kind = r.choice(3, n, p=[.46, .22, .32])
    grp = r.integers(0, 3, n)
    pal = dict(coat=np.array([_lin(c) for c in COATS]), dress=np.array([_lin(c) for c in DRESS]), hat=np.array([_lin(c) for c in HATS]), straw=np.array([_lin(c) for c in ("#ecd9a0", "#e3cd8c", "#f3e6bd")]))
    sc = r.uniform(.90, 1.08, n)
    child = r.random(n) < .10
    sc = np.where(child, sc * .70, sc)
    pick = {k: v[r.integers(0, len(v), n)] * r.uniform(.85, 1.1, (n, 1)) for k, v in pal.items()}
    D = _dolls()
    tilt = np.stack([r.normal(3, 3, n), yaw, r.normal(0, 3, n)], 1)
    for i, kd in enumerate(("man", "gent", "lady")):
        for g in range(3):
            q = (kind == i) & (grp == g)
            if not q.any():
                continue
            for m, mat, c in D[kd]:
                if seated and mat == "bk_d_leg":
                    continue
                S.scatter(lean(m), mat, at[q], rot=tilt[q], scale=sc[q], color=pick[c][q] if c else None, node="crowd%d" % g, shadow=mat in ("bk_coat",))
    return n


def _hill_people(S, r):
    """the grass bank full of people, the rows behind the rail far left and right, the crowds inside the track"""
    at, yaw = [], []

    def row(p, d, y=None):
        x, z = xz(p, d)
        h = height(p, d) if y is None else y
        at.append(np.stack([x, h, z], 1))
        yaw.append(-np.degrees(np.clip(p, -HALF, HALF) / R0) * np.ones(len(x)))
    for o in np.arange(17.5, 36, 2.9):                             # terraces outside the rim, 25 m and more from the racing line
        q = np.arange(S_STAND + 17 - S_TOP, 100, 1.0)
        q = q + r.normal(0, .16, len(q))
        k = r.random(len(q)) < .80 * (.55 + .8 * G.vn(q, 0 * q + o, 7, 9)) * (1 - .35 * (o > 30))
        row(q[k], WIDE + o + r.normal(0, .22, int(k.sum())))
    for a, b in ((-HALF - 6, S_TOP * 0 - 92), (103, HALF + 4)):       # close behind the rail where no camera comes near
        for o in (1.55, 3.4):
            q = np.arange(a, b, 1.0)
            q = q + r.normal(0, .15, len(q))
            row(q[r.random(len(q)) < .84], WIDE + o)
    for a0, a1, r0, r1 in ((34, 66, 35, 44), (-86, -30, 37, 45)):     # two enclosures inside
        for rad in np.arange(r0, r1, 2.4):
            a = np.arange(a0, a1, 70 / rad) + r.normal(0, .25)
            a = np.radians(a[r.random(len(a)) < .74] + r.normal(0, .3))
            q = rad + r.normal(0, .25, len(a))
            at.append(np.stack([q * np.sin(a), 0 * a, -q * np.cos(a)], 1))
            yaw.append(180 - np.degrees(a))
    return crowd(S, np.vstack(at), np.concatenate(yaw), 11)


# ---------------------------------------------------------------- fences, flags, boards
def pole_flag(S, at, h=5.0, color="red", yaw=0.0, w=1.5, kind="flag"):
    """a pole with cloth that moves by itself: flag (square) or pennant (long and pointed)"""
    mats(S)
    A = Put(S, at, yaw)
    A(lathe([(.060, -.2), (.060, .06), (.044, .12), (.026, h), (.0001, h + .01)], 7), "bk_rail")
    A(sphere(.062, 8, 6), "bk_gold", (0, h + .04, 0))
    c, d = (10, 5) if kind == "flag" else (12, 3)
    hh = w * .62 if kind == "flag" else w * .30
    u, v = np.meshgrid(np.linspace(0, 1, c), np.linspace(0, 1, d), indexing="ij")
    e = 1 - (.0 if kind == "flag" else .88) * u
    X = np.stack([.03 + u * w, h - .10 - hh * (.5 + (v - .5) * e) - .10 * w * u * u, .10 * w * np.sin(u * 6.5 + v) * u], 2)
    m = sheet(X)
    m.uv = np.stack([v.ravel(), u.ravel()], 1)
    A(m, "bk_flag_" + color)


def bunting(S, a, b, drop=.6, n=None, seed=1):
    """a cord with solid little pennants in many colours"""
    mats(S)
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    n = n or max(4, int(L / .42))
    q = kit.sag(a, b, drop, 18)
    S.add(tube(q, .010, 4), "bk_rope", shadow=False)
    t = (np.arange(n) + .5) / n
    p = a + (b - a) * t[:, None]
    p[:, 1] -= 4 * t * (1 - t) * drop
    m = sheet(np.array([[(-.13, 0, 0), (.13, 0, 0)], [(-.066, -.17, .022), (.066, -.17, .022)], [(-.004, -.33, .0), (.004, -.33, 0)]]))
    m.uv = np.array([[0, 0], [1, 0], [0, .5], [1, .5], [0, .8], [1, .8]], float)
    yaw = -math.degrees(math.atan2(b[2] - a[2], b[0] - a[0]))
    c = np.arange(n) % 5
    for k, col in enumerate(("red", "white", "blue", "yellow", "green")):
        if (c == k).any():
            S.scatter(m, "bk_flag_" + col, p[c == k], rot=np.tile([0, yaw, 0], ((c == k).sum(), 1)), shadow=False)


def advert(S, at, text, yaw=0.0, w=4.2, h=1.05, foot=.75, mat="bk_red", ink="bk_num", back=True, node=None):
    """thick painted board on two timber legs with a moulded frame and raised solid letters, facing +z"""
    mats(S)
    A = Put(S, at, yaw)
    A(box(w, h, .07, .012, False), mat, (0, foot + h / 2, 0))
    for y in (foot - .04, foot + h + .04):
        A(box(w + .20, .10, .12, .02, False), "bk_cream", (0, y, 0))
    for x in (-w / 2 - .05, w / 2 + .05):
        A(box(.10, h + .12, .12, .02, False), "bk_cream", (x, foot + h / 2, 0))
    k = N._glyph(text, None)[2]
    lh = min(h * .60, (w - .30) / k)
    m = letters(text, lh, .035, step=lh / 7)
    A(m, ink, (0, foot + h / 2, .068))
    if back:
        A(m, ink, (0, foot + h / 2, -.068), (0, 180, 0))
    for x in (-w * .36, w * .36):
        A(box(.13, foot + h + .10, .10, .015), "bk_wood_old", (x, -.05, -.10))
        A(beam((x, foot + h * .6, -.12), (x, -.05, -.95), .09), "bk_wood_old")
        A(box(.22, .16, .22, .03), "bk_wood_old", (x, -.06, -.98))


def _rail(S, pts, h=1.02, step=2.0, mat="bk_rail", bars=(1.0, .55), r_=.026):
    """iron railing along points (x, y, z)"""
    pts = np.asarray(pts, float)
    for b in bars:
        S.add(tube(pts + [0, h * b, 0], r_, 6), mat)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    q = np.arange(0, L[-1], step)
    at = np.stack([np.interp(q, L, pts[:, k]) for k in range(3)], 1)
    S.scatter(lathe([(.036, -.15), (.036, h - .01), (.0001, h + .075)], 6), mat, at)


def _white_fence(S, pts, h=1.0, step=1.8):
    """white post and rail fence along points (x, z) on the grass inside"""
    p = np.asarray(pts, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.linspace(0, L[-1], max(2, int(L[-1] / step)) + 1)
    at = np.stack([np.interp(q, L, p[:, 0]), 0 * q, np.interp(q, L, p[:, 1])], 1)
    d = np.gradient(at, axis=0)
    yaw = -np.degrees(np.arctan2(d[:, 2], d[:, 0]))
    S.scatter(box(.09, h + .1, .09, .015) + lathe([(.062, h + .1), (.0001, h + .17)], 4).move(rot=(0, 45, 0)), "bk_fence", at - [0, .05, 0], rot=np.stack([0 * yaw, yaw, 0 * yaw], 1))
    for y in (h * .90, h * .50):
        for a, b in zip(at[:-1], at[1:]):
            S.add(beam(a + [0, y, 0], b + [0, y, 0], .035, .085, .006), "bk_fence")


# ---------------------------------------------------------------- the lap board
def _board_at():
    a = (S_BOARD - S_TOP) / R0
    q = R_IN - 3.4
    return (q * math.sin(a), 0.0, -q * math.cos(a)), -math.degrees(a)


FACE = .56                                                         # height of one face of a number wheel
RAD = FACE / 2 / math.tan(math.radians(18))


def _drum(w=.50):
    """one number wheel: ten flat faces with raised figures 0 to 9, axle along x through 0. Face k comes to the front (+z) when the wheel is turned by 36 k degrees about x. Returns [(mesh, material)]"""
    out = []
    a = np.radians(np.arange(11) * 36 + 18)
    R_ = FACE / 2 / math.sin(math.radians(18))
    V = np.array([[(x, math.sin(q) * R_, math.cos(q) * R_) for q in a] for x in (-w / 2, w / 2)])
    m = sheet(V).flat()
    out.append((m.outward((0, 0, 0)), "bk_black"))
    for s in (-1, 1):                                               # spoked side rings
        ring = FG.holed(np.c_[np.sin(a[:10]), np.cos(a[:10])] * R_, [np.array([(math.sin(b + t) * q, math.cos(b + t) * q) for b, q in ((-.24, RAD * .84), (0, RAD * .86), (.24, RAD * .84), (.17, RAD * .30), (-.17, RAD * .30))]) for t in np.arange(5) * 2 * PI / 5], .03)
        out.append((ring.move(rot=(0, 90, 0)).move((s * (w / 2 + .015), 0, 0)), "bk_wood"))
        out.append((cyl(.095, .05, seg=14).move((s * (w / 2 + .03) - .025, 0, 0), (0, 0, -90)), "bk_iron"))
    out.append((many(box(w + .012, .016, .020, .003, False), [((0, math.sin(q) * (R_ - .002), math.cos(q) * (R_ - .002)), (-math.degrees(q), 0, 0), 1) for q in a[:10]]), "bk_gold"))
    for k in range(10):
        f = letters(str(k), .405, .026, step=.405 / 14).move((0, 0, RAD + .026))
        out.append((f.move(rot=(-36 * k, 0, 0)), "bk_num"))
    return out


def lapboard(S, at, yaw=0.0, node="lapboard", start=(0, 9, 7)):
    """the speed board at the finishing line, front to +z: thick timber frame on legs, three real number wheels behind their windows, raised letters MPH, a brass bell on top.
    Parts: lap0 (hundreds), lap1 (tens), lap2 (ones): rot x = 36 degrees a figure, digit(k), growing numbers roll down from above; bell: rot z about its pin, +-28; bell_rope is an empty name. Returns points in the place's metres"""
    mats(S)
    A = Put(S, at, yaw, node)
    H0, W0, CY = 1.62, 2.72, 3.02                                    # foot of the panel, its width, middle of the windows
    top = 3.72
    xs = (-.72, 0.0, .72)
    outer = [(-W0 / 2, H0), (W0 / 2, H0), (W0 / 2, top), (-W0 / 2, top)]
    A(FG.holed(outer, [[(x - .265, CY - .29), (x + .265, CY - .29), (x + .265, CY + .29), (x - .265, CY + .29)] for x in xs], .07), "bk_pl_dkgreen")
    for x in xs:                                                    # window frames
        for s in (-1, 1):
            A(box(.07, .72, .11, .018, False), "bk_cream", (x + s * .300, CY, .055))
            A(box(.67, .07, .13, .018, False), "bk_cream", (x, CY + s * .325, .062))
        A(box(.70, .035, .20, .010, False), "bk_cream", (x, CY - .372, .085))
        for sx in (-1, 1):
            for sy in (-1, 1):
                A(N.nut(.014, .008), "bk_brass", (x + sx * .300, CY + sy * .325, .126))
    for y in (H0 - .06, top + .06):                                  # outer frame
        A(box(W0 + .34, .17, .20, .03, False), "bk_red", (0, y, .01))
    for x in (-W0 / 2 - .085, W0 / 2 + .085):
        A(box(.17, top - H0 + .06, .20, .03, False), "bk_red", (x, (H0 + top) / 2, .01))
        for y in (H0 - .06, top + .06):
            A(slab(rpoly([(-.14, -.14), (.14, -.14), (.14, .14), (-.14, .14)], .03, 3), .03, .006), "bk_iron", (x, y, .118))
            for q in ((-.09, -.09), (.09, -.09), (.09, .09), (-.09, .09)):
                A(N.nut(.017, .012), "bk_steel_dk", (x + q[0], y + q[1], .132))
    m = letters("MPH", .40, .05, step=.40 / 14, wide=1.12)
    A(m, "bk_num", (0, 2.16, .085))
    for sx in (-1, 1):                                               # a small star and a line on both sides of the word
        A(slab([(math.cos(q) * (.085 if i % 2 == 0 else .038), math.sin(q) * (.085 if i % 2 == 0 else .038)) for i, q in enumerate(np.arange(10) * PI / 5 + PI / 2)], .04, .006, fan=True), "bk_gold", (sx * 1.02, 2.16, .055))
    # legs, feet, braces, cross beams
    zb = -RAD * 2 - .16
    for x in (-1.30, 1.30):
        for z in (-.16, zb):
            A(box(.20, top + .10, .20, .025), "bk_wood_old", (x, -.05, z))
            A(box(.42, .20, .42, .04), "bk_kerb", (x, -.10, z))
        A(beam((x, .45, -.16), (x, 2.0, zb), .12), "bk_wood_old")
        A(beam((x, .45, zb), (x, 2.0, -.16), .12), "bk_wood_old")
        A(box(.16, .18, abs(zb) + .3, .02, False), "bk_wood_old", (x, CY - .02, zb / 2 - .08))
        A(box(.16, .16, abs(zb) + .3, .02, False), "bk_wood_old", (x, .42, zb / 2 - .08))
    for z in (-.18, zb):
        A(beam((-1.3, .42, z), (1.3, .42, z), .14), "bk_wood_old")
        A(beam((-1.3, .50, z - .06), (1.3, 1.50, z - .06), .09), "bk_wood_old")
        A(beam((1.3, .50, z + .06), (-1.3, 1.50, z + .06), .09), "bk_wood_old")
    A(box(2.8, .14, .16, .02, False), "bk_wood_old", (0, 1.60, zb))
    A(box(2.8, .14, .16, .02, False), "bk_wood_old", (0, top - .05, zb))
    zc = -.045 - .026 - RAD
    A(cyl(.045, 3.05, seg=12), "bk_iron", (-1.525, CY, zc), (0, 0, -90))
    for x in (-1.10, -.36, .36, 1.10):                                # bearings between the wheels
        A(box(.05, .16, .30, .01, False), "bk_iron", (x, CY, zc))
        A(beam((x, CY, zc), (x, 1.66, zb + .1), .06), "bk_wood_old")
    for x in (-1.43, 1.43):                                           # side cheeks of boards, open below
        A(box(.045, 1.62, abs(zb) - .06, .01, False), "bk_pl_green", (x + (.03 if x > 0 else -.03), 2.92, zb / 2 - .05))
    # crank with a toothed wheel outside on the right
    A(N.sprocket(.20, 22, .035, 5, .34).move(rot=(0, 90, 0)), "bk_brass", (1.545, CY, zc))
    A(cyl(.05, .10, seg=12), "bk_iron", (1.50, CY, zc), (0, 0, -90))
    A(N.sprocket(.085, 10, .035, 0).move(rot=(0, 90, 0)), "bk_iron", (1.545, CY - .29, zc))
    A(tube([(1.50, CY - .29, zc), (1.64, CY - .29, zc)], .022, 9), "bk_iron")
    A(tube([(1.63, CY - .29, zc), (1.63, CY - .56, zc + .05)], .020, 8), "bk_iron")
    A(tube([(1.62, CY - .56, zc + .05), (1.80, CY - .56, zc + .05)], .032, 10), "bk_wood")
    # little roof
    for s in (-1, 1):
        A(box(W0 + .70, .05, abs(zb) * .58 + .36, .012, False), "bk_iron_red", (0, top + .40, zb / 2 + s * (abs(zb) * .27 + .12)), (s * 14, 0, 0))
    A(cyl(.07, W0 + .74, seg=10), "bk_red", (-(W0 + .74) / 2, top + .535, zb / 2), (0, 0, -90))
    for x in (-1.30, 1.30):
        A(slab([(-abs(zb) / 2 - .10, 0), (abs(zb) / 2 + .10, 0), (0, .36)], .06, .008).move(rot=(0, 90, 0)), "bk_cream", (x, top + .13, zb / 2))
    # bell frame on the front of the roof
    by, bz = top + 1.42, .02
    for s in (-1, 1):
        A(beam((s * .60, top + .12, bz), (s * .49, by + .06, bz), .11), "bk_red")
        A(beam((s * .58, top + .20, bz - .06), (s * .54, top + .42, zb * .36), .08), "bk_red")
    A(box(1.28, .13, .15, .025, False), "bk_red", (0, by + .09, bz))
    A(slab([(-.76, 0), (.76, 0), (0, .28)], .30, .02), "bk_dkgreen", (0, by + .155, bz))
    A(sphere(.055, 10, 8), "bk_gold", (0, by + .47, bz))
    S.node("bell", (0, by, bz), (0, 0, 0), parent=node)
    B = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0): S.add(m, mat, at, rot, node="bell")
    B(lathe([(.0001, -.055), (.050, -.060), (.085, -.082), (.108, -.120), (.120, -.180), (.132, -.260), (.155, -.320), (.196, -.368), (.214, -.392), (.214, -.408), (.200, -.412)][::-1], 30).outward((0, -.2, 0)), "bk_brass")
    m = lathe([(.196, -.408), (.180, -.368), (.140, -.316), (.118, -.255), (.105, -.170), (.0001, -.110)], 26)
    B(W.facing(m, (0, -2, 0)), "bk_brass_in")
    for y, q in ((-.290, .147), (-.150, .1165)):
        B(W.torus(q, .0055, 28, 6), "bk_brass", (0, y, 0), (90, 0, 0))
    B(slab(disc(.046, 16), .050, .006), "bk_iron")                     # the eye it hangs by, round the pin
    B(box(.046, .062, .046, .008), "bk_iron", (0, -.088, 0))
    for s in (-1, 1):
        B(W.torus(.030, .010, 14, 6), "bk_brass", (s * .040, -.066, 0))
    B(tube([(0, -.10, 0), (0, -.36, 0)], .010, 7), "bk_iron")
    B(sphere(.042, 12, 8), "bk_iron", (0, -.385, 0))
    for s in (-1, 1):                                                  # two iron straps bolted to the beam carry the pin
        A(slab([(-.070, .185), (-.070, .085), (-.040, -.020), (-.018, -.044), (.018, -.044), (.040, -.020), (.070, .085), (.070, .185)], .018, .004), "bk_iron", (0, by, bz + s * .086))
        for x in (-.040, .040):
            A(N.nut(.016, .010), "bk_steel", (x, by + .150, bz + s * .095), (0, 0 if s > 0 else 180, 0))
        A(N.nut(.026, .014), "bk_brass", (0, by, bz + s * .095), (0, 0 if s > 0 else 180, 0))
    A(tube([(0, by, bz - .092), (0, by, bz + .092)], .018, 10), "bk_iron")
    S.node("bell_rope", (.265, by - .055, bz + .13), (0, 0, 0), parent=node)      # empty: a long rope cannot follow the quick bell. The name stays for the plans
    # the wheels
    D = _drum()
    for k, x in enumerate(xs):
        nm = "lap%d" % k
        S.node(nm, (x, CY, zc), (36.0 * start[k], 0, 0), parent=node)
        for m, mat in D:
            S.add(m, mat, node=nm)
    return dict(face=tuple(A.w((0, CY, .1))), bell=tuple(A.w((0, by - .3, bz))), rope=tuple(A.w((1.56 + .265, by - 3.4, bz + .19))), front=tuple(A.w((0, 0, 3.0))))


# ---------------------------------------------------------------- the bridge across the banking
def _members(L, n):
    """bars of one lattice side of a footbridge, L long, 1.5 high, along x from 0, in the plane z = 0"""
    s = L / n
    out = [beam((0, y, 0), (L, y, 0), .11, .13, 0) for y in (0, 1.42)]
    for k in range(n + 1):
        out.append(beam((k * s, 0, 0), (k * s, 1.42, 0), .07, .07, 0))
    for k in range(n):
        out.append(beam((k * s, .05, .03), ((k + 1) * s, 1.38, .03), .055, .055, 0))
        out.append(beam((k * s, 1.38, -.03), ((k + 1) * s, .05, -.03), .055, .055, 0))
        out.append(cyl(.075, .10, seg=6).move((0, -.05, 0)).move(rot=(90, 0, 0)).move(((k + .5) * s, .715, 0)))
    return N._join(out)


def _bridge(S, r):
    """steel footbridge over the whole banking, from a lattice tower on the grass inside to the hill"""
    p = S_BRIDGE - S_TOP
    Y, d0 = 12.3, -4.2
    o1 = float(np.interp(Y, height(p, WIDE + np.linspace(2.4, 38, 200)), np.linspace(2.4, 38, 200)))
    x0, z0 = xz(p, d0)
    x1, z1 = xz(p, WIDE + o1 + .6)
    L = float(math.hypot(x1 - x0, z1 - z0))
    yaw = -math.degrees(math.atan2(z1 - z0, x1 - x0))
    A = Put(S, (float(x0), Y, float(z0)), yaw)
    n = 18
    side = _members(L, n)
    for z in (-.95, .95):
        A(side, "bk_steel", (0, -.08, z))
    A(many(box(.17, .045, 1.84, 0, False), [((.10 + .20 * k, .10 + .004 * math.sin(k * 7), 0), (0, 0, 0), 1) for k in range(int(L / .20))]), "bk_wood_old")
    A(many(box(.09, .12, 2.0, 0, False), [((k * L / n, -.02, 0), (0, 0, 0), 1) for k in range(n + 1)]), "bk_steel")
    for z in (-.99, .99):
        A(tube([(0, 1.44, z), (L, 1.44, z)], .035, 7), "bk_rail")

    def tower(x, h, w=1.5):
        q = [(sx * w / 2, sz * .95) for sx in (-1, 1) for sz in (-1, 1)]
        for a, b in q:
            A(beam((x + a * 1.25, -h, b * 1.15), (x + a, 0, b), .14), "bk_steel")
            A(box(.42, .5, .42, .04), "bk_kerb", (x + a * 1.25, -h - .3, b * 1.15))
        m = max(2, int(h / 1.9))
        for k in range(m):
            y0, y1 = -h + h * k / m, -h + h * (k + 1) / m
            f0, f1 = 1 + .25 * (1 - k / m), 1 + .25 * (1 - (k + 1) / m)
            g0, g1 = 1 + .15 * (1 - k / m), 1 + .15 * (1 - (k + 1) / m)
            for s in (-1, 1):
                A(beam((x - w / 2 * f0, y0, s * .95 * g0), (x + w / 2 * f1, y1, s * .95 * g1), .06, .06, 0), "bk_steel")
                A(beam((x + w / 2 * f0, y0, s * .95 * g0), (x - w / 2 * f1, y1, s * .95 * g1), .06, .06, 0), "bk_steel")
                A(beam((x + s * w / 2 * f0, y0, -.95 * g0), (x + s * w / 2 * f1, y1, .95 * g1), .06, .06, 0), "bk_steel")
                A(beam((x - w / 2 * f1, y1, s * .95 * g1), (x + w / 2 * f1, y1, s * .95 * g1), .08, .08, 0), "bk_steel")
                A(beam((x + s * w / 2 * f1, y1, -.95 * g1), (x + s * w / 2 * f1, y1, .95 * g1), .08, .08, 0), "bk_steel")
    tower(.9, Y)
    xr = WIDE - d0 + 1.35
    tower(xr, Y - float(height(p, WIDE + 1.35)))
    # stairs down to the grass inside: two flights beside the tower
    n1 = 32
    run, rise = .27, Y / (2 * n1)
    for f in range(2):
        for k in range(n1):
            y = -rise * (k + 1 + f * n1)
            z = 1.6 + run * k if f == 0 else 1.6 + run * (n1 - 1 - k)
            xx = .55 if f == 0 else -.75
            A(box(1.05, .045, run + .03, 0, False), "bk_wood_old", (xx, y + .1, z))
        za, zb = (1.5, 1.6 + run * n1) if f == 0 else (1.6 + run * n1, 1.5)
        ya, yb = -rise * f * n1, -rise * (f + 1) * n1
        for sx in (-.55, .55):
            xx = (.55 if f == 0 else -.75) + sx
            A(beam((xx, ya, za), (xx, yb, zb), .06, .24, .006), "bk_steel")
            A(tube([(xx, ya + 1.0, za), (xx, yb + 1.0, zb)], .026, 6), "bk_rail")
            for q in np.linspace(.04, .96, 7):
                A(tube([(xx, ya + (yb - ya) * q, za + (zb - za) * q), (xx, ya + (yb - ya) * q + 1.0, za + (zb - za) * q)], .018, 5), "bk_rail")
    zl = 1.6 + run * n1 + .55
    A(box(2.5, .10, 1.2, .01, False), "bk_wood_old", (-.10, -Y / 2, zl))
    for sx in (-1.2, 1.0):
        for dz in (-.45, .45):
            A(beam((sx, -Y, zl + dz), (sx, -Y / 2, zl + dz), .12), "bk_steel")
    A(tube([(-1.3, -Y / 2 + 1.0, zl - .5), (-1.3, -Y / 2 + 1.0, zl + .55), (1.1, -Y / 2 + 1.0, zl + .55), (1.1, -Y / 2 + 1.0, zl - .5)], .026, 6), "bk_rail")
    # words on both sides: raised letters on a thick board that hangs on the lattice
    for s, text in ((1, "MOTOR OIL"), (-1, "FINE TYRES")):
        A(box(9.4, 1.30, .08, .015, False), "bk_red" if s > 0 else "bk_blue", (15.5, .66, s * 1.10))
        for y in (.02, 1.30):
            A(box(9.6, .10, .13, .02, False), "bk_cream", (15.5, y, s * 1.10))
        for x in (-4.75, 4.75):
            A(box(.10, 1.38, .13, .02, False), "bk_cream", (15.5 + x, .66, s * 1.10))
        A(letters(text, .84, .05, step=.10, wide=1.1), "bk_num", (15.5, .66, s * 1.20), (0, 0 if s > 0 else 180, 0))
    for k, (x, c) in enumerate(((.9, "red"), (10.2, "white"), (21, "blue"), (xr, "yellow"), (L - .6, "red"))):
        pole_flag(S, tuple(A.w((x, 1.40, .95))), 3.0, c, 30 + 12 * k, 1.5)
    q = np.array([A.w((x, .12, z)) for x in (4.2, 5.1, 7.4, 8.2, 9.0, 21.5, 22.3, 24.0, 25.2, 26.0, 28.4, 29.3) for z in (.45,)])
    crowd(S, q, yaw + 0, 23)
    FREE.append((float(x0), float(z0), 1.8))
    return dict(yaw=yaw, L=L)


# ---------------------------------------------------------------- the members' stand
def _stand(S, r):
    """wooden stand with nine rows of seats full of people, a boarded roof on posts, a striped edge and flags"""
    p = S_STAND - S_TOP
    a = p / R0
    q = R_IN + WIDE + 15.0
    y0 = float(height(p, WIDE + 15.0)) + .75
    A = Put(S, (q * math.sin(a), y0, -q * math.cos(a)), -math.degrees(a))
    Wd, n, run, rise = 25.0, 9, .82, .46
    back, topy = -run * n, rise * n
    g = lambda x, z: float(bk_land(*A.w((x, 0, z))[[0, 2]])) - y0
    for k in range(n):
        z = -run * k
        A(box(Wd, .06, run + .02, .008, False), "bk_pl_wood_old", (0, rise * k, z - run / 2))
        A(box(Wd, rise - .06, .05, .006, False), "bk_pl_wood", (0, rise * k - rise / 2, z))
        A(box(Wd - .4, .055, .30, .012, False), "bk_green", (0, rise * k + .43, z - run * .62))
        A(many(box(.07, .40, .24, 0), [((x, rise * k + .03, z - run * .62), (0, 0, 0), 1) for x in np.linspace(-Wd / 2 + .4, Wd / 2 - .4, 11)]), "bk_wood_old")
    xs = np.linspace(-Wd / 2, Wd / 2, 9)
    rf = lambda z: topy + 2.75 - .10 * (z - back)                    # roof falls to the front
    for x in xs:
        for z in (.10, back * .5, back - .05):
            yb = g(x, z) - .3
            yt = rf(z) - .05
            A(box(.17, yt - yb, .17, .02), "bk_cream" if z > back * .4 else "bk_wood_old", (x, yb, z))
        A(beam((x, rf(.1) - .85, .10), (x, rf(1.3) - .08, 1.25), .10), "bk_cream")
        A(beam((x, rf(.1) - .75, .10), (x, rf(-1.2) - .08, -1.0), .10), "bk_cream")
    for x0, x1 in zip(xs[:-1], xs[1:]):                               # arched braces between the front posts
        for s, xx in ((1, x0), (-1, x1)):
            A(beam((xx, rf(.1) - .75, .10), (xx + s * .75, rf(.1) - .12, .10), .08), "bk_cream")
    A(beam((-Wd / 2 - .1, rf(.1) - .10, .10), (Wd / 2 + .1, rf(.1) - .10, .10), .16, .20), "bk_cream")
    A(beam((-Wd / 2, .95, .16), (Wd / 2, .95, .16), .07, .10), "bk_cream")
    A(many(box(.05, .90, .05, 0), [((x, .02, .16), (0, 0, 0), 1) for x in np.arange(-Wd / 2, Wd / 2 + .01, .42)]), "bk_cream")
    A(box(Wd + .1, 1.0, .07, .01, False), "bk_pl_green", (0, -.46, .10))
    m = kit.box(Wd, rf(back) - topy + .5, .06, .01, False)
    A(m, "bk_pl_wood", (0, (topy + rf(back)) / 2 - .2, back - .08))
    for sx in (-1, 1):                                                # side walls: boards that follow the steps, with an open window
        zf, zb = 0.0, back
        poly = [(-zf - .05, -.5), (-zb, topy - 1.1), (-zb, rf(zb)), (-zb * .55, rf(zb * .55)), (-zb * .55, topy * .55 + 1.05), (-zf - .05, 1.0)]
        A(slab(poly, .06, .008, fan=False).move(rot=(0, 90, 0)), "bk_pl_wood", (sx * (Wd / 2 + .06), 0, 0))
    # roof: boards, iron sheets, a ridge, scalloped cloth edge
    zf, zb = 1.45, back - .55
    ang = math.degrees(math.atan2(rf(zb) - rf(zf), zf - zb))
    Lr = math.hypot(rf(zb) - rf(zf), zf - zb)
    mid = (0, (rf(zb) + rf(zf)) / 2, (zf + zb) / 2)
    A(box(Wd + 1.2, .06, Lr, .01, False), "bk_pl_wood", mid, (ang, 0, 0))
    A(box(Wd + 1.35, .05, Lr + .1, .01, False).move((0, .062, 0)), "bk_iron_r", mid, (ang, 0, 0))
    u = np.linspace(-Wd / 2 - .62, Wd / 2 + .62, 211)
    low = .34 + .16 * np.abs(np.sin((u + Wd / 2) * PI / 1.02))
    V = np.array([[(x, rf(zf) - h * t, zf + .03) for t in (0, .5, 1)] for x, h in zip(u, low)])
    m = sheet(V)
    m.uv = np.stack([np.repeat(u / 4.08, 3), np.tile([0, .5, 1], len(u))], 1)
    A(m, "bk_canvas_rw")
    # gable with a clock in the middle of the roof edge
    A(slab([(-2.1, 0), (2.1, 0), (2.1, .35), (0, 1.35), (-2.1, .35)], .16, .02), "bk_cream", (0, rf(zf) + .05, zf - .10))
    for s in (-1, 1):
        A(beam((s * 2.25, rf(zf) + .37, zf - .06), (0, rf(zf) + 1.47, zf - .06), .20, .10), "bk_red")
    _clock(A, (0, rf(zf) + .66, zf), .36)
    for x, c in ((-Wd / 2, "red"), (-Wd / 4, "white"), (0, "yellow"), (Wd / 4, "blue"), (Wd / 2, "red")):
        y = rf(zf) + (1.40 if x == 0 else .05)
        pole_flag(S, tuple(A.w((x, y, zf - .15))), 3.1, c, 24, 1.9)
    bunting(S, A.w((-Wd / 2, rf(.1) - .5, .30)), A.w((-Wd / 6, rf(.1) - .5, .30)), .45)
    bunting(S, A.w((-Wd / 6, rf(.1) - .5, .30)), A.w((Wd / 6, rf(.1) - .5, .30)), .45)
    bunting(S, A.w((Wd / 6, rf(.1) - .5, .30)), A.w((Wd / 2, rf(.1) - .5, .30)), .45)
    pts = []
    for k in range(n):
        x = np.arange(-Wd / 2 + .6, Wd / 2 - .4, .88)
        x = x + r.normal(0, .09, len(x))
        x = x[r.random(len(x)) < .86]
        pts += [A.w((v, rise * k + .06, -run * k - run * .50)) for v in x]
    crowd(S, pts, A.yaw, 17)
    # stairs at both ends down the hill
    for sx in (-1, 1):
        A(beam((sx * (Wd / 2 + .5), .0, .3), (sx * (Wd / 2 + .5), g(sx * (Wd / 2 + .5), 3.4), 3.4), .10, .22), "bk_wood_old")


def _clock(A, at, R_=.5, yaw=0.0, hour=2.6):
    """a clock with raised marks and hands on something built with Put; faces +z before yaw"""
    q = lambda m: m.move(rot=(0, yaw, 0)).move(at)
    A(q(zlathe([(R_ * 1.10, 0), (R_ * 1.10, .05), (R_ * 1.02, .075), (R_, .045)], 28)), "bk_black")
    A(q(zlathe([(R_ * 1.01, .045), (.0001, .045)], 28)), "bk_clock")
    A(q(many(box(R_ * .05, R_ * .17, .012, 0, False), [((math.sin(k * PI / 6) * R_ * .84, math.cos(k * PI / 6) * R_ * .84, .050), (0, 0, -30 * k), 1) for k in range(12)])), "bk_ink")
    for L, w, a in ((.52, .075, hour * 30), (.80, .050, (hour % 1) * 360)):
        A(q(slab(rpoly([(-w * R_, -.10 * R_), (w * R_, -.10 * R_), (w * R_ * .4, L * R_), (-w * R_ * .4, L * R_)], .003, 2), .012, .002).move((0, 0, .066), (0, 0, -a))), "bk_ink")


# ---------------------------------------------------------------- buildings and things inside the track
def _clubhouse(S, at, yaw=0.0):
    """low white clubhouse with a green clock tower"""
    A = Put(S, at, yaw)
    A(box(11, .35, 6.4, .03), "bk_kerb")
    A(box(10.4, 3.4, 5.8, .05), "bk_stucco", (0, .3, 0))
    A(box(11.2, .22, 6.6, .05), "bk_white", (0, 3.65, 0))
    for s in (-1, 1):
        A(box(11.4, .07, 3.75, .01, False), "bk_roof", (0, 4.42, s * 1.66), (s * 24, 0, 0))
        A(slab([(-3.3, 0), (3.3, 0), (0, 1.5)], .12, .01).move(rot=(0, 90, 0)), "bk_stucco", (s * 5.1, 3.85, 0))
    for x in (-4.1, -2.5, 2.5, 4.1):
        for s in (-1, 1):
            z = s * 2.92
            A(box(1.05, 1.45, .10, .02, False), "bk_white", (x, 1.95, z))
            A(box(.86, 1.26, .05, .005, False), "bk_glass", (x, 1.95, z + s * .045))
            A(box(.05, 1.26, .05, 0, False), "bk_white", (x, 1.95, z + s * .065))
            A(box(.86, .05, .05, 0, False), "bk_white", (x, 2.1, z + s * .065))
            A(box(1.25, .09, .22, .02, False), "bk_white", (x, 1.18, z + s * .08))
            A(box(.9, .20, .22, .03, False), "bk_wood_old", (x, 1.02, z + s * .16))
    for s in (-1, 1):                                                 # the two ends: windows, a round one in the gable
        for z in (-1.4, 1.4):
            A(box(.10, 1.45, 1.05, .02, False), "bk_white", (s * 5.22, 1.95, z))
            A(box(.05, 1.26, .86, .005, False), "bk_glass", (s * 5.265, 1.95, z))
            A(box(.05, 1.26, .05, 0, False), "bk_white", (s * 5.285, 1.95, z))
            A(box(.05, .05, .86, 0, False), "bk_white", (s * 5.285, 2.1, z))
            A(box(.22, .09, 1.25, .02, False), "bk_white", (s * 5.30, 1.18, z))
            A(box(.22, .20, .9, .03, False), "bk_wood_old", (s * 5.38, 1.02, z))
        A(cyl(.42, .06, seg=18).move((0, -.03, 0)).move(rot=(0, 0, 90)), "bk_white", (s * 5.17, 4.45, 0))
        A(cyl(.32, .06, seg=18).move((0, -.03, 0)).move(rot=(0, 0, 90)), "bk_glass", (s * 5.19, 4.45, 0))
    A(box(1.5, 2.3, .14, .02), "bk_white", (0, .32, 2.90))
    A(box(1.2, 2.1, .08, .01), "bk_dkgreen", (0, .32, 2.97))
    for x in (-1.0, 1.0):
        A(lathe([(.17, 0), (.17, .12), (.12, .2), (.105, 2.5), (.16, 2.62), (.16, 2.72)], 12), "bk_white", (x, .32, 4.0))
    A(slab([(-1.5, 0), (1.5, 0), (0, .62)], 1.4, .03), "bk_white", (0, 3.05, 3.5))
    A(box(2.8, .16, 1.5, .03), "bk_kerb", (0, .15, 3.7))
    # tower
    A(box(2.7, 5.4, 2.7, .05), "bk_stucco", (0, 3.4, 0))
    A(box(3.0, .20, 3.0, .05), "bk_white", (0, 6.0, 0))
    A(box(3.1, .22, 3.1, .06), "bk_white", (0, 8.75, 0))
    for k in range(4):
        q = k * 90
        _clock(A, (1.36 * math.sin(math.radians(q)), 7.35, 1.36 * math.cos(math.radians(q))), .82, q)
    A(lathe([(.0001, .02), (2.05, 0), (1.95, .10), (1.35, .75), (1.12, 1.05), (.62, 1.45), (.30, 1.75), (.12, 2.25), (.0001, 2.45)], 8, smooth=False).move(rot=(0, 22.5, 0)), "bk_roof", (0, 8.97, 0))
    A(sphere(.13, 10, 8), "bk_gold", (0, 11.45, 0))
    pole_flag(S, tuple(A.w((0, 11.3, 0))), 2.6, "blue", 30, 1.7)


def _shed(S, at, yaw=0.0, w=11.0, d=8.0, h=3.6, wall="bk_pl_green", roof="bk_iron_r"):
    """long workshop shed: boarded walls, two big open doors, corrugated roof"""
    A = Put(S, at, yaw)
    for s in (-1, 1):
        A(box(.09, h, d, .01), wall, (s * w / 2, 0, 0))
    A(box(w, h, .09, .01), wall, (0, 0, -d / 2))
    hole = lambda c: [(c - 1.75, .02), (c + 1.75, .02), (c + 1.75, 2.75), (c - 1.75, 2.75)]
    A(FG.holed([(-w / 2, 0), (w / 2, 0), (w / 2, h), (0, h + 1.25), (-w / 2, h)], [hole(-2.6), hole(2.6)], .09), wall, (0, 0, d / 2))
    A(slab([(-w / 2, 0), (w / 2, 0), (0, 1.25)], .08, .005), wall, (0, h, -d / 2))
    A(box(w - .1, .05, d - .1, 0), "bk_cinder", (0, .01, 0))
    A(box(w - .25, h - .2, .04, 0), "bk_shade", (0, .06, -d / 2 + .5))
    ang = math.degrees(math.atan2(1.25, w / 2))
    for s in (-1, 1):
        A(box(math.hypot(w / 2, 1.25) + .45, .07, d + .8, .01, False), roof, (s * (w / 4 + .10), h + .66, 0), (0, 0, -s * ang))
    A(cyl(.09, d + .85, seg=8), "bk_iron", (0, h + 1.36, -d / 2 - .42), (90, 0, 0))
    for c in (-2.6, 2.6):
        for s in (-1, 1):
            A(box(.14, 2.85, .16, .02), "bk_cream", (c + s * 1.82, 0, d / 2 + .03))
            m = box(1.70, 2.68, .07, .01).move((s * .85, .04, 0)).move(rot=(0, -s * 112 if s > 0 else 112, 0))
            A(m, "bk_pl_dkgreen", (c + s * 1.80, 0, d / 2 + .10))
        A(box(3.9, .16, .18, .02, False), "bk_cream", (c, 2.86, d / 2 + .03))
        A(cyl(.30, .88, seg=12), "bk_tin_red" if c > 0 else "bk_tin_green", (c - .9, .05, d / 2 - 1.6))
        A(box(1.8, .10, .7, .01), "bk_wood", (c + .4, .85, -d / 2 + 1.1))


def tent(S, at, yaw=0.0, r_=2.6, h=2.1, top=1.9, mat="rw", flag="red", n=20):
    """round striped tent with a scalloped edge, an open doorway to +z, a pole and a pennant"""
    mats(S)
    A = Put(S, at, yaw)
    m_ = "bk_canvas_" + mat
    k = n * 3
    a = np.linspace(0, 2 * PI, k + 1)
    s = np.linspace(0, 1, 9)
    rad = lambda t: r_ * 1.10 * (1 - t) + .05 * t
    V = np.array([[(math.sin(b) * rad(t) * (1 - .015 * math.cos(b * n)), h + top * (t ** 1.28) + .02 * math.cos(b * n) * (1 - t), math.cos(b) * rad(t) * (1 - .015 * math.cos(b * n))) for b in a] for t in s])
    m = sheet(V)
    m.uv = np.stack([np.tile(a / (2 * PI) * n / 4, len(s)), np.repeat(s * 2, k + 1)], 1)
    A(m, m_)
    low = .26 + .13 * np.abs(np.sin(a * n / 2))
    V = np.array([[(math.sin(b) * r_ * 1.105, h + .02 - t * q, math.cos(b) * r_ * 1.105) for b, q in zip(a, low)] for t in (0, 1)])
    m = sheet(V)
    m.uv = np.stack([np.tile(a / (2 * PI) * n / 4 + .125, 2), np.repeat([0., .3], k + 1)], 1)
    A(m, m_)
    b0 = math.radians(24)
    q = np.linspace(b0, 2 * PI - b0, k)
    V = np.array([[(math.sin(b) * r_ * (1 + .012 * math.cos(b * n)), t * h, math.cos(b) * r_ * (1 + .012 * math.cos(b * n))) for b in q] for t in (0, .5, 1)])
    m = sheet(V)
    m.uv = np.stack([np.tile(q / (2 * PI) * n / 4, 3), np.repeat([0., .5, 1.], k)], 1)
    A(m, m_)
    for sg in (-1, 1):                                                # flaps tied back
        V = np.array([[(sg * (math.sin(b0) * r_ - .10 - .34 * (1 - abs(t - .45) * 1.6) * u - .06 * math.sin(u * 8)), t * h, math.cos(b0) * r_ + .10 + .10 * math.sin(u * 9)) for u in np.linspace(0, 1, 7)] for t in np.linspace(0, 1, 7)])
        A(sheet(V), "bk_canvas")
    A(tube([(0, 0, 0), (0, h + top + .2, 0)], .05, 6), "bk_wood")
    A(sphere(.09, 8, 6), "bk_gold", (0, h + top + .05, 0))
    pole_flag(S, tuple(A.w((0, h + top, 0))), 1.3, flag, 28, 1.3, "pennant")
    for b in np.arange(8) * PI / 4 + PI / 8:
        A(tube([(math.sin(b) * r_ * 1.1, h, math.cos(b) * r_ * 1.1), (math.sin(b) * r_ * 1.62, .03, math.cos(b) * r_ * 1.62)], .012, 4), "bk_rope")
        A(tube([(math.sin(b) * r_ * 1.60, .20, math.cos(b) * r_ * 1.60), (math.sin(b) * r_ * 1.66, -.1, math.cos(b) * r_ * 1.66)], .030, 5), "bk_wood")
    FREE.append((A.at[0], A.at[2], r_ + .1))


def _hung(kind):
    """one hand tool as [(mesh, material)], hanging from (0, 0), about half a metre long, flat to the wall, facing +z"""
    def jaw(c, R, turn):                                               # round spanner head with an open mouth
        a = np.radians(np.linspace(36, 324, 13))
        q = np.vstack([np.c_[np.cos(a), np.sin(a)] * R, [[-.15 * R, -.59 * R], [-.15 * R, .59 * R]]])
        t = math.radians(turn)
        return q @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + c
    if kind == "spanner":
        return [(slab(hull2((0, -.07), .024, (0, -.42), .020, 5), .022, .005) + slab(jaw((0, -.47), .070, -72), .030, .005, False) + W.torus(.036, .015, 14, 6).move((0, -.036, 0)), "bk_chrome")]
    if kind == "hammer":
        return [(tube([(0, -.06, 0), (0, -.30, 0), (0, -.50, 0)], [.018, .021, .027], 8), "bk_cream"),
                (box(.13, .075, .070, .012).move((-.01, -.075, 0)) + cyl(.046, .055, seg=10).move((.05, -.038, 0), (0, 0, -90)) + slab([(-.07, -.075), (-.07, 0), (-.15, -.045), (-.15, -.060)], .060, .006), "bk_iron")]
    if kind == "saw":
        t = np.linspace(0, 1, 23)
        edge = np.c_[.105 - .070 * t + .012 * (np.arange(23) % 2), -.17 - .42 * t]
        grip = FG.holed(rpoly([(-.060, -.19), (.120, -.19), (.095, .01), (-.035, .01)], .03, 3), [rpoly([(-.015, -.135), (.070, -.135), (.058, -.045), (-.002, -.045)], .015, 3)], .036)
        return [(slab(np.vstack([edge, [[-.045, -.59], [-.045, -.17]]]), .010, .002, False), "bk_chrome"), (grip, "bk_tin_red")]
    if kind == "pincers":
        a = [(.066, -.47, .006), (.058, -.33, .006), (.014, -.18, .006), (-.050, -.105, .006), (-.034, -.035, .006), (-.004, -.012, .006)]
        b = [(-x, y, -z) for x, y, z in a]
        return [(tube(a, [.013, .014, .019, .018, .013, .009], 7) + tube(b, [.013, .014, .019, .018, .013, .009], 7) + N.nut(.018, .012).move((0, -.165, .020)), "bk_steel_dk"), (tube(a[:2], .021, 7) + tube(b[:2], .021, 7), "bk_tin_red")]
    if kind == "driver":
        return [(lathe([(.0001, 0), (.020, -.004), (.031, -.03), (.024, -.075), (.033, -.12), (.027, -.165), (.0001, -.168)][::-1], 9), "bk_tin_yel"), (tube([(0, -.16, 0), (0, -.43, 0)], .010, 6) + box(.030, .035, .009, .002).move((0, -.46, 0)), "bk_chrome")]
    if kind == "clamp":
        c = [(-.11, .0), (.12, .0), (.12, -.055), (-.055, -.055), (-.055, -.29), (.12, -.29), (.12, -.345), (-.11, -.345)]
        return [(slab(c, .042, .007, False), "bk_tin_green"), (tube([(.085, -.42, 0), (.085, -.17, 0)], .014, 7) + cyl(.026, .018, seg=8).move((.085, -.175, 0)) + tube([(.025, -.415, 0), (.145, -.415, 0)], .009, 6), "bk_chrome")]
    if kind == "chain":
        return [(W.torus(.105, .013, 18, 5).move((0, -.20, 0), (0, 0, 0), (.72, 1.75, 1)) + W.torus(.095, .013, 18, 5).move((.02, -.18, .02), (0, 0, 5), (.70, 1.70, 1)), "bk_steel_dk")]
    return [(N._join([W.torus(R, .017, 18, 6).move((x, -R - .012, z), (0, 0, a)) for R, x, z, a in ((.135, 0, 0, 0), (.128, .012, .024, 8), (.140, -.010, .016, -9))]), "bk_rope")]


def _toolwall(A, x, z, k):
    """a wooden tool board on the back wall at z: iron rail with hooks, on every hook another tool"""
    A(box(2.20, .74, .035, .008), "bk_board", (x, 1.14, z + .018))
    for y, h in ((1.86, .06), (1.10, .05)):
        A(box(2.28, h, .07, .012, False), "bk_green", (x, y, z + .035))
    A(tube([(x - 1.04, 1.775, z + .095), (x + 1.04, 1.775, z + .095)], .013, 6), "bk_steel_dk")
    for q in (-1.0, 0, 1.0):
        A(box(.045, .06, .09, .008, False), "bk_steel_dk", (x + q, 1.775, z + .055))
    row = ("spanner", "hammer", "saw", "pincers", "coil", "driver", "clamp", "chain")
    order = ((1, 0, 2, 5, 4), (3, 6, 0, 1, 7), (2, 5, 4, 3, 0), (6, 1, 5, 2, 7))[k % 4]
    for j, i in enumerate(order):
        q = x - .82 + .41 * j
        A(tube([(q, 1.788, z + .095), (q, 1.775, z + .118), (q, 1.735, z + .112), (q, 1.728, z + .088)], .007, 5), "bk_steel_dk")
        for m, mat in _hung(row[i]):
            A(m, mat, (q, 1.745, z + .095), (0, 0, (3, -2, 2, -4, 3)[(j + k) % 5]), 1.08)


def _bench(A, x, y, z, k):
    """real things on the bench top (height y, middle x, z), others in every bay, and something on the ground below"""
    def box_(q, t):                                                    # tool box with a handle
        A(box(.46, .19, .22, .014), "bk_tin_red", (x + q, y, z), (0, t, 0)), A(box(.48, .045, .24, .012), "bk_tin_red", (x + q, y + .185, z), (0, t, 0))
        A(tube([(-.11, .23, 0), (-.10, .30, 0), (.10, .30, 0), (.11, .23, 0)], .013, 6), "bk_iron", (x + q, y, z), (0, t, 0))
        A(box(.05, .06, .02, .005), "bk_brass", (x + q, y + .15, z + .12), (0, 0, 0))

    def vice(q):
        A(cyl(.075, .035, seg=12) + box(.11, .12, .15, .014).move((0, .03, -.02)), "bk_tin_green", (x + q, y, z + .10))
        A(box(.15, .065, .035, .006).move((0, .13, .030)) + box(.15, .065, .035, .006).move((0, .13, .085)) + box(.09, .06, .05, .008).move((0, .07, .085)) + tube([(0, .10, .08), (0, .10, .19)], .014, 7) + tube([(-.07, .085, .185), (.07, .115, .185)], .008, 6), "bk_chrome", (x + q, y, z + .10))

    def oiler(q, mat):
        A(lathe([(.0001, 0), (.078, 0), (.082, .02), (.070, .05), (.026, .15), (.017, .19), (.0001, .19)], 12), mat, (x + q, y, z + .04))
        A(tube([(0, .18, 0), (.02, .25, 0), (.09, .33, 0), (.15, .36, 0)], [.011, .009, .007, .005], 6), "bk_brass", (x + q, y, z + .04))

    def barrel(q):                                                     # a cylinder barrel with cooling fins and its piston
        pr = [(.0001, 0), (.060, 0), (.060, .03)] + [c for i in range(6) for c in ((.095, .035 + .035 * i), (.095, .047 + .035 * i), (.062, .049 + .035 * i), (.062, .067 + .035 * i))] + [(.066, .26), (.050, .26), (.0001, .20)]
        A(lathe(pr, 14, smooth=False), "bk_iron", (x + q, y, z + .02))
        A(lathe([(.0001, 0), (.046, 0), (.046, .075), (.040, .088), (.0001, .094)], 12), "bk_chrome", (x + q + .17, y, z + .10))

    def tins(q, a, b):
        for u, v, h, mat, R in ((0, 0, .16, a, .068), (.15, 0, .13, b, .060), (.02, .165, .11, b, .055)):
            A(cyl(R, h, seg=12), mat, (x + q + u, y + v, z)), A(cyl(R + .003, h * .42, seg=12, cap=False), "bk_cream", (x + q + u, y + v + h * .28, z)), A(cyl(R * .80, .010, seg=10), "bk_chrome", (x + q + u, y + v + h, z))

    def jar(q):
        A(cyl(.050, .13, seg=10), "bk_glass", (x + q, y, z + .05))
        for u, t, mat in ((-.02, 12, "bk_tin_red"), (.0, -4, "bk_cream"), (.02, -16, "bk_tin_yel")):
            A(tube([(0, .02, 0), (0, .21, 0)], .009, 5), "bk_wood", (x + q + u, y, z + .05), (0, 0, t)), A(box(.034, .065, .018, .006).move((0, .20, 0)), mat, (x + q + u, y, z + .05), (0, 0, t))

    def lamp(q):
        A(lathe([(.0001, 0), (.075, 0), (.078, .045), (.045, .062), (.0001, .062)], 12) + lathe([(.0001, .30), (.022, .30), (.052, .245), (.040, .215), (.0001, .215)][::-1], 12) + W.torus(.092, .006, 14, 5, 0, 180).move((0, .235, 0)) + tube([(-.075, .04, 0), (-.088, .24, 0)], .007, 5) + tube([(.075, .04, 0), (.088, .24, 0)], .007, 5), "bk_iron", (x + q, y, z))
        A(lathe([(.040, .062), (.058, .11), (.056, .17), (.040, .215)], 12), "bk_tin_yel", (x + q, y, z))

    def rag(q, mat):
        A(box(.24, .030, .17, .012), mat, (x + q, y, z + .10), (0, 18, 0)), A(box(.17, .026, .13, .010), mat, (x + q + .02, y + .028, z + .09), (0, -9, 0))

    def wheel(q):                                                      # a spare wheel leaning on the bench
        c = dict(at=(x + q, .335, z + .44), rot=(-13, 8, 0))
        A(W.torus(.285, .042, 22, 7), "bk_tyre", **c), A(W.torus(.245, .016, 22, 5) + zlathe([(.0001, -.05), (.040, -.045), (.040, .045), (.0001, .05)], 9), "bk_chrome", **c)
        A(N._join([tube([(.03, 0, .03 * (-1) ** i), (.24, 0, 0)], .0045, 3, caps=False).move(rot=(0, 0, 30 * i)) for i in range(12)]), "bk_chrome", **c)

    def crate(q, mat):
        for v in (.02, .13, .24):
            A(box(.52, .085, .34, .010), "bk_wood_old", (x + q, v, z + .12))
        A(box(.46, .05, .28, .012), mat, (x + q, .315, z + .12))
    k %= 4
    if k == 0:
        box_(-.72, 6), vice(-.18), oiler(.22, "bk_tin_green"), jar(.50), tins(.78, "bk_tin_yel", "bk_tin_red"), wheel(.35)
    elif k == 1:
        tins(-.98, "bk_tin_green", "bk_tin_yel"), barrel(-.46), rag(.08, "bk_canvas"), oiler(.42, "bk_tin_red"), lamp(.86), crate(-.45, "bk_tin_red")
    elif k == 2:
        lamp(-.92), jar(-.62), box_(-.12, -8), barrel(.42), vice(.90), wheel(-.45)
    else:
        oiler(-.94, "bk_brass"), tins(-.62, "bk_tin_red", "bk_tin_green"), vice(.02), rag(.42, "bk_flag_blue"), box_(.86, 5), crate(.40, "bk_straw")


def _bays(S, at, yaw=0.0, n=4, w=3.0, d=3.6):
    """the paddock's open bays: timber posts, iron roof with a striped edge, half-high partitions, benches with tools, number boards"""
    A = Put(S, at, yaw)
    L = n * w
    for k in range(n + 1):
        x = -L / 2 + k * w
        for z, h in ((d / 2, 2.55), (-d / 2, 2.15)):
            A(box(.13, h, .13, .018), "bk_white", (x, 0, z))
        A(box(.05, 1.15, d - .1, .008), "bk_pl_white", (x, .05, 0))
        A(beam((x, 2.0, d / 2), (x, 2.44, d / 2 - .45), .07), "bk_white")
    A(box(L, 2.17, .05, .008), "bk_pl_white", (0, .05, -d / 2))
    ang = math.degrees(math.atan2(.40, d))
    A(box(L + .5, .05, d + .9, .01, False), "bk_iron_red", (0, 2.44, .08), (-ang, 0, 0))
    A(beam((-L / 2 - .1, 2.50, d / 2), (L / 2 + .1, 2.50, d / 2), .12, .14), "bk_white")
    u = np.linspace(-L / 2 - .25, L / 2 + .25, 141)
    low = .26 + .12 * np.abs(np.sin(u * PI / .60))
    m = sheet(np.array([[(x, 2.62 - q * t, d / 2 + .53) for t in (0, .5, 1)] for x, q in zip(u, low)]))
    m.uv = np.stack([np.repeat(u / 2.4, 3), np.tile([0, .2, .4], len(u))], 1)
    A(m, "bk_canvas_gw")
    for k in range(n):
        x = -L / 2 + (k + .5) * w
        A(box(.52, .40, .05, .01, False), "bk_black", (x, 2.86, d / 2 + .10))
        A(letters(str(k + 4), .28, .02, step=.034), "bk_num", (x, 2.86, d / 2 + .145))
        A(box(w - .5, .07, .60, .01), "bk_wood", (x, .84, -d / 2 + .40))
        for sx in (-1, 1):
            A(box(.09, .84, .5, .01), "bk_wood_old", (x + sx * (w / 2 - .45), 0, -d / 2 + .40))
        _toolwall(A, x, -d / 2 + .025, k)
        _bench(A, x, .91, -d / 2 + .42, k)
    for k in range(-int(L / 6), int(L / 6) + 1, 2):
        FREE.append((*A.w((k * 3 + 1.0, 0, 0))[[0, 2]], 2.3))
    return A


def bale(S, at, yaw=0.0, tilt=0.0):
    """a hay bale with twine, .95 m long"""
    mats(S)
    S.add(box(.95, .46, .48, .045).move((0, tilt * 0, 0)), "bk_hay", at, (tilt, yaw, 0))
    for x in (-.24, .24):
        S.add(tube(np.c_[np.full(5, x), [0.0, .465, .465, -.0, .0], [.244, .244, -.244, -.244, .244]], .008, 4), "bk_rope", at, (tilt, yaw, 0))


def _bales(S, r):
    at, yaw = [], []
    P_ = PADDOCK
    for x, z, y, q in ((3.6, -23.2, 0, 12), (4.7, -23.0, 0, -6), (4.1, -23.1, .46, 5), (5.8, -22.6, 0, 74), (-9.6, -24.6, 0, 80), (-9.4, -25.8, 0, 96), (-9.5, -25.2, .46, 88)):
        at.append((x, y, z)), yaw.append(q)
    for s in list(np.arange(60, 90, 1.05)) + list(np.arange(103, 122, 1.05)):          # a low wall of bales along the inner edge
        x, z = xz(s - S_TOP, -1.5)
        at.append((float(x), 0, float(z))), yaw.append(-math.degrees((s - S_TOP) / R0) + r.normal(0, 3))
        if r.random() < .30:
            x, z = xz(s - S_TOP + .5, -1.5)
            at.append((float(x), .455, float(z))), yaw.append(-math.degrees((s - S_TOP) / R0) + r.normal(0, 6))
    at, rot = np.array(at), np.stack([np.zeros(len(yaw)), np.array(yaw), np.zeros(len(yaw))], 1)
    c = r.uniform(.86, 1.08, (len(at), 1)) * [[1, 1, 1]]
    S.scatter(box(.95, .46, .48, .045), "bk_hay", at, rot, color=c)
    S.scatter(many(tube(np.c_[np.full(5, 0), [0.0, .465, .465, -.0, .0], [.244, .244, -.244, -.244, .244]], .008, 4), [((x, 0, 0), (0, 0, 0), 1) for x in (-.24, .24)]), "bk_rope", at, rot, shadow=False)
    n = 900
    k = r.integers(0, len(at), n)
    p = at[k] * [1, 0, 1] + r.normal(0, .42, (n, 3)) * [1, 0, 1] + [0, .03, 0]
    S.scatter(sheet(np.array([[(-.10, 0, -.004), (.10, .01, -.004)], [(-.10, 0, .004), (.10, .01, .004)]])), "bk_straw", p, np.stack([r.normal(0, 12, n), r.uniform(0, 360, n), r.normal(0, 12, n)], 1), r.uniform(.6, 1.4, n), shadow=False)


# ---------------------------------------------------------------- parked cars of the time: cheap, for 15 m away and more
def _car_mesh(open_):
    """a period car 3.9 m long, nose to +x: [(mesh, material, painted?)]"""
    from snowkit import loft, sring
    out = []
    A = lambda m, mat, c=False: out.append((m, mat, c))
    bon = loft([sring(x, w, .52, y, 4, 11) for x, w, y in ((1.50, .30, 1.02), (1.44, .335, 1.06), (.95, .37, 1.09), (.42, .44, 1.13), (.36, .44, 1.13))]).outward((.9, .8, 0))
    A(bon, "bk_car", True)
    if open_:
        tub = loft([sring(x, w, .46, y, 4.5, 12) for x, w, y in ((.42, .46, 1.13), (.30, .57, 1.16), (-.20, .64, 1.06), (-.75, .65, 1.12), (-1.25, .60, 1.10), (-1.50, .48, .98))]).outward((-.5, .8, 0))
        A(tub, "bk_car", True)
        A(box(1.36, .06, 1.02, .03, False).move((-.50, 1.105, 0)), "bk_shade")
        for x in (-.32, -1.02):
            A(box(.20, .44, 1.0, .06, False).move((x - .15, 1.17, 0), (0, 0, 10)), "bk_seat")
            A(box(.42, .10, 1.0, .04, False).move((x + .10, 1.12, 0)), "bk_seat")
        for z in (-.52, .52):
            A(tube([(.22, 1.12, z), (.10, 1.58, z)], .018, 5), "bk_chrome")
        A(tube([(.10, 1.58, -.52), (.10, 1.58, .52)], .018, 5), "bk_chrome")
        A(W.torus(.19, .018, 16, 5).move((-.02, 1.22, -.26), (0, 90, 0)).move((0, 0, 0)), "bk_black")
        A(loft([sring(x, w, y0, y1, 3, 12) for x, w, y0, y1 in ((-1.22, .60, 1.10, 1.16), (-1.36, .62, 1.06, 1.27), (-1.60, .60, 1.04, 1.25), (-1.70, .54, 1.08, 1.16))]).outward((-1.45, 1.16, 0)), "bk_canvas")
    else:
        cab = loft([sring(x, w, .46, y, 5, 12) for x, w, y in ((.46, .47, 1.12), (.40, .58, 1.18), (.18, .63, 1.66), (.02, .64, 1.73), (-.85, .65, 1.75), (-1.28, .62, 1.70), (-1.50, .56, 1.45), (-1.62, .50, .95), (-1.63, .45, .6))]).outward((-.5, 1.0, 0))
        A(cab, "bk_car", True)
        for s in (-1, 1):
            for x0, x1 in ((-.28, .10), (-.86, -.36), (-1.26, -.95)):
                A(slab(rpoly([(x0, 1.20), (x1, 1.20), (x1 - .03, 1.60), (x0 + .02, 1.60)], .05, 2), .03, .006).move((0, 0, s * .648)), "bk_glass")
            A(box(.05, .60, .02, 0, False).move((-.32, .85, s * .655)), "bk_black")
        A(slab(rpoly([(-.50, 0), (.50, 0), (.47, .38), (-.47, .38)], .05, 2), .03, .006).move(rot=(0, 90, 0)).move((.315, 1.24, 0), (0, 0, 24)), "bk_glass")
        A(slab(rpoly([(-.32, 0), (.32, 0), (.30, .26), (-.30, .26)], .05, 2), .03, .006).move(rot=(0, 90, 0)).move((-1.475, 1.30, 0), (0, 0, -26)), "bk_glass")
    A(loft([sring(x, w, .44, y, 5, 11) for x, w, y in ((1.49, .33, 1.08), (1.56, .33, 1.08))]).outward((1.52, .8, 0)), "bk_chrome")
    A(slab(rpoly([(-.26, .54), (.26, .54), (.26, 1.00), (-.26, 1.00)], .08, 3), .02, .004).move(rot=(0, 90, 0)).move((1.565, 0, 0)), "bk_black")
    A(box(3.0, .12, .72, .02, False).move((0, .46, 0)), "bk_shade")
    ax = (1.10, -1.12)
    for s in (-1, 1):
        for x in ax:
            A(zlathe([(.20, -.05), (.31, -.065), (.345, -.03), (.345, .03), (.31, .065), (.20, .05)], 14).move((x, .345, s * .60)), "bk_tyre")
            A(zlathe([(.23, -.01), (.22, .045), (.10, .025), (.07, .075), (.0001, .08)] if s > 0 else [(.0001, -.08), (.07, -.075), (.10, -.025), (.22, -.045), (.23, .01)], 14).move((x, .345, s * .60)), "bk_car", True)
        for c, a0, a1 in ((ax[0], 28, 178), (ax[1], -4, 165)):
            t = np.radians(np.linspace(a0, a1, 10))
            q = np.c_[c + np.cos(t) * .43, .345 + np.sin(t) * .43]
            V = np.array([[(x, y - .02 * u * u, s * (.60 + .125 * u)) for u in (-1, 0, 1)] for x, y in q])
            m = sheet(V)
            m = W.facing(m, (c, 9, s * .6)) if False else (m if np.sum(m.n[:, 1]) > 0 else Mesh(m.v, m.i[:, ::-1]))
            A(m, "bk_black")
            A(Mesh(m.v - m.n * .015, m.i[:, ::-1], -m.n), "bk_black")
        A(box(1.52, .045, .26, .012, False).move((0, .335, s * .60)), "bk_black")
        A(xlathe([(.0001, -.13), (.09, -.08), (.115, .0), (.115, .03), (.09, .045), (.0001, .05)], 12).move((1.42, .98, s * .42)), "bk_chrome")
        A(tube([(1.40, .62, s * .42), (1.40, .92, s * .42)], .02, 5), "bk_black")
    for x in (1.78, -1.80):
        A(tube([(x - .08 * (1 if x > 0 else -1), .47, -.72), (x, .47, -.4), (x, .47, .4), (x - .08 * (1 if x > 0 else -1), .47, .72)], .032, 6), "bk_chrome")
        for s in (-1, 1):
            A(beam((x, .47, s * .3), (x * .8, .47, s * .3), .05, .05, 0), "bk_black")
    A(zlathe([(.0001, -.07), (.20, -.07), (.31, -.055), (.31, .055), (.20, .07), (.0001, .07)], 14).outward((0, 0, 0)).move((-1.78 if not open_ else -1.74, .92, 0), (0, 90, 0)), "bk_tyre")
    j = {}
    for m, mat, c in out:
        j.setdefault((mat, c), []).append(m)
    return [(N._join(v), k[0], k[1]) for k, v in j.items()]


CARC = ("#2f5f8a", "#8a2f2c", "#2f6b4a", "#d8c89a", "#3a3a44", "#b8862f", "#6a8f9a", "#7a3a5a", "#e8e0cc", "#4a6b3a")


def _cars(S, r):
    """rows of parked cars inside the track"""
    at, yaw = [], []
    for z, x0, x1, q in ((5.0, -8, 16, 96), (12.5, -9, 32, 84)):
        for x in np.arange(x0, x1, 2.55):
            if _dist(np.array([x]), np.array([z]), _RD[1])[0] > 3.6 and _dist(np.array([x]), np.array([z]), _RD[0])[0] > 3.6 and math.hypot(x - 25, z - 9) > 8.5 and r.random() < .92:
                at.append((x + r.normal(0, .12), 0, z + r.normal(0, .25))), yaw.append(q + r.normal(0, 3) + 180 * (r.random() < .15))
    for a in np.arange(-60, -44, 5.4):                                  # a few on the grass left of the paddock, side on
        q = 31.0
        at.append((q * math.sin(math.radians(a)), 0, -q * math.cos(math.radians(a)))), yaw.append(-a + 90 + r.normal(0, 5))
    at, yaw = np.array(at), np.array(yaw)
    o = r.random(len(at)) < .36
    c = np.array([_lin(CARC[int(k)]) for k in r.integers(0, len(CARC), len(at))])
    for f in (False, True):
        q = o == f
        for m, mat, col in _car_mesh(f):
            S.scatter(lean(m), mat, at[q], np.stack([0 * yaw, yaw, 0 * yaw], 1)[q], color=c[q] if col else None)
    for x, _, z in at:
        FREE.append((x, z, 1.0))
    return len(at)


def _water_cart(S, at, yaw=0.0):
    """the cart that wets the paddock: a round tank on four wooden wheels with a spray pipe, nose to +x"""
    A = Put(S, at, yaw)
    tank = [(.0001, -1.05), (.40, -1.05), (.52, -.98), (.55, -.80), (.565, -.40), (.565, .40), (.55, .80), (.52, .98), (.40, 1.05), (.0001, 1.05)]
    A(xlathe(tank, 26), "bk_tin_green", (0, 1.32, 0))
    for x in (-.78, 0, .78):
        A(W.torus(.566, .022, 28, 6), "bk_brass", (x, 1.32, 0), (0, 90, 0))
    A(cyl(.18, .16, seg=14), "bk_iron", (.1, 1.84, 0))
    A(cyl(.21, .04, seg=14), "bk_brass", (.1, 2.0, 0))
    m = letters("WATER", .30, .012, step=.036)
    for s in (-1, 1):
        A(m, "bk_num", (0, 1.34, s * .582), (0, 0 if s > 0 else 180, 0))
        A(beam((-1.25, .72, s * .36), (1.35, .72, s * .36), .10, .14), "bk_tin_red")
    for x in (-.75, .75):
        A(box(.14, .24, 1.0, .02, False), "bk_wood", (x, .82, 0))
    for x, q in ((.85, .40), (-.80, .48)):
        A(tube([(x, q, -.66), (x, q, .66)], .035, 8), "bk_iron")
        A(box(.12, .72 - q + .1, .12, 0), "bk_iron", (x, q, -.36))
        A(box(.12, .72 - q + .1, .12, 0), "bk_iron", (x, q, .36))
        for s in (-1, 1):
            w = [zlathe([(q - .06, -.04), (q, -.045), (q, .045), (q - .06, .04), (q - .06, -.04)], 26).outward((0, 0, 0))]
            A(zlathe([(q - .005, -.045), (q, -.045), (q, .045), (q - .005, .045)], 26), "bk_iron", (x, q, s * .66))
            rim = [zlathe([(q - .075, .04), (q - .002, .04)][::-1], 26), zlathe([(q - .002, -.04), (q - .075, -.04)][::-1], 26), zlathe([(q - .075, -.04), (q - .075, .04)][::-1], 26)]
            for m2 in rim:
                A(m2, "bk_tin_red", (x, q, s * .66))
            A(many(tube([(.05, 0, 0), (q - .06, 0, 0)], [.028, .020], 5), [((0, 0, 0), (0, 0, 36 * k), 1) for k in range(10)]), "bk_tin_red", (x, q, s * .66))
            A(zlathe([(.0001, -.10), (.055, -.10), (.075, -.05), (.075, .05), (.055, .10), (.0001, .10)], 12), "bk_iron", (x, q, s * .66))
    A(tube([(-1.05, 1.0, 0), (-1.25, .80, 0), (-1.28, .52, 0)], .035, 8), "bk_brass")
    A(tube([(-1.28, .52, -.62), (-1.28, .52, .62)], .030, 8), "bk_brass")
    A(box(.40, .06, .9, .015, False), "bk_wood", (1.20, 1.28, 0))
    A(beam((1.05, .8, 0), (1.05, 1.26, 0), .08), "bk_iron")
    A(beam((1.3, .66, 0), (3.0, .34, 0), .09, .08), "bk_wood")
    A(tube([(3.0, .34, -.34), (3.0, .34, .34)], .035, 7), "bk_wood")
    FREE.append((A.at[0], A.at[2], 1.2))


def _timebox(S, at, yaw=0.0):
    """the timekeepers' box beside the finishing line: a small boarded room on legs with a big window, a clock, a ladder and a flag, front to +z"""
    A = Put(S, at, yaw)
    for x in (-1.1, 1.1):
        for z in (-.9, .9):
            A(box(.17, 1.75, .17, .02), "bk_wood_old", (x, -.05, z))
        A(beam((x, .15, -.9), (x, 1.6, .9), .09), "bk_wood_old")
    for z in (-.9, .9):
        A(beam((-1.1, .15, z), (1.1, 1.6, z), .09), "bk_wood_old")
    A(box(2.8, .12, 2.5, .02), "bk_pl_wood_old", (0, 1.66, 0))
    A(box(2.5, .95, .08, .012), "bk_pl_cream", (0, 1.78, 1.04))
    A(box(2.5, 2.25, .08, .012), "bk_pl_cream", (0, 1.78, -1.04))
    for s in (-1, 1):
        A(FG.holed([(-1.04, 1.78), (1.04, 1.78), (1.04, 4.03), (-1.04, 4.03)], [[(-.6, 2.75), (.7, 2.75), (.7, 3.65), (-.6, 3.65)]], .08).move(rot=(0, 90, 0)), "bk_pl_cream", (s * 1.23, 0, 0))
        A(box(.12, 2.30, .12, .015), "bk_red", (s * 1.23, 1.76, 1.04))
    A(box(2.6, .14, .14, .02, False), "bk_red", (0, 2.76, 1.05))
    A(box(2.6, .14, .14, .02, False), "bk_red", (0, 3.94, 1.05))
    A(box(2.3, .06, .45, .01, False), "bk_wood", (0, 2.72, .80))
    A(box(2.2, 1.1, .03, 0, False), "bk_shade", (0, 3.35, -.92))
    A(cyl(.10, .16, seg=10), "bk_brass", (-.6, 2.75, .78))
    A(box(.42, .30, .26, .02), "bk_wood", (.35, 2.75, .74))
    for s in (-1, 1):
        A(box(3.2, .06, 1.62, .01, False), "bk_red", (0, 4.42, s * .70), (s * 24, 0, 0))
        A(slab([(-1.2, 0), (1.2, 0), (0, .56)], .06, .006).move(rot=(0, 90, 0)), "bk_cream", (s * 1.20, 4.02, 0))
    _clock(A, (0, 4.42, 1.38), .40)
    A(box(.12, .5, .5, .02, False), "bk_red", (0, 4.42, 1.20), (0, 90, 0))
    A(box(1.0, 1.0, .10, .02, False), "bk_red", (0, 4.42, 1.32))
    A(letters("TIME", .30, .03, step=.034), "bk_red", (0, 2.24, 1.11))
    for s in (-1, 1):
        A(beam((-1.55, -.05, s * .24 - .3), (-1.35, 1.75, s * .24 - .3), .07), "bk_wood")
    for k in range(6):
        A(tube([(-1.53 + .033 * k, .20 + k * .28, -.54), (-1.53 + .033 * k, .20 + k * .28, -.06)], .022, 6), "bk_wood")
    pole_flag(S, tuple(A.w((1.1, 4.3, -.4))), 2.8, "yellow", 24, 1.5)
    FREE.append((A.at[0], A.at[2], 1.5))


def _horn(S, at, yaw=0.0, h=4.6):
    """a loudspeaker mast: two big horns on a pole with stay wires"""
    A = Put(S, at, yaw)
    A(lathe([(.075, -.2), (.075, .1), (.055, .2), (.045, h), (.0001, h + .02)], 8), "bk_wood_old")
    for k, (a, y) in enumerate(((35, h - .25), (-120, h - .75))):
        q = [(.030, .0), (.034, .16), (.060, .34), (.120, .54), (.235, .72), (.245, .735)]
        m = zlathe(q, 18)
        A(m if m.n[:, 2].mean() < 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "bk_tin_green", (0, y, 0), (-6, a, 0))
        q = [(.226, .722), (.112, .53), (.052, .34), (.026, .16)]
        A(W.facing(zlathe(q, 18), (0, 0, 9)), "bk_cream", (0, y, 0), (-6, a, 0))
        A(cyl(.055, .14, seg=10), "bk_iron", (0, y - .07, 0))
    for b in (20, 140, 260):
        c = math.radians(b)
        A(tube([(0, h * .8, 0), (math.cos(c) * 1.5, .02, math.sin(c) * 1.5)], .008, 4), "bk_iron")
        A(box(.06, .3, .06, .01), "bk_wood", (math.cos(c) * 1.5, -.16, math.sin(c) * 1.5))
    FREE.append((A.at[0], A.at[2], .2))


def _picnic(S, at, yaw, mat, r):
    """a blanket with a basket, plates, a flask and a hat"""
    A = Put(S, at, yaw)
    x, z = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-.75, .75, 7))
    m = G._up(sheet(np.stack([x + .03 * np.sin(z * 9), .045 + .018 * np.sin(x * 5 + z * 7), z + .03 * np.sin(x * 8)], 2)))
    m.uv = np.stack([x.ravel() * .5, z.ravel() * .5], 1)
    A(m, mat)
    A(box(.52, .26, .34, .03), "bk_hay", (-.45, .05, -.2), (0, 14, 0))
    A(box(.54, .04, .36, .012, False), "bk_wood", (-.45, .33, -.2), (0, 14, 0))
    A(tube([(-.45 + .2 * math.cos(a), .34 + .20 * math.sin(a), -.2 - .05 * math.cos(a)) for a in np.linspace(0, PI, 9)], .013, 6), "bk_wood")
    for x, z in ((.1, .15), (.45, -.1), (.3, .42)):
        A(lathe([(.0001, .012), (.07, .012), (.115, .026), (.115, .032), (.07, .020), (.0001, .020)], 14), "bk_num", (x, .055, z))
    A(cyl(.05, .24, seg=12), "bk_tin_red", (.72, .05, .30))
    A(lathe([(.05, .24), (.035, .27), (.035, .33), (.0001, .335)], 12), "bk_chrome", (.72, .05, .30))
    A(lathe([(.190, 0), (.190, .014), (.100, .018), (.100, .095), (.0001, .10)], 16), "bk_straw", (-.05, .06, -.42))
    FREE.append((A.at[0], A.at[2], .95))


def _icecream(S, at, yaw=0.0):
    """a three-wheeled ice-cream cart with a striped roof"""
    A = Put(S, at, yaw)
    A(box(1.15, .62, .72, .05), "bk_num", (0, .52, 0))
    A(box(1.19, .07, .76, .02, False), "bk_blue", (0, .55, 0))
    A(box(1.19, .06, .78, .02, False), "bk_tin_red", (0, 1.14, 0))
    for x in (-.28, .28):
        A(lathe([(.16, 0), (.16, .03), (.10, .07), (.03, .09), (.03, .12), (.0001, .13)], 14), "bk_chrome", (x, 1.17, 0))
    m = letters("ICES", .30, .02, step=.034)
    for s in (-1, 1):
        A(m, "bk_tin_red", (0, .86, s * .385), (0, 0 if s > 0 else 180, 0))
        A(many(tube([(.04, 0, 0), (.27, 0, 0)], .011, 5), [((0, 0, 0), (0, 0, 30 * k), 1) for k in range(12)]), "bk_tin_red", (-.32, .33, s * .43))
        A(W.torus(.30, .028, 26, 7), "bk_black", (-.32, .33, s * .43))
        A(cyl(.045, .08, seg=10).move((0, -.04, 0)).move(rot=(90, 0, 0)), "bk_brass", (-.32, .33, s * .43))
    A(tube([(-.32, .33, -.44), (-.32, .33, .44)], .02, 6), "bk_iron")
    A(W.torus(.20, .025, 22, 7), "bk_black", (.66, .23, 0))
    A(tube([(.66, .23, .05), (.62, .60, .05), (.45, .62, .05)], .018, 6), "bk_iron")
    A(tube([(.66, .23, -.05), (.62, .60, -.05), (.45, .62, -.05)], .018, 6), "bk_iron")
    A(tube([(-.56, 1.0, -.28), (-.95, 1.08, -.28), (-.95, 1.08, .28), (-.56, 1.0, .28)], .018, 7), "bk_brass")
    for x in (-.5, .5):
        for z in (-.30, .30):
            A(tube([(x, 1.15, z), (x, 2.0, z)], .016, 6), "bk_rail")
    u = np.linspace(-.74, .74, 41)
    V = np.array([[(x, 2.0 + .22 * (1 - abs(t)) - (.10 + .05 * abs(math.sin((x + .74) / .185 * PI)) if abs(t) == 1 and e else 0), .56 * t) for t, e in ((-1, 1), (-1, 0), (-.5, 0), (0, 0), (.5, 0), (1, 0), (1, 1))] for x in u])
    m = G._up(sheet(V))
    m.uv = np.stack([np.repeat(u / 1.48, 7), np.tile(np.linspace(0, 1, 7), len(u))], 1)
    A(m, "bk_canvas_rw")
    FREE.append((A.at[0], A.at[2], .8))


def _signpost(S, at, yaw=0.0):
    """a wooden finger post"""
    A = Put(S, at, yaw)
    A(box(.13, 2.75, .13, .02), "bk_white", (0, -.1, 0))
    A(sphere(.10, 10, 7), "bk_red", (0, 2.72, 0))
    for k, (t, a) in enumerate((("PADDOCK", 12), ("TRACK", 152), ("TEA", -64))):
        L = .24 + .165 * len(t)
        p_ = slab([(0, -.13), (L, -.13), (L + .16, 0), (L, .13), (0, .13)], .05, .008)
        y = 2.42 - .32 * k
        A(p_, "bk_cream", (0, y, 0), (0, a, 0))
        for s in (0, 180):
            A(letters(t, .15, .012, step=.022).move((0, 0, .031), (0, s, 0)).move((L / 2 + .05, 0, 0)), "bk_ink", (0, y, 0), (0, a, 0))
    FREE.append((A.at[0], A.at[2], .25))


def _middle(S, r):
    """what stands on the grass between the paddock and the track, so that no camera looks over an empty lawn"""
    for x, z, y in ((-13.5, -40.5, 20), (17.5, -37.5, -30), (31.5, -31, -60), (-31, -36, 40)):
        _horn(S, (x, 0, z), y)
    for x, z, y, m in ((-6.5, -43.5, 14, "bk_canvas_rw"), (2.6, -45.8, -20, "bk_canvas_bw"), (20.5, -42.0, 30, "bk_canvas_gw"), (-24, -41, -35, "bk_canvas_yw"), (6.2, -39.5, 60, "bk_canvas_gw")):
        _picnic(S, (x, 0, z), y, m, r)
    _icecream(S, (5.8, 0, -35.5), 24)
    _signpost(S, (-11.6, 0, -33.4), 8)                              # seen left of the bay posts from the paddock
    # benches facing the track
    b = [(box(1.9, .05, .30, .012), (0, .42, 0)), (box(1.9, .20, .04, .01, False), (0, .82, .20))]
    for x, z, y in ((-16.5, -45.5, 200), (12.8, -44.5, 164), (24.5, -38.5, 148), (-2.0, -47.6, 180)):
        A = Put(S, (x, 0, z), y - 180)
        for m, at in b:
            A(m, "bk_green", at)
        for sx in (-.78, .78):
            A(box(.07, .44, .34, .01), "bk_iron", (sx, 0, 0))
            A(beam((sx, .40, .16), (sx, .95, .23), .05), "bk_iron")
        FREE.append((x, z, .9))
    # a rope on short stakes that keeps people off the bales
    a = np.radians(np.arange(-26, 23.1, 2.6))
    q = np.stack([51.2 * np.sin(a), 0 * a, -51.2 * np.cos(a)], 1)
    q = q[np.hypot(q[:, 0] - _board_at()[0][0], q[:, 2] - _board_at()[0][2]) > 2.6]
    q = q[(np.abs(q[:, 0] + 21) > 1.6)]
    S.scatter(lathe([(.034, -.2), (.034, .74), (.045, .76), (.0001, .80)], 7), "bk_rail", q)
    for a_, b_ in zip(q[:-1], q[1:]):
        if np.linalg.norm(b_ - a_) < 2.8:
            S.add(tube(kit.sag(a_ + [0, .70, 0], b_ + [0, .70, 0], .10, 8), .014, 5), "bk_rope", shadow=False)


def _paddock_things(S, r):
    """round the place where the hero bike stands: tools, drums, spare tyres, petrol cans, a trestle"""
    px, pz = PADDOCK
    A = Put(S, (px, 0, pz))
    # trestle bench with open tool box, funnel, cans
    B = Put(S, (px - 3.1, 0, pz - 1.6), 24)
    B(box(1.7, .06, .62, .012), "bk_wood", (0, .78, 0))
    for x in (-.66, .66):
        for s in (-1, 1):
            B(beam((x, .78, s * .12), (x * 1.05, 0, s * .32), .07), "bk_wood_old")
    B(box(.55, .16, .30, .015), "bk_tin_red", (-.40, .84, .02))
    B(box(.55, .025, .30, .006, False), "bk_tin_red", (-.40, 1.10, -.17), (-68, 0, 0))
    for k in range(4):
        B(tube([(-.60 + .11 * k, 1.01, -.06), (-.55 + .11 * k, 1.03, .13)], .012, 6), "bk_chrome")
    B(lathe([(.012, 0), (.016, .10), (.095, .22), (.10, .24)], 16), "bk_brass", (.12, .84, .05))
    B(W.facing(lathe([(.010, .02), (.014, .10), (.092, .22), (.10, .24)], 16), (0, 5, 0)), "bk_brass_in", (.12, .84, .05))
    B(box(.24, .34, .15, .025), "bk_tin_green", (.44, .84, -.04), (0, 12, 0))
    B(cyl(.028, .05, seg=8), "bk_brass", (.38, 1.18, -.04))
    B(tube([(.40, 1.18, -.05), (.44, 1.24, -.04), (.50, 1.18, -.03)], .012, 6), "bk_tin_green")
    B(slab(hull2((0, 0), .024, (.26, 0), .018, 6), .014, .003).move(rot=(-90, 0, 0)), "bk_chrome", (.62, .855, .16), (0, 30, 0))
    FREE.append((B.at[0], B.at[2], .55))
    # two-gallon petrol cans, a drum, tyres, crate
    for x, z, m, q in ((-2.0, -2.5, "bk_tin_red", 10), (-1.66, -2.62, "bk_tin_green", -14), (3.0, -1.5, "bk_tin_red", 32)):
        C = Put(S, (px + x, 0, pz + z), q)
        C(box(.26, .32, .17, .02), m)
        C(slab(rpoly([(-.09, .06), (.09, .06), (.09, .26), (-.09, .26)], .02, 3), .19, .008), m)
        C(cyl(.030, .045, seg=8), "bk_brass", (-.07, .32, 0))
        C(tube([(-.02, .32, 0), (.0, .385, 0), (.07, .385, 0), (.10, .32, 0)], .010, 6), m)
        FREE.append((px + x, pz + z, .22))
    D = Put(S, (px + 3.9, 0, pz - 2.3))
    D(lathe([(.0001, 0), (.29, 0), (.30, .03), (.29, .06), (.285, .28), (.30, .30), (.285, .32), (.285, .56), (.30, .58), (.285, .60), (.29, .82), (.30, .85), (.29, .88), (.27, .87), (.0001, .87)], 24), "bk_tin_yel")
    D(cyl(.03, .03, seg=8), "bk_brass", (.16, .87, .06))
    D(tube([(.0, .87, -.08), (.0, 1.16, -.08), (.12, 1.20, -.04), (.30, 1.14, .02)], .020, 8), "bk_iron")
    for k in range(4):
        D(zlathe([(.215, -.045), (.29, -.05), (.335, -.025), (.335, .025), (.29, .05), (.215, .045), (.215, -.045)], 26).outward((0, 0, 0)) if False else W.torus(.285, .050, 28, 9), "bk_tyre", (-.95 + .02 * (k % 2), .055 + k * .098, -.35 + .015 * k), (90, 0, 0))
    D(W.torus(.285, .050, 28, 9), "bk_tyre", (-.62, .325, .22), (0, 20, 0) if False else (-14, 0, 0))
    FREE.append((px + 3.4, pz - 2.5, .9))
    # wooden crate with bottles of lemonade, a folded chair
    E = Put(S, (px + 2.2, 0, pz - 3.1), -18)
    E(box(.62, .07, .42, .01), "bk_wood", (0, 0, 0))
    for s in (-1, 1):
        for y in (.10, .24):
            E(box(.62, .11, .025, .005), "bk_wood", (0, y, s * .20))
            E(box(.025, .11, .42, .005), "bk_wood", (s * .30, y, 0))
    E(many(lathe([(.0001, 0), (.040, 0), (.042, .16), (.016, .23), (.016, .29), (.020, .30), (.0001, .31)], 9), [((-.20 + .10 * i, .08, -.11 + .11 * j), (0, 0, 0), 1) for i in range(5) for j in range(3)]), "bk_glass")
    FREE.append((px + 2.2, pz - 3.1, .45))
    # oil spots and trodden earth where the bike stands
    a, b = np.meshgrid(np.linspace(-1, 1, 14), np.linspace(-1, 1, 14))
    n = np.maximum(np.hypot(a, b), 1e-6)
    f = np.maximum(np.abs(a), np.abs(b)) / n
    X, Z = a * f * 1.95, b * f * 1.30
    w = 1 + .18 * np.sin(np.arctan2(b, a) * 3 + 1) + .10 * np.sin(np.arctan2(b, a) * 7)
    q = np.maximum(np.abs(a), np.abs(b))
    m = G._up(sheet(np.stack([X * w + px, .030 * (1 - q ** 3) + .004 - .03 * (q > .97), Z * w + pz], 2)))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "bk_earth", shadow=False)
    for k, (x, z, s) in enumerate(((.10, .06, .30), (-.34, .20, .17), (.62, -.24, .14))):
        m = kit.ground(s * 2, s * 1.6, 1)
        m.uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        S.add(m, "bk_blot0", (px + x, .0400 + .002 * k, pz + z), shadow=False)


# ---------------------------------------------------------------- trees and bushes
def _star(k, r, low=-.16, mid=.26, top=.44):
    """a cushion of needles about 1 m in radius with a ragged edge: (upper side, dark underside)"""
    a = np.arange(k + 1) * 2 * PI / k
    q = np.where(np.arange(k + 1) % 2, .80, 1.0) * r.uniform(.90, 1.10, k + 1)
    q[-1] = q[0]
    y = low + r.uniform(-.06, .06, k + 1)
    y[-1] = y[0]
    ring = lambda f, h: np.stack([np.cos(a) * q ** .5 * f, h + 0 * a, np.sin(a) * q ** .5 * f], 1)
    e = np.stack([np.cos(a) * q, y, np.sin(a) * q], 1)
    up = G._up(sheet(np.array([e, ring(.58, mid), ring(.0002, top)])))
    dn = sheet(np.array([e, ring(.0002, low + .13)]))
    return up, (dn if np.sum(dn.n[:, 1]) < 0 else Mesh(dn.v, dn.i[:, ::-1], -dn.n, dn.uv))


def _tuft(k, r):
    """a round cushion of needles, about 1 m in radius and .95 high, bumpy edge: (upper side, underside), closed together"""
    a = np.arange(k + 1) * 2 * PI / k
    q = np.where(np.arange(k + 1) % 2, .86, 1.0) * r.uniform(.92, 1.08, k + 1)
    q[-1] = q[0]
    y = r.uniform(-.07, .07, k + 1)
    y[-1] = y[0]
    ring = lambda f, h, g=1.0: np.stack([np.cos(a) * (1 + (q - 1) * g) * f, h + 0 * a, np.sin(a) * (1 + (q - 1) * g) * f], 1)
    e = ring(1.0, 0) + np.stack([0 * a, y, 0 * a], 1)
    up = G._up(sheet(np.array([e, ring(.84, .34, .7), ring(.46, .60, .4), ring(.0002, .68, 0)])))
    dn = sheet(np.array([e, ring(.0002, -.34, 0)]))
    return up, (dn if np.sum(dn.n[:, 1]) < 0 else Mesh(dn.v, dn.i[:, ::-1], -dn.n, dn.uv))


def _fartree(kind, h, seed):
    """a cheap tree for 40 m away and more, all solid: "pine" (bare red trunk, cushions high up) or "spruce" (skirts down to the ground)"""
    r = np.random.default_rng(seed)
    up, dn, wood = [], [], []
    if kind == "pine":
        bend = r.normal(0, .022, 2) * h
        c = lambda t: np.array([bend[0] * t * t, h * t, bend[1] * t * t])
        t = np.linspace(0, .95, 6)
        wood.append(tube(np.array([c(v) - [0, .3 * (v == 0), 0] for v in t]), h * np.array([.020, .015, .013, .011, .008, .004]), 6))
        n = 9
        for i in range(n):
            f = i / (n - 1)
            a, y = i * 2.4 + r.normal(0, .3), .50 + .48 * f
            R_ = h * (.045 + .115 * (1 - f) ** .8) * r.uniform(.8, 1.15) * (i < n - 1)
            e = c(y) + np.array([math.cos(a) * R_, 0, math.sin(a) * R_])
            if i < n - 1:
                wood.append(tube(np.array([c(y - .06), (c(y - .035) + e) / 2, e]), h * np.array([.0055, .004, .002]), 3))
            w = h * r.uniform(.088, .122) * (1 - .30 * f)
            a0 = r.uniform(0, 6.3)
            for k in range(3 if i < n - 1 else 2):                     # three round tufts make one cushion
                b, z = a0 + k * 2.09, r.uniform(.62, .80)
                mv = dict(at=tuple(e + [math.cos(b) * w * .52, w * (-.06 + .20 * (k == 1)), math.sin(b) * w * .52]), rot=(r.normal(0, 7), r.uniform(0, 360), r.normal(0, 7)), scale=w * z)
                u, d = _tuft(7, r)
                up.append(u.move(**mv)), dn.append(d.move(**mv))
    else:
        wood.append(tube(np.array([(0, -.3, 0), (0, h * .5, 0), (0, h * .96, 0)]), h * np.array([.020, .012, .003]), 5))
        for i in range(8):
            f = i / 7
            w = h * (.195 * (1 - f) ** .9 + .022)
            u, d = _star(14, r, -.30, .14, .62)
            mv = dict(at=(0, h * (.17 + .79 * f), 0), rot=(0, r.uniform(0, 360), 0), scale=(w, w * .85 + h * .015, w))
            up.append(u.move(**mv)), dn.append(d.move(**mv))
    return [(lean(N._join(wood)), "bk_bark", True), (lean(N._join(up), 3e-3), "bk_pine" if kind == "pine" else "bk_spruce", True), (lean(N._join(dn), 3e-3), "bk_pad", False)]


def _harvest(S, fn, keep=1.0):
    """builds something in an empty scene and gives back [(mesh, material, shadow)] with every leaf in its place, ready to be scattered whole. keep < 1: fewer and larger leaves, for far away"""
    Q = kit.Scene("bk_h", S.texdir)
    Q.mats = S.mats
    fn(Q)
    out = [(N._join(ms), mat, sh) for (nd, mat, sh), ms in Q.parts.items()]
    for q in getattr(Q, "inst", []):
        M, m = q["m"].transpose(0, 2, 1).astype(float), q["mesh"]
        if q["mat"] == "wd_twig":                                      # too thin to be seen from here
            continue
        if keep < 1:
            M = M[np.sort(np.random.default_rng(len(M)).permutation(len(M))[:max(6, int(len(M) * keep))])]
            M[:, :3, :3] *= min(2.0, keep ** -.46)
        v = (np.einsum("kij,nj->kni", M[:, :3, :3], m.v) + M[:, None, :3, 3]).reshape(-1, 3)
        nn = np.einsum("kij,nj->kni", M[:, :3, :3], m.n).reshape(-1, 3)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        i = (m.i[None] + np.arange(len(M))[:, None, None] * len(m.v)).reshape(-1, 3)
        out.append((Mesh(v, i, nn, np.tile(m.uv, (len(M), 1))), q["mat"], q["shadow"]))
    return out


def _trees(S, r):
    """pines along the rim and on the crest, gorse with yellow flowers, a dark belt of wood behind"""
    kinds = [_harvest(S, lambda Q, k=k: WD.pine(Q, (0, 0, 0), 17.0, 3 + k, clear=.52 - .06 * k, detail=0), .95) for k in range(2)]
    kinds += [_fartree("pine", 16.5, 21 + k) for k in range(3)] + [_fartree("spruce", 14.0, 31 + k) for k in range(2)]
    at, kd, sc = [], [], []

    def add(p, o, k, s):
        x, z = xz(p, WIDE + o)
        at.append((float(x), float(height(p, WIDE + o)) - .15, float(z))), kd.append(k), sc.append(s)
    for s, o in ((-24, 7.5), (-14, 11), (20, 6.8), (25.5, 9.5), (66, 7.2), (71.5, 11.5), (88, 8.0), (112, 7.0), (116.5, 11.0), (131, 8.4), (152, 7.0), (157, 12), (172, 9), (192, 8)):
        add(s - S_TOP, o, int(r.integers(0, 2)), r.uniform(.78, 1.06))
    for p in np.arange(-HALF - 70, HALF + 70, 6.2):                    # crest behind the crowd
        add(p + r.uniform(-1.6, 1.6), r.uniform(38, 47), int(r.integers(2, 5)), r.uniform(.72, 1.12))
    for p in np.arange(-HALF - 90, HALF + 90, 10.0):
        add(p + r.uniform(-2, 2), r.uniform(49, 60), int(r.integers(2, 7)), r.uniform(.85, 1.2))
    for x in np.arange(-150, 151, 9.0):                                # the far end inside and between the straights
        if abs(abs(x) - 70) > 17:
            at.append((x + r.uniform(-2, 2), -.2, 128 + r.uniform(0, 14))), kd.append(int(r.integers(2, 7))), sc.append(r.uniform(.7, 1.1))
    for x, z, k, s in ((-31, 26, 0, .8), (-37, 31, 3, .9), (40, -3, 4, .82), (45, 6, 2, .92), (-44, 14, 1, .7), (49, 44, 4, .9), (-48, 52, 0, .8)):
        at.append((x, -.1, z)), kd.append(k), sc.append(s)
    at, kd, sc = np.array(at), np.array(kd), np.array(sc)
    for k, parts in enumerate(kinds):
        q = kd == k
        if q.any():
            yaw = r.uniform(0, 360, int(q.sum()))
            for m, mat, sh in parts:
                S.scatter(m, mat, at[q], np.stack([0 * yaw, yaw, 0 * yaw], 1), sc[q], color=np.repeat(r.uniform(.80, 1.18, (int(q.sum()), 1)), 3, 1) * r.uniform(.93, 1.07, (int(q.sum()), 3)), shadow=sh)
    # gorse and bracken behind the rail
    leaf = N._join([sheet(np.array([[(-.02, 0, 0), (.02, 0, 0)], [(-.055, .12, .02), (.055, .12, .02)], [(-.004, .26, .05), (.004, .26, .05)]])).move(rot=(0, a, 0)).move(rot=(28, a * 1.7, 0)) for a in (0, 120, 240)])
    P0, U0, B0 = [], [], []
    for _ in range(42):
        p, o = r.uniform(-HALF - 5, HALF + 5), 2.9 + 10 * r.random() ** 2
        if abs(p - S_STAND + S_TOP) < 15 and o > 9 or abs(p - S_BRIDGE + S_TOP) < 3:
            continue
        R_ = r.uniform(.45, 1.05)
        n = int(32 * R_ + 12)
        i = np.arange(n)
        y = 1 - (i + .5) / n * 1.1
        g = np.sqrt(np.maximum(0, 1 - y * y))
        d = np.stack([np.cos(i * 2.39996) * g, y, np.sin(i * 2.39996) * g], 1) + r.normal(0, .12, (n, 3))
        x, z = xz(p, WIDE + o)
        c = np.array([float(x), float(height(p, WIDE + o)) - .05, float(z)])
        q = c + d * [R_ * 1.25, R_ * .95, R_ * 1.25] * r.uniform(.80, 1.02, (n, 1))
        P0.append(q), U0.append(d + [0, .3, 0]), B0.append(np.full(n, r.random() < .55))
    P0, U0, B0 = np.vstack(P0), np.vstack(U0), np.concatenate(B0)
    n = len(P0)
    S.scatter(leaf, "bk_gorse", P0, up=U0, spin=r.uniform(0, 360, n), scale=r.uniform(1.3, 2.3, n), color=r.uniform(.55, 1.15, (n, 1)) * [[1, 1, .85]])
    k = B0 & (r.random(n) < .4) & (U0[:, 1] > .4)
    S.scatter(sphere(1, 4, 2), "bk_bloom", P0[k] + U0[k] * .16, scale=r.uniform(.035, .07, int(k.sum())), shadow=False)


# ---------------------------------------------------------------- the whole place
def _fences(S, r):
    q = np.arange(-HALF - 40, HALF + 40.1, 1.6)
    x, z = xz(q, WIDE + .52)
    y = height(q, WIDE + .52)
    keep = np.abs(q - S_BRIDGE + S_TOP) > -1
    _rail(S, np.stack([x, y, z], 1)[keep], 1.05, 2.0)
    for a0, a1, rad in ((31, 69, 46.5), (-87, -29, 47.0)):              # rails in front of the two crowds inside
        a = np.radians(np.linspace(a0, a1, 22))
        _white_fence(S, np.c_[rad * np.sin(a), -rad * np.cos(a)])
    for k, s in enumerate(np.arange(-34, 200, 9.0)):                     # flags on the rim
        if abs(s - S_BRIDGE) < 4:
            continue
        x, z = xz(s - S_TOP, WIDE + 2.6)
        pole_flag(S, (float(x), float(height(s - S_TOP, WIDE + 2.6)), float(z)), 5.4, ("red", "white", "blue", "yellow", "green", "orange")[k % 6], 25 + 6 * math.sin(k * 2.1), 1.55)
    # none between the bridge and the stand but LEMONADE: a board there stands in the views from the rim
    for k, (s, t, m, i) in enumerate(((-27, "TEA", "bk_green", "bk_num"), (16.5, "LEMONADE", "bk_cream", "bk_tin_red"), (62, "FAST PETROL", "bk_red", "bk_num"), (76.5, "SPARK PLUGS", "bk_cream", "bk_ink"), (91, "MOTOR OIL", "bk_green", "bk_num"),
                                      (107, "BRAKES", "bk_red", "bk_num"), (122, "TOFFEE", "bk_blue", "bk_num"), (138, "FINE CHAINS", "bk_cream", "bk_tin_red"), (162, "TYRES", "bk_green", "bk_num"), (182, "TEA", "bk_red", "bk_num"))):
        x, z = xz(s - S_TOP, WIDE + 1.2)                               # close behind the rail and above it: no rail across the letters
        advert(S, (float(x), float(height(s - S_TOP, WIDE + 1.2)), float(z)), t, -math.degrees((s - S_TOP) / R0), 1.4 + .40 * len(t), .98, 1.75, m, i, back=False)


FOLLOW = (((3.5, .80, 2.6), (.05, .80, .1), 46), ((.7, 2.1, 11.0), (.9, 1.25, -1.0), 42), ((3.3, .75, 2.3), (.15, .80, .1), 46), ((-2.6, .6, 2.2), (.3, .8, 0), 46), ((-.4, .7, 3.4), (0, .75, 0), 46),
          ((0, 1.6, 7), (0, 1.2, 0), 46), ((5, 1.6, 6), (0, 1.0, 0), 46), ((-5, 1.6, 6), (0, 1.0, 0), 46), ((7, 2.2, 8), (0, 1.2, 0), 44), ((-7, 2.2, 8), (0, 1.2, 0), 44))      # cameras that go with the bike, in its metres
FIXED = (((-3, 1.55, -11.7), (-1.72, 1.05, -17), 43), ((-3, 1.55, -11.7), (-2.05, 1.05, -17), 43), ((10.6, 2.6, -46.9), (11.2, 3.25, -51.9), 46))                              # paddock, speed board


def _thin(S, spare=8.0):
    """takes out the scattered copies (grass, stones, people, trees, posts) that no camera of the film sees, itself or its shadow: FOLLOW for s 30 to 110 and FIXED, each `spare` degrees wider on all sides"""
    V = [(beside(q, 0, a), beside(q, 0, b), f) for q in range(30, 112, 2) for a, b, f in FOLLOW] + list(FIXED)
    C = []
    for a, b, f in V:
        a, z = np.array(a, float), np.array(b, float) - np.array(a, float)
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 1, 0])
        x /= np.linalg.norm(x)
        ty, tx = math.tan(math.radians(f / 2 + spare)), math.tan(math.atan(math.tan(math.radians(f / 2)) * 9 / 16) + math.radians(spare))
        C.append((a, x, np.cross(x, z), z, tx, ty))

    def seen(P, R):
        ok = np.zeros(len(P), bool)
        for a, x, y, z, tx, ty in C:
            q = P - a
            d = q @ z
            ok |= (d > -R) & (np.abs(q @ x) < np.maximum(d, 0) * tx + R * math.hypot(1, tx)) & (np.abs(q @ y) < np.maximum(d, 0) * ty + R * math.hypot(1, ty))
        return ok
    az, el = (math.radians(q) for q in looks.LOOKS["field"]["sun"])
    ray = -np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)])     # the way the light goes
    gone = 0
    for q in S.inst:
        if q["node"] not in (None, S.into, "crowd0", "crowd1", "crowd2"):
            continue
        M = q["m"].transpose(0, 2, 1)
        b = (q["mesh"].v.min(0) + q["mesh"].v.max(0)) / 2
        R = np.linalg.norm(q["mesh"].v - b, axis=1).max() * np.linalg.norm(M[:, :3, :3], axis=1).max(1)
        P = np.einsum("kij,j->ki", M[:, :3, :3].astype(float), b) + M[:, :3, 3]
        ok = seen(P, R)
        if q["shadow"] and R.max() > .5:
            for t in np.arange(1, 9) * (R.max() * 2 / math.sin(el) / 8):
                ok |= seen(P + ray * t, R)
        gone += int((~ok).sum()) * len(q["mesh"].i)
        q["m"], q["c"] = q["m"][ok], None if q["c"] is None else q["c"][ok]
    S.inst = [q for q in S.inst if len(q["m"])]
    return gone


def bankedtrack(S, whole=False):
    """the race track with everything round it. Parts: lapboard with lap0 lap1 lap2, bell; crowd0 crowd1 crowd2 (hop on y). The film sets the motorbikes down itself.
    whole=False: as the film's cameras need it, see _thin (no car park, no grass, people or trees where none of them looks). whole=True: everything, for views from the rim or across the grass"""
    S.room = [-125, 125, .25, 60, -132, 95]
    S.land = bk_land
    FREE.clear()
    mats(S)
    HV.backdrop(S, ("field",), 11)
    r = np.random.default_rng(7)
    _track(S, r)
    _land(S, r)
    _bridge(S, r)
    _stand(S, r)
    at, yaw = _board_at()
    q = lapboard(S, at, yaw)
    FREE.append((at[0] + .4, at[2] - .8, 1.9))
    a = (S_BOARD + 6.6 - S_TOP) / R0
    _timebox(S, ((R_IN - 4.2) * math.sin(a), 0, -(R_IN - 4.2) * math.cos(a)), -math.degrees(a))
    _fences(S, r)
    _clubhouse(S, (26.5, 0, 9.5), -24)
    for x, z, yw, wl, rf in ((-33, 44, 160, "bk_pl_green", "bk_iron_r"), (-18, 47, 172, "bk_pl_cream", "bk_iron_red"), (-3, 48.5, 178, "bk_pl_wood", "bk_iron_r"), (12, 48, 184, "bk_pl_blue", "bk_iron_red"), (27, 46, 192, "bk_pl_green", "bk_iron_r")):
        _shed(S, (x, 0, z), yw, wall=wl, roof=rf)
    for x, z, yw, q_, m, f in ((-22.5, -24.5, 60, 2.7, "rw", "yellow"), (-26.5, -17.5, 70, 2.3, "yw", "blue"), (12.5, -31.5, 20, 2.5, "bw", "red"), (18.5, -26.5, -10, 2.2, "gw", "white"), (-8.5, -36.5, 10, 2.3, "gw", "red"), (14.5, -13.0, -60, 2.6, "rw", "blue"), (-29, 0, 80, 2.8, "bw", "yellow"), (39, -14, -70, 2.4, "yw", "red")):
        tent(S, (x, 0, z), yw, q_, mat=m, flag=f)
    _bays(S, (-1.0, 0, -28.5), 2)
    for x in (-.62, .62):                                             # nothing grows where the hero bike stands
        FREE.append((PADDOCK[0] + x, PADDOCK[1], .82))
    _paddock_things(S, r)
    _water_cart(S, (9.8, 0, -20.5), 154)
    _middle(S, r)
    _bales(S, r)
    side = S if whole else kit.Scene("bk_side", S.texdir)                # the car park is built aside and dropped: the dice stays the same, so all other things keep their places
    side.mats = S.mats
    n = _cars(side, r)
    m = _hill_people(S, r)
    _trees(S, r)
    _grass(S, r)
    if not whole:
        _thin(S)
    px, pz = PADDOCK
    S.spot("paddock", (px + 1.55, 0, pz + .35), 0)
    S.spot("bike", (px, 0, pz), 0)
    S.spot("board", tuple(q["front"]), yaw)
    S.spot("infield", (0, 0, -41), 0)
    a = (30 - S_TOP) / R0
    x, z = xz(30 - S_TOP, WIDE + 1.4)
    S.spot("rim", (float(x), float(height(30 - S_TOP, WIDE + 1.4)), float(z)), -math.degrees(a))
    return dict(cars=n, people=m)


def demo(S, whole=False):
    """the place with a hero bike standing in the paddock and three on the wall, for test pictures"""
    bankedtrack(S, whole)
    px, pz = PADDOCK
    N.racebike(S, (px, .034, pz), 0, node="bike0", stand=True)
    for nm, s, l, kw in (("bike", 62, 0.0, {}), ("rival0", 70.5, -2.6, dict(far=True, color="#b3262a", number="")), ("rival1", 55, 3.0, dict(far=True, color="#2f6aa0", number=""))):
        p, q = ride(s, l)
        N.racebike(S, (0, 0, 0), 0, node=nm, **kw)
        S.nodes[nm]["at"], S.nodes[nm]["rot"] = list(p), list(q)
