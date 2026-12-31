"""A rock-cut painted tomb room, with a raised picture of many men hauling a statue on its back wall. Made by code.

Metres, y up, floor y = 0. The scene wall is the back wall at z = WALL_Z (-3.0), facing +z, x -5.25 .. 5.25, 3.4 high.
Everything on it is RAISED relief (real geometry 2 to 7 cm off the plaster, then painted):
  left   a seated stone colossus on a wooden sledge, facing right; on the front of its base ONE small man bends and pours
         water from a jar onto the ground in front of the sledge (three raised wavy blue lines and a zigzag puddle)
  right  four registers of 43 hauling men each (172), every row with its own rope; the four ropes meet in a knot and run to the sledge
  above  a band of invented signs and a frieze; below a painted dado.
The room: slab floor, side walls (a standing figure on the left, a false door on the right), front wall with the doorway at z = FRONT_Z
(daylight falls in as a pale patch on the floor), painted ceiling, two square pillars with an architrave, offering table, jars,
a chest, a reed basket, sand drifts, two oil lamps on tall stands (TORCHES = the feet of their flames).

Plan: "set": "paintedtomb", "look": "tomb". Spots: tb_scholar, tb_door, tb_mid, tb_table. No moving parts.
Material and texture names start with tb_.
"""
import math

import cv2
import numpy as np

import looks
import tex as T
from kit import Mesh, box, cyl, earclip, lathe, many, sphere, tube

# ---------------------------------------------------------------- numbers the plan can use
WALL_Z = -3.0                                                     # the plaster face of the scene wall
WALL_W, WALL_H = 10.5, 3.4
FRONT_Z = 7.2                                                     # inner face of the wall with the doorway
ROOM = [-4.9, 4.9, .3, 3.15, WALL_Z - .06, 6.9]                   # the camera cage (it must hold the wall itself, or a camera aimed at the wall is pushed close)
ROW_Y = [1.00, 1.42, 1.84, 2.26]                                  # the ground line of each row of haulers
MEN = 43                                                          # men in one row
MAN_H = .36
ROW_X = (-2.20, 5.00)                                             # first and last man of a row
PITCH = (ROW_X[1] - ROW_X[0]) / (MEN - 1)
GX0, GY0 = -4.92, 1.24                                            # back corner of the statue's base slab, on its top
GIANT = [-4.38, 1.90, WALL_Z]                                     # middle of the seated colossus
GIANT_TOP = 2.60                                                  # top of its headcloth
POURER = [-3.10, 1.47, WALL_Z]                                    # middle of the pouring man
JAR = [-2.98, 1.47, WALL_Z]                                       # his jar
WATER = [-2.80, 1.00, WALL_Z]                                     # where the water meets the ground, in front of the sledge
KNOT = [-2.62, 1.20, WALL_Z]                                      # where the four ropes meet
ROWS_MID = [1.40, 1.81, WALL_Z]                                   # middle of the four rows
BAND_Y = (2.72, 3.00)                                             # the band of signs
FRIEZE_Y = (3.05, 3.38)
TORCHES = [[-.3, .93, -2.2], [1.9, .93, -2.2]]                    # feet of the two lamp flames (plan: "flames" kind camp, h about .24); under the rows, clear of the pourer and of a person at tb_scholar or a step right of it
PILLAR_Z = 5.9                                                    # the two pillars and their beam stand just inside the doorway
STATUE_LIGHT = [-3.8, 1.9, -1.5]                                  # a soft warm lamp the place carries so the colossus and the pourer are never dim
DOOR = [0.0, 0.0, FRONT_Z]                                        # the doorway: 1.3 wide, 2.3 high
SCHOLAR = [-2.0, 0.0, -2.05]
_V = "6"                                                          # raise when a painter changes: textures are cached by name


COL = dict(skin="#a64d2c", skin2="#84391f", kilt="#dbd0b2", hair="#261c1e", rope="#e6c676", water="#2c86cc", water2="#6fb8e6", wet="#6e4a30", stone="#dccb9c", stone2="#c4b080",
           gold="#dca638", blue="#2b64b2", green="#3c8e5c", red="#b4402a", black="#261c1e", wood="#8e5a2c", wood2="#5c371c", jar="#dc8440", line="#5a2a1c")


# ---------------------------------------------------------------- shapes
def _ccw(p):
    p = np.asarray(p, float)
    p = p[[k for k in range(len(p)) if np.hypot(*(p[k] - p[k - 1])) > 1e-6]]
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    return p


def inset(poly, d):
    """the outline moved inwards by d (outwards when d is negative)"""
    p = _ccw(poly)
    u0, u1 = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    u0, u1 = u0 / np.linalg.norm(u0, axis=1, keepdims=True), u1 / np.linalg.norm(u1, axis=1, keepdims=True)
    n0, n1 = np.c_[-u0[:, 1], u0[:, 0]], np.c_[-u1[:, 1], u1[:, 0]]
    b = n0 + n1
    L = np.linalg.norm(b, axis=1, keepdims=True)
    b = np.where(L > 1e-6, b / np.maximum(L, 1e-6), n0)
    return p + b * (d / np.clip(np.sum(b * n0, 1), .5, 1))[:, None]


def soft(poly, k=1):
    """rounds every corner of an outline (k times corner cutting)"""
    p = _ccw(poly)
    for _ in range(k):
        b = np.roll(p, -1, 0)
        p = np.stack([p * .75 + b * .25, p * .25 + b * .75], 1).reshape(-1, 2)
    return p


def relief(poly, depth, bev=.005, z0=0.0):
    """a raised shape: outline (x, y) standing from z0 to z0 + depth towards +z, with a soft chamfered rim"""
    p = _ccw(poly)
    n = len(p)
    bev = min(bev, depth * .6)
    q = inset(p, bev)
    cap = earclip(q)
    if len(cap) < n - 2:                                          # the inset crossed itself: flat top to the edge
        q, cap = p, earclip(p)
    z = lambda a, h: np.c_[a, np.full(n, h)]
    V = np.vstack([z(p, z0), z(p, z0 + depth - bev), z(q, z0 + depth), z(q, z0 + depth)])
    k = np.arange(n)
    j = (k + 1) % n
    tri = np.vstack([np.c_[k, j, n + j], np.c_[k, n + j, n + k], np.c_[n + k, n + j, 2 * n + j], np.c_[n + k, 2 * n + j, 2 * n + k], np.asarray(cap) + 3 * n])
    return Mesh(V, tri)


def ell(cx, cy, rx, ry, n=14, a0=0, a1=360, rot=0):
    a = np.radians(np.linspace(a0, a1, n, endpoint=(a1 - a0) < 360))
    x, y, r = np.cos(a) * rx, np.sin(a) * ry, math.radians(rot)
    return np.c_[cx + x * math.cos(r) - y * math.sin(r), cy + x * math.sin(r) + y * math.cos(r)]


def strip(path, w):
    """a thick line as an outline; w = one width or one per point"""
    p = np.asarray(path, float)
    w = np.broadcast_to(np.asarray(w, float), len(p))[:, None]
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nr = np.c_[-t[:, 1], t[:, 0]]
    return np.vstack([p + nr * w / 2, (p - nr * w / 2)[::-1]])


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def turn(poly, deg, c=(0.0, 0.0)):
    """an outline turned by deg (anticlockwise) round c"""
    a = math.radians(deg)
    return (np.asarray(poly, float) - c) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + c


def slab(poly, depth, z0=0.0):
    """a raised shape with a plain flat top and sharp rim: cheap, for the dark underlay that shows as a drawn outline"""
    p = _ccw(poly)
    n = len(p)
    z = lambda h: np.c_[p, np.full(n, h)]
    k = np.arange(n)
    j = (k + 1) % n
    return Mesh(np.vstack([z(z0), z(z0 + depth), z(z0 + depth)]), np.vstack([np.c_[k, j, n + j], np.c_[k, n + j, n + k], np.asarray(earclip(p)) + 2 * n]))


def outline(polys, grow=.004, res=.0005, eps=1.6):
    """ONE outline round a group of overlapping shapes, grown by `grow` metres: the shapes are drawn as a picture and traced"""
    P = [np.asarray(p, float) for p in polys]
    lo = np.min([p.min(0) for p in P], 0) - grow - 6 * res
    hi = np.max([p.max(0) for p in P], 0) + grow + 6 * res
    w, h = np.int32(np.ceil((hi - lo) / res)) + 1
    img = np.zeros((h, w), np.uint8)
    for p in P:
        cv2.fillPoly(img, [np.int32(np.round((p - lo) / res))], 255)
    k = int(round(grow / res))
    if k > 0:
        img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    out = []
    for c in cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(c) >= 3:
            out.append(c * res + lo)
    return out


def _lathe(profile, seg=24):
    """kit.lathe with its seam closed: the first and last column share their normals, so no crease runs down a jar"""
    m = lathe(profile, seg)
    n = m.n.reshape(len(profile), seg + 1, 3).copy()
    a = n[:, 0] + n[:, -1]
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    n[:, 0] = n[:, -1] = a
    m.n = n.reshape(-1, 3)
    return m


def _ease(profile, k=1):
    """a turned profile with its corners cut k times (both ends stay), so pottery swells instead of bending at a point"""
    p = np.asarray(profile, float)
    for _ in range(k):
        a, b = p[:-1], p[1:]
        p = np.vstack([p[:1], np.stack([a * .75 + b * .25, a * .25 + b * .75], 1).reshape(-1, 2), p[-1:]])
    return p


class _Bag(dict):
    """collects raised shapes by paint, so a whole wall is one mesh per colour"""

    def put(s, mat, m):
        s.setdefault(mat, []).append(m)

    def rel(s, mat, polys, depth, bev=.004, at=(0, 0), sc=1.0, z0=0.0, line=0.0, rnd=0):
        """line > 0 also lays a dark drawn outline of that width round the shape, 12 mm lower; rnd = how often the corners are rounded"""
        for p in polys:
            q = (soft(p, rnd) if rnd else np.asarray(p, float)) * sc + at
            s.put(mat, relief(q, depth, bev, z0))
            if line:
                s.put("line", relief(inset(q, -line), depth - .012, .003, z0))

    def sign(s, c, sg, depth, at, sc, z0=0.0):
        """one picture sign in colour c; a part given as ("in", outline) is an inlay in a second colour, a little higher"""
        for p in sg:
            if isinstance(p, tuple):
                s.rel("gold" if c not in ("gold", "red") else "kilt", [p[1]], depth + .006, .002, at, sc, z0)
            else:
                s.rel(c, [p], depth, .003, at, sc, z0)

    def flush(s, G, **k):
        for mat, ms in s.items():
            G.add(_join(ms), "tb_" + mat, **k)
        s.clear()


def _join(ms):
    n = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + k for m, k in zip(ms, n)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


class _G:
    """shapes built in their own metres (x along a wall, z out of it), then stood somewhere and turned"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0):
        s.S, s.at, s.yaw = S, at, yaw

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, **k):
        if tuple(at) != (0, 0, 0) or tuple(rot) != (0, 0, 0) or not np.isscalar(scale) or scale != 1.0:
            m = m.move(at, rot, scale)
        s.S.add(m.move(s.at, (0, s.yaw, 0)), mat, **k)

    def world(s, p):
        a = math.radians(s.yaw)
        return (s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))


# ---------------------------------------------------------------- painted textures
def _plaster(n=1024, seed=811):
    x = T.blotch("#c8a466", "#a98548", "#dcbd84", n, 5, seed, 0)
    r = np.random.default_rng(seed)
    for _ in range(14):                                           # places where the paint coat has flaked
        c, a, b, an = r.integers(0, n, 2), r.uniform(3, 9), r.uniform(.4, .9), float(r.uniform(0, 180))
        cv2.ellipse(x, (int(c[0] + 2), int(c[1] + 2)), (int(a), int(a * b)), an, 0, 360, (222, 196, 146), -1, cv2.LINE_AA)
        cv2.ellipse(x, (int(c[0]), int(c[1])), (int(a), int(a * b)), an, 0, 360, (178, 144, 92), -1, cv2.LINE_AA)
    return T.cracks(x, n, 12, T.hx("#7c5a34"), seed + 1, 30, 2)


def _paint(n=512, seed=901):
    """worn paint, nearly white: every colour of the relief is this picture times its own colour"""
    x = np.full((n, n, 3), 238, np.float32) * (.88 + .13 * T.noise(n, 6, seed, 4))[..., None]
    x += T.strokes(n, 900, 60, 5, .2, .5, seed + 1)[..., None] * 8
    x = T.done(x)
    r = np.random.default_rng(seed)
    for _ in range(60):
        c, a = r.integers(0, n, 2), r.uniform(2, 6)
        cv2.ellipse(x, (int(c[0]), int(c[1])), (int(a), int(a * r.uniform(.4, .9)) + 1), float(r.uniform(0, 180)), 0, 360, (184, 176, 162), -1, cv2.LINE_AA)
    return T.cracks(x, n, 5, [150, 142, 132], seed + 2, 16, 1)


def _ceil(n=2048, seed=905):
    """night-blue ceiling with rows of yellow stars; one tile is 8 stars wide, so no flaked patch comes back beside every fourth star"""
    k = 8
    s = n // k
    x = T.done(T.paint("#23509c", "#183a7a", "#2f66b6", T.noise(n, 7, seed, 4)))
    for a in range(k):
        for b in range(k):
            c = np.array([b * s + s / 2, a * s + s / 2])
            t = np.radians(np.arange(10) * 36 - 90)
            rr = np.where(np.arange(10) % 2 == 0, s * .36, s * .15)
            cv2.fillPoly(x, [np.int32((c + np.c_[np.cos(t) * rr, np.sin(t) * rr]) * 8)], (228, 180, 62), cv2.LINE_AA, 3)
            cv2.circle(x, (int(c[0]), int(c[1])), int(s * .055), (180, 66, 44), -1, cv2.LINE_AA)
    for i in range(k + 1):
        cv2.line(x, (i * s, 0), (i * s, n), (20, 44, 96), 7, cv2.LINE_AA)
        cv2.line(x, (0, i * s), (n, i * s), (20, 44, 96), 7, cv2.LINE_AA)
    x = x.astype(np.float32) * (.80 + .26 * T.noise(n, 9, seed + 1, 4))[..., None]
    m = np.clip((T.noise(n, 26, seed + 2, 4) - .86) * 12, 0, 1)[..., None]                    # flaked patches show the plaster
    return T.done(x * (1 - m) + T.rgb("#b98f56") * m)


def _outside(n=256):
    """the sky the doorway shows, far behind the steps and the cliff: deep blue above, pale and warm at the horizon"""
    y = np.linspace(0, 1, n)[:, None, None]
    k = np.clip((y - .30) / .45, 0, 1) ** 1.3
    return T.done((T.rgb("#3f8fe6") * (1 - k) + T.rgb("#d6e2e6") * k + np.zeros((n, n, 1))).astype(np.float32))


def _patch(n=256):
    """the daylight lying on the floor: soft-edged, RGBA"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    a = np.clip(np.minimum(x, 1 - x) / .16, 0, 1) * np.clip(y / .30, 0, 1) * np.clip((1 - y) / .05, 0, 1)    # picture row 0 is the far end
    return np.dstack([np.full((n, n, 3), 255), a * 255]).astype(np.uint8)


def mats(S):
    """every material of the tomb; safe to call twice"""
    g = lambda n, f, *a, **k: T.get(S.texdir, f"tb_{n}{_V}", f, *a, **k)
    S.mat("tb_plaster", "#ffffff", g("plaster", _plaster), 2.6, .92, bump=.75)
    pt = g("paint", _paint)
    for k, c in COL.items():
        S.mat("tb_" + k, c, pt, .55, .84, bump=.45)
    S.mat("tb_dado", "#ffffff", g("dado", T.blotch, "#7a4632", "#5a3024", "#96583e", 1024, 6, 815, 30, "#a8704e"), 2.2, .9, bump=.6)
    S.mat("tb_floor_a", "#ffffff", g("floor", T.blotch, "#a58a66", "#7e664a", "#c0a57e", 1024, 6, 821, 60, "#8c7458"), 2.3, .7, bump=.7)
    S.mat("tb_floor_b", "#e9dcc6", g("floor", T.blotch, "#a58a66", "#7e664a", "#c0a57e", 1024, 6, 821, 60, "#8c7458"), 1.9, .75, bump=.7)
    S.mat("tb_floor_c", "#fff0d2", g("floor", T.blotch, "#a58a66", "#7e664a", "#c0a57e", 1024, 6, 821, 60, "#8c7458"), 2.7, .65, bump=.7)
    S.mat("tb_joint", "#4a3a2c", rough=1)
    S.mat("tb_rock", "#ffffff", g("rock", T.blotch, "#b08a56", "#86683e", "#c8a674", 1024, 4, 826, 80, "#8a6c44"), 3.0, .95, bump=.8)
    S.mat("tb_lime", "#ffffff", g("lime", T.blotch, "#cdb686", "#a8905e", "#e0cca0", 1024, 6, 829, 40, "#b29a6c"), 1.6, .8, bump=.6)
    S.mat("tb_granite", "#ffffff", g("granite", T.blotch, "#98483a", "#6e3028", "#b86c54", 1024, 9, 831, 420, "#2e2022"), 1.2, .55, bump=.5)
    S.mat("tb_ceil", "#b6b4c8", g("ceil", _ceil), 3.4, .9, bump=.4)
    S.mat("tb_timber", "#ffffff", g("timber", T.planks, "#8c5a2e", 1024, 5, 841, "#33200f"), 1.0, .7, bump=.6)
    S.mat("tb_weave", "#ffffff", g("weave", T.blotch, "#c09448", "#8a6428", "#dcb866", 1024, 22, 851, 0), .5, .85, bump=.5)
    S.mat("tb_clay", "#ffffff", g("clay", T.blotch, "#c4703a", "#9a5028", "#dc8c50", 1024, 7, 856, 30, "#8a4a26"), .7, .7, bump=.4)
    S.mat("tb_clay2", "#ffffff", g("clay2", T.blotch, "#b98e5a", "#94703e", "#d2aa74", 1024, 7, 857, 30, "#8a6a3e"), .7, .7, bump=.4)
    S.mat("tb_bread", "#ffffff", g("bread", T.blotch, "#c99650", "#a06e30", "#e4bc78", 1024, 10, 861, 0), .4, .9, bump=.4)
    S.mat("tb_dust", "#ffffff", g("dust", T.blotch, "#c6a26a", "#a5844e", "#dcbc88", 1024, 8, 866, 60, "#a98a58"), 1.3, .95, bump=.5)
    S.mat("tb_bronze", "#b27a34", rough=.42, metal=.55)
    S.mat("tb_oil", "#3a2a12", rough=.15)
    S.mat("tb_soot", "#241b1d", rough=1)
    S.mat("tb_flame", "#ffb44a", kind="flat", emit=2.3)
    S.mat("tb_day", "#ffffff", g("sky", _outside), 1.0, kind="flat", emit=1.15)
    S.mat("tb_sunstep", "#e8c88e", g("lime", T.blotch, "#cdb686", "#a8905e", "#e0cca0", 1024, 6, 829, 40, "#b29a6c"), 1.6, .85, bump=.6, emit=.42)      # what stands outside in the sun
    S.mat("tb_sunsand", "#f0c478", g("dust", T.blotch, "#c6a26a", "#a5844e", "#dcbc88", 1024, 8, 866, 60, "#a98a58"), 1.3, .95, bump=.5, emit=.50)
    S.mat("tb_suncliff", "#e2a062", g("rock", T.blotch, "#b08a56", "#86683e", "#c8a674", 1024, 4, 826, 80, "#8a6c44"), 2.4, .95, bump=.8, emit=.40)
    S.mat("tb_patch", "#ffe6b4", g("patch", _patch), 1.0, kind="glow", alpha=.80)
    S.mat("tb_mote", "#ffe6b0", kind="glow", alpha=.3)


# ---------------------------------------------------------------- the figures of the scene (outlines in metres)
def _hauler(v):
    """one hauling man, walking right and leaning into the rope; feet on y = 0, 1 high. v = 0 long stride, 1 shorter"""
    s = (1.0, .74)[v]
    skin = [
        strip([(.02, .50), (.15 * s + .02, .27), (.16 * s + .03, .05)], [.105, .08, .058]),          # front leg
        [(.10 * s + .02, 0), (.27 * s + .04, 0), (.27 * s + .04, .032), (.19 * s + .04, .072), (.10 * s + .02, .072)],
        strip([(-.02, .50), (-.12 * s, .28), (-.22 * s, .09)], [.105, .08, .058]),                   # back leg, heel lifted
        [(-.27 * s - .01, .075), (-.21 * s - .01, 0), (-.10 * s - .01, 0), (-.10 * s, .04), (-.19 * s, .115)],
        [(-.075, .47), (.075, .45), (.19, .70), (.225, .80), (.16, .865), (.07, .845), (.0, .70)],  # trunk
        strip([(.15, .82), (.225, .885)], .072),
        ell(.243, .908, .066, .074, 12),
        strip([(.17, .80), (.29, .71 - .02 * v), (.36, .605)], [.062, .05, .046]),                  # front arm to the rope
        strip([(.10, .825), (-.01, .70 + .02 * v), (-.115, .605)], [.062, .05, .046]),              # rear arm to the rope
    ]
    kilt = [[(-.092, .535), (.088, .505), (.155 * s + .01, .36), (.03, .30), (-.125 * s - .01, .335)]]
    hair = [np.vstack([ell(.243, .908, .078, .086, 9, 35, 215), [(.225, .905)]])]
    return dict(skin=skin, kilt=kilt, hair=hair)


def _pourer():
    """the man with the jar: bent over the edge of the base, both hands on the tilted jar; feet on y = 0, standing height 1"""
    skin = [
        strip([(.0, .50), (-.06, .27), (-.10, .05)], [.115, .088, .062]),
        [(-.17, 0), (.0, 0), (.0, .04), (-.06, .075), (-.17, .075)],
        strip([(.02, .50), (.11, .28), (.10, .05)], [.115, .088, .062]),
        [(.05, 0), (.24, 0), (.24, .036), (.16, .075), (.05, .075)],
        [(-.075, .50), (.06, .415), (.33, .595), (.375, .68), (.30, .765), (.20, .745), (-.02, .61)],   # the bent trunk
        strip([(.32, .70), (.41, .745)], .078),
        [(.40, .845), (.47, .848), (.515, .815), (.526, .782), (.560, .745), (.532, .732), (.536, .708), (.518, .698), (.515, .672), (.482, .662), (.43, .690), (.385, .735), (.372, .80)],   # head in profile: brow, nose, lips, chin
        ell(.535, .512, .036, .030, 10),                                                           # far fist
        strip([(.30, .705), (.43, .575), (.53, .515)], [.064, .052, .046]),                           # far arm
    ]
    arm = [strip([(.335, .665), (.45, .51), (.565, .445)], [.068, .054, .05]), ell(.572, .440, .038, .031, 10)]                        # near arm, over the jar
    kilt = [[(-.095, .565), (.088, .44), (.175, .315), (-.135, .29)]]
    belt = [strip([(-.095, .555), (.085, .432)], .03)]
    hair = [np.vstack([ell(.452, .768, .084, .09, 10, 22, 205, rot=0), [(.44, .775)]])]
    eye = [ell(.487, .772, .010, .010, 8), strip([(.455, .800), (.512, .797)], .008)]
    white = [ell(.485, .772, .025, .012, 10, rot=-8)]
    jar = [ell(.655, .395, .165, .108, 18, rot=-35), strip([(.755, .325), (.80, .293), (.835, .268)], [.085, .10, .135])]
    band = [strip([(.60, .315), (.71, .475)], .03), strip([(.693, .277), (.775, .392)], .018)]
    return dict(skin=skin, arm=arm, kilt=kilt, belt=belt, hair=hair, eye=eye, white=white, jar=jar, band=band)


def _colossus(B):
    """the seated stone giant, its throne, base slab and sledge; origin = back end of the base, on its top"""
    at = (GX0, GY0)
    R = lambda mat, polys, depth, bev=.007, line=0.0, rnd=0: B.rel(mat, polys, depth, bev, at, line=line, rnd=rnd)
    hd = lambda P: (np.asarray(P, float) - [.40, 1.04]) * 1.2 + [.40, 1.04]      # the head is drawn a fifth larger than life, as the old painters did
    R("wood", [[(-.12, -.24), (1.72, -.24), (1.85, -.215), (1.93, -.15), (1.965, -.05), (1.905, -.04), (1.86, -.115), (1.78, -.14), (-.12, -.14)]], .028, line=.008)
    R("wood2", [rect(x - .045, -.222, x + .045, -.158) for x in (.14, .62, 1.10, 1.58)], .038, .004)
    R("stone2", [rect(0, -.14, 1.80, 0)], .036)
    R("gold", [rect(.0, -.034, 1.80, -.008)], .046, .003)
    R("blue", [rect(x, -.118, x + .09, -.058) for x in np.arange(.05, 1.70, .18)], .046, .003)
    R("rope", [rect(x - .014, -.236, x + .014, .0) for x in (.33, .37, .86, .90, 1.36, 1.40)], .056, .004)
    R("gold", [[(.06, 0), (.60, 0), (.60, .50), (.20, .50), (.20, .74), (.06, .74)]], .030, line=.008)
    R("blue", [rect(.105, .045, .555, .455)], .038, .004)
    R("red", [rect(.155, .095, .505, .405)], .046, .004)
    R("green", [rect(.215, .155, .445, .345)], .054, .004)
    R("stone", [
        [(.24, .50), (.84, .50), (.90, .56), (.90, .70), (.84, .72), (.30, .72), (.22, .64)],                                        # thigh
        [(.73, .58), (.90, .58), (.885, .10), (.75, .10)],                                                                          # shin
        [(.73, 0), (1.03, 0), (1.06, .035), (1.0, .075), (.89, .115), (.73, .115)],                                                 # foot
        [(.22, .62), (.46, .62), (.495, .80), (.515, .94), (.47, 1.02), (.36, 1.05), (.25, 1.02), (.205, .90)],                     # trunk
        rect(.34, 1.02, .46, 1.10),
        hd([(.40, 1.065), (.455, 1.062), (.49, 1.085), (.50, 1.12), (.497, 1.14), (.527, 1.15), (.50, 1.175), (.495, 1.21), (.47, 1.245), (.42, 1.26), (.36, 1.25), (.33, 1.20), (.33, 1.11), (.36, 1.07)]),
    ], .040, line=.008, rnd=2)
    R("kilt", [[(.235, .52), (.80, .52), (.80, .725), (.31, .725), (.225, .65)]], .048, .005)
    R("line", [rect(x - .004, .535, x + .004, .715) for x in (.37, .46, .55, .64, .73)], .056, .002)
    R("red", [[(.213, .655), (.47, .665), (.478, .705), (.208, .70)]], .058, .004)
    R("green", [[(.40, 1.03), (.478, 1.018), (.52, .945), (.508, .895), (.458, .885), (.418, .935)]], .048, .005, rnd=1)                    # the broad collar
    R("gold", [strip([(.424, .925), (.462, .875), (.514, .888)], .014)], .058, .003)
    R("stone", [strip([(.345, .97), (.41, .76)], [.11, .09]), strip([(.41, .775), (.76, .775)], [.09, .07]), [(.74, .74), (.90, .74), (.918, .775), (.90, .81), (.74, .81)]], .070, line=.007, rnd=2)
    R("blue", [rect(.682, .737, .716, .813)], .078, .003)
    R("blue", [hd([(.495, 1.215), (.48, 1.27), (.42, 1.305), (.33, 1.30), (.255, 1.25), (.225, 1.16), (.215, 1.06), (.20, .98), (.31, .98), (.335, 1.08), (.35, 1.16), (.39, 1.195), (.45, 1.205)])], .056, .006, line=.006, rnd=2)
    R("gold", [hd(strip([a, b], .014)) for a, b in (((.238, 1.20), (.468, 1.238)), ((.232, 1.14), (.352, 1.166)), ((.226, 1.08), (.33, 1.096)), ((.216, 1.02), (.312, 1.032)), ((.30, 1.278), (.452, 1.272)))], .064, .003)
    R("gold", [hd([(.485, 1.20), (.525, 1.215), (.537, 1.262), (.512, 1.25), (.50, 1.225)])], .064, .004)
    R("black", [hd([(.447, 1.068), (.488, 1.072), (.484, .99), (.462, .99)])], .060, .004)
    R("black", [hd(ell(.458, 1.166, .023, .0095, 8)), hd(strip([(.43, 1.187), (.488, 1.192)], .007)), hd(strip([(.47, 1.103), (.497, 1.107)], .006))], .050, .002)


def _signs():
    """invented picture signs in a 1 x 1 cell; none of them is a real letter"""
    zig = strip([(-.42, -.1), (-.21, .12), (0, -.1), (.21, .12), (.42, -.1)], .13)
    snake = strip([(x, .12 * math.sin(x * 9)) for x in np.linspace(-.42, .42, 9)], .11)
    reed = [strip([(-.04, -.46), (-.02, 0), (.0, .46)], .06), [(.0, .46), (.20, .30), (.24, .02), (.02, -.14)]]
    jar = [[(-.12, .46), (.12, .46), (.09, .30), (.26, .10), (.24, -.22), (.10, -.45), (-.10, -.45), (-.24, -.22), (-.26, .10), (-.09, .30)]]
    eye = [[(-.46, .02), (-.22, .20), (.05, .24), (.30, .12), (.46, -.02), (.22, -.14), (-.05, -.17), (-.28, -.10)], strip([(.02, -.15), (.0, -.42)], .07), strip([(-.12, -.15), (-.30, -.34)], .06)]
    feather = [[(-.06, -.46), (.05, -.46), (.10, -.05), (.20, .22), (.14, .42), (-.02, .47), (-.16, .32), (-.14, .02)]]
    loaf = [[(-.44, -.16), (.44, -.16), (.38, .04), (.18, .17), (-.18, .17), (-.38, .04)]]
    sandal = [[(-.44, -.10), (-.30, -.20), (.10, -.14), (.36, -.18), (.46, -.02), (.34, .14), (.10, .10), (-.30, .16), (-.44, .08)]]
    fish = [[(-.46, .18), (-.28, .02), (-.05, .20), (.22, .16), (.45, .0), (.22, -.17), (-.05, -.19), (-.28, -.04), (-.46, -.18), (-.38, .0)]]
    lotus = [[(0, .44), (.13, .20), (.38, .34), (.28, -.02), (.06, -.16), (.05, -.46), (-.05, -.46), (-.06, -.16), (-.28, -.02), (-.38, .34), (-.13, .20)]]
    bird = [[(-.4, -.05), (-.2, .15), (.1, .2), (.2, .42), (.34, .42), (.45, .32), (.34, .28), (.3, .05), (.12, -.15), (.12, -.45), (.02, -.45), (.02, -.2), (-.2, -.2)]]
    beetle = [ell(0, -.06, .24, .30, 12), ell(0, .32, .15, .11, 9), strip([(-.18, .10), (-.42, .30)], .06), strip([(.18, .10), (.42, .30)], .06), strip([(-.20, -.18), (-.40, -.38)], .06), strip([(.20, -.18), (.40, -.38)], .06)]
    return [[ell(0, 0, .33, .33, 14)], [zig], [snake], reed, jar, eye, feather, loaf, sandal, fish, lotus, bird, beetle, bird, reed, lotus]


def _owner():
    """the tomb owner, standing with a staff, facing +x; feet on y = 0, 1 high"""
    skin = [
        strip([(-.02, .50), (-.06, .26), (-.08, .045)], [.10, .078, .056]), [(-.13, 0), (.06, 0), (.06, .03), (-.02, .062), (-.13, .062)],
        strip([(.03, .50), (.12, .26), (.16, .045)], [.10, .078, .056]), [(.10, 0), (.30, 0), (.30, .03), (.22, .062), (.10, .062)],
        [(-.09, .50), (.09, .50), (.12, .66), (.175, .80), (.05, .845), (-.125, .80), (-.11, .66)],
        rect(-.005, .82, .07, .875),
        [(.0, .86), (.07, .855), (.098, .875), (.10, .905), (.122, .915), (.10, .935), (.092, .97), (.04, .985), (-.02, .965), (-.03, .90)],
        strip([(.15, .79), (.24, .665), (.335, .70)], [.056, .05, .046]),
        strip([(-.10, .79), (-.135, .62), (-.12, .455)], [.056, .05, .046]),
    ]
    kilt = [[(-.112, .525), (.10, .525), (.215, .25), (.06, .22), (-.135, .225)]]
    green = [[(-.105, .805), (.16, .805), (.10, .735), (-.05, .725)]]
    hair = [[(.095, .955), (.045, .998), (-.03, .99), (-.072, .935), (-.078, .835), (-.02, .835), (-.02, .90), (.03, .938), (.09, .942)]]
    staff = [rect(.33, 0, .352, 1.0)]
    belt = [rect(-.112, .50, .10, .535)]
    return dict(skin=skin, kilt=kilt, green=green, hair=hair, wood=staff, red=belt)


# ---------------------------------------------------------------- what every wall carries: dado, band of signs, frieze
def _dress(G, x0, x1, seed=1, band=True, shadow=True):
    """the painted dado, the band of signs and the frieze along one stretch of wall (wall metres: x along it, z out of it)"""
    B, w, xm = _Bag(), x1 - x0, (x0 + x1) / 2
    G.add(box(w, .78, .03, .008), "tb_dado", (xm, 0, .015), shadow=shadow)
    n = int(w / .26)                                               # the dado is cut like a niched palace front: upright strips between two rails
    xs = xm + (np.arange(n) - (n - 1) / 2) * (w / n)
    G.add(_join([many(box(.13, .50, .024, .01), [((x, .13, .042), (0, 0, 0), 1.0) for x in xs]), many(box(.05, .40, .016, .006), [((x, .18, .062), (0, 0, 0), 1.0) for x in xs]),
                 box(w, .075, .034, .01).move((xm, .665, .047)), box(w, .10, .04, .012).move((xm, 0, .05))]), "tb_dado", shadow=shadow)
    for y, h, d, c in ((.80, .06, .022, "gold"), (.875, .012, .014, "black"), (.90, .05, .022, "red")):
        B.put(c, box(w, h, d, .004).move((xm, y, d / 2)))
    r = np.random.default_rng(seed)
    if band:
        for y in (BAND_Y[0] - .02, BAND_Y[1]):
            B.put("blue", box(w, .02, .018, .004).move((xm, y, .009)))
        S_ = _signs()
        cell, ym = .168, (BAND_Y[0] + BAND_Y[1]) / 2
        n = int((w - .1) / cell)
        xs = xm + (np.arange(n) - (n - 1) / 2) * cell
        for i, x in enumerate(xs):
            if i % 7 == 6:                                         # a dividing bar between groups
                B.put("black", box(.012, BAND_Y[1] - BAND_Y[0] - .03, .012, .003).move((x, BAND_Y[0] + .015, .006)))
                continue
            c = ("blue", "red", "green", "black")[int(r.integers(0, 4))]
            if r.random() < .34:                                   # two small signs, one above the other
                for dy in (-.062, .062):
                    B.rel(c, S_[int(r.integers(0, len(S_)))], .016, .003, (x, ym + dy), .105)
                    c = ("blue", "red", "green", "black")[int(r.integers(0, 4))]
            else:
                B.rel(c, S_[int(r.integers(0, len(S_)))], .018, .003, (x, ym), .17)
    # the frieze: pointed bundles standing side by side, each on a red disc
    B.put("red", box(w, .022, .02, .004).move((xm, FRIEZE_Y[0] - .012, .01)))
    u, h = .152, FRIEZE_Y[1] - FRIEZE_Y[0] - .02
    n = int(w / u)
    leaf = relief(np.array([(-.38, .30), (-.33, 1.15), (0, 2.0), (.33, 1.15), (.38, .30), (.2, .12), (-.2, .12)]) * [u * 1.05, h / 2], .022, .005)
    disc = relief(ell(0, .34 * h / 2, .2 * u, .2 * u, 10), .032, .004)
    tie = relief(rect(-.3 * u, 1.02 * h / 2, .3 * u, 1.14 * h / 2), .030, .003)
    xs = xm + (np.arange(n) - (n - 1) / 2) * u
    B.put("blue", many(leaf, [((x, FRIEZE_Y[0] + .012, 0), (0, 0, 0), 1.0) for x in xs[::2]]))
    B.put("green", many(leaf, [((x, FRIEZE_Y[0] + .012, 0), (0, 0, 0), 1.0) for x in xs[1::2]]))
    B.put("red", many(disc, [((x, FRIEZE_Y[0] + .012, 0), (0, 0, 0), 1.0) for x in xs]))
    B.put("gold", many(tie, [((x, FRIEZE_Y[0] + .012, 0), (0, 0, 0), 1.0) for x in xs]))
    B.flush(G, shadow=shadow)


def _border(B, x, y0, y1, w=.10):
    """a ladder of coloured blocks up the end of a wall"""
    n = int((y1 - y0) / .105)
    h = (y1 - y0) / n
    for k in range(n):
        B.put(("blue", "gold", "red", "green")[k % 4], box(w - .012, h - .014, .02, .005).move((x, y0 + k * h + .007, .01)))


# ---------------------------------------------------------------- the scene wall
def scene(S):
    """the hauling scene on the back wall"""
    G, B = _G(S, (0, 0, WALL_Z)), _Bag()
    _dress(G, -WALL_W / 2, WALL_W / 2, 3)
    for s in (-1, 1):
        _border(B, s * (WALL_W / 2 - .055), .985, BAND_Y[0] - .03)
    # ground line under the statue and the bottom row, and a line under every other row
    B.put("line", box(WALL_W - .23, .016, .018, .004).move((0, ROW_Y[0] - .016, .009)))
    xa, xb = ROW_X[0] - .2, WALL_W / 2 - .115
    for y in ROW_Y[1:]:
        B.put("line", box(xb - xa, .014, .018, .004).move(((xa + xb) / 2, y - .014, .009)))
    # 4 x 43 haulers: two outlines, two skin tones, two heights off the wall, so neighbours overlap like in the old paintings
    tpl = []
    for v in (0, 1):
        H, d = _hauler(v), (.022, .034)[v]
        tpl.append({k: _join([relief(soft(p, 1) * MAN_H, d + dd, .003) for p in H[k]]) for k, dd in (("skin", 0), ("kilt", .009), ("hair", .007))})
    r, sp = np.random.default_rng(43), ([], [])
    for i, y in enumerate(ROW_Y):
        for j in range(MEN):
            sp[(i + j) % 2].append(((ROW_X[0] + j * PITCH + r.uniform(-.004, .004), y, 0), (0, 0, 0), 1.0))
    assert len(sp[0]) + len(sp[1]) == 172
    B.put("skin", many(tpl[0]["skin"], sp[0]))
    B.put("skin2", many(tpl[1]["skin"], sp[1]))
    for k in ("kilt", "hair"):
        B.put(k, many(tpl[0][k], sp[0]))
        B.put(k, many(tpl[1][k], sp[1]))
    # one rope per row: along the hands, down to the knot, on to the nose of the sledge
    for i, y in enumerate(ROW_Y):
        hy = y + .605 * MAN_H
        a_, b_, c_ = np.array(KNOT[:2]), np.array([ROW_X[0] - .32, hy - .03]), np.array([ROW_X[0] - .06, hy])
        path = [tuple((1 - q) ** 2 * a_ + 2 * q * (1 - q) * b_ + q * q * c_) for q in np.linspace(0, 1, 10)] + [(ROW_X[1] + .15, hy)]
        B.rel("rope", [strip(path, .019)], .056, .004, line=.005)
    B.rel("rope", [strip([(GX0 + 1.935, GY0 - .07), ((GX0 + 1.935 + KNOT[0]) / 2, KNOT[1] - .06), (KNOT[0], KNOT[1])], .032)], .034, .005, line=.005)
    B.rel("rope", [ell(KNOT[0], KNOT[1], .046, .046, 12)], .062, .006)
    _colossus(B)
    # the pouring man on the front of the base
    P_, at, h = _pourer(), (GX0 + 1.62, GY0), .52
    for k, mat, d in (("skin", "skin", .052), ("arm", "skin", .062), ("kilt", "kilt", .061), ("belt", "red", .069), ("hair", "hair", .060), ("white", "kilt", .058), ("eye", "black", .064), ("jar", "jar", .044), ("band", "wood2", .052)):
        B.rel(mat, P_[k], d, .0045 if k not in ("eye", "white", "band", "belt") else .002, at, h, line=.006 if k in ("skin", "arm", "kilt", "hair", "jar") else 0, rnd=2 if k in ("skin", "arm", "jar") else 1 if k in ("kilt", "hair") else 0)
    # the water: three wavy lines from the lip of the jar to the ground, then a zigzag puddle in front of the sledge
    lip = (at[0] + .842 * h, at[1] + .262 * h)
    B.rel("wet", [rect(-3.06, 1.001, -2.33, 1.016)], .024, .003)
    B.rel("water", [soft(ell(-2.76, 1.030, .27, .030, 16), 1)], .034, .004)
    for k in (-1, 0, 1):
        ys = np.linspace(lip[1] + .012 * k, ROW_Y[0] + .03, 24)
        f = (lip[1] - ys) / (lip[1] - ROW_Y[0])
        xs = lip[0] + .008 + .046 * k * (.5 + .9 * f) + .013 * np.sin(ys * 2 * math.pi / .135 + .5) * np.clip(f * 6, 0, 1) + .03 * f
        B.rel("water", [strip(np.c_[xs, ys], .026)], .052, .004)
        B.rel("water2", [strip(np.c_[xs, ys], .009)], .058, .002)
    B.rel("water2", [strip([(-2.96 + .4 * q / 12, 1.030 + .008 * (1 if q % 2 else -1)) for q in range(13)], .009)], .042, .002)
    S_, r = _signs(), np.random.default_rng(31)                  # columns of signs over him, as a caption stands over a figure in the old paintings
    for k in range(5):
        x = -3.94 + .23 * k
        B.put("black", box(.011, .76, .012, .003).move((x, 1.87, .006)))
        if k < 4:
            for q in range(4):
                B.rel(("blue", "red", "green", "black")[int(r.integers(0, 4))], S_[int(r.integers(0, len(S_)))], .018, .003, (x + .115, 1.965 + .19 * q), .165)
    B.rel("water", [ell(x, y, .010, .016, 8) for x, y in ((-2.955, 1.27), (-2.72, 1.215), (-2.985, 1.13), (-2.69, 1.12))], .036, .003)
    B.flush(G)


# ---------------------------------------------------------------- things in the room
def _lamp(S, x, z, fy):
    """an oil lamp on a tall stand; fy = height of the foot of its flame"""
    top = fy - .045
    S.add(lathe([(.15, 0), (.155, .03), (.09, .06), (.045, .12), (.03, .20), (.026, top * .45), (.042, top * .47), (.042, top * .50), (.024, top * .52), (.022, top - .22), (.04, top - .20), (.04, top - .17), (.024, top - .15),
                 (.03, top - .08), (.085, top - .03), (.115, top), (.001, top)], 16), "tb_bronze", (x, 0, z))
    S.add(lathe([(.03, 0), (.10, .012), (.132, .045), (.138, .062), (.12, .062), (.09, .03), (.001, .022)], 18), "tb_clay", (x, top, z))
    S.add(cyl(.085, .004, seg=14), "tb_oil", (x, top + .034, z), shadow=False)
    S.add(cyl(.008, .03, seg=6), "tb_soot", (x, top + .03, z), shadow=False)
    S.add(lathe([(.001, 0), (.016, .012), (.021, .032), (.013, .062), (.001, .095)], 10), "tb_flame", (x, fy, z), shadow=False)
    S.lamp((x, fy + .10, z + .35), "#ffac5c", 3.2, 7.0, ("tomb",))


def _jar(kind, s=1.0):
    P = dict(
        tall=[(.001, 0), (.05, .02), (.13, .22), (.17, .46), (.15, .68), (.085, .80), (.075, .88), (.10, .91), (.10, .93), (.07, .93), (.06, .89), (.001, .88)],
        pot=[(.001, 0), (.10, .0), (.19, .10), (.215, .22), (.18, .34), (.12, .39), (.135, .43), (.135, .45), (.105, .45), (.095, .41), (.001, .40)],
        slim=[(.001, 0), (.07, 0), (.075, .03), (.05, .07), (.075, .30), (.105, .52), (.085, .66), (.05, .72), (.06, .80), (.11, .84), (.11, .86), (.05, .86), (.04, .80), (.001, .80)],
        bowl=[(.001, 0), (.07, 0), (.16, .07), (.19, .12), (.175, .12), (.15, .085), (.001, .03)])[kind]
    return lathe([(a * s, b * s) for a, b in P], 16)


def _props(S):
    r = np.random.default_rng(77)
    # jars in the back left corner, on ring stands, with painted bands and clay stoppers
    stand = lathe([(.14, 0), (.15, .02), (.11, .07), (.12, .09), (.09, .09), (.085, .07), (.115, .02), (.11, 0)], 14)
    stopper = lathe([(.075, 0), (.085, .03), (.05, .11), (.001, .13)], 10)
    tall, pot, slim = [], [], []
    for x, z, k, s in ((-4.82, -2.35, "tall", .92), (-4.45, -2.42, "tall", .80), (-4.86, -1.85, "pot", 1.1), (-4.5, -1.95, "slim", .9), (-4.84, -1.3, "tall", .93), (-4.52, -1.45, "pot", .8),
                       (4.78, -2.45, "tall", 1.05), (4.83, -1.95, "slim", 1.0), (4.42, -2.5, "pot", .95), (-4.82, 4.6, "pot", 1.2), (-4.5, 5.1, "tall", .9), (4.8, 5.3, "tall", 1.0), (4.5, 5.9, "pot", 1.0)):
        y = .07 * s if k == "tall" else 0
        (tall if k == "tall" else pot if k == "pot" else slim).append((_jar(k, s).move((x, y, z), (r.uniform(-3, 3), r.uniform(0, 360), 0))))
        if k == "tall":
            S_ = stand.move((x, 0, z), scale=s)
            pot.append(S_)
            pot.append(stopper.move((x, y + .86 * s, z), scale=s))
    S.add(_join(tall), "tb_clay")
    S.add(_join(pot), "tb_clay2")
    S.add(_join(slim), "tb_lime")
    bands = [lathe([(.172 * s, 0), (.176 * s, .012), (.172 * s, .024)], 16).move((x, .07 * s + .44 * s, z)) for x, z, s in ((-4.82, -2.35, .92), (-4.45, -2.42, .80), (-4.84, -1.3, .93), (4.78, -2.45, 1.05), (-4.5, 5.1, .9), (4.8, 5.3, 1.0))]
    S.add(_join(bands), "tb_blue")
    # the offering table: a stone slab on two blocks, loaves, a cone loaf, a bowl of figs, a goose-shaped jar, leeks
    g = _G(S, (3.35, 0, -2.05), -6)
    g.add(box(1.25, .10, .62, .02), "tb_lime", (0, .40, 0))
    g.add(box(1.31, .035, .68, .012), "tb_granite", (0, .50, 0))
    g.add(box(.22, .40, .50, .02).move((-.42, 0, 0)) + box(.22, .40, .50, .02).move((.42, 0, 0)), "tb_lime")
    loaf = lathe([(.001, 0), (.13, 0), (.15, .025), (.13, .055), (.001, .065)], 14)
    cone = lathe([(.001, 0), (.075, 0), (.08, .02), (.03, .24), (.001, .27)], 12)
    g.add(_join([loaf.move((-.40, .535, .02)), loaf.move((-.39, .60, .03), (4, 30, 0), .92), loaf.move((-.41, .66, .02), (-3, 70, 0), .84), loaf.move((-.08, .535, .16), scale=.8), cone.move((-.1, .535, -.14)), cone.move((.08, .535, -.17), scale=.85)]), "tb_bread")
    g.add(_jar("bowl").move((.16, .535, .08)) + _jar("bowl", .7).move((.48, .535, -.15)), "tb_clay")
    g.add(many(sphere(.03, 8, 6), [((.16 + .07 * math.cos(a), .60 + .02 * (k % 2), .08 + .07 * math.sin(a)), (0, 0, 0), r.uniform(.8, 1.1)) for k, a in enumerate(np.linspace(0, 6.28, 7, endpoint=False))] + [((.16, .64, .08), (0, 0, 0), 1.0)]), "tb_red")
    g.add(_jar("slim", .62).move((.45, .535, .12)), "tb_blue")
    g.add(many(cyl(.012, .46, .006, 6), [((.20 + .02 * k, .55 + .008 * (k % 2), -.20 - .015 * k), (90, 100 + 4 * k, 0), 1.0) for k in range(5)]), "tb_green")
    g.add(many(sphere(.022, 6, 5), [((.20 + .02 * k - .0, .55 + .008 * (k % 2), -.20 - .015 * k), (0, 0, 0), 1.0) for k in range(5)]), "tb_kilt")
    S.spot("tb_table", g.world((0, 0, 1.0)))
    # the wooden chest with a gabled lid, corner posts, rails, knobs and a cord
    g = _G(S, (4.38, 0, 1.9), -84)
    g.add(box(.92, .40, .50, .012), "tb_timber", (0, .10, 0))
    g.add(_join([box(.07, .56, .07, .01).move((sx * .46, 0, sz * .25)) for sx in (-1, 1) for sz in (-1, 1)] + [box(.96, .05, .03, .008).move((0, y, sz * .26)) for y in (.10, .45) for sz in (-1, 1)]
                + [box(.03, .05, .52, .008).move((sx * .47, y, 0)) for y in (.10, .45) for sx in (-1, 1)]), "tb_wood2")
    gable = relief([(-.27, 0), (.27, 0), (.27, .03), (0, .13), (-.27, .03)], .98, .008).move((0, .50, 0), (0, 90, 0)).move((-.49, 0, 0))
    g.add(gable, "tb_timber")
    g.add(many(box(.06, .06, .012, .004), [((-.36 + .09 * k, .24, .257), (0, 0, 0), 1.0) for k in range(9)][::2]), "tb_blue")
    g.add(many(box(.06, .06, .012, .004), [((-.36 + .09 * k, .24, .257), (0, 0, 0), 1.0) for k in range(9)][1::2]), "tb_gold")
    g.add(lathe([(.012, 0), (.012, .02), (.03, .03), (.03, .045), (.001, .05)], 10).move((0, .40, .26), (90, 0, 0)) + lathe([(.012, 0), (.012, .02), (.03, .03), (.03, .045), (.001, .05)], 10).move((0, .575, .20), (60, 0, 0)), "tb_bronze")
    g.add(tube([(0, .42, .295), (.02, .47, .30), (0, .55, .27), (-.01, .60, .24)], .007, 5), "tb_rope")
    # the reed basket: ribbed coils, a lid leaning against it
    g = _G(S, (4.25, 0, .75), 20)
    prof = [(.001, 0), (.20, 0)]
    for k in range(9):
        y, rr = .02 + .04 * k, .205 + .05 * math.sin(k / 8 * 2.2)
        prof += [(rr + .012, y), (rr + .012, y + .016), (rr, y + .032)]
    prof += [(.20, .385), (.001, .36)]
    g.add(lathe(prof, 18), "tb_weave")
    g.add(lathe([(.001, .0), (.23, 0), (.235, .02), (.15, .07), (.04, .10), (.04, .13), (.001, .135)], 18), "tb_weave", (.36, .21, .05), (0, 0, -68))
    g.add(many(sphere(.035, 8, 6, 1.25), [((r.uniform(-.1, .1), .37, r.uniform(-.1, .1)), (0, 0, 0), 1.0) for _ in range(7)]), "tb_bread")


def _dust(S):
    """sand drifted in along the walls, pebbles, potsherds"""
    r = np.random.default_rng(5)
    lump = lathe([(1.0, 0), (.9, .12), (.72, .40), (.48, .72), (.22, .93), (.001, 1.0)], 18)
    sp = []
    for _ in range(46):
        side = int(r.integers(0, 4))
        t = r.uniform(-1, 1)
        x, z = ((-5.2 + r.uniform(0, .25), 2.1 + t * 5.0), (5.2 - r.uniform(0, .25), 2.1 + t * 5.0), (t * 5.0, WALL_Z + .05 + r.uniform(0, .2)), (t * 5.0, FRONT_Z - .05 - r.uniform(0, .25)))[side]
        if side == 3 and abs(x) < 1.1:
            continue
        a = r.uniform(.18, .55)
        sp.append(((x, -.004, z), (0, r.uniform(0, 360), 0), (a, r.uniform(.025, .06), a * r.uniform(.5, .9))))
    for x, z in ((-5.1, -2.85), (5.1, -2.85), (-5.05, 7.0), (5.05, 7.0), (-1.2, 6.95), (1.25, 6.9)):
        sp.append(((x, -.004, z), (0, r.uniform(0, 360), 0), (r.uniform(.5, .8), r.uniform(.07, .12), r.uniform(.4, .6))))
    S.add(many(lump, sp), "tb_dust")
    peb = sphere(1, 6, 4, .6).flat()
    pts = [(r.uniform(-5.0, 5.0), r.uniform(-2.8, 7.0)) for _ in range(150)]
    pts = [(x, z) for x, z in pts if abs(x) > 3.4 or z < -2.3 or z > 6.3 or r.random() < .12]
    S.add(many(peb, [((x, .004, z), (r.uniform(0, 40), r.uniform(0, 360), 0), r.uniform(.012, .04)) for x, z in pts]), "tb_rock")
    S.add(many(box(.07, .008, .05, .002), [((x + .1, .003, z - .1), (r.uniform(-8, 8), r.uniform(0, 360), r.uniform(-8, 8)), r.uniform(.5, 1.3)) for x, z in pts[::4]]), "tb_clay")


def _pillar(S, x, z, h):
    g, B = _G(S, (x, 0, z)), _Bag()
    g.add(box(.96, .14, .96, .03), "tb_lime")
    g.add(box(.72, h - .28, .72, .02), "tb_plaster", (0, .14, 0))
    g.add(box(.92, .14, .92, .03), "tb_lime", (0, h - .14, 0))
    S_, r = _signs(), np.random.default_rng(int(abs(x) * 10 + z))
    for yaw in (0, 90, 180, 270):
        f = _G(S, g.world((.36 * math.sin(math.radians(yaw)), 0, .36 * math.cos(math.radians(yaw)))), yaw)
        b = _Bag()
        for y, c, hh in ((.20, "black", .10), (.32, "gold", .05), (.39, "red", .05), (h - .50, "blue", .05), (h - .43, "gold", .05), (h - .36, "green", .05), (h - .29, "red", .05)):
            b.put(c, box(.70, hh, .016, .004).move((0, y, .008)))
        for s in (-1, 1):
            b.put("blue", box(.016, h - 1.12, .014, .003).move((s * .14, .52, .007)))
        for k in range(int((h - 1.2) / .26)):
            b.rel(("blue", "red", "green", "black")[int(r.integers(0, 4))], S_[int(r.integers(0, len(S_)))], .018, .003, (0, .68 + .26 * k), .21)
        for mat, ms in b.items():
            B.setdefault(mat, []).extend(m.move(f.at, (0, yaw, 0)) for m in ms)
    for mat, ms in B.items():
        S.add(_join(ms), "tb_" + mat)


def _false_door(G):
    """a stone false door: a niche inside stepped jambs, a drum, a lintel and a flared cornice"""
    G.add(box(1.70, 2.36, .08, .02), "tb_granite", (0, 0, .04))
    G.add(_join([box(.26, 2.10, .07, .015).move((s * .66, 0, .115)) for s in (-1, 1)] + [box(1.58, .24, .07, .015).move((0, 1.86, .115))]), "tb_granite")
    G.add(_join([box(.20, 1.80, .06, .012).move((s * .40, 0, .11)) for s in (-1, 1)] + [box(1.0, .20, .06, .012).move((0, 1.62, .11))]), "tb_lime")
    G.add(box(.42, 1.52, .02, .004), "tb_soot", (0, .0, .09))
    G.add(cyl(.085, .56, seg=14).move((.28, 1.46, .13), (0, 0, 90)), "tb_granite")
    G.add(tube([(-.87, 0, .10), (-.87, 2.38, .10), (.87, 2.38, .10), (.87, 0, .10)], .04, 8), "tb_lime")
    cav = [(.0, 0), (.10, 0), (.115, .10), (.17, .20), (.21, .22), (.21, .26), (.0, .26)]
    G.add(relief(cav, 1.86, .006).move((0, 0, 0), (0, -90, 0)).move((.93, 2.42, 0)), "tb_granite")
    B, S_, r = _Bag(), _signs(), np.random.default_rng(12)
    for s in (-1, 1):
        for k in range(8):
            B.rel(("gold", "blue")[k % 2], S_[int(r.integers(0, len(S_)))], .012, .003, (s * .66, .22 + .22 * k), .15, .15)
    for k in range(7):
        B.rel("gold", S_[int(r.integers(0, len(S_)))], .012, .003, (-.6 + .2 * k, 1.98), .15, .15)
    B.flush(G)
    G.add(box(.9, .07, .5, .015), "tb_lime", (0, 0, .42))
    G.add(lathe([(.001, 0), (.11, 0), (.125, .02), (.11, .045), (.001, .05)], 12).move((-.2, .07, .42)) + lathe([(.001, 0), (.11, 0), (.125, .02), (.11, .045), (.001, .05)], 12).move((.18, .07, .5), scale=.8), "tb_bread")


def _room(S):
    W, H, z0, z1 = WALL_W, WALL_H, WALL_Z, FRONT_Z
    zm, D = (z0 + z1) / 2, z1 - z0
    # the rock the chapel is cut from (walls carry no shadow of the key light: it stands for the daylight coming in at the door)
    S.add(box(W + 1.2, H + .4, .6, 0), "tb_plaster", (0, 0, z0 - .3), shadow=False)
    for s in (-1, 1):
        S.add(box(.6, H + .4, D, 0), "tb_plaster", (s * (W / 2 + .3), 0, zm), shadow=False)
        S.add(box(W / 2 - .65 + .6, H + .4, .9, 0), "tb_plaster", (s * (.65 + (W / 2 - .65 + .6) / 2), 0, z1 + .45), shadow=False)
    S.add(box(1.34, H + .4 - 2.3, .9, 0), "tb_plaster", (0, 2.3, z1 + .45), shadow=False)
    S.add(box(W + 1.2, .4, D + 1.8, 0), "tb_ceil", (0, H, zm + .3), shadow=False)
    S.add(box(.62, .07, D, .015), "tb_gold", (0, H - .07, zm), shadow=False)
    S.add(box(.05, .09, D, .01).move((-.36, H - .09, zm)) + box(.05, .09, D, .01).move((.36, H - .09, zm)), "tb_red", shadow=False)
    # floor: real slabs, each a little higher or lower than its neighbour, on a dark bed
    S.add(box(W + 1.2, .05, D + 4, 0), "tb_joint", (0, -.075, zm + 1), shadow=False)
    r, sl = np.random.default_rng(21), ([], [], [])
    z = z0
    while z < z1 + 1.3:
        d = r.uniform(.72, 1.0)
        x = -W / 2 - r.uniform(0, .5)
        while x < W / 2:
            w = r.uniform(.8, 1.45)
            sl[int(r.integers(0, 3))].append(box(w - .016, .09, d - .016, .014).move((x + w / 2, -.09 - float(r.choice([0, .004, .008, .013])), z + d / 2), (r.uniform(-.25, .25), 0, r.uniform(-.25, .25))))
            x += w
        z += d
    for k, m in enumerate(sl):
        S.add(_join(m), "tb_floor_" + "abc"[k])
    # the doorway: jambs, lintel, drum; outside is only glare
    g = _G(S, (0, 0, z1), 180)
    g.add(_join([box(.26, 2.42, .09, .02).move((s * .80, 0, .045)) for s in (-1, 1)] + [box(2.0, .30, .11, .02).move((0, 2.30, .055))]), "tb_lime")
    g.add(cyl(.11, 1.3, seg=16).move((.65, 2.19, -.22), (0, 0, 90)), "tb_lime")
    g.add(box(1.94, .05, .13, .01), "tb_red", (0, 2.60, .065))
    S.add(Mesh([(8, -2.5, z1 + 1.7), (-8, -2.5, z1 + 1.7), (-8, 5.5, z1 + 1.7), (8, 5.5, z1 + 1.7)], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "tb_day", shadow=False)
    _dress(_G(S, (-W / 2, 0, zm), 90), -D / 2, D / 2, 5, shadow=False)      # no shadows from these: they would fall across the scene wall
    _dress(_G(S, (W / 2, 0, zm), -90), -D / 2, D / 2, 6, shadow=False)
    for s in (-1, 1):
        _dress(_G(S, (s * (.93 + (W / 2 - .93) / 2), 0, z1), 180), -(W / 2 - .93) / 2, (W / 2 - .93) / 2, 8 + s, shadow=False)
    # daylight: a pale patch on the floor and motes in it (no drawn shaft: a camera standing at the door would look through it)
    q = lambda a, b, c, d: Mesh([a, b, c, d], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
    a, b, c, d = (-.62, .02, z1 + .1), (.62, .02, z1 + .1), (1.25, .02, z1 - 3.0), (-.15, .02, z1 - 3.0)
    S.add(q(b, a, d, c), "tb_patch", shadow=False)
    r = np.random.default_rng(8)
    sp = []
    for _ in range(170):
        u, v, w = r.uniform(0, 1), r.uniform(0, 1), r.uniform(0, 1)
        top = np.array([-.62 + 1.24 * u, 2.28 * v, z1])
        end = np.array([-.15 + 1.4 * u, .03, z1 - 3.0])
        sp.append((top + (end - top) * (.52 + .48 * w), (0, 0, 0), r.uniform(.5, 1.4)))
    S.add(many(sphere(.004, 4, 3), sp), "tb_mote", shadow=False)
    S.lamp((.5, .45, z1 - 1.5), "#ffe4b8", 4.0, 6.5, ("tomb",))


def paintedtomb(S):
    """the place builder"""
    S.room = list(ROOM)
    mats(S)
    looks.dome(S, "tomb")
    _room(S)
    scene(S)
    # left wall: the tomb owner, larger than life; right wall: a false door
    g, B, O = _G(S, (-WALL_W / 2, 0, -.9), 90), _Bag(), _owner()
    for k in ("skin", "kilt", "green", "hair", "wood", "red"):
        B.rel(k, O[k], .05 + dict(skin=0, kilt=.012, green=.012, hair=.012, wood=.024, red=.022)[k], .008, (0, ROW_Y[0]), 1.62, line=.008 if k in ("skin", "kilt", "hair") else 0, rnd=2 if k in ("skin", "hair") else 0)
    B.put("line", box(1.6, .016, .018, .004).move((.1, ROW_Y[0] - .016, .009)))
    _border(B, -1.95, .985, BAND_Y[0] - .03)
    B.flush(g)
    _false_door(_G(S, (WALL_W / 2, 0, -.6), -90))
    for s in (-1, 1):
        _pillar(S, s * 1.9, PILLAR_Z, WALL_H - .35)
    S.add(box(WALL_W, .35, .78, .03), "tb_lime", (0, WALL_H - .35, PILLAR_Z), shadow=False)
    for x, fy, z in TORCHES:
        _lamp(S, x, z, fy)
    S.lamp(STATUE_LIGHT, "#ffc890", 1.7, 6.0, ("tomb",))
    _props(S)
    _dust(S)
    S.spot("tb_scholar", SCHOLAR)
    S.spot("tb_door", (0.0, 0.0, FRONT_Z - 1.1))
    S.spot("tb_mid", (0.0, 0.0, 1.0))
