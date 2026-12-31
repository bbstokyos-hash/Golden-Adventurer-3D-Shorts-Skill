"""A grass fighter airfield of the 1940s and the country lane beside it.

fighterfield(S) builds all of it. Metres, y up, the camera usually stands at +z and looks to -z.
  z  -4 .. -8    the flight line: six bays for fighters, 13 m apart, noses to +z
  z  +3 .. +5    worn service track in front of the noses
  z +11 .. +15   the country lane (x -112 .. 112): a wood with a bridge (x < -48), the open airfield (-46 .. 46), the gate with its barrier (x > 58)
  z +16 .. +20   loose things close to the lens, for speed
  z -20 .. -80   dispersal hut, windsock, perimeter track, hangar, watch office, huts, parked aircraft; then woods, fields, a village and hills
Every material and texture starts with af_. land(x, z) is the height people stand on.
"""
import math

import cv2
import numpy as np

import groundwork as G
import highsky as HV
import looks
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, sag, sheet, sphere, trs, tube

PI = math.pi
LANE_Z, LANE_W = 13.0, 4.0
BROOK_X = -72.0
BAYS = (-32.5, -19.5, -6.5, 6.5, 19.5, 32.5)
BAY_Z = -6.0
BAY_YAW = -78.0                                                   # a plane's nose is its own +x: this turns it to +z and a little to +x
TAU = 2 * PI


# ---------------------------------------------------------------- the lie of the land
def _s(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def brook_x(z):
    """middle of the brook; it runs straight where it passes under the lane"""
    z = np.asarray(z, float)
    return BROOK_X + 1.5 * np.sin(z * .16 + .5) * (1 - np.exp(-((z - LANE_Z) / 5.5) ** 2))


def bed(x, z):
    """height of the soil: flat, a brook 1.15 m deep in the wood, low waves behind the lane and far to the sides"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = np.abs(x - brook_x(z))
    y = -1.15 * (1 - _s((d - .95) / 1.75)) * _s((z + 25) / 5)
    return y + (.55 * G.vn(x, z, 17, 3) + .20 * G.vn(x, z, 6, 4)) * _s((z - 22) / 12) * _s((d - 3) / 4)


def lane_y(x, z):
    """top of the lane: a low crown with grass, two wheel lines at .75 m from the middle"""
    u = np.abs(np.asarray(z, float) - LANE_Z)
    y = .060 + .022 * np.exp(-(u / .30) ** 2) - .020 * np.exp(-((u - .75) / .24) ** 2) + .010 * np.exp(-((u - 1.30) / .22) ** 2)
    return y * (1 - _s((u - 1.62) / .45)) - .04 * _s((u - 1.70) / .35)


def land(x, z):
    """the height people and wheels stand on"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    return np.where(np.abs(z - LANE_Z) < 1.85, np.maximum(lane_y(x, z), 0), bed(x, z))


def bay(k, side, ahead, y=0.0):
    """a point in the space of bay k: `ahead` metres towards the nose, `side` metres to the right as seen from in front (+x)"""
    a = math.radians(BAY_YAW)
    f, s = (math.cos(a), -math.sin(a)), (-math.sin(a), -math.cos(a))
    return (BAYS[k] + side * s[0] + ahead * f[0], y, BAY_Z + side * s[1] + ahead * f[1])


# ---------------------------------------------------------------- where wheels, boots and oil have been
_KEEP = {}
_WX, _WZ, _WQ = (-60.0, 60.0), (-32.0, 11.5), .1


def _side_line(p, d):
    """the same path, d metres to the side"""
    p = np.asarray(p, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return p + np.stack([-t[:, 1], t[:, 0]], 1) * d


def _curve(pts, n=12):
    from wheels import crv
    return crv(pts, n)


FLAT = ((.9, -18.3, .75), (2.0, -18.0, .75), (4.3, -18.2, .75), (5.4, -17.7, .75), (3.15, -18.5, .7), (-1.3, -19.6, .9), (-4.1, -18.7, .4), (-12.7, 1.3, .5), (-13.8, 1.3, .5), (-11.6, 1.6, .5), (-26.2, -1, 1.5), (43.8, 1.2, 1.9), (41.6, .7, 1.8), (46.0, 1.8, 1.8),
        (-9.0, -2.7, 1.0), (-3.8, -2.4, 1.0), (-11.6, -2.6, 1.3), (-45.2, -8.5, 3.6), (-15.2, -2.3, .8), (-12.7, -8.4, .9), (9.3, -1.6, .6), (36.9, -2.4, .6), (48.5, -7.4, 2.8), (13.6, -9.3, .8), (-38.9, -4.3, .7))


def _worn():
    """three maps of the flight line, 10 cm a cell: bare soil, oil, trodden grass"""
    if "worn" in _KEEP:
        return _KEEP["worn"]
    nx, nz = int((_WX[1] - _WX[0]) / _WQ), int((_WZ[1] - _WZ[0]) / _WQ)
    soil, oil, low = (np.zeros((nz, nx), np.float32) for _ in range(3))

    def run(layer, p, w, v):
        q = np.stack([(np.asarray(p)[:, 0] - _WX[0]) / _WQ, (np.asarray(p)[:, 1] - _WZ[0]) / _WQ], 1)
        tmp = np.zeros_like(layer)
        cv2.polylines(tmp, [np.round(q * 16).astype(np.int32)], False, float(v), max(1, int(round(w / _WQ))), cv2.LINE_AA, 4)
        np.maximum(layer, cv2.GaussianBlur(tmp, (0, 0), .8), out=layer)

    def ruts(p, gauge, w, v):
        for d in (-gauge / 2, gauge / 2):
            run(soil, _side_line(p, d), w, v)
        run(low, p, gauge + .7, .5)
    for p in ([(2.2, 11.4), (2.0, 9), (-.5, 6.2), (-5, 4.8), (-14, 4.3), (-30, 4.4), (-46, 4.0), (-52, 1), (-54, -8), (-53, -20), (-56, -30)],
              [(2.4, 11.4), (3.0, 9), (5.5, 6.4), (10, 5.0), (22, 4.4), (36, 4.5), (47, 3.6), (52, 0), (53, -10), (52, -22), (56, -31)]):
        ruts(_curve(p), 1.5, .42, .95)
    for k in range(6):
        P = lambda s, a: bay(k, s, a)[::2]
        ruts(_curve([P(0, -.5), P(0, 2.5), P(.3, 5.5), P(1.6, 8.0), P(4.5, 9.3)]), 1.96, .26, .62)
        run(soil, _curve([P(0, -3.9), P(0, 0), P(.2, 5)]), .10, .42)
        run(low, [P(0, -4.0), P(0, 4.2)], 2.6, .9)
        run(low, [P(-4.4, .5), P(4.4, .5)], 2.0, .8)
        for s in (-1, 1):                                         # where the mechanics stand
            run(soil, [P(s * 1.5, 1.9), P(s * 1.5, 3.3)], .8, .50)
        r = np.random.default_rng(70 + k)
        for _ in range(9):
            c = P(r.normal(0, .35), r.uniform(1.6, 3.7))
            q = (int((c[0] - _WX[0]) / _WQ), int((c[1] - _WZ[0]) / _WQ))
            cv2.circle(oil, q, int(r.integers(1, 5)), float(r.uniform(.5, 1)), -1, cv2.LINE_AA)
    for p, w, v in (([(0, -19.6), (.1, -16), (-.2, -11), (-.8, -4), (-3.2, .5), (-8, 2.6)], .55, .72), ([(0, -16), (1.0, -10), (1.2, -3), (3, 2), (6, 4)], .45, .55),
                    ([(-3, -18.7), (4, -18.6)], 1.7, .70), ([(8, -24), (4, -21), (1, -19)], .4, .5), ([(-9.6, 3.6), (-11, 2.2), (-14, 1.5), (-20, 1.2)], .45, .5), ([(20, 1), (30, .6)], .45, .5)):
        run(soil, _curve(p) if len(p) > 2 else p, w, v)
    for x, z, q in FLAT:
        cv2.circle(low, (int((x - _WX[0]) / _WQ), int((z - _WZ[0]) / _WQ)), int(q / _WQ), .8, -1, cv2.LINE_AA)
    oil = cv2.GaussianBlur(oil, (0, 0), 1.0)
    low = np.maximum(cv2.GaussianBlur(low, (0, 0), 3.0), soil)
    _KEEP["worn"] = soil, oil, low
    return _KEEP["worn"]


def _ask(layer, x, z):
    """the value of one of the maps at any place (0 outside)"""
    m = _worn()[layer]
    i, j = np.floor((np.asarray(z, float) - _WZ[0]) / _WQ).astype(int), np.floor((np.asarray(x, float) - _WX[0]) / _WQ).astype(int)
    ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
    return np.where(ok, m[np.clip(i, 0, m.shape[0] - 1), np.clip(j, 0, m.shape[1] - 1)], 0.0)


# ---------------------------------------------------------------- painted surfaces
def tex_worn(x0, x1, z0, z1, n=2048, seed=1, base="#94764f"):
    """see-through layer of one part of the flight line: bare soil in the wheel lines and paths, crumbs, tyre marks, oil"""
    w, h = n, int(round(n * (z1 - z0) / (x1 - x0)))
    px = (x1 - x0) / w
    X, Z = np.meshgrid(x0 + (np.arange(w) + .5) * px, z0 + (np.arange(h) + .5) * px)
    X = (X + (G.vn(X, Z, .55, seed) - .5) * .20).astype(np.float32)
    Z = (Z + (G.vn(X, Z, .55, seed + 1) - .5) * .20).astype(np.float32)
    up = lambda m: cv2.remap(m, (X - _WX[0]) / _WQ - .5, (Z - _WZ[0]) / _WQ - .5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    soil, oil, low = (np.clip(up(m), 0, 1) for m in _worn())
    r = np.random.default_rng(seed)
    f1 = cv2.resize(r.random((max(4, int(h * px / .05)), max(4, int(w * px / .05)))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    f2 = cv2.resize(r.random((max(4, int(h * px / .16)), max(4, int(w * px / .16)))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    f3 = cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), .8)
    f3 = (f3 - f3.mean()) / f3.std()
    a = _s((soil * 1.45 + .55 * (f1 - .5) + .50 * (f2 - .5) - .34) / .22)
    t = np.clip(.5 + .6 * (f2 - .5) + .5 * (f1 - .5) + .10 * f3 - .35 * np.clip(soil - .6, 0, 1), 0, 1)
    c = T.paint(base, "#5b442e", "#c3a478", t)
    o = _s((oil * 1.3 + .5 * (f2 - .5) - .30) / .3)
    c = c * (1 - .80 * o[..., None]) + T.rgb("#1d1a22") * .80 * o[..., None]
    al = np.maximum(a * .96, o * .86)
    dull = np.clip(low * .30 * (.6 + .8 * f2), 0, .34)            # trodden grass: a thin straw-coloured veil
    c = np.where((al > dull)[..., None], c, T.rgb("#b9a75c")[None, None])
    return T.done(np.dstack([c, np.maximum(al, dull) * 255]))


def tex_lane(n=2048, seed=5):
    """pale macadam 4.4 m across and 8.8 m along: rolled wheel lines, loose stones along them, moss and grass in the middle, soil at the sides"""
    u = ((np.arange(n) + .5) / n * 4.4 - 2.2)[None, :] + (T.noise(n, 4, seed + 1, 3) - .5) * .16
    a = np.abs(u)
    f, fine = T.noise(n, 7, seed + 2, 5), T.noise(n, 90, seed + 3, 3)
    x = T.paint("#b5a68e", "#8b7c67", "#d8ccb4", np.clip(.2 + .5 * f + .35 * (fine - .5), 0, 1))
    r = np.random.default_rng(seed)
    P = r.integers(0, n, (9000, 2))
    for c in P:                                                   # stones: fewer and smaller in the wheel lines
        q = abs(c[0] / n * 4.4 - 2.2)
        s = np.exp(-((q - .75) / .26) ** 2)
        if r.random() < s * .8:
            continue
        d = r.uniform(3, 8.5) * (1 - .4 * s)
        k, ax, rot = r.uniform(.78, 1.16), (int(d * 8), int(d * r.uniform(4.6, 6.6))), float(r.uniform(0, 180))
        ay = (int(ax[0] / 2), ax[1])                              # the picture is twice as long as wide on the ground
        for off, col in ((1.6, T.hx("#5d5142", 1)), (0, T.hx("#b7aa95", k)), (-1.0, T.hx("#cfc3ad", k))):
            g = 1 if off >= 0 else .55
            cv2.ellipse(x, [int((c[0] + off) * 8), int((c[1] + off * .5) * 8)], (int(ax[0] * g), int(ay[0] * g) + 4), rot * .15, 0, 360, col, -1, cv2.LINE_AA, 3)
    x = x.astype(np.float32)
    line = np.exp(-((a - .75) / .24) ** 2)[..., None]
    x = x * (1 - .45 * line) + T.paint("#c0b196", "#a08f76", "#d9ccb2", np.clip(.3 + .5 * fine, 0, 1)) * .45 * line
    x *= 1 - .20 * np.exp(-((a - .50) / .05) ** 2)[..., None] - .16 * np.exp(-((a - 1.02) / .06) ** 2)[..., None]
    g = np.clip(1.5 * np.exp(-(u / .26) ** 2) + 1.3 * _s((a - 1.62) / .4) + 1.4 * (f - .62) + 1.1 * (fine - .5) - .34, 0, 1)[..., None]
    x = x * (1 - g) + T.paint("#6f8f3c", "#4b5f2c", "#a3b85a", np.clip(.2 + .6 * fine, 0, 1)) * g
    d = np.clip(1.6 * (T.noise(n, 5, seed + 6, 4) - .60), 0, 1)[..., None] * .45      # damp places
    return T.done(x * (1 - d) + T.rgb("#5c5146") * d)


def tex_mown(n=2048, seed=9):
    """the landing ground from far, 64 m: lanes left by the gang mower, 8 m wide, each with its own tone, and faint wheel lines"""
    v = np.arange(n) / n * 8
    k = (v.astype(int) % 2)[:, None]
    e = np.minimum(v % 1, 1 - v % 1)[:, None]
    f, fine = T.noise(n, 9, seed, 5), T.noise(n, 220, seed + 1, 2)
    t = .40 + .17 * (k * 2 - 1) * _s(e / .05) + .50 * (f - .5) + .34 * (fine - .5) + .10 * T.strokes(n, 6000, 26, 3, 0, .5, seed + 2)
    x = T.paint("#86bd46", "#55892f", "#bfd869", np.clip(t, 0, 1))
    for y in (1.5, 4.3, 6.6):
        for d in (-.12, .12):
            q = np.exp(-((v - y - d - .10 * np.sin(np.arange(n) * 0)) / .022) ** 2)[:, None, None] * np.clip(T.noise(n, 12, seed + 5, 3) * 2 - .5, 0, 1)[..., None] * .55
            x = x * (1 - q) + T.rgb("#9a8a5a") * q
    return T.done(x)


def tex_camo(a="#6e6040", b="#4f5f3a", c=None, n=1024, seed=21, sheet_=8, rust=.0):
    """big soft-edged patches in two or three colours over sheets with joints and rivet rows"""
    f = T.noise(n, 3, seed, 3)
    x = np.where((f > .5)[..., None], T.rgb(a), T.rgb(b)).astype(np.float32)
    if c:
        x = np.where((T.noise(n, 4, seed + 7, 3) > .64)[..., None], T.rgb(c), x)
    x = cv2.GaussianBlur(x, (0, 0), 2.0)
    x = x * (.86 + .28 * T.noise(n, 7, seed + 1, 5))[..., None] * (1 + .06 * T.strokes(n, 700, 130, 7, PI / 2, .1, seed + 2))[..., None]
    x = T.done(x)
    if sheet_:
        for k in range(sheet_):
            y = int((k + .5) * n / sheet_)
            cv2.line(x, (0, y), (n, y), (38, 36, 34), 2)
            cv2.line(x, (0, y + 3), (n, y + 3), (168, 164, 140), 1)
            cv2.line(x, (y, 0), (y, n), (46, 44, 40), 2)
            for q in range(0, n, 16):
                cv2.circle(x, (q + 8, y + 7), 1, (50, 47, 42), -1)
    return x


def tex_coat(n=1024, seed=31):
    """old paint, neutral (the material gives the colour): brush lines, soft stains, small chips with a dark rim, dust low in the picture"""
    t = .93 + .10 * (T.noise(n, 5, seed, 5) - .5) + .05 * T.strokes(n, 1500, 120, 6, PI / 2, .15, seed + 1)
    x = np.array([244, 242, 238], np.float32) * t[..., None]
    k = (np.clip(T.noise(n, 9, seed + 2, 5) * 2 - 1.18, 0, 1) * .42)[..., None]
    x = T.done(x * (1 - k) + np.array([150, 132, 108]) * k)
    r = np.random.default_rng(seed)
    for _ in range(150):
        p, d = r.integers(0, n, 2), r.uniform(2, 6)
        q = np.array([p + d * r.uniform(.6, 1.2) * np.array([math.cos(b), math.sin(b)]) for b in np.linspace(0, TAU, 7)[:-1]]).astype(np.int32)
        cv2.fillPoly(x, [q + 1], (110, 100, 92), cv2.LINE_AA)
        cv2.fillPoly(x, [q], (176, 160, 142), cv2.LINE_AA)
    return x


def tex_ensign(n=2048, seed=3):
    """an air force flag, twice as long as high, the mast at the left: sky blue cloth, the Union Flag in the upper corner, the roundel in the fly"""
    h, q = n // 2, 4                                              # drawn 4 x larger for clean edges, a quarter at a time
    blue, white, red = (np.array(T.rgb(c), np.float32) for c in ("#1f3f86", "#f4f0e6", "#c8302a"))
    x = np.empty((h, n, 3), np.float32)
    x[:] = [118, 168, 214]
    # Union Flag, 60 x 30 units: white diagonals 6 wide, on them the red ones 2 wide beside the middle line, then the white cross 10 and the red cross 6
    W, H = n // 2, h // 2
    X, Y = np.meshgrid((np.arange(W * q) + .5) / (W * q) * 60, (np.arange(H * q) + .5) / (H * q) * 30)
    c = np.empty((H * q, W * q, 3), np.float32)
    c[:] = blue
    L = math.hypot(60, 30)
    a, b = (30 * X - 60 * Y) / L, (30 * X + 60 * Y - 1800) / L    # distance from the falling and from the rising diagonal
    c[(np.abs(a) < 3) | (np.abs(b) < 3)] = white
    left, up = X < 30, Y < 15
    # beside the mast the broad white stripe is the upper one, in the fly half the lower one
    c[(left == up) & np.where(left, (a < 0) & (a > -2), (a > 0) & (a < 2))] = red
    c[(left != up) & np.where(left, (b > 0) & (b < 2), (b < 0) & (b > -2))] = red
    c[(np.abs(X - 30) < 5) | (np.abs(Y - 15) < 5)] = white
    c[(np.abs(X - 30) < 3) | (np.abs(Y - 15) < 3)] = red
    x[:H, :W] = cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA)
    X, Y = np.meshgrid(np.arange(n) + .5, np.arange(h) + .5)
    d = np.hypot(X - .74 * n, Y - .5 * h) / h
    for r, k in ((.30, blue), (.20, white), (.10, red)):
        m = np.clip((r - d) * h + .5, 0, 1)[..., None]
        x = x * (1 - m) + k * m
    x *= (.93 + .12 * cv2.resize(T.noise(1024, 6, seed, 4), (n, h)) + .035 * cv2.resize(T.noise(1024, 200, seed + 1, 2), (n, h)))[..., None]
    for y in (.012, .988):                                        # hems
        x[int(y * h) - 2:int(y * h) + 2] *= .86
    x[:, int(.988 * n) - 2:int(.988 * n) + 2] *= .86
    x[:, :int(.014 * n)] = np.array([232, 226, 210], np.float32)  # the white band along the mast
    return T.done(x)


def tex_edge(n=2048, seed=6):
    """grass that thins out: the picture's lower edge is thick, towards the upper edge single tufts are left and then nothing"""
    g = G._turf(n, seed)
    k = 1 - (np.arange(n)[:, None] + .5) / n                      # 0 at the lower edge of the picture
    f = .55 * T.noise(n, 5, seed + 1, 3) + .45 * T.noise(n, 34, seed + 2, 3)
    lum = cv2.GaussianBlur(g.astype(np.float32).mean(2), (0, 0), 1.2)
    lum = (lum - lum.mean()) / (lum.std() + 1e-6)
    a = _s((1.12 - 1.42 * k + 1.5 * (f - .5) - .10 * lum) / .62) * _s((1 - k) / .12)
    return T.done(np.dstack([g, a * 255]))


PAINTS = dict(bluegrey="#7489a0", green="#66774a", dgreen="#46583a", red="#cf3428", yellow="#e4b23a", white="#f4f0e4", black="#2c2b32", steel="#a8b0b8", navy="#2c425f", brown="#7a4c33", cream="#efe2bf", orange="#e2752c", grey="#8c8f8f", brick="#a8573f")


def mats(S):
    """every material of this module; safe to call more than once"""
    if "af_turf" in S.mats:
        return
    import forge as F
    import haulers as H
    import houses
    import trees
    g = lambda name, fn, *a, **k: T.get(S.texdir, "af_" + name, fn, *a, **k)
    turf, bl = g("turf", G._turf), g("blade", G._bladetex)
    S.mat("af_turf", "#97cf45", turf, 7.0, .95, bump=.6)
    S.mat("af_thatch", "#6b9a35", turf, 5.0, .98, bump=.6)
    S.mat("af_edge", "#6b9a35", g("edge", tex_edge), 1.0, .98, alpha=.99)
    S.mat("af_mown", "#f2ffe0", g("mown", tex_mown), 64.0, .95)
    S.mat("af_fields", "#ffffff", g("fields", T.fields), 130.0, .95)
    S.mat("af_ridge", "#6f93a8", rough=1)
    S.mat("af_blade", "#a0dc48", bl, 1.0, .75, wind=.035, root=True, leafy=True)
    S.mat("af_long", "#a6cb4c", bl, 1.0, .8, wind=.07, root=True, leafy=True)
    S.mat("af_straw", "#e8cc83", bl, 1.0, .85, wind=.06, root=True, leafy=True)
    S.mat("af_reed", "#7fae4a", bl, 1.0, .8, wind=.06, root=True, leafy=True)
    S.mat("af_stem", "#5f9a35", rough=.8, leafy=True)
    for n, c in (("white", "#fffaf0"), ("gold", "#ffc81e"), ("red", "#ee3a22"), ("blue", "#5b7cf0"), ("pink", "#f0a2c4")):
        S.mat("af_p_" + n, c, rough=.7, leafy=True)
    S.mat("af_lane", "#ffffff", g("lane", tex_lane), 1.0, .93, bump=.8)
    S.mat("af_earth", "#ffffff", g("earth", G._earth, "#7d6446", "#46362a", "#b0946c", .10, 1024, 27, 500), 1.6, .97, bump=.9)
    S.mat("af_pebble", "#bfb5a3", rough=.9)
    S.mat("af_stone", "#ffffff", g("stone", F.tex_masonry, "#a99c88", "#5d5448", "#d2c6ae", 1024, 7, 11, .30), 1.7, .93, bump=.85)
    S.mat("af_cope", "#ffffff", g("cope", G._rocky, "#b6ac9b", 1024, 52, ("#8f8779", "#e6dfcf", "#a8937c"), 6500, 3.2, 150, .30, 14, 1.0, .25), 1.3, .9, bump=.8)
    S.mat("af_conc", "#ffffff", g("conc", T.slabs, "#b8b2a4", "#7f796c", 2048, 3, 61, False, .08, 3, 8), 15.0, .85, bump=.35)
    S.mat("af_block", "#ffffff", g("block", G._rocky, "#bdb6a8", 1024, 54, ("#8b8274", "#ded6c5", "#a08a72"), 4200, 3.0, 170, .40, 6, 1.1, .14), 1.4, .92, bump=.7)
    S.mat("af_puddle", "#5d7f95", rough=.05, metal=.1, alpha=.74)
    S.mat("af_water", "#d8efe4", g("water", T.water, "#2f5c50", "#5f8f78", "#dff4e4"), 5.0, .12, bump=.5, flow=(.0, .09))
    for k, (x0, x1, z0, z1, n) in enumerate(WORN):
        S.mat(f"af_worn{k}", "#ffffff", g(f"worn{k}", tex_worn, x0, x1, z0, z1, n, 40 + k), 1.0, .95, alpha=.99)
    grain, coat = g("grain", houses._t_grain), g("coat", tex_coat)
    for n, c in (("wood", "#b3a48e"), ("woodn", "#dcb478"), ("woodb", "#7d583c"), ("woodw", "#fbf6e8"), ("woodg", "#6d8a58"), ("woodd", "#5d4a3c"), ("woodv", "#38536f")):
        S.mat("af_" + n, c, grain, .9, .86, bump=.55)
    for n, c in PAINTS.items():
        S.mat("af_" + n, c, coat, 1.1, .34 if n == "steel" else .58, .55 if n == "steel" else 0, bump=.25)
    S.mat("af_bag", "#ffffff", g("bag", T.sacks, "#cdb78a", 512), .42, .97, bump=.7)
    S.mat("af_canvas", "#ffffff", g("canvas", H.tex_canvas, "#8f8c60"), 1.6, .95, bump=.35)
    S.mat("af_tent", "#ffffff", g("tent", H.tex_canvas, "#cfc6a2", 1024, 75), 1.8, .95, bump=.35, leafy=True)
    S.mat("af_ribs", "#ffffff", g("ribs", T.ribs, "#7f8a68", 1024, 9, 5, .5), 1.1, .60, .10, bump=.6)
    S.mat("af_ribsin", "#4f5548", g("ribs", T.ribs, "#7f8a68", 1024, 9, 5, .5), 1.1, .8, bump=.4)
    S.mat("af_roof", "#ffffff", g("roof", tex_camo, "#7a6847", "#566a40", "#3f4a35", 2048, 23, 8), 17.0, .82, bump=.3)
    S.mat("af_skin", "#ffffff", g("skin", tex_camo, "#7b6644", "#55683e", None, 1024, 29, 6), 6.5, .55, bump=.2)
    S.mat("af_brick", "#ffffff", g("brick", T.bricks, "#ae5a40", "#cbb9a0", 1024, 14, 4), 1.5, .9, bump=.6)
    S.mat("af_plaster", "#ffffff", g("plaster", F.tex_plaster, "#f0ebde", 1024, 21, .28), 3.2, .95, bump=.35)
    S.mat("af_felt", "#ffffff", g("felt", T.blotch, "#5a5b5e", "#3f4045", "#7c7a76", 1024, 7, 33, 500, "#8d8b86"), 1.6, .96, bump=.5)
    S.mat("af_tiles", "#ffffff", g("tiles", F.tex_tiles, "#b5533a", 1024), 1.9, .86, bump=.8)
    S.mat("af_boards", "#ffffff", g("boards", F.tex_boards, "#6d5a3e", 1024, 31, 6, .35), 1.1, .88, bump=.6)
    S.mat("af_cable", "#5d636b", rough=.8)
    S.mat("af_hay", "#ffffff", g("hay", H.tex_hay, "#dcb868"), 1.2, .95, bump=.8)
    S.mat("af_glass", "#67889c", rough=.06, metal=.45)
    S.mat("af_lit", "#ffe2a6", rough=.6, emit=.55)
    S.mat("af_dark", "#1f1c22", rough=.95)
    S.mat("af_inside", "#4b443d", rough=.95)
    S.mat("af_rubber", "#2d2b31", rough=.88)
    S.mat("af_brass", "#d9a441", rough=.24, metal=.75)
    S.mat("af_rope", "#c6ab78", rough=.95)
    S.mat("af_wire", "#33302f", rough=.7)
    S.mat("af_iron", "#4b4a50", g("coat", tex_coat), 1.1, .5, .35, bump=.25)
    S.mat("af_balloon", "#c3cad1", g("canvas2", H.tex_canvas, "#e6e6e6", 1024, 77), 4.0, .42, .30, bump=.25)
    S.mat("af_under", "#b9cbd0", rough=.6)
    S.mat("af_rr", "#c8392c", rough=.6)
    S.mat("af_rw", "#f4f0e6", rough=.6)
    S.mat("af_rb", "#24468a", rough=.6)
    for n, c in (("net1", "#5f7f3a"), ("net2", "#86904a"), ("net3", "#8f6f45")):
        S.mat("af_" + n, c, rough=.95, leafy=True, wind=.02)
    for n, a, b in (("deck1", "#d9722e", "#f6ead0"), ("deck2", "#2f7f6a", "#f6ead0")):
        S.mat("af_" + n, "#ffffff", g(n, T.print_cloth, a, b, 512, 8), .52, .92, leafy=True)
    S.mat("af_flag", "#ffffff", g("ensign", tex_ensign), 1.0, .85, leafy=True, wind=.03)
    lm = g("leafmap", trees._leafmap)
    for n, c, w in (("leaf1", "#62aa36", .035), ("leaf2", "#86c144", .035), ("leaf3", "#4a9440", .03), ("fern", "#79b845", .03)):
        S.mat("af_" + n, c, lm, 1.0, .9, wind=w, leafy=True)
    S.mat("af_crown1", "#55923a", lm, 1.0, .95)
    S.mat("af_crown2", "#77a846", lm, 1.0, .95)
    S.mat("af_core", "#2e5a2c", rough=1.0)
    S.mat("af_corel", "#3c7431", lm, .62, 1.0)
    S.mat("af_bark", "#ffffff", g("bark", trees._bark, "#94704f", "#3d2a2e", "#d0a67c", 512, 4, 2, 17), 1.0, .95, bump=.7)


# parts of the flight line that carry the see-through layer: x0, x1, z0, z1, dots across. The second one lies where people act
WORN = ((-60.0, 60.0, -32.0, 11.5, 4096), (-17.0, 5.0, -8.0, 7.0, 2048))


# ---------------------------------------------------------------- small builders
class Ob:
    """a thing with its own metres. add() puts a piece into it, part() makes a moving part inside it. Without a node the pieces are merged into the place"""

    def __init__(s, S, at=(0, 0, 0), yaw=0, node=None, parent=None, rot=None, scale=1.0):
        s.S, s.node, s.at, s.rot, s.k = S, node, tuple(float(q) for q in at), tuple(rot) if rot is not None else (0, float(yaw), 0), scale
        s.m = trs(s.at, s.rot, s.k)
        if node:
            S.node(node, s.at, s.rot, parent, scale)

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        if s.node:
            s.S.add(m, mat, at, rot, scale, node=s.node, shadow=shadow)
        else:
            s.S.add(m.move(at, rot, scale), mat, s.at, s.rot, s.k, shadow=shadow)

    def line(s, paths, w=.008, mat="af_wire"):
        s.S.line(paths, w, (0, 0, 0) if s.node else s.at, (0, 0, 0) if s.node else s.rot, 1.0 if s.node else s.k, node=s.node, mat=mat)

    def pt(s, p):
        return tuple(float(q) for q in (s.m @ [*p, 1.0])[:3])

    def part(s, name, at, rot=(0, 0, 0)):
        if s.node:
            return Ob(s.S, at, node=name, parent=s.node, rot=rot)
        return Ob(s.S, s.pt(at), node=name, rot=(rot[0], rot[1] + s.rot[1], rot[2]))


class _Plain:
    """inside `with _Plain():` blocks and bars have no bevels: for things that are never seen from near"""

    def __enter__(s):
        s.old = _KEEP.get("plain", False)
        _KEEP["plain"] = True

    def __exit__(s, *a):
        _KEEP["plain"] = s.old


def _plain(f):
    """a builder with the choice near=False: the same thing without bevels"""
    import functools

    @functools.wraps(f)
    def g(*a, near=True, **k):
        if near:
            return f(*a, **k)
        with _Plain():
            return f(*a, **k)
    return g


def _b(x0, x1, y0, y1, z0, z1, b=0.0):
    """block between two corners"""
    if _KEEP.get("plain"):
        b = 0.0
    return box(x1 - x0, y1 - y0, z1 - z0, b).move(((x0 + x1) / 2, y0, (z0 + z1) / 2))


def _up(m):
    """grain along the height instead of along the length"""
    return Mesh(m.v, m.i, m.n, m.uv[:, ::-1], m.e)


def _bar(a, b, w, h, bev=.0):
    """square bar from a to b; its grain runs along it"""
    from haulers import strut
    return strut(a, b, w, h, 0.0 if _KEEP.get("plain") else bev)


def _rod(a, b, r, seg=6):
    return tube([a, b], r, seg)


def _face(m, d):
    """turns an open surface so that it looks towards d"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    f = np.cross(b - a, c - a).sum(0)
    return m if f @ np.asarray(d, float) > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv, m.e)


def _two(m):
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _join(ms):
    from wheels import join
    return join(ms)


def _disc(r, seg=14, y=0.0):
    a = np.linspace(0, TAU, seg, endpoint=False)
    return Mesh(np.vstack([[[0, y, 0]], np.stack([np.cos(a) * r, 0 * a + y, -np.sin(a) * r], 1)]), [[0, 1 + k, 1 + (k + 1) % seg] for k in range(seg)])


def _blob(r, seed=1, squash=.7, seg=8, rings=5, rough=.16):
    m = G._lump(seed, seg, rings, rough, squash)
    return m.move(scale=r)


def _spline(p, n=8):
    from wheels import crv
    return crv(p, n)


def _word(text, h, depth=.03):
    """raised solid letters facing +z, middle at 0: outlines with few corners, so that a word costs some hundred triangles"""
    k = (text, h, depth)
    if k not in _KEEP:
        import forge as F
        import motors
        d, H, asp = motors._glyphs(text)
        q = 4
        d = cv2.resize(np.asarray(d, np.float32), None, fx=q, fy=q, interpolation=cv2.INTER_CUBIC)
        ink = ((d > 0) if d[0, 0] < 0 else (d < 0)).astype(np.uint8)
        cs, tree_ = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        w, u = h * asp, h / (H * q)
        f = lambda c: np.stack([(c[:, 0, 0] / q - 20) * h / H - w / 2, h / 2 - (c[:, 0, 1] / q - 20) * h / H], 1)
        P = [cv2.approxPolyDP(c, .0055 * H * q, True) for c in cs]
        ms = []
        for n, c in enumerate(P):
            if tree_[0][n][3] >= 0 or len(c) < 3 or cv2.contourArea(c) < (.02 * H * q) ** 2:
                continue
            holes = [f(P[m]) for m in range(len(P)) if tree_[0][m][3] == n and len(P[m]) > 2 and cv2.contourArea(P[m]) > (.02 * H * q) ** 2]
            ms.append(F.holed(f(c), holes, depth))
        _KEEP[k] = _join(ms).move((0, 0, depth / 2))
    m = _KEEP[k]
    return Mesh(m.v.copy(), m.i.copy(), m.n.copy(), m.uv.copy())


def _blockm(r, w):
    """a tread block without its hidden foot: five faces"""
    x, y, z = .011, r * .055, w * .40
    V = np.array([[(-x, -y * .8, z), (x, -y * .6, z), (x, y * .6, z), (-x, y * .8, z)], [(-x, -y * .8, -z), (x, -y * .6, -z), (x, y * .6, -z), (-x, y * .8, -z)]], float)
    v = V.reshape(-1, 3)
    m = Mesh(v, [[0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6], [1, 5, 6], [1, 6, 2], [4, 5, 1], [4, 1, 0], [3, 2, 6], [3, 6, 7]])
    return m.move((0, 0, 0)).flat() if hasattr(m, "flat") else m


def _wheel(o, r, w, tyre="af_rubber", rim="af_bluegrey", hub="af_steel", seg=20, twin=False, holes=True, name=None, at=(0, 0, 0), fine=True):
    """road wheel with its axle along z; with a name it is a part that turns on z"""
    q = o.part(name, at) if name else None
    A = (lambda m, mat: q.add(m, mat)) if q else (lambda m, mat: o.add(m, mat, at))
    ring = lambda p, s=seg: lathe(p, s).move(rot=(90, 0, 0))
    for z in ((-w * .56, w * .56) if twin else (0,)):
        t = ring([(r * .60, -w / 2), (r * .90, -w / 2), (r * .985, -w * .34), (r, -w * .12), (r, w * .12), (r * .985, w * .34), (r * .90, w / 2), (r * .60, w / 2)])
        A(t.outward((0, 0, 0)).move((0, 0, z)), tyre)
    e = w * .56 if twin else 0
    for s in (-1, 1):
        A(_face(ring([(r * .62, s * (e + w * .44)), (r * .56, s * (e + w * .30)), (r * .30, s * (e + w * .18)), (r * .24, s * (e + w * .34)), (.001, s * (e + w * .38))]), (0, 0, s)), rim)
        A(_face(ring([(r * .15, s * (e + w * .34)), (r * .13, s * (e + w * .56)), (.001, s * (e + w * .60))], 10), (0, 0, s)), hub)
        for k in range(6 if fine and (not twin or s * at[2] > 0) else 0):
            a = k * TAU / 6
            A(cyl(r * .032, w * .10, None, 5).move((math.cos(a) * r * .24, math.sin(a) * r * .24, s * (e + w * .37)), (90 * s, 0, 0)), hub)
    for k in range(int(seg * 1.4) if fine else 0):                               # tread blocks
        a = k * TAU / int(seg * 1.4)
        for z in ((-w * .56, w * .56) if twin else (0,)):
            A(_blockm(r, w).move((math.cos(a) * r * .995, math.sin(a) * r * .995, z), (0, 0, math.degrees(a))), tyre)
    return q


def _spokewheel(o, r, w, mat="af_woodb", iron="af_iron", n=10, name=None, at=(0, 0, 0)):
    """wooden cart wheel with an iron tyre, axle along z"""
    q = o.part(name, at) if name else None
    A = (lambda m, m_: q.add(m, m_)) if q else (lambda m, m_: o.add(m, m_, at))
    ring = lambda p: lathe(p, 22).move(rot=(90, 0, 0)).outward((0, 0, 0))
    A(ring([(r * .84, -w * .42), (r * .96, -w * .42), (r * .96, w * .42), (r * .84, w * .42), (r * .84, -w * .42)]), mat)
    A(ring([(r * .96, -w * .5), (r, -w * .5), (r, w * .5), (r * .96, w * .5)]), iron)
    for k in range(n):
        a = (k + .5) * TAU / n
        A(_bar((math.cos(a) * r * .1, math.sin(a) * r * .1, 0), (math.cos(a) * r * .86, math.sin(a) * r * .86, 0), w * .42, r * .075), mat)
    A(lathe([(.001, -w * 1.1), (r * .10, -w * 1.1), (r * .15, -w * .5), (r * .15, w * .5), (r * .10, w * 1.2), (.001, w * 1.2)], 10).move(rot=(90, 0, 0)).outward((0, 0, 0)), mat)
    A(cyl(r * .11, w * .25, None, 10).move((0, 0, w * .9), (90, 0, 0)), iron)
    return q


# ---------------------------------------------------------------- leaves, trees, hedges
def _leafm(n, seed, el=(8, 42), L=(.75, 1.1), w=.27, start=.08):
    """n folded leaves round a twig end that points along +y, about 1 long: 2 triangles each"""
    r = np.random.default_rng(seed)
    V, N, U, I = [], [], [], []
    for k in range(n):
        a = TAU * k / n + r.uniform(-.35, .35)
        e = math.radians(r.uniform(*el) if k else 72)
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        x = np.cross(d, [0, 1, 0])
        x /= np.linalg.norm(x) + 1e-9
        z = np.cross(x, d)
        l, o, t = r.uniform(*L), len(V), k % 4
        p = d * start + [0, r.uniform(-.1, .06), 0]
        V += [p, p + d * l * .48 + x * w * l + z * .09 * l, p + d * l - z * .20 * l, p + d * l * .48 - x * w * l + z * .09 * l]
        nn = z * .5 + np.array([0, .6, 0]) + d * .25
        N += [nn / np.linalg.norm(nn)] * 4
        c = (t % 2 / 2, t // 2 / 2)
        U += [(c[0] + .25, c[1] + .02), (c[0] + .46, c[1] + .24), (c[0] + .25, c[1] + .48), (c[0] + .04, c[1] + .24)]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    return Mesh(V, I, np.array(N), np.array(U))


def _tone(t, r):
    """0 = deep inside, cool and dark; 1 = outside in the sun, warm and bright"""
    t = np.clip(t + r.normal(0, .08, len(t)), 0, 1)
    k = np.array([[.34, .56, .50], [.66, .86, .70], [1.02, 1.08, .86], [1.42, 1.28, .74]])
    return np.stack([np.interp(t, np.linspace(0, 1, 4), k[:, c]) for c in range(3)], 1)


class Leaves:
    """collects thousands of leaf sprays and hands them over in a few scatters"""
    MESH = {}

    def __init__(s):
        s.q = {}

    @classmethod
    def mesh(c, key):
        if key not in c.MESH:
            c.MESH[key] = {"a": lambda: _leafm(5, 3, w=.34), "b": lambda: _leafm(6, 8, (15, 60)), "far": lambda: _leafm(5, 5, (0, 50), (.8, 1.2), .36), "fern": lambda: _leafm(8, 11, (18, 40), (.9, 1.2), .13)}[key]()
        return c.MESH[key]

    def put(s, key, mat, at, up, size, tone):
        s.q.setdefault((key, mat), []).append((np.asarray(at, float), np.asarray(up, float), np.broadcast_to(np.asarray(size, float), len(at)), np.asarray(tone, float)))

    def flush(s, S, seed=1):
        r = np.random.default_rng(seed)
        for (key, mat), q in s.q.items():
            at, up, sz, tn = (np.concatenate([w[k] for w in q]) for k in range(4))
            S.scatter(s.mesh(key), mat, at, up=up, spin=r.uniform(0, 360, len(at)), scale=sz, color=_tone(tn, r))


def hedge(S, L, path, h=1.0, w=.7, seed=1, dens=26, size=.24, mat="af_leaf3", land_=bed, back=True):
    """a field hedge along (x, z) points: a dark core and leaf sprays, uneven on top"""
    r = np.random.default_rng(seed)
    p = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(3, int(s[-1] / .8))
    q = np.stack([np.interp(np.linspace(0, s[-1], n + 1), s, p[:, k]) for k in (0, 1)], 1)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    d = np.stack([-t[:, 1], t[:, 0]], 1)
    hh = h * (.86 + .28 * G.vn(np.linspace(0, s[-1], n + 1), np.zeros(n + 1), 1.6, seed)) * np.r_[.8, np.ones(n - 1), .8]
    y0 = land_(q[:, 0], q[:, 1])
    ring = [(-.38, -.05), (-.46, .45), (-.36, .84), (0, .95), (.36, .84), (.46, .45), (.38, -.05)]
    V = np.array([[(q[k, 0] + d[k, 0] * a * w, y0[k] + b * hh[k], q[k, 1] + d[k, 1] * a * w) for a, b in ring] for k in range(n + 1)])
    c = (q.mean(0)[0], y0.mean() + h * .4, q.mean(0)[1])
    m = sheet(V).outward(c)
    for k in (0, n):
        m = m + _face(Mesh(V[k], [[0, j, j + 1] for j in range(1, 6)]), (V[k].mean(0) - V[n // 2].mean(0)) * [1, 0, 1])
    m.uv = np.stack([m.v[:, 0] + .5 * m.v[:, 2], m.v[:, 1] + .7 * m.v[:, 2]], 1)
    S.add(m, "af_corel")
    k = int(s[-1] * (h * (2 if back else 1) + w) * dens)
    u, a = r.uniform(0, s[-1], k), r.random(k)
    side = np.where(r.random(k) < .5, 1.0, -1.0) if back else np.ones(k)
    top = r.random(k) < w / (h * (2 if back else 1) + w)
    X = np.stack([np.interp(u, s, p[:, j]) for j in (0, 1)], 1)
    i = np.clip((u / s[-1] * n).astype(int), 0, n)
    D = d[i] * (1 if d[n // 2, 1] > 0 else -1)                    # the side towards +z when only one is wanted
    H_ = hh[i]
    off = np.where(top, r.uniform(-.42, .42, k), side * (.47 - .10 * a ** 3)) * w
    y = np.where(top, H_ * .95, (.04 + .90 * a) * H_)
    at = np.stack([X[:, 0] + D[:, 0] * off, y0[i] + y, X[:, 1] + D[:, 1] * off], 1) + r.normal(0, .03, (k, 3))
    up = np.stack([D[:, 0] * np.where(top, 0, side), np.where(top, 1.0, .35), D[:, 1] * np.where(top, 0, side)], 1) + r.normal(0, .28, (k, 3))
    tone = np.where(top, .80, .22 + .45 * a) + .25 * (G.vn(at[:, 0], at[:, 1] + at[:, 2], .9, seed + 3) - .5)
    L.put("a", mat, at, up, size * r.uniform(.75, 1.3, k), tone)
    e = int(s[-1] * 1.4)                                          # shoots that stand out
    u = r.uniform(0, s[-1], e)
    i = np.clip((u / s[-1] * n).astype(int), 0, n)
    at = np.stack([np.interp(u, s, p[:, 0]) + r.normal(0, w * .2, e), y0[i] + hh[i] * r.uniform(.98, 1.14, e), np.interp(u, s, p[:, 1]) + r.normal(0, w * .2, e)], 1)
    L.put("b", mat, at, np.stack([r.normal(0, .3, e), np.ones(e), r.normal(0, .3, e)], 1), size * 1.35, r.uniform(.7, 1.0, e))


def tree(S, L, at, h=8.0, R=3.2, seed=1, sprays=420, size=.52, mat="af_leaf1", low=.34, trunk=.030, lean=0.0, near=True):
    """a leafy field tree: rooted bent trunk, limbs, clumps of leaf sprays with sky between them"""
    r = np.random.default_rng(seed)
    at = np.array([at[0], bed(at[0], at[-1]) if len(at) == 2 else at[1], at[-1]], float)
    r0 = h * trunk
    top = np.array([r.normal(0, .04) * h + lean * h, h * .80, r.normal(0, .04) * h])
    P = _spline([(0, -.25, 0), (0, .02 * h, 0), tuple(top * [.25, .30, .6] + r.normal(0, .012 * h, 3)), tuple(top * [.6, .62, .8] + r.normal(0, .02 * h, 3)), tuple(top)], 3 if near else 1)
    rr = np.interp(P[:, 1] / h, [-.05, 0, .05, .3, .8], [1.75, 1.5, 1.05, .82, .20]) * r0
    m = tube(P, rr, 9 if near else 5)
    m = Mesh(m.v, m.i, m.n, np.stack([m.uv[:, 1] * 2.0, m.uv[:, 0]], 1))
    S.add(m, "af_bark", tuple(at))
    if near:
        for k in range(5):
            a = k * TAU / 5 + r.uniform(-.3, .3)
            S.add(tube([(math.cos(a) * r0 * .7, r0 * 1.5, math.sin(a) * r0 * .7), (math.cos(a) * r0 * 1.5, r0 * .45, math.sin(a) * r0 * 1.5), (math.cos(a) * r0 * 2.7, -.10, math.sin(a) * r0 * 2.7)], [r0 * .42, r0 * .34, r0 * .12], 5), "af_bark", tuple(at))
    n = max(6, int(sprays / 34)) if near else 6
    C, limbs = [], []
    for k in range(n):
        t = (k + .5) / n
        y = h * (low + (.93 - low) * t ** .85)
        a = k * 2.39996 + r.uniform(-.4, .4)
        q = R * math.sin(PI * np.clip(.22 + .74 * t, 0, 1)) ** .8 * r.uniform(.55, .82) * (1 if k < n - 1 else .1)
        c = np.array([math.cos(a) * q + lean * h * t, y, math.sin(a) * q])
        C.append((c, R * r.uniform(.40, .54)))
        if near or k % 2:
            yb = max(h * .22, y - q * .75)
            b = np.array([np.interp(yb, P[:, 1], P[:, i]) for i in range(3)])      # on the trunk's middle line
            rb = np.interp(yb, P[:, 1], rr)
            mid = (b + c) / 2 + [0, -.05 * h * r.random(), 0]
            d = (mid - b) / (np.linalg.norm(mid - b) + 1e-9)
            if near:                                              # the limb starts deep in the trunk, nearly as thick as it, and thins out through a collar
                e = b + d * rb * 2.8 + [0, rb * .12, 0]
                w = tube([b - d * rb * .35 - [0, rb * 1.1, 0], b + d * rb * .75, e, (e + mid) / 2 + [0, -.012 * h, 0], mid, (mid + c) / 2 + [0, .012 * h, 0], c], [rb * .80, rb * .76, rb * .50, rb * .42, rb * .34, rb * .22, rb * .09], 6)
                limbs.append((b, mid, rb))
            else:
                w = tube([b - [0, rb * .5, 0], mid, c], [rb * .70, rb * .38, rb * .13], 3)
            w.uv = np.stack([w.uv[:, 1] * 2.0, w.uv[:, 0]], 1)    # the bark runs along the limb
            S.add(w, "af_bark", tuple(at))
    each = max(3, sprays // n)
    cm = np.array([0, h * (low + .97) / 2, 0])
    for c, q in C:
        per = each
        d = r.normal(0, 1, (per, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 1] = np.where(d[:, 1] < -.45, -d[:, 1] * .6, d[:, 1])
        x = c + d * q * r.uniform(.72, 1.05, (per, 1)) * [1, .74, 1]
        for b, e, w in limbs:                                     # no leaves right on the forks: there the wood shows
            u = np.clip(((x - b) @ (e - b)) / ((e - b) @ (e - b)), 0, .7)
            free = np.linalg.norm(x - b - u[:, None] * (e - b), axis=1) > w + size * .42
            x, d = x[free], d[free]
        per = len(x)
        out = np.linalg.norm((x - cm) / [R, h * .34, R], axis=1)
        tone = .12 + .36 * np.clip(d[:, 1] * .6 + .5, 0, 1) + .34 * np.clip(out, 0, 1) + .14 * (x[:, 1] / h)
        L.put("a" if near else "far", mat, x + at, d + [0, .35, 0] + r.normal(0, .2, (per, 3)), size * r.uniform(.8, 1.25, per), tone)
    if not near:                                                  # a dark heart, so that the sky does not shine through a far crown
        m = _blob(R * .54, seed, .8).move((0, h * .69, 0))
        m.uv = np.stack([m.v[:, 0] + .5 * m.v[:, 2], m.v[:, 1] + .7 * m.v[:, 2]], 1) * .7
        S.add(m, "af_corel", tuple(at), shadow=False)


# ---------------------------------------------------------------- grass and flowers
def _clumps(nb, h, w, spread, lean, tri, seeds):
    return [G._clump(s, nb, h, w, spread, lean, tri) for s in seeds]


def _sow_grass(S, inside, box_, n, h, seed, kind="lawn", focus=None, fall=12.0, straw=0, posts=None):
    r = np.random.default_rng(seed)
    x, z, L, out, dist = G._sow(r, inside, box_, n, focus, fall, .16 if kind == "lawn" else .22)
    if kind == "lawn":
        G._grow(S, x, z, L, out, dist, bed, h, r, seed, "af_blade", None, posts, _clumps(6, .22, .034, .10, .62, 2, (100, 101, 102)), .22)
    else:
        G._grow(S, x, z, L, out, dist, bed, h, r, seed, "af_long", None, posts, _clumps(5, .50, .040, .13, .60, 3, (200, 201, 202)), .50, (.66, .66), (.30, .17), ((1.35, 1.05, .60), (.62, .92, .86)), (.55, .75))
    if straw:
        q = r.choice(len(x), min(straw, len(x)), replace=False)
        G._stalks(S, x[q], z[q], bed, h * 1.5, r, None, "af_straw")
    return len(x)


def _bloom(kind):
    """parts of one small flower, about .2 m tall: 18 to 30 triangles"""
    n, r1, y, mat = {"daisy": (8, .021, .10, "af_p_white"), "clover": (7, .014, .09, "af_p_pink"), "butter": (5, .017, .20, "af_p_gold"), "poppy": (5, .040, .34, "af_p_red"), "corn": (8, .022, .32, "af_p_blue"), "ox": (9, .036, .38, "af_p_white")}[kind]
    a = np.linspace(0, TAU, n, endpoint=False)
    w = PI / n * 1.05
    cup = {"poppy": .5, "butter": .4, "clover": .9}.get(kind, .12)
    V, I = [], []
    for k, q in enumerate(a):
        o = len(V)
        V += [(0, y, 0), (math.cos(q - w) * r1 * .8, y + cup * r1 * .7, math.sin(q - w) * r1 * .8), (math.cos(q) * r1, y + cup * r1, math.sin(q) * r1), (math.cos(q + w) * r1 * .8, y + cup * r1 * .7, math.sin(q + w) * r1 * .8)]
        I += [[o, o + 2, o + 1], [o, o + 3, o + 2]]
    out = [(Mesh(V, I, np.tile([0, 1., 0], (len(V), 1))), mat)]
    if kind != "clover":
        b = np.arange(5) * TAU / 5
        out.append((Mesh([(0, y + r1 * .30, 0)] + [(math.cos(q) * r1 * .36, y + r1 * .10, math.sin(q) * r1 * .36) for q in b], [[0, 1 + (j + 1) % 5, 1 + j] for j in range(5)], np.tile([0, 1., 0], (6, 1))), {"poppy": "af_core", "corn": "af_p_blue"}.get(kind, "af_p_gold")))
    s = .0035 if y < .15 else .005
    out.append((Mesh([(-s, 0, 0), (s, 0, 0), (.006, y, 0), (0, 0, -s), (0, 0, s), (.006, y, 0)], [[0, 1, 2], [3, 4, 5]]), "af_stem"))
    return out


def flowers(S, inside, box_, n, kinds, seed=1, s=1.3, clump=.7):
    p = G.sprinkle(inside, box_, n, seed, clump)
    if not len(p):
        return
    r = np.random.default_rng(seed + 50)
    k = np.minimum((G.vn(p[:, 0], p[:, 1], 2.4, seed + 8) * 1.7 - .35 + r.normal(0, .14, len(p))).clip(0, .999) * len(kinds), len(kinds) - 1).astype(int)
    y = bed(p[:, 0], p[:, 1])
    for j, q in enumerate(kinds):
        i = k == j
        c = int(i.sum())
        if c:
            up, sp, sc = G._tilt(r, c, .2), r.uniform(0, 360, c), s * r.uniform(.8, 1.3, c)
            for m, mat in _bloom(q):
                S.scatter(m, mat, np.stack([p[i, 0], y[i], p[i, 1]], 1), up=up, spin=sp, scale=sc, shadow=False)


def _stones(S, p, r0, seed, mat="af_pebble", sink=.3):
    """loose stones at points (x, y, z) of about r0 metres"""
    r = np.random.default_rng(seed)
    p = np.asarray(p, float)
    n = len(p)
    a = r0 * r.uniform(.5, 1.6, n)
    c = r.uniform(.70, 1.12, (n, 1)) * np.array([[1, .97, .92]])
    if "pebble" not in _KEEP:                                     # a stone without its underside: 15 triangles
        q = np.random.default_rng(3)
        ms = []
        for k in range(2):
            b = np.arange(5) * TAU / 5
            f = q.uniform(.8, 1.15, 5)
            V = np.vstack([np.stack([np.cos(b) * f, np.full(5, -.45), np.sin(b) * f], 1), np.stack([np.cos(b + .2) * f * .78, .25 + q.uniform(-.1, .1, 5), np.sin(b + .2) * f * .78], 1), [[.1, .58, .05]]])
            I = [w for j in range(5) for w in ([j, (j + 1) % 5, 5 + j], [(j + 1) % 5, 5 + (j + 1) % 5, 5 + j], [5 + j, 5 + (j + 1) % 5, 10])]
            m = Mesh(V, I, uv=V[:, [0, 2]])
            c0 = V[m.i].mean(1)
            nn = np.cross(V[m.i[:, 1]] - V[m.i[:, 0]], V[m.i[:, 2]] - V[m.i[:, 0]])
            m.i[(nn * (c0 - [0, -.3, 0])).sum(1) < 0] = m.i[(nn * (c0 - [0, -.3, 0])).sum(1) < 0][:, ::-1]
            ms.append(Mesh(V, m.i, uv=V[:, [0, 2]]).flat())
        _KEEP["pebble"] = ms
    for k in range(2):
        S.scatter(_KEEP["pebble"][k], mat, p[k::2] + np.stack([0 * a, a * (.6 - sink), 0 * a], 1)[k::2], np.stack([r.uniform(-20, 20, n), r.uniform(0, 360, n), r.uniform(-20, 20, n)], 1)[k::2], a[k::2], c[k::2], shadow=r0 > .05)


# ---------------------------------------------------------------- the flight line: walls, tools, vehicles
def _bagm():
    """a filled sandbag .52 m long lying along x, its middle at the origin, soft and a little flat: 44 triangles"""
    if "bag" not in _KEEP:
        x = np.array([-.262, -.165, .165, .262])
        k = np.array([.42, .97, .97, .42])
        a = np.linspace(0, TAU, 7)
        f = lambda q: np.sign(q) * np.abs(q) ** .72
        V = np.array([[(p, .085 * q ** .7 * f(math.sin(b)), .155 * q * f(math.cos(b))) for b in a] for p, q in zip(x, k)])
        m = sheet(V).outward((0, 0, 0))
        for e, d in ((0, -1), (-1, 1)):
            m = m + _face(Mesh(V[e], [[0, j, j + 1] for j in range(1, 5)]), (d, 0, 0))
        m.uv = np.stack([m.v[:, 0], m.v[:, 1] + m.v[:, 2]], 1)
        _KEEP["bag"] = m
    return _KEEP["bag"]


class Bags:
    """collects sandbags for one scatter"""

    def __init__(s, seed=1):
        s.at, s.rot, s.c, s.r = [], [], [], np.random.default_rng(seed)

    def lay(s, x, y, z, yaw):
        """a bag with its middle at x, y, z, lying along the direction yaw"""
        s.at.append((x + s.r.normal(0, .012), y + s.r.normal(0, .006), z + s.r.normal(0, .012)))
        s.rot.append((s.r.normal(0, 4), yaw + s.r.normal(0, 4), s.r.normal(0, 3)))
        s.c.append(np.array([1.0, .98, .93]) * s.r.uniform(.76, 1.14) * (1 - .22 * math.exp(-max(y, 0) / .22)))

    def row(s, pts, y, shift=0.0, step=.49):
        """one course along (x, z) points"""
        p = np.asarray(pts, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = int((d[-1] - shift) / step)
        for k in range(n):
            u = shift + (k + .5) * step
            q = [np.interp([u - .05, u, u + .05], d, p[:, j]) for j in (0, 1)]
            s.lay(q[0][1], y, q[1][1], -math.degrees(math.atan2(q[1][2] - q[1][0], q[0][2] - q[0][0])))

    def flush(s, S):
        if s.at:
            S.scatter(_bagm(), "af_bag", np.array(s.at), np.array(s.rot), s.r.uniform(.94, 1.07, (len(s.at), 3)), np.array(s.c))


def blast_wall(S, B, xb, kind="bags", seed=1, R=5.5, zc=-7.4, half=58, top=1.40):
    """half-round wall behind a parked fighter: courses of sandbags (bags) or a timber lining (timber) in front of an earth bank with turf on it, both ends stepped down"""
    r = np.random.default_rng(seed)
    P = lambda a, q: (xb + math.sin(math.radians(a)) * q, zc - math.cos(math.radians(a)) * q)
    a = np.linspace(-half, half, 41)
    h = top * _s((1 - np.abs(a) / half) / .30) ** .8 * (.93 + .12 * G.vn(a * .1, a * 0, 1.1, seed)) + .10
    prof = [(.18, -.05), (.24, .96), (.55, 1.06), (.95, 1.03), (1.45, .72), (2.05, .26), (2.60, .02), (2.9, -.06)]
    V = np.array([[(*P(q, R + d + .10 * r.normal() * (d > .5)), y * k + .05 * r.normal() * (.3 < y < 1.05)) for d, y in prof] for q, k in zip(a, h)])[:, :, [0, 2, 1]]
    m = _face(sheet(V), (0, 1, 0))
    m.uv = np.stack([m.v[:, 0], m.v[:, 2] + m.v[:, 1]], 1) * 1.8
    S.add(m, "af_turf")
    if kind == "bags":
        n = 9
        for j in range(n):
            y = .085 + j * .150
            lim = np.abs(a)[h >= y + .02].max() if (h >= y + .02).any() else 0
            if lim < 4:
                continue
            q = np.linspace(-lim, lim, 40)
            B.row([P(v, R + .02 + j * .024) for v in q], y, .245 * (j % 2))
            if j == n - 1 or j == n - 3:                          # the top course goes back over the earth
                B.row([P(v, R + .30 + j * .024) for v in q], y + .02, .12)
    else:
        n = 13
        A = np.linspace(-half + 3, half - 3, n)
        H_ = np.interp(A, a, h)
        for k, (q, e) in enumerate(zip(A, H_)):
            x, z = P(q, R + .02)
            S.add(_up(box(.13, e + .32, .13, .012)), "af_woodb", (x, -.12, z), (r.normal(0, 1.5), -q, r.normal(0, 1.5)))
        for j in range(8):
            for k in range(n - 1):
                y = .02 + j * .165
                if y + .14 > min(H_[k], H_[k + 1]) + .10:
                    continue
                p, q = P(A[k], R + .13), P(A[k + 1], R + .13)
                S.add(_bar((p[0], y + .08 + r.normal(0, .004), p[1]), (q[0], y + .08 + r.normal(0, .004), q[1]), .045, .150), "af_woodb" if (j + k) % 3 else "af_wood")
    k = 100                                                       # rough grass on the bank
    q, d = r.uniform(-half * .96, half * .96, k), r.uniform(.45, 2.7, k)
    X = np.array([P(u, R + v) for u, v in zip(q, d)])
    y = np.interp(q, a, h) * np.interp(d, [p[0] for p in prof], [p[1] for p in prof])
    S.scatter(_clumps(6, .50, .034, .13, .60, 2, (205,))[0], "af_long", np.stack([X[:, 0], y - .02, X[:, 1]], 1), up=G._tilt(r, k, .22), spin=r.uniform(0, 360, k), scale=r.uniform(.45, .95, k), color=r.uniform(.72, 1.15, (k, 1)) * [[1.12, 1.0, .66]], shadow=False)
    return P


@_plain
def drum(S, at, mat="af_dgreen", yaw=0, lying=False, h=.88, r=.29, band=None):
    """oil drum with two rolling hoops, rims and screw plugs"""
    o = Ob(S, at, yaw)
    turn = (0, 0, 90) if lying else (0, 0, 0)
    up = (h / 2, r, 0) if lying else (0, 0, 0)
    prof = [(r * .97, .0), (r, .012), (r, .03), (r * .965, .045), (r * .965, h * .32), (r, h * .335), (r, h * .355), (r * .965, h * .37), (r * .965, h * .63), (r, h * .645), (r, h * .665), (r * .965, h * .68), (r * .965, h - .045), (r, h - .03), (r, h - .012), (r * .97, h)]
    o.add(lathe(prof if not _KEEP.get("plain") else [prof[k] for k in (0, 3, 4, 5, 7, 8, 9, 11, 12, 15)], 18 if not _KEEP.get("plain") else 14), mat, up, turn)
    o.add(_disc(r * .96, 18, h - .018), mat, up, turn)
    o.add(_disc(r * .96, 18, -.012).move(rot=(180, 0, 0)), mat, up, turn)
    o.add(cyl(.036, .022, None, 8), "af_steel", *(((0, 0, 0), turn) if 0 else (((h / 2 - h + .0, r + .17, .0), turn) if lying else ((.17, h - .02, 0), turn))))
    if band:
        o.add(lathe([(r * .972, h * .40), (r * .972, h * .60)], 18), band, up, turn)


@_plain
def can(S, at, yaw=0, mat="af_bluegrey"):
    """square two-gallon petrol can with a pressed panel, a handle and a brass cap"""
    o = Ob(S, at, yaw)
    o.add(box(.24, .29, .17, .014), mat)
    o.add(box(.18, .20, .176, .010), mat, (0, .045, 0))
    o.add(tube(_spline([(-.07, .285, 0), (-.06, .335, 0), (.03, .335, 0), (.04, .285, 0)], 3), .010, 5), mat)
    o.add(cyl(.026, .035, None, 8), "af_brass", (.085, .285, 0))


@_plain
def ammo_box(S, at, yaw=0, open_=False, mat="af_woodg", w=.62, h=.27, d=.30):
    """boarded ammunition box with battens, iron corners and rope handles; open_=True shows the belts"""
    o = Ob(S, at, yaw)
    if open_:
        for z in (-d / 2 + .012, d / 2 - .012):
            o.add(_b(-w / 2, w / 2, 0, h, z - .012, z + .012, .003), mat)
        for x in (-w / 2 + .012, w / 2 - .012):
            o.add(_b(x - .012, x + .012, 0, h, -d / 2 + .024, d / 2 - .024, .003), mat)
        o.add(_b(-w / 2 + .02, w / 2 - .02, .0, h * .66, -d / 2 + .02, d / 2 - .02), "af_dark")
        for j in range(3):                                        # belts lying in the box, below its rim
            for k in range(15):
                o.add(cyl(.0125, .060, .011, 5, cap=False).move((0, 0, -.036), (90, 0, 0)) + cyl(.011, .026, .002, 5, cap=False).move((0, 0, .024), (90, 0, 0)), "af_brass", (-w * .43 + k * w * .0610, h * .72 + .012 * math.sin(k * 1.1 + j), -.082 + j * .082), (0, 0, 0))
        o.add(box(w, .022, d, .004), mat, (0, h * .55, -d / 2 - .10), (-68, 0, 0))
    else:
        o.add(box(w, h, d, .010), mat)
        o.add(box(w + .02, .024, d + .02, .005), mat, (0, h, 0))
    for x in (-w * .34, w * .34):
        o.add(_b(x - .03, x + .03, .0, h, d / 2, d / 2 + .016, .003), mat)
    for s in (-1, 1):
        o.add(tube(_spline([(s * w / 2, h * .66, -.07), (s * (w / 2 + .05), h * .50, -.05), (s * (w / 2 + .05), h * .50, .05), (s * w / 2, h * .66, .07)], 3), .011, 5), "af_rope")
        o.add(_b(s * w / 2 - .012, s * w / 2 + .012, h * .60, h * .74, -.10, .10, .003), mat)


def toolbox(S, at, yaw=0, node=None):
    """open steel tool chest with trays and spanners"""
    o = Ob(S, at, yaw, node)
    w, h, d = .58, .24, .28
    for z in (-d / 2, d / 2):
        o.add(_b(-w / 2, w / 2, 0, h, z - .008, z + .008, .002), "af_red")
    for x in (-w / 2, w / 2):
        o.add(_b(x - .008, x + .008, 0, h, -d / 2, d / 2, .002), "af_red")
    o.add(_b(-w / 2, w / 2, 0, .015, -d / 2, d / 2), "af_iron")
    o.add(_b(-w / 2 + .01, w / 2 - .01, .12, .13, -d / 2 + .01, d / 2 - .01), "af_dark")
    for s in (-1, 1):                                             # trays that swing out
        o.add(_b(-w / 2 + .02, w / 2 - .02, h + .07, h + .085, s * .19 - .075, s * .19 + .075, .003), "af_red")
        for z in (s * .19 - .075, s * .19 + .075):
            o.add(_b(-w / 2 + .02, w / 2 - .02, h + .07, h + .13, z - .005, z + .005, .001), "af_red")
        for x in (-w * .4, w * .4):
            o.add(_bar((x, h - .02, s * .12), (x, h + .08, s * .19), .018, .005), "af_steel")
    r = np.random.default_rng(3)
    for k in range(12):
        s = -1 if k % 2 else 1
        x, L = r.uniform(-.16, .16), r.uniform(.12, .22)
        y, z = (h + .095, s * .19 + r.uniform(-.045, .045)) if k < 8 else (.14, r.uniform(-.08, .08))
        o.add(box(L, .010, .020, .003), "af_steel", (x, y, z), (0, r.uniform(-14, 14), 0))
        o.add(cyl(.018, .012, None, 6), "af_steel", (x + L / 2, y, z))
    o.add(tube(_spline([(-w * .42, h, 0), (-w * .36, h + .20, 0), (w * .36, h + .20, 0), (w * .42, h, 0)], 4), .012, 6), "af_steel")
    return o


@_plain
def extinguisher(S, at, yaw=0):
    """big foam extinguisher on two wheels, as it stood beside every running engine"""
    o = Ob(S, at, yaw)
    tilt = (0, 0, 14)
    o.add(lathe([(.001, 0), (.15, .02), (.19, .07), (.19, .86), (.17, .97), (.09, 1.05), (.05, 1.07), (.05, 1.14), (.001, 1.15)], 16), "af_red", (0, .16, 0), tilt)
    for y in (.30, .76):
        o.add(lathe([(.193, y), (.200, y + .01), (.200, y + .05), (.193, y + .06)], 16), "af_brass", (0, .16, 0), tilt)
    o.add(_b(-.10, .10, .42, .66, .188, .197, .004), "af_cream", (0, .16, 0), tilt)
    o.add(cyl(.10, .02, None, 10), "af_brass", (0, .16, 0), tilt)
    for s in (-1, 1):
        o.add(_rod((.12, .22, s * .22), (-.42, 1.22, s * .17), .016, 6), "af_iron")
        _wheel(o, .20, .055, at=(.09, .20, s * .29), rim="af_red", seg=16 if not _KEEP.get("plain") else 12, fine=not _KEEP.get("plain"))
    o.add(_rod((-.42, 1.22, -.17), (-.42, 1.22, .17), .018, 6), "af_iron")
    o.add(_rod((.09, .20, -.30), (.09, .20, .30), .02, 6), "af_iron")
    o.add(tube(_spline([(-.18, 1.26, 0), (-.05, 1.42, .06), (.20, 1.20, .16), (.24, .70, .20), (.10, .55, .24), (.16, .95, .23)], 5), .020, 6), "af_rubber")
    o.add(cyl(.020, .16, .034, 8), "af_brass", (.16, .94, .23))


def chock(S, at, yaw=0, rope=True):
    """a pair of wedges joined by a rope, one before and one behind a wheel that runs along local x"""
    o = Ob(S, at, yaw)
    for s in (-1, 1):
        o.add(extrude([(0, 0), (.24, 0), (.24, .05), (.05, .19), (0, .19)], .34), "af_yellow", (s * .36, 0, 0), (0, 0 if s > 0 else 180, 0))
        o.add(_b(-.004, .024, .02, .07, -.18, .18), "af_iron", (s * (.36 + .24), 0, 0))
    if rope:
        o.add(tube(_spline([(-.5, .10, .18), (-.3, .02, .30), (.1, .015, .36), (.4, .02, .28), (.52, .10, .18)], 4), .012, 5), "af_rope")


@_plain
def platform(S, at, yaw=0, node="platform", w=1.20):
    """work platform beside an engine: deck 1.20 x .78 m at the height 1.10, rails at both ends, small wheels. Local +x runs along the plane, the open side is local -z (towards the engine), the ladder is on the outer side, local +z"""
    o = Ob(S, at, yaw, node)
    d, h = .78, 1.10
    for x in (-w / 2 + .06, w / 2 - .06):
        for z in (-d / 2 + .05, d / 2 - .05):
            s = 1 if z > 0 else 0
            p = (x, .10, z * (1 + .18 * s))
            o.add(_bar(p, (x, h - .06, z), .055, .055, .006), "af_yellow")
            o.add(lathe([(.03, -.03), (.10, -.03), (.10, .03), (.03, .03)], 14).move(p, (90, 0, 0)).outward(p), "af_rubber")
            o.add(cyl(.035, .10, None, 8), "af_steel", (x, .10, p[2] - .05), (90, 0, 0))
        o.add(_bar((x, .42, -d / 2 + .02), (x, .42, d / 2 - .0), .04, .05, .004), "af_yellow")
        o.add(_bar((x, .44, -d / 2 + .05), (x, h - .08, d / 2 - .05), .03, .04, .004), "af_yellow")
    for z in (-d / 2 + .05, d / 2 - .0):
        o.add(_bar((-w / 2 + .06, .42, z), (w / 2 - .06, .42, z), .04, .05, .004), "af_yellow")
    o.add(_bar((-w / 2 + .08, .44, -d / 2 + .05), (w / 2 - .08, h - .08, -d / 2 + .05), .03, .04, .004), "af_yellow")
    for z in (-d / 2 + .02, d / 2 - .02):
        o.add(_b(-w / 2, w / 2, h - .10, h - .035, z - .025, z + .025, .006), "af_yellow")
    for k in range(6):                                            # deck boards
        z = -d / 2 + (k + .5) * d / 6
        o.add(_b(-w / 2 - .02, w / 2 + .02, h - .035, h, z - d / 12 + .005, z + d / 12 - .005, .004), "af_wood")
    y1 = h + .92
    for x in (-w / 2 + .03, w / 2 - .03):
        for z in (-d / 2 + .05, d / 2 - .03):
            o.add(_rod((x, h - .04, z), (x, y1 - .03, z), .017, 6), "af_steel")
        o.add(tube(_spline([(x, y1 - .04, -d / 2 + .05), (x, y1, -d / 2 + .10), (x, y1, 0), (x, y1, d / 2 - .08), (x, y1 - .04, d / 2 - .03)], 3), .017, 6), "af_steel")
        o.add(_rod((x, h + .48, -d / 2 + .05), (x, h + .48, d / 2 - .03), .014, 6), "af_steel")
    for x in (-.20, .20):                                         # ladder on the outer side
        o.add(_bar((x, .02, d / 2 + .44), (x, h + .02, d / 2 + .02), .035, .06, .005), "af_wood")
    for k in range(4):
        q = (k + .7) / 4.4
        o.add(_b(-.20, .20, -.014, .014, -.05, .05, .004), "af_wood", (0, .02 + h * q, d / 2 + .44 - .42 * q))
    for x in (.18, .30):                                          # what lies on the deck, out of the way of feet
        o.add(cyl(.012, .22, None, 5), "af_steel", (x, h + .012, d / 2 - .10 - x * .1), (0, 0, -90))
    o.add(cyl(.06, .12, .065, 10), "af_red", (-w / 2 + .14, h, d / 2 - .14))
    o.add(tube(_spline([(-w / 2 + .08, h + .12, d / 2 - .14), (-w / 2 + .14, h + .20, d / 2 - .14), (-w / 2 + .20, h + .12, d / 2 - .14)], 3), .005, 4), "af_steel")
    return o


@_plain
def starter(S, at, yaw=0, node="starter", plug=None):
    """starter trolley with batteries under a lid, two spoked road wheels (<node>_w0, _w1 turn on z, radius .28) and a pulling bar towards local +x; plug = where its cable ends (world point)"""
    o = Ob(S, at, yaw, node)
    o.add(_b(-.58, .50, .30, .37, -.34, .34, .01), "af_bluegrey")
    o.add(box(.98, .40, .62, .02), "af_bluegrey", (-.04, .37, 0))
    o.add(extrude([(-.55, 0), (.55, 0), (.50, .07), (-.50, .07)], .70), "af_bluegrey", (-.04, .77, 0))
    for z in (-1, 1):
        for x in (-.30, .22):
            o.add(box(.36, .24, .012, .004), "af_bluegrey", (x, .45, z * .312))
        o.add(_b(-.30, .20, .60, .635, .312 * z - .008, .312 * z + .008), "af_white")
        for x in (-.4, .3):
            o.add(box(.05, .08, .02, .004), "af_brass", (x, .74, z * .318))
        _wheel(o, .28, .09, name=(node + ("_w0" if z < 0 else "_w1")) if node else None, at=(-.10, .28, z * .42), rim="af_yellow", seg=18 if not _KEEP.get("plain") else 14, fine=not _KEEP.get("plain"))
    o.add(_rod((-.10, .28, -.44), (-.10, .28, .44), .022, 6), "af_iron")
    o.add(tube(_spline([(.48, .34, 0), (.90, .36, 0), (1.35, .62, 0), (1.52, .86, 0)], 4), .024, 6), "af_yellow")
    o.add(_rod((1.52, .86, -.20), (1.52, .86, .20), .022, 6), "af_yellow")
    o.add(_rod((.58, .32, 0), (.62, .02, 0), .020, 6), "af_iron")
    o.add(cyl(.05, .02, None, 8), "af_iron", (.62, .0, 0))
    for k in range(4):                                            # spare cable hung on the back
        a = np.linspace(0, TAU, 15)
        o.add(tube(np.stack([np.full(15, -.59 - .022 * k), .56 + np.sin(a) * (.15 + .01 * k), np.cos(a) * (.20 + .01 * k)], 1), .013, 5, caps=False), "af_rubber")
    if plug is not None:
        a, b = np.array(o.pt((-.40, .50, .36))), np.array(plug, float)
        d = b - a
        c = _spline([a, a + d * .08 + [0, -.32, 0], (a[0] + d[0] * .22 + .10, .06, a[2] + d[2] * .22 + .08), (a[0] + d[0] * .45 + .22, .06, a[2] + d[2] * .45 + .20), (b[0] + .16, .06, b[2] + .30), (b[0] + .03, .34, b[2] + .10), b], 6)
        c[:, 1] = np.maximum(c[:, 1], .06)                        # it lies on the grass, nowhere in it
        c = (np.linalg.inv(o.m) @ np.c_[c, np.ones(len(c))].T).T[:, :3]
        o.add(tube(c, .022, 6), "af_rubber")                      # a part of the trolley: hidden or moved together with it
    return o


@_plain
def stepladder(S, at, yaw=0, h=1.9):
    """wooden double ladder"""
    o = Ob(S, at, yaw)
    for s in (-1, 1):
        for x in (-1, 1):
            o.add(_bar((x * .27, 0, s * .48), (x * .19, h, s * .03), .030, .065, .004), "af_woodn" if s > 0 else "af_wood")
        if s > 0:
            for k in range(6):
                t = (k + .8) / 6.6
                o.add(_b(-.24 + .06 * t, .24 - .06 * t, -.012, .012, -.055, .055, .003), "af_woodn", (0, h * t, .48 - .45 * t))
        else:
            o.add(_bar((-.23, h * .45, -.27), (.23, h * .45, -.27), .025, .05), "af_wood")
    o.add(_b(-.22, .22, h, h + .025, -.11, .12, .005), "af_woodn")
    o.add(tube(sag((.24, h * .42, .29), (.24, h * .42, -.29), .10, 8), .008, 4), "af_rope")


def engine_stand(S, at, yaw=0):
    """a spare V engine on its steel cradle with small wheels, half covered by a sheet"""
    o = Ob(S, at, yaw)
    for z in (-.34, .34):
        o.add(_b(-.95, .95, .14, .22, z - .04, z + .04, .006), "af_yellow")
        for x in (-.72, .62):
            o.add(_bar((x, .22, z), (x, .78, z * .82), .05, .05, .005), "af_yellow")
            o.add(_bar((x + .28, .22, z), (x, .62, z * .86), .035, .035), "af_yellow")
        for x in (-.85, .85):
            o.add(lathe([(.02, -.025), (.075, -.025), (.075, .025), (.02, .025)], 12).move(rot=(90, 0, 0)).outward((0, 0, 0)), "af_rubber", (x, .075, z))
    for x in (-.9, .9):
        o.add(_b(x - .04, x + .04, .14, .22, -.34, .34, .006), "af_yellow")
    o.add(box(1.45, .36, .46, .06), "af_steel", (0, .62, 0))
    o.add(box(1.10, .16, .30, .05), "af_iron", (0, .48, 0))
    for s in (-1, 1):                                             # two banks of cylinders
        B = trs((0, .92, s * .10), (s * 30, 0, 0))
        bank = box(1.30, .42, .22, .02).move((0, 0, 0), (0, 0, 0))
        o.add(Mesh(bank.v @ B[:3, :3].T + B[:3, 3], bank.i, bank.n @ B[:3, :3].T, bank.uv), "af_black")
        for k in range(6):
            p = B @ [-.52 + k * .21, .20, s * .115, 1]
            q = B @ [-.55 + k * .21, .14, s * .24, 1]
            o.add(tube([p[:3], q[:3], q[:3] + [-.05, -.03, s * .02]], [.040, .042, .036], 7), "af_iron")
        c = box(1.26, .10, .19, .03)
        c = c.move((0, .42, 0))
        o.add(Mesh(c.v @ B[:3, :3].T + B[:3, 3], c.i, c.n @ B[:3, :3].T, c.uv), "af_steel")
    o.add(lathe([(.001, 0), (.10, 0), (.10, .12), (.14, .14), (.14, .20), (.05, .22), (.05, .42), (.001, .42)], 14), "af_steel", (.72, .80, 0), (0, 0, -90))
    o.add(lathe([(.001, 0), (.25, .02), (.28, .10), (.22, .18), (.001, .20)], 14), "af_steel", (-.72, .84, 0), (0, 0, 90))
    x = np.linspace(-1.02, .10, 12)                               # the sheet thrown over the back half
    a = np.linspace(-1, 1, 15)
    V = np.array([[(p + .03 * math.sin(q * 9), 1.42 - .10 * abs(q) ** 1.5 - .95 * max(0, abs(q) - .42) ** 1.15 * 1.5 + .02 * math.sin(p * 17 + q * 5), .44 * np.sign(q) * min(abs(q) * 1.45, 1) + .05 * q * max(0, abs(q) - .5) + .03 * math.sin(p * 13 + q * 3) * abs(q)) for q in a] for p in x])
    V[0, :, 1] -= .10
    o.add(_two(sheet(V)), "af_canvas")


def cowls(S, at, yaw=0):
    """two engine covers taken off a fighter and laid over a pair of trestles"""
    o = Ob(S, at, yaw)
    for x in (-.62, .62):
        for s in (-1, 1):
            for z in (-.30, .30):
                o.add(_bar((x + s * .16, 0, z), (x, .56, z * .9), .04, .05), "af_wood")
        o.add(_b(x - .04, x + .04, .54, .62, -.52, .52, .006), "af_wood")
    for z0, m, y in ((-.24, "af_skin", .62), (.26, "af_skin", .62)):
        a = np.linspace(8, 172, 11)
        V = np.array([[(x, y + (.17 + .03 * (x + .9) / 1.8) * math.sin(math.radians(q)), z0 + .23 * math.cos(math.radians(q))) for q in a] for x in np.linspace(-.92, .92, 5)])
        q = _face(sheet(V), (0, 1, 0))
        o.add(q, m)
        o.add(Mesh(q.v - [0, .012, 0], q.i[:, ::-1], -q.n, q.uv), "af_under")
        for k in (0, -1):
            o.add(tube(V[k], .009, 4, caps=False), "af_steel")
        for k in (0, -1):
            o.add(tube(V[:, k], .009, 4, caps=False), "af_steel")
        for x in np.linspace(-.8, .8, 7):
            for q_ in (14, 166):
                o.add(cyl(.013, .008, None, 6), "af_steel", (x, y + .185 * math.sin(math.radians(q_)) + .003, z0 + .232 * math.cos(math.radians(q_))), (0, 0, 0))


# ---------------------------------------------------------------- lorries and a tractor
def _arc(R0, a0, a1, cx, cy, z0, z1, th=.02, n=12):
    """a mudguard: a bent band round (cx, cy), from angle a0 to a1, between z0 and z1"""
    a = np.radians(np.linspace(a0, a1, n))
    V = lambda r: np.array([[(cx + math.cos(q) * r, cy + math.sin(q) * r, z) for z in (z0, z0 + .03, (z0 + z1) / 2, z1 - .03, z1)] for q in a])
    top, low = V(R0 + th), V(R0)
    top[:, [0, -1]] -= (top[:, [0, -1]] - low[:, [0, -1]]) * .8
    c = (cx, cy, (z0 + z1) / 2)
    m = sheet(top).outward(c)
    k = sheet(low).outward(c)
    return m + Mesh(k.v, k.i[:, ::-1], -k.n, k.uv)


@_plain
def lorry(S, at, yaw=0, kind="tank", node=None, color="af_bluegrey", fine=True):
    """1930s two-axle lorry, 6.5 m, nose to +x. kind tank: petrol bowser with hoses; canvas: covered load bed. With a node its wheels <node>_w0 .. _w3 turn on z (radius .45)"""
    o = Ob(S, at, yaw, node)
    nm = lambda k: f"{node}_w{k}" if node else None
    for z in (-.42, .42):
        o.add(_b(-3.05, 3.1, .60, .78, z - .04, z + .04, .008), "af_black")
    for x in (-2.7, -1.5, -.3, .9):
        o.add(_b(x - .04, x + .04, .62, .74, -.42, .42), "af_black")
    for k, (x, z, tw) in enumerate(((2.10, -.80, 0), (2.10, .80, 0), (-1.55, -.78, 1), (-1.55, .78, 1))):
        _wheel(o, .45, .22, rim=color, name=nm(k), at=(x, .45, z), twin=bool(tw), seg=22 if fine else 14, fine=fine)
        for q in range(3 if fine else 1):
            o.add(_b(x - .48 + q * .07, x + .48 - q * .07, .60 - q * .03, .625 - q * .03, np.sign(z) * .44 - .04, np.sign(z) * .44 + .04), "af_iron")
    for x in (2.10, -1.55):
        o.add(_rod((x, .45, -.8), (x, .45, .8), .05, 8), "af_iron")
    o.add(sphere(.17, 10, 6), "af_iron", (-1.55, .45, 0))
    # bonnet, radiator, lamps, wings
    x = np.array([1.62, 2.2, 2.85, 2.92])
    hw, y1 = np.array([.52, .46, .40, .38]), np.array([1.62, 1.57, 1.50, 1.47])
    a = np.linspace(0, PI, 13)
    f = lambda q, p: np.sign(q) * np.abs(q) ** p
    V = np.array([[(q, .84 + (h - .84) * f(math.sin(b), .55) if 0 < i < 12 else .80, w * f(math.cos(b), .55)) for i, b in enumerate(a)] for q, w, h in zip(x, hw, y1)])
    o.add(sheet(V).outward((2.3, .9, 0)), color)
    o.add(_b(2.90, 3.00, .74, 1.52, -.38, .38, .04), "af_steel")
    o.add(_b(2.99, 3.012, .82, 1.44, -.31, .31), "af_dark")
    for k in range(9 if fine else 4):
        o.add(_b(3.005, 3.022, .82, 1.44, -.30 + k * .075 - .010, -.30 + k * .075 + .010), "af_steel")
    o.add(cyl(.045, .07, .03, 10), "af_steel", (2.95, 1.52, 0))
    for s in (-1, 1):
        for k in range(8 if fine else 0):
            o.add(_b(1.78 + k * .10, 1.82 + k * .10, 1.02, 1.32, s * .497 - .012 - k * .009 * s, s * .497 + .012 - k * .009 * s), "af_dark")
        o.add(_arc(.56, 12, 168, 2.10, .47, s * .62 if s > 0 else -1.02, 1.02 if s > 0 else -.62), "af_black")
        o.add(_b(.92, 1.56, .44, .48, s * .62 if s > 0 else -1.0, 1.0 if s > 0 else -.62, .008), "af_black")
        o.add(_bar((1.55, .50, s * .82), (1.62, .60, s * .82), .40, .03), "af_black")
        o.add(lathe([(.001, -.02), (.09, 0), (.13, .08), (.135, .14)], 14).move((2.80, 1.10, s * .62), (0, 0, -90)), "af_black")
        o.add(_disc(.130, 14).move((2.935, 1.10, s * .62), (0, 0, -90)), "af_glass" if s > 0 else "af_black")
        o.add(lathe([(.138, .0), (.142, .02), (.10, .05), (.09, .05)], 14).move((2.92, 1.10, s * .62), (0, 0, -90)), "af_white")
        o.add(_rod((2.78, .72, s * .60), (2.80, 1.0, s * .62), .018, 6), "af_black")
        o.add(_b(3.16, 3.20, .58, .70, s * .78 - .28, s * .78 + .28, .01), "af_white")
    o.add(_b(3.12, 3.17, .57, .71, -1.05, 1.05, .015), "af_black")
    for s in (-1, 1):
        o.add(_bar((3.0, .66, s * .42), (3.14, .64, s * .42), .05, .08), "af_black")
    o.add(tube([(3.02, .52, 0), (3.20, .50, 0), (3.20, .38, 0), (3.20, .38, .16)], .014, 6), "af_iron")
    # cab
    X0, X1, h0, h1, h2, W_ = .70, 1.66, .78, 1.62, 2.36, .92
    for s in (-1, 1):
        o.add(_b(X0, X1, h0, h1, s * W_ - .03, s * W_ + .03, .012), color)
        for p in (X0 + .04, X1 - .04):
            o.add(_bar((p, h1 - .02, s * (W_ - .01)), (p - (.06 if p > 1 else 0), h2, s * (W_ - .04)), .055, .07, .006), color)
        o.add(_b(X0 + .07, X1 - .13, h1 + .0, h2 - .04, s * (W_ - .035) - .004, s * (W_ - .035) + .004), "af_glass")
        o.line([[(X0 + .12, h0 + .04, s * (W_ + .034)), (X1 - .06, h0 + .04, s * (W_ + .034)), (X1 - .06, h1 - .05, s * (W_ + .034)), (X0 + .12, h1 - .05, s * (W_ + .034)), (X0 + .12, h0 + .04, s * (W_ + .034))]], .011, "af_black")
        o.add(_b(X0 + .16, X0 + .30, 1.36, 1.385, s * (W_ + .045) - .012, s * (W_ + .045) + .012, .003), "af_steel")
        for y in (.98, 1.42):
            o.add(_b(X1 - .09, X1 - .02, y, y + .07, s * (W_ + .036) - .008, s * (W_ + .036) + .008), "af_black")
        o.add(_rod((X1 - .02, 1.70, s * W_), (X1 + .16, 1.86, s * (W_ + .20)), .010, 5), "af_black")
        o.add(cyl(.085, .02, None, 12), "af_black", (X1 + .16, 1.90, s * (W_ + .20)), (0, 0, -90))
    o.add(_b(X0, X0 + .05, h0, h2, -W_, W_, .01), color)
    o.add(_b(X1 - .05, X1, h0, h1 + .02, -W_, W_, .012), color)
    o.add(_b(X1 - .16, X1 - .10, h2 - .10, h2, -W_ + .05, W_ - .05, .006), color)
    o.add(_bar((X1 - .04, h1, 0), (X1 - .11, h2 - .05, 0), .035, .04), color)
    for s in (-1, 1):
        q = box(.008, h2 - h1 - .08, W_ - .10, 0)
        o.add(q, "af_glass", (X1 - .035, h1 + .01, s * W_ / 2), (0, 0, 5.5))
    top = np.array([[(p, h2 - .02 + .10 * (1 - abs(q) ** 2.6) * (1 - abs(2 * (p - X0) / (X1 - X0) - 1) ** 6 * .5), q * (W_ + .05)) for q in np.linspace(-1, 1, 11)] for p in np.linspace(X0 - .05, X1 + .08, 6)])
    o.add(_face(sheet(top), (0, 1, 0)), color)
    o.add(_b(X0 - .04, X1 + .07, h2 - .05, h2 - .015, -W_ - .04, W_ + .04, .01), color)
    o.add(_b(X0 + .10, X0 + .50, 1.10, 1.24, -W_ + .06, W_ - .06, .03), "af_brown")
    o.add(_b(X0 + .06, X0 + .16, 1.24, 1.78, -W_ + .06, W_ - .06, .03), "af_brown")
    o.add(_b(X0 + .06, X1 - .06, h0 + .02, h0 + .06, -W_ + .03, W_ - .03), "af_dark")
    a = np.linspace(0, TAU, 17)
    o.add(tube(np.stack([1.28 + np.sin(a) * .13, 1.55 + np.sin(a) * .16, -.42 + np.cos(a) * .20], 1), .014, 6, caps=False), "af_black")
    if kind == "tank":
        yc, ry, rz = 1.60, .62, .93
        prof = [(-3.00, .0), (-2.99, .55), (-2.95, .86), (-2.86, .97), (-2.80, 1.0), (.36, 1.0), (.42, .97), (.51, .86), (.55, .55), (.56, 0)]
        A = np.linspace(0, TAU, 29)
        g = lambda q: np.sign(q) * np.abs(q) ** .84
        V = np.array([[(p, yc + ry * max(k, 1e-3) * g(math.sin(b)), rz * max(k, 1e-3) * g(math.cos(b))) for b in A] for p, k in prof])
        o.add(sheet(V).outward((-1.2, yc, 0)), color)
        for p in (-2.80, -1.75, -.70, .34):
            o.add(tube(np.array([(p, yc + (ry + .006) * g(math.sin(b)), (rz + .006) * g(math.cos(b))) for b in A]), .016, 5, caps=False), "af_steel")
        for p in (-2.4, -1.22, -.05):
            for s in (-1, 1):
                o.add(_b(p - .10, p + .10, .78, 1.12, s * .46 - .05, s * .46 + .05, .01), "af_black")
        for p in (-2.2, -1.2, -.2):
            o.add(cyl(.22, .09, None, 14), "af_steel", (p, yc + ry - .02, 0))
            o.add(cyl(.25, .03, None, 14), color, (p, yc + ry + .07, 0))
            o.add(_rod((p - .18, yc + ry + .115, 0), (p + .18, yc + ry + .115, 0), .014, 5), "af_steel")
        for z in (-.34, .34):
            o.add(_b(-2.7, .3, yc + ry + .015, yc + ry + .04, z - .10, z + .10), "af_wood")
        for s in (-1, 1):
            m = _word("PETROL", .30, .018)
            o.add(m, "af_yellow", (-1.22, yc + .02, s * (rz + .004)), (0, 0 if s > 0 else 180, 0))
            o.add(_b(-2.6, -.2, yc - .60, yc - .54, s * .97 - .12, s * .97 + .12, .008), "af_black")
        for k in range(3):                                        # hose reels, valves and nozzles at the back
            z = -.42 + k * .42
            o.add(cyl(.05, .12, None, 8), "af_brass", (-3.02, .96, z), (0, 0, 90))
            a = np.linspace(0, TAU, 11)
            o.add(tube(np.stack([np.full(11, -3.17), .96 + np.sin(a) * .07, z + np.cos(a) * .07], 1), .011, 5, caps=False), "af_red")
        for s in (-1, 1):
            for k in range(3):
                a = np.linspace(0, TAU, 15)
                o.add(tube(np.stack([-2.45 + np.cos(a) * (.30 - .03 * (k % 2)), 1.0 + np.sin(a) * (.17 - .02 * (k % 2)) - .02, np.full(15, s * (.99 + .035 * k))], 1), .022, 5, caps=False), "af_rubber")
        for z in (-.26, .26):
            o.add(_rod((-3.10, .62, z), (-3.02, 2.24, z), .018, 6), "af_steel")
        for k in range(6):
            o.add(_rod((-3.095 + k * .012, .80 + k * .24, -.26), (-3.095 + k * .012, .80 + k * .24, .26), .014, 5), "af_steel")
    else:
        for k in range(9):
            z = -1.0 + (k + .5) * 2.0 / 9
            o.add(_b(-3.05, .56, .90, .95, z - .105, z + .105), "af_wood")
        for q in (-2.8, -1.6, -.4, .4):
            o.add(_b(q - .05, q + .05, .78, .90, -1.0, 1.0), "af_woodd")
        for s in (-1, 1):
            for k in range(3):
                o.add(_b(-3.05, .58, .95 + k * .17, 1.105 + k * .17, s * 1.02 - .018, s * 1.02 + .018, .004), color)
        for k in range(3):
            o.add(_b(-3.08, -3.04, .95 + k * .17, 1.105 + k * .17, -1.02, 1.02, .004), color)
        A = np.linspace(0, PI, 17)
        g = lambda q, p: np.sign(q) * np.abs(q) ** p
        xs = np.linspace(-3.05, .56, 22)
        V = np.array([[(p, (1.42 if b in (A[0], A[-1]) else 1.42 + (1.02 - .045 * abs(math.sin(i / 21 * 4 * PI)) * math.sin(b)) * g(math.sin(b), .50)), 1.045 * g(math.cos(b), .50)) for b in A] for i, p in enumerate(xs)])
        o.add(_two(sheet(V)), "af_canvas")
        o.add(_face(Mesh(V[-1], [[0, j, j + 1] for j in range(1, 16)]), (1, 0, 0)), "af_canvas")
        for i in (0, 5, 10, 16, 21):
            o.add(tube(V[i] * [1, .995, .995] + [0, -.01, 0], .018, 5, caps=False), "af_wood")
        for s in (-1, 1):
            o.add(tube([(q, 1.40 + .03 * (k % 2), s * 1.055) for k, q in enumerate(np.linspace(-3.0, .5, 20))], .009, 4), "af_rope")
        r = np.random.default_rng(4)
        for k in range(5):
            w = r.uniform(.5, .8)
            o.add(box(w, r.uniform(.4, .8), .6, .02), "af_woodg", (-2.5 + k * .55, .95, r.uniform(-.4, .4)), (0, r.uniform(-9, 9), 0))
    return o


@_plain
def tractor(S, at, yaw=0, node=None):
    """small tractor for pulling aircraft and trolleys, 2.7 m, nose to +x. Seat at (-.55, 1.05, 0)"""
    o = Ob(S, at, yaw, node)
    nm = lambda k: f"{node}_w{k}" if node else None
    for s in (-1, 1):
        _wheel(o, .56, .30, rim="af_yellow", name=nm(0 if s < 0 else 1), at=(-.62, .56, s * .66), seg=22)
        _wheel(o, .33, .16, rim="af_yellow", name=nm(2 if s < 0 else 3), at=(.92, .33, s * .52), seg=18)
        o.add(_arc(.62, 20, 172, -.62, .56, .48 if s > 0 else -.84, .84 if s > 0 else -.48), "af_dgreen")
    o.add(_rod((-.62, .56, -.6), (-.62, .56, .6), .07, 8), "af_iron")
    o.add(_rod((.92, .36, -.5), (.92, .36, .5), .04, 8), "af_iron")
    o.add(_b(-.95, 1.15, .46, .74, -.20, .20, .04), "af_iron")
    x = np.array([-.10, .5, 1.12, 1.17])
    a = np.linspace(0, PI, 11)
    f = lambda q: np.sign(q) * np.abs(q) ** .5
    V = np.array([[(q, .72 + (h - .72) * f(math.sin(b)), w * f(math.cos(b))) for b in a] for q, w, h in zip(x, (.30, .28, .25, .23), (1.22, 1.19, 1.14, 1.10))])
    o.add(sheet(V).outward((.5, .8, 0)), "af_dgreen")
    o.add(_b(1.13, 1.20, .60, 1.12, -.25, .25, .03), "af_yellow")
    for k in range(6):
        o.add(_b(1.195, 1.212, .68, 1.05, -.19 + k * .076 - .012, -.19 + k * .076 + .012), "af_dark")
    for s in (-1, 1):
        for k in range(5):
            o.add(_b(.15 + k * .15, .22 + k * .15, .84, 1.02, s * .27 - .006, s * .27 + .006), "af_dark")
        o.add(lathe([(.001, 0), (.07, .02), (.09, .09), (.09, .11)], 12).move((1.05, 1.00, s * .34), (0, 0, -90)), "af_black")
        o.add(_disc(.085, 12).move((1.155, 1.00, s * .34), (0, 0, -90)), "af_glass")
    o.add(tube([(.72, 1.14, .10), (.72, 1.62, .10), (.70, 1.70, .10)], .035, 8), "af_iron")
    o.add(_b(-1.05, -.15, .66, .70, -.34, .34, .006), "af_iron")
    a = np.linspace(0, TAU, 17)
    o.add(tube(np.stack([-.20 + np.sin(a) * .10, 1.30 + np.sin(a) * .13, np.cos(a) * .19], 1), .015, 6, caps=False), "af_black")
    o.add(_rod((-.20, 1.30, 0), (.05, 1.02, 0), .018, 6), "af_iron")
    V = np.array([[(-.55 + p * .20, 1.02 + .05 * p * p + .10 * max(0, -p) ** 2 + .04 * q * q, q * .22 * (1 - .2 * abs(p))) for q in np.linspace(-1, 1, 7)] for p in np.linspace(-1, 1, 7)])
    o.add(_two(sheet(V)), "af_yellow")
    o.add(_rod((-.75, .70, 0), (-.55, 1.02, 0), .025, 6), "af_iron")
    o.add(_b(-1.25, -.95, .42, .47, -.05, .05, .01), "af_iron")
    return o


# ---------------------------------------------------------------- buildings
def _pane(o, x, y, z, w, h, nx=2, ny=2, frame="af_woodw", yaw=0, glass="af_glass", sill=True):
    """a framed window standing proud of a wall that looks along +z before yaw; (x, y, z) = middle of its foot on the wall"""
    R = trs((x, y, z), (0, yaw, 0))
    def A(m, mat):
        o.add(Mesh(m.v @ R[:3, :3].T + R[:3, 3], m.i, m.n @ R[:3, :3].T, m.uv), mat)
    A(_b(-w / 2, w / 2, 0, h, -.03, .012), glass)
    for q in (-w / 2, w / 2):
        A(_b(q - .035, q + .035, -.03, h + .03, -.03, .05, .006), frame)
    for q in (0, h):
        A(_b(-w / 2, w / 2, q - .035, q + .035, -.03, .046, .006), frame)
    for k in range(1, nx):
        q = -w / 2 + k * w / nx
        A(_b(q - .014, q + .014, 0, h, 0, .034), frame)
    for k in range(1, ny):
        q = k * h / ny
        A(_b(-w / 2, w / 2, q - .014, q + .014, 0, .032), frame)
    if sill:
        A(_b(-w / 2 - .09, w / 2 + .09, -.085, -.03, -.03, .11, .01), frame)


def _pitched(o, x0, x1, z0, z1, y, rise, mat, over=.28, th=.07, edge="af_woodw", gables=None):
    """pitched roof with its ridge along x; gables = material of the end walls"""
    zc, hw = (z0 + z1) / 2, (z1 - z0) / 2
    k = rise / hw
    L = math.hypot(hw + over, rise + over * k)
    for s in (-1, 1):
        e, r = np.array([y - over * k, zc + s * (hw + over)]), np.array([y + rise, zc])
        m = box(x1 - x0 + 2 * over, th, L, .008, False)
        ang = math.degrees(math.atan2(r[0] - e[0], hw + over))
        o.add(m, mat, ((x0 + x1) / 2, (e[0] + r[0]) / 2 + th * .5, (e[1] + r[1]) / 2), (s * ang, 0, 0))
        for x in (x0 - over - .015, x1 + over + .015):
            o.add(_bar((x, e[0] + th * .4, e[1]), (x, r[0] + th * .4, r[1]), .035, th * 1.9), edge)
    o.add(_b(x0 - over, x1 + over, y + rise + th * .75, y + rise + th * 1.35, zc - .09, zc + .09, .02), mat)
    if gables:
        for x, d in ((x0, -1), (x1, 1)):
            V = np.array([(x, y, z0), (x, y, z1), (x, y + rise, zc)])
            m = _face(Mesh(V, [[0, 1, 2]]), (d, 0, 0))
            m.uv = np.stack([m.v[:, 2], m.v[:, 1]], 1)
            o.add(m, gables)


def _coat(o, at, mat, k=0):
    """a flying jacket or life vest on its peg: shoulders, body with a front seam, hanging sleeves, a collar"""
    st = [(0, .05, .05), (-.05, .12, .06), (-.10, .20, .075), (-.30, .19, .085), (-.55, .185, .085), (-.74, .205, .09), (-.76, .19, .08)]
    a = np.linspace(0, TAU, 13)
    V = np.array([[(math.cos(q) * w * (1 + .05 * math.sin(3 * q + y * 9 + k)), y, math.sin(q) * d) for q in a] for y, w, d in st])
    o.add(sheet(V).outward((0, -.4, 0)), mat, at)
    for s in (-1, 1):
        o.add(tube([(s * .15, -.10, 0), (s * .235, -.24, .02), (s * .255, -.46, .05), (s * .24, -.66, .07)], [.062, .058, .05, .046], 8), mat, at)
    o.add(tube(_spline([(-.075, -.04, .05), (0, -.015, -.02), (.075, -.04, .05), (0, -.12, .075), (-.075, -.04, .05)], 3), .022, 6, caps=False), "af_cream", at)
    o.add(_b(-.006, .006, -.72, -.12, .078, .094), "af_brass", at)


def dispersal(S, at, yaw=0):
    """wooden dispersal hut, 6.4 x 3.6 m, front to +z: open door (node hut_door: rot y 0 shut .. -105 open), windows, stove pipe, fire buckets, a bench of kit inside.
    Returns the object"""
    o = Ob(S, at, yaw)
    W2, D2, y0, H = 3.2, 1.8, .22, 2.45
    r = np.random.default_rng(11)
    for x in np.linspace(-W2 + .2, W2 - .2, 5):                   # brick piers
        for z in (-D2 + .15, D2 - .15):
            o.add(_b(x - .16, x + .16, -.05, y0 - .06, z - .16, z + .16), "af_brick")
    o.add(_b(-W2 - .03, W2 + .03, y0 - .07, y0, -D2 - .03, D2 + .03, .01), "af_woodd")
    dx0, dx1 = -1.75, -.85                                        # doorway
    def wall(a, b, h0, h1, z, n):                                 # upright boards with a lip
        k = max(1, int(round((b - a) / .20)))
        for j in range(k):
            u0, u1 = a + (b - a) * j / k, a + (b - a) * (j + 1) / k
            m = _up(_b(u0 + .004, u1 - .004, h0, h1, z - .02, z + .02 + .008 * (j % 2), .004))
            m.uv = m.uv + [r.random() * .9, r.random() * .9]
            o.add(m, "af_woodb" if r.random() < .8 else "af_woodd")
    for a, b in ((-W2, dx0), (dx1, W2)):
        wall(a, b, y0, H, D2, 0)
    wall(dx0, dx1, 2.12, H, D2, 0)
    for z, d in ((-D2, -1),):
        o.add(_b(-W2, W2, y0, H, z - .02, z + .02), "af_boards")
    for x in (-W2, W2):
        o.add(_b(x - .02, x + .02, y0, H, -D2, D2), "af_boards")
    for x in (-W2, W2):
        for z in (-D2, D2):
            o.add(_up(_b(x - .06, x + .06, y0, H, z - .06, z + .06, .01)), "af_woodw")
    o.add(_b(-W2 + .03, W2 - .03, y0, y0 + .02, -D2 + .03, D2 - .03), "af_wood")
    for a, b, c, d in ((-W2 + .03, W2 - .03, -D2 + .025, -D2 + .04), (-W2 + .025, -W2 + .04, -D2, D2), (W2 - .04, W2 - .025, -D2, D2)):
        o.add(_b(a, b, y0, H, c, d), "af_cream")
    o.add(_b(-W2, W2, H - .02, H, -D2, D2), "af_inside")
    _pitched(o, -W2, W2, -D2, D2, H, 1.05, "af_felt", .32, .05, "af_woodw", "af_boards")
    for x in np.linspace(-W2, W2, 6):                             # battens on the felt
        for s in (-1, 1):
            k = 1.05 / D2
            o.add(_bar((x, H - .32 * k + .085, s * (D2 + .32)), (x, H + 1.05 + .085, s * .03), .05, .02), "af_woodd")
    for x in (-2.55, .35, 1.95):
        _pane(o, x, 1.02, D2 + .028, .92 if x > 0 else .70, 1.0, 3 if x > 0 else 2, 2)
    for y, z in ((1.05, 0),):
        _pane(o, W2 + .02, y, z, 1.0, .95, 3, 2, yaw=90)
        _pane(o, -W2 - .02, y, z, 1.0, .95, 3, 2, yaw=-90)
    for a, b, c, d in ((dx0 - .08, dx0, y0, 2.18), (dx1, dx1 + .08, y0, 2.18), (dx0 - .08, dx1 + .08, 2.10, 2.20)):
        o.add(_b(a, b, c, d, D2 - .03, D2 + .055, .008), "af_woodw")
    d = o.part("hut_door", (dx0 + .01, y0, D2 + .035), (0, -78, 0))
    for k in range(5):
        d.add(_up(_b(.01 + k * .174, .01 + (k + 1) * .174 - .006, .02, 1.86, -.018, .018, .004)), "af_woodg")
    for y in (.30, 1.55):
        d.add(_b(.02, .86, y, y + .10, .018, .040, .004), "af_woodg")
    d.add(_bar((.08, .40, .03), (.80, 1.56, .03), .02, .09), "af_woodg")
    d.add(sphere(.03, 8, 5), "af_brass", (.80, .95, .05))
    for k in range(2):
        o.add(_b(dx0 - .10, dx1 + .10, 0 if k == 0 else 0, .11 * (2 - k) - .01, D2 + .04 + .26 * k, D2 + .30 + .26 * k, .012), "af_wood")
    # inside, seen through the door: a table with a lamp, a stove, coats
    o.add(_b(-1.0, .7, .90, .95, -1.2, -.5, .008), "af_wood")
    for x in (-.9, .6):
        for z in (-1.1, -.6):
            o.add(_b(x - .03, x + .03, y0, .90, z - .03, z + .03), "af_wood")
    o.add(cyl(.10, .14, .06, 10), "af_brass", (-.7, .95, -.8))
    o.add(sphere(.075, 10, 7), "af_lit", (-.7, 1.15, -.8), shadow=False)
    o.add(_b(-2.85, -.95, 1.86, 1.95, -D2 + .04, -D2 + .06, .004), "af_woodw")
    for k in range(4):
        _coat(o, (-2.55 + k * .45, 1.90, -D2 + .15), ("af_navy", "af_bluegrey", "af_brown", "af_yellow")[k], k)
    # stove pipe with collar and hat
    o.add(cyl(.085, 1.45, None, 12), "af_iron", (1.55, H + .15, -.55))
    o.add(cyl(.15, .10, .10, 12), "af_iron", (1.55, H + .68, -.55))
    for y in (H + .95, H + 1.35):
        o.add(lathe([(.086, 0), (.098, .01), (.098, .035), (.086, .045)], 12), "af_iron", (1.55, y, -.55))
    o.add(cyl(.17, .09, .02, 12), "af_iron", (1.55, H + 1.68, -.55))
    for k in range(3):
        a = k * TAU / 3
        o.add(_rod((1.55 + math.cos(a) * .08, H + 1.58, -.55 + math.sin(a) * .08), (1.55 + math.cos(a) * .11, H + 1.70, -.55 + math.sin(a) * .11), .008, 4), "af_iron")
    # red fire buckets on a rail, a water butt under the eave
    o.add(_b(-3.05, -2.05, .78, .83, D2 + .03, D2 + .07, .005), "af_woodw")
    for k in range(3):
        x = -2.90 + k * .35
        o.add(cyl(.095, .21, .13, 12), "af_red", (x, .50, D2 + .17))
        o.add(tube(_spline([(x - .125, .71, D2 + .17), (x, .84, D2 + .12), (x + .125, .71, D2 + .17)], 4), .007, 4), "af_steel")
    o.add(cyl(.30, .86, .30, 14), "af_woodd", (3.0, 0, D2 + .42))
    for y in (.12, .44, .74):
        o.add(lathe([(.302, 0), (.312, .005), (.312, .045), (.302, .05)], 14), "af_iron", (3.0, y, D2 + .42))
    o.add(_disc(.27, 14, .80), "af_puddle", (3.0, 0, D2 + .42), shadow=False)
    # name board without words: squadron colours in stripes
    o.add(_b(-.62, 1.32, 2.12, 2.36, D2 + .03, D2 + .07, .01), "af_woodw")
    for k, c in enumerate(("af_navy", "af_red", "af_yellow", "af_navy", "af_red", "af_yellow")):
        o.add(_b(-.50 + k * .29, -.27 + k * .29, 2.17, 2.31, D2 + .065, D2 + .085, .004), c)
    return o


def deckchair(S, at, yaw=0, cloth="af_deck1", name=None):
    """folding chair of beech and striped canvas; the sitter looks along local +z; hips at (0, .36, -.05)"""
    o = Ob(S, at, yaw)
    w = .30
    for s in (-1, 1):
        o.add(_bar((s * w, .02, .52), (s * w, 1.02, -.48), .028, .045, .004), "af_woodn")
        o.add(_bar((s * (w - .035), .02, -.50), (s * (w - .035), .50, .42), .028, .045, .004), "af_woodn")
        o.add(_bar((s * (w + .03), .10, -.62), (s * (w + .03), .62, -.10), .022, .035), "af_woodn")
    for y, z in ((1.0, -.46), (.06, .48)):
        o.add(_rod((-w, y, z), (w, y, z), .016, 6), "af_woodn")
    for y, z in ((.48, .40), (.05, -.46)):
        o.add(_rod((-w + .03, y, z), (w - .03, y, z), .016, 6), "af_woodn")
    p = _spline([(1.0, -.47), (.72, -.32), (.40, -.10), (.30, .12), (.36, .30), (.49, .41)], 4)
    V = np.array([[(q * (w - .05), y - .025 * (1 - q * q), z) for q in np.linspace(-1, 1, 7)] for y, z in p])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m = _face(sheet(V), (0, 1, .3))
    m.uv = np.stack([V[..., 0].ravel(), np.repeat(L, 7)], 1)
    o.add(m, cloth)
    if name:
        S.spot(name, o.pt((0, .36, -.05)), yaw)
    return o


def bell_post(S, at, yaw=0, node="bell"):
    """the alarm bell on its post; node `bell` hangs at its yoke and swings on x (-25 .. 25)"""
    o = Ob(S, at, yaw)
    o.add(_up(box(.14, 2.35, .14, .015)), "af_woodw", (0, -.1, 0))
    o.add(_bar((-.05, 2.12, 0), (.62, 2.12, 0), .10, .11, .01), "af_woodw")
    o.add(_bar((.05, 1.72, 0), (.42, 2.08, 0), .07, .08, .006), "af_woodw")
    o.add(_b(-.10, .72, 2.22, 2.25, -.16, .16, .006), "af_felt")
    b = o.part(node, (.44, 2.04, 0))
    b.add(lathe([(.001, -.06), (.05, -.065), (.095, -.10), (.115, -.17), (.125, -.26), (.165, -.34), (.18, -.37), (.165, -.375), (.11, -.27), (.09, -.12), (.001, -.09)], 18).outward((0, -.2, 0)), "af_brass")
    b.add(cyl(.022, .09, None, 8), "af_iron", (0, -.07, 0))
    b.add(sphere(.035, 8, 6), "af_iron", (0, -.35, 0))
    b.add(tube([(0, -.36, 0), (.01, -.55, .01), (0, -.82, 0)], .010, 5), "af_rope")
    b.add(sphere(.028, 7, 5), "af_rope", (0, -.84, 0))
    return o


def gramophone(S, at, yaw=0):
    """little table with a wind-up gramophone, mugs and a teapot"""
    o = Ob(S, at, yaw)
    o.add(_b(-.42, .42, .62, .66, -.28, .28, .008), "af_wood")
    for x in (-.36, .36):
        o.add(_bar((x, 0, -.24), (x, .62, .22), .03, .045), "af_wood")
        o.add(_bar((x, 0, .24), (x, .62, -.22), .03, .045), "af_wood")
    o.add(box(.30, .15, .28, .012), "af_brown", (-.16, .66, 0))
    o.add(cyl(.12, .014, None, 18), "af_black", (-.16, .815, 0))
    o.add(cyl(.045, .004, None, 12), "af_red", (-.16, .829, 0))
    h = _spline([(-.27, .82, -.10), (-.29, .98, -.13), (-.24, 1.10, -.10), (-.12, 1.16, 0), (.05, 1.24, .12)], 4)
    rr = np.interp(np.linspace(0, 1, len(h)), [0, .5, .8, 1], [.014, .028, .09, .20])
    m = tube(h, rr, 12, caps=False)
    o.add(_two(m), "af_brass")
    for k, (x, z, c) in enumerate(((.14, .12, "af_white"), (.26, -.05, "af_bluegrey"), (.33, .14, "af_white"))):
        o.add(lathe([(.001, 0), (.034, 0), (.038, .085), (.032, .085), (.028, .02)], 10), c, (x, .66, z))
        o.add(tube(_spline([(x + .036, .725, z), (x + .066, .715, z), (x + .036, .68, z)], 3), .006, 4), c)


def windsock(S, at, h=6.4, node="sock"):
    """windsock on its mast. Node `sock`: pivot at the ring, the sock blows along local +x: rot y = where the wind blows to, rot z = 0 level .. -65 hanging"""
    o = Ob(S, at)
    o.add(lathe([(.10, 0), (.10, .4), (.055, .5), (.04, h), (.001, h + .02)], 10), "af_woodw")
    o.add(sphere(.07, 8, 6), "af_red", (0, h + .05, 0))
    o.add(cyl(.42, .16, .30, 12), "af_block", (0, -.04, 0))
    for k in range(3):
        a = k * TAU / 3 + .4
        o.add(_rod((math.cos(a) * 2.3, .02, math.sin(a) * 2.3), (0, h * .72, 0), .010, 4), "af_wire")
        o.add(_bar((math.cos(a) * 2.32, -.1, math.sin(a) * 2.32), (math.cos(a) * 2.24, .22, math.sin(a) * 2.24), .05, .05), "af_wood")
    q = o.part(node, (0, h - .18, 0), (0, 24, -16))
    L, n, A = 3.0, 21, np.linspace(0, TAU, 17)
    x = np.linspace(.16, L, n)
    rr = np.interp(x, [.16, L], [.42, .20])
    V = np.array([[(u, -.10 * (u / L) ** 2 * L * .5 + r_ * math.sin(b) * (1 + .05 * math.sin(u * 7)), r_ * math.cos(b) * (1 + .05 * math.cos(u * 6)) + .07 * math.sin(u * 2.4)) for b in A] for u, r_ in zip(x, rr)])
    for k in range(5):
        q.add(_two(sheet(V[k * 4:k * 4 + 5])), "af_orange" if k % 2 == 0 else "af_white")
    q.add(tube(V[0], .018, 5, caps=False), "af_steel")
    for k in range(0, 16, 4):
        q.add(_rod((0, 0, 0), V[0, k], .008, 4), "af_steel")
    q.add(cyl(.06, .16, None, 8), "af_steel", (0, -.08, 0))
    return o


@_plain
def nissen(S, at, yaw=0, L=11.0, R=2.5, seed=1):
    """half-round hut of corrugated iron, brick end with door and windows towards +z"""
    o = Ob(S, at, yaw)
    a = np.linspace(0, PI, 17)
    V = np.array([[(math.cos(q) * R, .15 + math.sin(q) * R, z) for q in a] for z in (0, -L)])
    m = sheet(V).outward((0, 0, -L / 2))
    m.uv = np.stack([np.repeat([0., L], 17), np.tile(a * R, 2)], 1)
    o.add(m, "af_ribs")
    P = np.array([(math.cos(q) * (R - .04), .15 + math.sin(q) * (R - .04)) for q in a])
    for z, d in ((-.12, 1), (-L + .12, -1)):
        e = _face(Mesh(np.c_[P, np.full(17, z)], [[0, j, j + 1] for j in range(1, 16)]), (0, 0, d))
        o.add(e, "af_brick")
    o.add(tube(np.c_[np.stack([np.cos(a) * R, .15 + np.sin(a) * R], 1), np.zeros(17)], .045, 5), "af_ribs")
    o.add(_b(-R - .1, R + .1, -.05, .16, -L - .1, .12, .02), "af_block")
    o.add(_b(-.45, .45, .16, 2.10, -.12, -.06, .01), "af_woodg")
    for x in (-.49, .49):
        o.add(_b(x - .05, x + .05, .16, 2.18, -.12, -.03), "af_woodw")
    o.add(_b(-.54, .54, 2.10, 2.20, -.12, -.03), "af_woodw")
    for x in (-1.35, 1.35):
        _pane(o, x, .95, -.10, .72, .85, 2, 2)
    o.add(cyl(.08, .9, None, 8), "af_iron", (.9, 2.35, -L * .4))
    o.add(cyl(.14, .07, .02, 8), "af_iron", (.9, 3.27, -L * .4))
    return o


@_plain
def bell_tent(S, at, yaw=0, R=2.3, h=3.0, seed=1, mat="af_tent"):
    """round army tent with sagging cloth, an open way in towards +z with both flaps folded back, guy ropes and pegs"""
    o = Ob(S, at, yaw)
    ys = np.array([.02, .55, .95, 1.32, 1.62, 2.12, h, h + .02])
    ks = np.interp(ys, [.02, .55, 1.32, 2.12, h, h + .02], [1.0, 1.0, .66, .34, .05, .001])
    half = np.arcsin(np.clip(.52 * np.clip(1 - ys / 1.62, 0, 1) ** .7 / (R * ks), 0, 1))       # the way in: half its angle at every height, 0 from 1.62 m up

    def wall(n, k=1.0, folds=True):
        """the cloth round the tent from one edge of the way in to the other"""
        V = []
        for y, q, e in zip(ys, ks * k, half):
            a = e + np.linspace(0, 1, n + 1) * (TAU - 2 * e)
            f = 1 - .035 * (np.arange(n + 1) % 2) * (1 if .1 < q < .9 else .5) * folds
            V.append(np.stack([np.sin(a) * R * q * f, y - .05 * (f < 1) * (.1 < q < .9), np.cos(a) * R * q * f], 1))
        return sheet(np.array(V)).outward((0, 1, 0))
    m = wall(32)
    m.uv = np.stack([np.arctan2(m.v[:, 0], m.v[:, 2]) * R * .8, m.v[:, 1]], 1)
    o.add(m, mat)
    m = wall(9, .91, False)                                      # dark lining: what one sees through the way in
    o.add(Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "af_inside", shadow=False)
    o.add(_disc(R * .92, 16, .03), "af_inside", shadow=False)
    for s in (-1, 1):                                             # the two door flaps, folded back: they start on the edge and lie 4 to 9 cm outside the wall
        V = []
        for y, q, e in zip(ys[:5], ks, half):
            w = .12 + .34 * (1 - y / 1.62)
            a = s * (e + np.array([0, .08, .38, .75, 1.0]) * w / (R * q))
            d = R * q + np.array([0, .055, .09, .075, .042])
            V.append(np.stack([np.sin(a) * d, np.full(5, y + .02), np.cos(a) * d], 1))
        m = sheet(np.array(V)).outward((0, 1, 0))
        m.uv = np.stack([m.v[:, 0], m.v[:, 1]], 1)
        o.add(m, mat)
    o.add(_rod((0, 0, 0), (0, h + .12, 0), .04, 6), "af_wood")
    for k in range(10):
        q = (k + .5) * TAU / 10 + PI / 2
        p, e = np.array([math.cos(q) * R * .98, .62, -math.sin(q) * R * .98]), np.array([math.cos(q) * (R + 1.0), .03, -math.sin(q) * (R + 1.0)])
        o.add(tube([p, e], .009, 3, caps=False), "af_rope")
        o.add(_bar(e + [0, -.08, 0], e + [math.cos(q) * .06, .14, -math.sin(q) * .06], .035, .035), "af_wood")


@_plain
def hangar(S, at, yaw=0, fine=True):
    """big hangar, 34 x 26 m, 10.4 m high, curved camouflaged roof, steel sliding doors half open towards +z, a lit inside with roof trusses"""
    o = Ob(S, at, yaw)
    W2, D2, He, Rise = 17.0, 13.0, 5.2, 5.2
    a = np.linspace(-1, 1, 25)
    x, y = a * (W2 + .3), He + Rise * (1 - np.abs(a) ** 2.15)
    V = np.array([[(p, q, z) for p, q in zip(x, y)] for z in np.linspace(-D2 - .3, D2 + .4, 7)])
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    m = _face(sheet(V), (0, 1, 0))
    m.uv = np.stack([np.tile(s, 7), V[..., 2].ravel()], 1)
    o.add(m, "af_roof")
    k = _face(sheet(V - [0, .16, 0]), (0, -1, 0))
    k.uv = m.uv
    o.add(k, "af_ribsin")
    for z in np.linspace(-D2, D2 + .3, 7):                        # raised joints of the roofing
        o.add(tube(np.c_[x, y + .02, np.full(25, z)], .055, 4), "af_felt")
    for z in (D2 + .42, -D2 - .32):
        o.add(tube(np.c_[x, y - .08, np.full(25, z)], .13, 5), "af_dgreen")
    for q in (-W2, W2):
        d = np.sign(q)
        o.add(_b(q - .15, q + .15, 0, He + .1, -D2, D2), "af_brick")
        for z in np.linspace(-D2, D2, 7):
            o.add(_b(q + d * .15 - .30, q + d * .15 + .30, 0, He - .5, z - .35, z + .35, .04), "af_brick")
        for z in np.linspace(-D2 + 2.2, D2 - 2.2, 6 if fine else 3):
            _pane(o, q + d * .15, 2.0, z, 1.9, 1.7, 3, 3, "af_dgreen", 90 * d, sill=False)
    # annexe with a flat roof on the right side
    o.add(_b(W2 + .15, W2 + 5.2, 0, 3.1, -9, 7), "af_brick")
    o.add(_b(W2 + .0, W2 + 5.5, 3.1, 3.35, -9.3, 7.3, .03), "af_block")
    for q in (1.5, 3.7):
        _pane(o, W2 + q, 1.0, 7.0, 1.2, 1.3, 3, 2)
    for z in (-6, -3, 0, 3, 5.6):
        _pane(o, W2 + 5.2, 1.0, z, 1.2, 1.3, 3, 2, yaw=90)
    # front: sheeting over the doors up to the roof line
    yt = 6.4
    j = y > yt + .15
    P = np.vstack([[(x[j][0], yt)], np.c_[x[j], y[j] - .1], [(x[j][-1], yt)]])
    f = _face(Mesh(np.c_[P, np.full(len(P), D2 + .10)], [[0, q, q + 1] for q in range(1, len(P) - 1)]), (0, 0, 1))
    o.add(f, "af_roof")
    o.add(_b(-W2 + .1, W2 - .1, yt - .45, yt + .15, D2 - .15, D2 + .45, .03), "af_dgreen")
    for q in np.linspace(-12, 12, 7):
        o.add(_b(q - .06, q + .06, yt, He + Rise * (1 - abs(q / (W2 + .3)) ** 2.15) - .12, D2 + .10, D2 + .20), "af_dgreen")
    for q in (-W2 + .5, W2 - .5):
        o.add(_b(q - .6, q + .6, 0, He + .6, D2 - .4, D2 + .5, .05), "af_brick")
    for sd in (-1, 1):                                            # three leaves pushed behind each other at each side
        for k in range(3):
            c, z = sd * (13.9 - k * 1.15), D2 + .34 - k * .22
            w = 4.6
            o.add(_b(c - w / 2, c + w / 2, .08, yt - .42, z - .05, z + .05, .01), "af_dgreen")
            for q in (-w / 2 + .1, 0, w / 2 - .1):
                o.add(_b(c + q - .07, c + q + .07, .08, yt - .42, z + .05, z + .11), "af_green")
            for q in (.10, 2.9, 5.75):
                o.add(_b(c - w / 2, c + w / 2, q, q + .14, z + .05, z + .12), "af_green")
            for q in (-w / 4, w / 4):
                _pane(o, c + q, 4.0, z + .06, w / 2 - .5, 1.2, 4, 2, "af_green", sill=False)
    # inside
    o.add(_b(-W2 + .2, W2 - .2, -.04, .06, -D2 + .1, D2 + 1.2), "af_block")
    P = np.vstack([[(-W2 + .1, 0)], np.c_[x, y - .2], [(W2 - .1, 0)]])
    for z, d, mt in ((-D2 + .1, 1, "af_ribsin"), (-D2 - .1, -1, "af_roof")):
        o.add(_face(Mesh(np.c_[P, np.full(len(P), z)], [[0, q, q + 1] for q in range(1, len(P) - 1)]), (0, 0, d)), mt)
    for q in np.linspace(-12, 12, 7):                             # bright windows in the back wall
        o.add(_b(q - 1.5, q + 1.5, 1.8, 4.6, -D2 + .10, -D2 + .16), "af_lit", shadow=False)
        for t in (-.75, 0, .75):
            o.add(_b(q + t - .05, q + t + .05, 1.8, 4.6, -D2 + .16, -D2 + .22), "af_dgreen")
        o.add(_b(q - 1.5, q + 1.5, 3.15, 3.25, -D2 + .16, -D2 + .22), "af_dgreen")
    for z in np.linspace(-9.5, 9.5, 5) if fine else ():                           # bow trusses
        o.add(tube(np.c_[x[2:-2], y[2:-2] - .30, np.full(21, z)], .09, 4), "af_grey")
        o.add(_rod((x[2], y[2] - .35, z), (x[-3], y[2] - .35, z), .08, 4), "af_grey")
        for q in range(4, 21, 2):
            o.add(tube([(x[q], y[q] - .3, z), (x[q + (1 if q < 12 else -1)], y[2] - .35, z), (x[q + (2 if q < 12 else -2)], y[q + (2 if q < 12 else -2)] - .3, z)], .045, 3, caps=False), "af_grey")
    for q in (-8, 0, 8) if fine else ():
        for z in (-5, 4):
            o.add(lathe([(.42, 0), (.12, .22), (.05, .30)], 10), "af_dgreen", (q, 4.55, z))
            o.add(_disc(.36, 10, .03).move(rot=(180, 0, 0)), "af_lit", (q, 4.55, z), shadow=False)
    return o


@_plain
def watch_office(S, at, yaw=0):
    """white control building: two floors, wide windows, a balcony with rails all round the front, a glazed lookout and rails on the roof, a signal mast"""
    o = Ob(S, at, yaw)
    W2, D2, h1, h2 = 5.0, 3.8, 3.2, 6.2
    o.add(_b(-W2, W2, 0, h2, -D2, D2, .02), "af_plaster")
    o.add(_b(-W2 - .06, W2 + .06, 0, .45, -D2 - .06, D2 + .06, .02), "af_brick")
    o.add(_b(-W2 - .18, W2 + .18, h2, h2 + .22, -D2 - .18, D2 + .18, .03), "af_white")
    for y, h in ((1.0, 1.35), (h1 + .75, 1.75)):
        for x in (-3.5, -1.35, .85, 3.3) if y < 2 else (-3.35, 0, 3.35):
            if y < 2 and x == .85:
                continue
            _pane(o, x, y, D2, 1.5 if y < 2 else 2.8, h, 3 if y < 2 else 5, 2, "af_green")
        for sd in (-1, 1):
            for z in (-2.0, .4, 2.5) if y > 2 else (-1.6, 1.5):
                _pane(o, sd * W2, y, z, 1.7, h, 3, 2, "af_green", 90 * sd)
    o.add(_b(.35, 1.35, .05, 2.25, D2, D2 + .06, .01), "af_woodg")
    o.add(_b(.15, 1.55, 2.30, 2.42, D2 - .02, D2 + .70, .02), "af_white")
    o.add(_b(.1, 1.6, 0, .14, D2, D2 + .8, .02), "af_block")
    # balcony
    o.add(_b(-W2 - 1.2, W2 + 1.2, h1 + .30, h1 + .48, D2 - 5.0, D2 + 1.35, .02), "af_white")
    for x in np.linspace(-W2 + .4, W2 - .4, 5):
        o.add(_bar((x, h1 - .35, D2), (x, h1 + .30, D2 + 1.05), .10, .12), "af_white")
    def rail(p, y, n):
        p = np.asarray(p, float)
        for h in (1.02, .55):
            o.add(tube(np.c_[p[:, 0], np.full(len(p), y + h), p[:, 1]], .028, 5), "af_white")
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        for u in np.linspace(0, d[-1], n):
            q = (np.interp(u, d, p[:, 0]), np.interp(u, d, p[:, 1]))
            o.add(_b(q[0] - .025, q[0] + .025, y, y + 1.02, q[1] - .025, q[1] + .025), "af_white")
    e = 1.12
    rail([(-W2 - e, D2 - 4.9), (-W2 - e, D2 + 1.27), (W2 + e, D2 + 1.27), (W2 + e, D2 - 4.9)], h1 + .48, 21)
    rail([(-W2, -D2), (-W2, D2), (W2, D2), (W2, -D2), (-W2, -D2)], h2 + .22, 27)
    # lookout on the roof
    y = h2 + .22
    o.add(_b(-1.8, 1.8, y, y + .95, -2.4, 1.2, .02), "af_plaster")
    o.add(_b(-1.72, 1.72, y + .95, y + 2.05, -2.32, 1.12), "af_glass")
    for x in np.linspace(-1.76, 1.76, 6):
        for z in (-2.36, 1.16):
            o.add(_b(x - .05, x + .05, y + .95, y + 2.05, z - .05, z + .05), "af_white")
    for z in np.linspace(-1.5, .4, 3):
        for x in (-1.76, 1.76):
            o.add(_b(x - .05, x + .05, y + .95, y + 2.05, z - .05, z + .05), "af_white")
    o.add(_b(-2.1, 2.1, y + 2.05, y + 2.22, -2.7, 1.5, .03), "af_white")
    # outside ladder, signal mast with yard and balls, a big letter C on a yellow board
    for z in (-.24, .24):
        o.add(_rod((W2 + .30, .0, z - 2.9), (W2 + .30, h2 + 1.1, z - 2.9), .03, 5), "af_white")
    for k in range(22):
        o.add(_rod((W2 + .30, .3 + k * .32, -3.14), (W2 + .30, .3 + k * .32, -2.66), .018, 4), "af_white")
    o.add(lathe([(.06, 0), (.03, 6.5), (.001, 6.52)], 8), "af_white", (-3.6, h2 + .2, -1.5))
    o.add(_rod((-4.9, h2 + 5.2, -1.5), (-2.3, h2 + 5.2, -1.5), .025, 5), "af_white")
    for x, c in ((-4.7, "af_red"), (-4.15, "af_black")):
        o.add(sphere(.22, 10, 7), c, (x, h2 + 4.6, -1.5))
        o.add(_rod((x, h2 + 4.7, -1.5), (x, h2 + 5.2, -1.5), .01, 4), "af_wire")
    o.add(_b(2.0, 3.4 - .2, h1 + .62, h1 + 1.9, D2 + 1.32, D2 + 1.38, .01), "af_yellow")
    o.add(_word("C", .90, .03), "af_black", (2.6, h1 + 1.26, D2 + 1.38))
    return o


@_plain
def church(S, at, yaw=0, spire=False):
    """village church from far: square tower with battlements, nave with a tiled roof"""
    o = Ob(S, at, yaw)
    o.add(_b(-2.6, 2.6, 0, 16, -2.6, 2.6), "af_stone")
    for x in (-2.6, 2.6):
        for z in (-2.6, 2.6):
            o.add(_b(x - .5, x + .5, 0, 14.5, z - .5, z + .5), "af_stone")
            o.add(_b(x - .45, x + .45, 16, 18.2, z - .45, z + .45), "af_cope")
    for k in range(4):
        for s in (-1, 1):
            o.add(_b(-2.1 + k * 1.2, -1.5 + k * 1.2, 16, 16.9, s * 2.6 - .2, s * 2.6 + .2), "af_cope")
            o.add(_b(s * 2.6 - .2, s * 2.6 + .2, 16, 16.9, -2.1 + k * 1.2, -1.5 + k * 1.2), "af_cope")
    for s in (-1, 1):
        o.add(_b(-.8, .8, 11, 14, s * 2.62 - .03, s * 2.62 + .03), "af_dark")
        o.add(_b(s * 2.62 - .03, s * 2.62 + .03, 11, 14, -.8, .8), "af_dark")
    o.add(cyl(1.0, .1, None, 14), "af_white", (0, 9.3, 2.6), (90, 0, 0))
    if spire:
        o.add(lathe([(2.4, 0), (.05, 11), (.001, 11.1)], 8, False), "af_felt", (0, 16, 0))
    o.add(_b(2.6, 17, 0, 6, -3.6, 3.6), "af_stone")
    _pitched(o, 2.6, 17, -3.6, 3.6, 6, 3.6, "af_tiles", .3, .12, "af_cope", "af_stone")
    for k in range(5):
        o.add(_b(4 + k * 2.6, 4.9 + k * 2.6, 2, 4.8, 3.58, 3.66), "af_dark")


@_plain
def cottage(S, at, yaw=0, w=8.0, d=6.0, h=3.4, wall="af_plaster", roof="af_tiles", seed=1):
    """house of the village, seen from far"""
    o = Ob(S, at, yaw)
    o.add(_b(-w / 2, w / 2, 0, h, -d / 2, d / 2), wall)
    _pitched(o, -w / 2, w / 2, -d / 2, d / 2, h, d * .46, roof, .3, .12, "af_woodw", wall)
    for x in (-w * .32, w * .32):
        for y in (.9, 2.1) if h > 4 else (.9,):
            o.add(_b(x - .55, x + .55, y, y + 1.1, d / 2, d / 2 + .06), "af_white")
            o.add(_b(x - .45, x + .45, y + .1, y + 1.0, d / 2 + .05, d / 2 + .08), "af_glass")
    o.add(_b(-.5, .5, 0, 2.1, d / 2, d / 2 + .07), "af_woodg")
    for x in (-w / 2 + .5, w / 2 - .5) if seed % 2 else (w / 2 - .5,):
        o.add(_b(x - .4, x + .4, h, h + d * .46 + 1.1, -.35, .35), "af_brick")
        for z in (-.15, .15):
            o.add(cyl(.12, .35, .10, 6), "af_tiles", (x, h + d * .46 + 1.1, z))


def far_plane():
    """a small fighter seen from far, nose to +x on its wheels: list of (mesh, material), about 700 triangles"""
    if "plane" in _KEEP:
        return _KEEP["plane"]
    from snowkit import loft, sring
    st = [(3.55, .30, -.30, .32), (3.0, .42, -.46, .46), (1.6, .46, -.58, .56), (.4, .47, -.60, .66), (-.9, .44, -.52, .70), (-2.4, .28, -.30, .46), (-4.1, .07, .02, .26)]
    B = [(loft([sring(x, w, a, b, 2.6, 10) for x, w, a, b in st]).outward((0, 0, 0)), "af_skin")]
    B.append((lathe([(.29, 0), (.24, .18), (.12, .36), (.001, .42)], 12).move((3.52, 0, 0), (0, 0, -90)), "af_yellow"))
    def wing(span, chord, y, x, dih, n, mat):
        z = np.linspace(-1, 1, n)
        out = []
        for lo in (0, 1):
            V = []
            for q in z:
                c = chord * math.sqrt(max(1 - q ** 2 * .97, .02))
                t = .06 * chord * (1 - .5 * abs(q))
                V.append([(x + c * (.40 - u), y + abs(q) * dih + t * f, q * span) for u, f in ((0, 0), (.08, .8), (.3, 1.1), (.65, .7), (1, 0))] if not lo else [(x + c * (.40 - u), y + abs(q) * dih - t * f, q * span) for u, f in ((0, 0), (.08, .5), (.3, .7), (.65, .4), (1, 0))])
            out.append((_face(sheet(V), (0, -1 if lo else 1, 0)), mat if not lo else "af_under"))
        return out
    B += wing(5.05, 2.35, -.38, .55, .42, 9, "af_skin") + wing(1.75, 1.05, .18, -3.55, .0, 5, "af_skin")
    fin = extrude([(-3.0, .20), (-3.35, .95), (-3.75, 1.28), (-4.2, 1.22), (-4.45, .75), (-4.35, .05), (-3.9, .02)], .09)
    B.append((fin, "af_skin"))
    B.append((sphere(1, 9, 5).move((-.35, .62, 0), scale=(.95, .40, .34)), "af_glass"))
    for k in range(3):
        a = math.radians(k * 120 + 20)
        B.append((box(.05, 1.42, .20, .02).move((3.66, 0, 0), (math.degrees(a), 12, 0)), "af_black"))
    for s in (-1, 1):
        B.append((_bar((1.05, -.45, s * .80), (1.35, -1.55, s * .95), .10, .12), "af_steel"))
        B.append((lathe([(.05, -.08), (.30, -.08), (.32, 0), (.30, .08), (.05, .08)], 10).move((1.35, -1.60, s * 1.02), (90, 0, 0)).outward((1.35, -1.6, s * 1.02)), "af_rubber"))
        B.append((_bar((.95, -.50, s * .90), (1.30, -1.35, s * 1.06), .02, .40), "af_skin"))
        for r_, c, k in ((.62, "af_rb", 1), (.42, "af_rw", 2), (.22, "af_rr", 3)):
            B.append((_disc(r_, 10).move((.35, -.38 + .42 * .70 + .135 + .012 * k, s * 3.5), (s * 4.5, 0, 0)), c))
        for r_, c, k in ((.42, "af_rb", 1), (.29, "af_rw", 2), (.15, "af_rr", 3)):
            m = _face(_disc(r_, 10).move(rot=(90, 0, 0)), (0, 0, s))
            B.append((m.move((-1.9, .06, s * (.345 + .012 * k)), (0, s * 6.5, 0)), c))
    out = [(m.move((0, 1.88, 0), (0, 0, 12)), mat) for m, mat in B]
    low = min(m.v[:, 1].min() for m, _ in out)
    _KEEP["plane"] = [(m.move((0, -low, 0)), mat) for m, mat in out]
    return _KEEP["plane"]


def far_planes(S, spots):
    """parked aircraft in the distance: spots = [(x, z, yaw)]"""
    s = np.array(spots, float)
    for m, mat in far_plane():
        S.scatter(m, mat, np.stack([s[:, 0], 0 * s[:, 0], s[:, 1]], 1), np.stack([0 * s[:, 0], s[:, 2], 0 * s[:, 0]], 1))


def balloon(S, at, yaw=0, node="balloon", s=1.0, foot=None):
    """barrage balloon with three fat fins, on its cable; the node drifts and turns"""
    o = Ob(S, at, yaw, node, scale=s)
    prof = [(.001, 9.5), (1.6, 9.1), (2.9, 7.8), (3.75, 5.4), (4.0, 2.6), (3.75, -.6), (3.0, -4.0), (1.9, -7.0), (.8, -9.0), (.001, -9.6)]
    o.add(lathe(prof[::-1], 20).move(rot=(0, 0, -90)).outward((0, 0, 0)), "af_balloon")
    for r_ in (0, 118, -118):
        m = sphere(1, 12, 8).move((-7.2, 2.9, 0), (0, 0, -14), (3.6, 2.6, .75))
        o.add(m.move(rot=(r_, 0, 0)), "af_balloon")
    for x, r_ in ((5.4, 3.80), (0, 3.86), (-4.0, 3.06)):
        a = np.linspace(0, TAU, 21)
        o.add(tube(np.stack([np.full(21, x), np.cos(a) * r_, np.sin(a) * r_], 1), .05, 4, caps=False), "af_grey")
    for x in (5, 1.5, -2, -5):
        for z in (-1, 1):
            o.add(_rod((x, -2.6 if abs(x) < 4 else -2.0, z * 2.3), (0, -9, 0), .035, 3), "af_wire")
    L = (at[1] - 0) / s
    o.add(_rod((0, -9, 0), (0, -L, 0) if foot is None else foot, .035, 3), "af_wire")
    return o


# ---------------------------------------------------------------- things along the lane
def notice(S, at, yaw=0, node="board", words=("FLYING", "FIELD"), w=2.3, hs=(.42, .42), low=.78, color="af_navy", letters="af_cream", roof=True, seed=1):
    """thick wooden notice board on two posts: planks with gaps, a bolted frame, a small shingle cap, and raised solid letters. The node stands at its foot"""
    o = Ob(S, at, yaw, node)
    r = np.random.default_rng(seed)
    H = sum(hs) + .17 * (len(hs) + 1)
    n = max(3, int(round(H / .20)))
    for k in range(n):                                            # planks
        y = low + k * H / n
        m = _b(-w / 2 + r.normal(0, .006), w / 2 + r.normal(0, .006), y + .004, y + H / n - .004, -.030, .030 + r.uniform(-.003, .003), .008)
        m.uv = m.uv + [k * .37, k * .21]
        o.add(m, color)
    for s in (-1, 1):
        q = _up(box(.15, low + H + .34, .15, .018))
        o.add(q, "af_woodd", (s * (w / 2 + .055), -.22, 0), (0, 0, r.normal(0, .5)))
        o.add(extrude([(-.10, 0), (.10, 0), (.0, .10)], .20), "af_woodd", (s * (w / 2 + .055), low + H + .115, 0))
        o.add(_bar((s * (w / 2 + .03), .05, -.55), (s * (w / 2 + .03), low * .95, -.06), .07, .09, .008), "af_woodd")
        for y in (low + .10, low + H - .10):
            for z in (.078,):
                o.add(cyl(.026, .022, None, 6), "af_iron", (s * (w / 2 + .055), y, z), (90, 0, 0))
    for y in (low - .045, low + H + .0):
        o.add(_b(-w / 2 - .01, w / 2 + .01, y, y + .05, -.055, .062, .010), "af_woodw")
    for x in (-w / 2 + .03, w / 2 - .03):
        o.add(_up(_b(x - .03, x + .03, low, low + H, .025, .058, .008)), "af_woodw")
    if roof:
        for s in (-1, 1):
            o.add(box(w + .52, .035, .24, .008), "af_woodd", (0, low + H + .20, s * .095), (s * 30, 0, 0))
        o.add(_b(-w / 2 - .27, w / 2 + .27, low + H + .255, low + H + .295, -.03, .03, .008), "af_woodd")
    y = low + H - .17
    for t, h in zip(words, hs):
        m = _word(t, h, .030)
        b = m.v[:, 0]
        k = min(1.0, (w - .30) / (b.max() - b.min()))
        o.add(m.move(scale=(k, 1, 1)), letters, (0, y - h / 2, .031))
        y -= h + .17
    for x in (-w * .47, w * .47):                                 # screws in the planks
        for k in range(n):
            o.add(cyl(.011, .006, None, 6), "af_steel", (x * .93, low + (k + .5) * H / n, .030), (90, 0, 0))
    return o


def gate_barrier(S, at, yaw=0, node="barrier", L=5.4):
    """red and white barrier pole across a road: it reaches along local +x. Node `barrier` turns on z at its bolt, 1.02 m up: 0 shut, 78 open (its post is the still node barrier_base)"""
    o = Ob(S, at, yaw, f"{node}_base")
    for s in (-1, 1):
        o.add(extrude([(-.15, .0), (.15, .0), (.08, 1.16), (-.08, 1.16)], .03), "af_dgreen", (0, 0, s * .10))
    o.add(box(.60, .22, .46, .03), "af_block", (0, -.10, 0))
    o.add(cyl(.028, .30, None, 8), "af_steel", (0, 1.02, -.15), (90, 0, 0))
    p = o.part(node, (0, 1.02, 0))
    n = 9
    for k in range(n):
        a, b = .10 + (L - .1) * k / n, .10 + (L - .1) * (k + 1) / n
        r0, r1 = .062 - .022 * k / n, .062 - .022 * (k + 1) / n
        p.add(cyl(r0, b - a, r1, 12).move((a, 0, 0), (0, 0, -90)), "af_red" if k % 2 == 0 else "af_white")
    p.add(_b(-1.0, .12, -.05, .05, -.045, .045, .012), "af_dgreen")
    for k in range(3):
        p.add(cyl(.19, .085, None, 16).move((-.80, -.04, -.14 + k * .095), (90, 0, 0)).move((0, 0, .09)), "af_iron")
    p.add(cyl(.20, .015, None, 18).move((L * .52, 0, .058), (90, 0, 0)), "af_red")
    p.add(cyl(.12, .010, None, 16).move((L * .52, 0, .072), (90, 0, 0)), "af_white")
    p.add(tube(sag((L - .1, -.04, 0), (L * .62, -.04, 0), .28, 8), .008, 4), "af_rope")
    e = o.pt((L - .22, 0, 0))
    o.add(_up(box(.11, .98, .11, .012)), "af_woodw", (L - .22, -.05, 0))
    for s in (-1, 1):
        o.add(_b(L - .27, L - .17, .90, 1.14, s * .075 - .015, s * .075 + .015, .004), "af_iron")
    return o


@_plain
def sentry_box(S, at, yaw=0):
    """upright boarded box with a pitched lid, open to +z, slanted stripes on the sides; standing place inside"""
    o = Ob(S, at, yaw)
    w, d, h = 1.06, .98, 2.25
    o.add(_b(-w / 2 - .05, w / 2 + .05, 0, .10, -d / 2 - .05, d / 2 + .05, .01), "af_woodd")
    for x in (-w / 2, w / 2):
        for k in range(5):
            z0 = -d / 2 + k * d / 5
            o.add(_up(_b(x - .018, x + .018, .10, h, z0 + .003, z0 + d / 5 - .003, .003)), "af_woodv")
        for k in range(4):                                        # painted slanted bands, solid laths
            y = .35 + k * .55
            o.add(_bar((x + np.sign(x) * .022, y, -d / 2 + .02), (x + np.sign(x) * .022, y + .30, d / 2 - .02), .012, .16), "af_woodw")
    for k in range(6):
        x0 = -w / 2 + k * w / 6
        o.add(_up(_b(x0 + .003, x0 + w / 6 - .003, .10, h, -d / 2 - .018, -d / 2 + .018, .003)), "af_woodv")
    for x in (-w / 2, w / 2):
        o.add(_up(_b(x - .045, x + .045, .10, h + .02, d / 2 - .05, d / 2 + .04, .008)), "af_woodw")
    o.add(_b(-w / 2, w / 2, h - .16, h + .02, d / 2 - .03, d / 2 + .035, .006), "af_woodw")
    o.add(_b(-w / 2 + .02, w / 2 - .02, .55, .57, -d / 2 + .02, -d / 2 + .20), "af_wood")
    for s in (-1, 1):
        o.add(_bar((s * (w / 2 + .12), h - .02, 0), (0, h + .40, 0), d + .24, .04, .006), "af_felt")
    o.add(_face(Mesh([(-w / 2, h, d / 2 + .02), (w / 2, h, d / 2 + .02), (0, h + .36, d / 2 + .02)], [[0, 1, 2]]), (0, 0, 1)), "af_woodv")
    o.add(_face(Mesh([(-w / 2, h, -d / 2 - .02), (w / 2, h, -d / 2 - .02), (0, h + .36, -d / 2 - .02)], [[0, 1, 2]]), (0, 0, -1)), "af_woodv")
    return o


def phone_box(S, at, yaw=0):
    """red telephone kiosk with small panes, a domed roof and four lit name panels; the door is on local +z"""
    o = Ob(S, at, yaw)
    w, h = .46, 2.02
    o.add(box(1.02, .12, 1.02, .02), "af_block")
    o.add(box(.98, .10, .98, .015), "af_black", (0, .12, 0))
    for x in (-w + .045, w - .045):
        for z in (-w + .045, w - .045):
            o.add(box(.09, h, .09, .014), "af_red", (x, .22, z))
    o.add(box(.96, .30, .96, .03), "af_red", (0, h + .10, 0))
    o.add(box(1.02, .05, 1.02, .015), "af_red", (0, h + .10, 0))
    for k in range(4):
        R = trs((0, 0, 0), (0, 90 * k, 0))
        def A(m, mat, shadow=True):
            o.add(Mesh(m.v @ R[:3, :3].T, m.i, m.n @ R[:3, :3].T, m.uv), mat, shadow=shadow)
        A(_b(-.36, .36, .22, .50, w - .06, w - .02, .01), "af_red")
        if k == 2:
            A(_b(-.36, .36, .22, 2.1, w - .06, w - .03, .01), "af_red")
        else:
            A(_b(-.36, .36, .50, 2.08, w - .045, w - .040), "af_glass", False)
            for y in np.linspace(.50, 2.08, 8):
                A(_b(-.36, .36, y - .012, y + .012, w - .055, w - .015), "af_red")
            for x in (-.36, -.24, .24, .36):
                A(_b(x - .013, x + .013, .50, 2.08, w - .055, w - .015), "af_red")
        A(_b(-.34, .34, 2.19, 2.34, w + .005, w + .03, .006), "af_white")
        if k % 2 == 0:
            A(_word("TELEPHONE", .075, .008).move((0, 2.265, w + .030)), "af_black")
        else:
            A(_b(-.26, .26, 2.240, 2.290, w + .028, w + .036), "af_black")
        a = np.linspace(0, PI, 11)                                # curved gable
        P = np.stack([np.cos(a) * .47, 2.42 + np.sin(a) * .13], 1)
        A(extrude(P, .05).move((0, 0, w - .01)), "af_red")
    G_ = np.array([[(x, 2.42 + .15 * (1 - (abs(x) / .48) ** 2.4) * (1 - (abs(z) / .48) ** 2.4), z) for x in np.linspace(-.47, .47, 9)] for z in np.linspace(-.47, .47, 9)])
    o.add(_face(sheet(G_), (0, 1, 0)), "af_red")
    o.add(_b(.36, .385, 1.05, 1.25, w - .01, w + .03, .004), "af_brass")
    o.add(_b(-.16, .16, 1.10, 1.60, -w + .06, -w + .20, .01), "af_black")
    return o


def pillar_box(S, at, yaw=0):
    """round red letter box with a cap, a slot and a black foot"""
    o = Ob(S, at, yaw)
    o.add(lathe([(.235, 0), (.235, .20), (.21, .22), (.205, 1.24), (.225, 1.27), (.225, 1.31), (.255, 1.33), (.265, 1.38), (.22, 1.45), (.10, 1.50), (.001, 1.51)], 22), "af_red")
    o.add(cyl(.242, .19, None, 22), "af_black")
    o.add(_b(-.12, .12, 1.10, 1.135, .185, .212), "af_dark")
    o.add(_bar((-.13, 1.15, .215), (.13, 1.15, .215), .03, .015), "af_red")
    o.add(_b(-.085, .085, .74, .98, .195, .214, .004), "af_white")
    o.add(tube([(-.13, .46, .175), (.13, .46, .175), (.13, 1.04, .175), (-.13, 1.04, .175), (-.13, .46, .175)], .007, 4), "af_red")
    return o


def milestone(S, at, yaw=0, text="7"):
    """old whitewashed milestone with a round head and a raised number"""
    o = Ob(S, at, yaw, rot=(-3, yaw, 2))
    a = np.linspace(0, PI, 11)
    P = np.vstack([[(.22, -.2)], np.stack([np.cos(a) * .21, .58 + np.sin(a) * .19], 1), [(-.22, -.2)]])
    m = extrude(P, .20)
    o.add(m, "af_block")
    o.add(extrude(P * [.86, .92] + [0, .02], .225), "af_white")
    o.add(_word(text, .24, .02), "af_black", (0, .50, .112))
    for k in range(9):
        q = k * 2.4
        o.add(_blob(.05, k, .5), "af_crown1", (math.cos(q) * .2, .02 + .05 * (k % 3), math.sin(q) * .11))
    return o


def finger_post(S, at, yaw=0, arms=(4, 176, -62), h=2.65):
    """signpost with blank arrow boards (the names were painted over in 1940); arms = directions in degrees, 0 along +x"""
    o = Ob(S, at, yaw, rot=(1.2, yaw, -1.6))
    o.add(_up(box(.13, h + .4, .13, .018)), "af_woodw", (0, -.4, 0))
    o.add(_up(box(.17, .80, .17, .022)), "af_black", (0, -.3, 0))
    o.add(extrude([(-.10, 0), (.10, 0), (0, .15)], .20), "af_woodw", (0, h, 0))
    for k, a in enumerate(arms):
        y = h - .22 - .25 * (k // 2) - .02 * (k % 2)
        P = [(.05, -.10), (.98, -.10), (1.16, 0), (.98, .10), (.05, .10)]
        m = extrude(P, .035)
        o.add(m, "af_woodw", (0, y, 0), (0, a, 0))
        for z in (-.0225, .0225):                                 # a dark painted bar where the name was, and an arrow head
            o.add(extrude([(.20, -.045), (.80, -.045), (.80, .045), (.20, .045)], .008).move((0, 0, z)), "af_dgreen", (0, y, 0), (0, a, 0))
            o.add(extrude([(.86, -.055), (.99, 0), (.86, .055)], .008).move((0, 0, z)), "af_black", (0, y, 0), (0, a, 0))
    return o


@_plain
def fence(S, a, b, h=1.05, rails=2, seed=1, mat="af_wood", step=2.3, gaps=(), y=bed):
    """post and rail fence between two (x, z) points; gaps = shares of the length (from, to) that stay open"""
    r = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    n = max(1, int(round(L / step)))
    p = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
    g = y(p[:, 0], p[:, 1])
    yaw = -math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    openg = lambda t: any(u < t < v for u, v in gaps)
    post = _up(box(.115, h + .42, .10, .012))
    for k in range(n + 1):
        t = k / n
        if openg(t) and openg(t - .5 / n) and openg(t + .5 / n):
            continue
        S.add(post, mat, (p[k, 0], g[k] - .30, p[k, 1]), (r.normal(0, 1.6), yaw + r.normal(0, 3), r.normal(0, 1.6)))
    s = np.array([-(b - a)[1], (b - a)[0]]) / L * .06
    for k in range(n):
        if openg((k + .5) / n):
            continue
        for q in range(rails):
            e = h * (.92 - .46 * q)
            u, v = p[k] + s, p[k + 1] + s
            j0, j1 = r.normal(0, .018, 2)
            S.add(_bar((u[0], g[k] + e + j0, u[1]), (v[0], g[k + 1] + e + j1, v[1]), .035, .105, .006), mat)


def five_bar(S, at, yaw=0, node="farmgate", w=3.0):
    """field gate with five bars and a brace between two round posts. Node: hinge at local x = 0, rot y 0 shut, -80 open towards +z"""
    o = Ob(S, at, yaw)
    for x in (-.14, w + .12):
        o.add(lathe([(.10, -.3), (.10, 1.30), (.05, 1.38), (.001, 1.39)], 10), "af_woodd", (x, 0, 0))
    g = o.part(node, (0, 0, 0))
    for k, y in enumerate((.18, .38, .60, .84, 1.10)):
        g.add(_b(.02, w - .04, y, y + .085, -.022, .022, .005), "af_wood")
    for x in (.05, w - .08, w * .5):
        g.add(_up(_b(x - .045, x + .045, .10, 1.24 if x < .1 else 1.18, -.04, .04, .006)), "af_wood")
    g.add(_bar((.08, .18, .035), (w * .92, 1.12, .035), .02, .08), "af_wood")
    for y in (.28, 1.02):
        g.add(_b(-.10, .30, y, y + .05, .040, .052, .003), "af_iron")
    return o


@_plain
def poles(S, xs, z, h=7.0, seed=3):
    """telegraph poles in a row along x with two cross-arms, white insulators and six sagging wires"""
    r = np.random.default_rng(seed)
    P = []
    for x in xs:
        g = float(bed(x, z))
        o = Ob(S, (x, g, z), 0, rot=(r.normal(0, 1), r.normal(0, 3), r.normal(0, 1)))
        o.add(_up(tube([(0, -.4, 0), (0, h * .5, 0), (0, h, 0)], [.15, .125, .10], 9)), "af_woodd")
        o.add(lathe([(.11, 0), (.001, .10)], 9), "af_iron", (0, h, 0))
        q = []
        for y in (h - .30, h - .85):
            o.add(_b(-.045, .045, y - .06, y + .06, -.85, .85, .008), "af_woodd", (.10, 0, 0))
            for s in (-1, 1):
                o.add(_bar((.12, y - .05, s * .50), (.08, y - .42, 0), .012, .035), "af_iron")
            for v in (-.75, -.42, .42, .75) if y > h - .5 else (-.42, .42):
                o.add(lathe([(.012, 0), (.012, .07), (.040, .08), (.050, .12), (.034, .145), (.045, .165), (.030, .21), (.001, .22)], 6), "af_white", (.10, y + .06, v))
                q.append(o.pt((.10, y + .22, v)))
        for k in range(5):
            o.add(_rod((-.14, 2.6 + k * .55, .0), (.14, 2.6 + k * .55, .0), .012, 4), "af_iron")
        P.append(q)
    S.line([sag(a, b, .45 + .06 * j, 9) for u, v in zip(P[:-1], P[1:]) for j, (a, b) in enumerate(zip(u, v))], .013, mat="af_cable")


def hay_cart(S, at, yaw=0):
    """four-wheeled farm waggon with a high load of hay, a fork stuck in it"""
    o = Ob(S, at, yaw)
    r = np.random.default_rng(7)
    for x, R in ((-1.15, .62), (1.20, .46)):
        for s in (-1, 1):
            _spokewheel(o, R, .085, "af_red", "af_iron", 12 if R > .5 else 10, at=(x, R, s * .92))
        o.add(_rod((x, R, -.9), (x, R, .9), .05, 7), "af_iron")
    for s in (-1, 1):
        o.add(_b(-1.95, 1.95, .86, .98, s * .42 - .05, s * .42 + .05, .01), "af_woodb")
        o.add(_b(-2.0, 2.0, 1.02, 1.36, s * .86 - .022, s * .86 + .022, .005), "af_woodg")
        for x in np.linspace(-1.85, 1.85, 5):
            o.add(_up(_b(x - .035, x + .035, .96, 1.62, s * .90 - .025, s * .90 + .025, .005)), "af_woodb")
        o.add(_b(-2.05, 2.05, 1.52, 1.58, s * .96 - .03, s * .96 + .03, .006), "af_woodb")
    o.add(_b(-2.0, 2.0, .98, 1.03, -.88, .88), "af_wood")
    for s in (-1, 1):
        o.add(_bar((1.5, .62, s * .30), (3.9, .72, s * .34), .06, .07, .01), "af_woodb")
    A = np.linspace(0, PI, 15)
    f = lambda q: np.sign(q) * np.abs(q) ** .62
    V = np.array([[(x, 1.08 + (1.35 * (1 - .35 * abs(x / 2.1) ** 4) * f(math.sin(b))) * (1 + .05 * math.sin(x * 5 + b * 4)), 1.10 * f(math.cos(b)) * (1 + .06 * math.sin(x * 4 + b * 7))) for b in A] for x in np.linspace(-2.1, 2.1, 13)])
    q = V.mean(1, keepdims=True)
    V = np.concatenate([(q[:1] + (V[:1] - q[:1]) * [1, .80, .80]) - [.16, 0, 0], V, (q[-1:] + (V[-1:] - q[-1:]) * [1, .80, .80]) + [.16, 0, 0]])
    m = sheet(V).outward((0, 1.2, 0))
    for e, d in ((0, -1), (-1, 1)):
        m = m + _face(Mesh(V[e], [[0, j, j + 1] for j in range(1, 14)]), (d, 0, 0))
    o.add(m, "af_hay")
    n = 300
    u, b = r.uniform(-2.1, 2.1, n), np.arccos(r.uniform(-1, 1, n))
    p = np.stack([u, 1.08 + 1.35 * (1 - .35 * np.abs(u / 2.1) ** 4) * f(np.sin(b)), 1.10 * f(np.cos(b))], 1)
    R = trs(o.at, o.rot)
    d = np.stack([r.normal(0, .8, n), np.sin(b) * .5 - .1, np.cos(b) * .9 + r.normal(0, .3, n)], 1)
    S.scatter(G._clump(41, 5, .30, .012, .05, .8, 2), "af_straw", p @ R[:3, :3].T + R[:3, 3], up=d @ R[:3, :3].T, spin=r.uniform(0, 360, n), scale=r.uniform(.6, 1.25, n), color=r.uniform(.78, 1.12, (n, 1)) * [[1, .95, .85]], shadow=False)
    n = 110                                                       # wisps at both ends
    b, h_, s = r.uniform(.2, PI - .2, n), np.sqrt(r.uniform(0, 1, n)), r.choice([-1, 1], n)
    p = np.stack([s * 2.24, 1.10 + .86 * f(np.sin(b)) * h_, .85 * f(np.cos(b)) * h_], 1)
    S.scatter(G._clump(41, 5, .30, .012, .05, .8, 2), "af_straw", p @ R[:3, :3].T + R[:3, 3], up=np.stack([s, r.normal(-.3, .5, n), r.normal(0, .6, n)], 1) @ R[:3, :3].T, spin=r.uniform(0, 360, n), scale=r.uniform(.6, 1.1, n), color=r.uniform(.78, 1.1, (n, 1)) * [[1, .95, .85]], shadow=False)
    o.add(_rod((.7, 2.2, .25), (.25, 3.35, .55), .020, 6), "af_woodn")
    return o


def haycock(S, at, h=1.6, seed=1):
    """a small round heap of hay drying in the field"""
    r = np.random.default_rng(seed + 500)
    y = float(bed(*at))
    a = np.linspace(0, TAU, 15)
    V = np.array([[(math.cos(q) * k * h * (.62 + .04 * math.sin(3 * q + seed)), v * h, math.sin(q) * k * h * (.62 + .04 * math.cos(2 * q + seed))) for q in a] for k, v in ((1.0, -.06), (1.03, .12), (.94, .42), (.70, .72), (.38, .92), (.02, 1.0))])
    m = sheet(V).outward((0, h * .4, 0))
    L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V[:, 0], axis=0), axis=1))]
    m.uv = np.stack([np.tile(a * h * .6, 6), np.repeat(L_, 15)], 1)
    S.add(m, "af_hay", (at[0], y, at[1]))
    n = 34
    b, t = r.uniform(0, TAU, n), r.uniform(.05, .95, n)
    w = np.interp(t, [0, .42, .72, .92, 1], [1.0, .94, .70, .38, .02]) * h * .62
    p = np.stack([at[0] + np.cos(b) * w, y + t * h, at[1] + np.sin(b) * w], 1)
    S.scatter(G._clump(41, 5, .30, .012, .05, .8, 2), "af_straw", p, up=np.stack([np.cos(b), t * .6, np.sin(b)], 1), spin=r.uniform(0, 360, n), scale=r.uniform(.6, 1.1, n), color=r.uniform(.78, 1.1, (n, 1)) * [[1, .95, .85]], shadow=False)


def bridge(S):
    """brick and stone bridge that carries the lane over the brook: arch, wing walls, low parapets with coping"""
    x0, w = float(brook_x(LANE_Z)), 4.6
    a = np.linspace(0, PI, 13)
    arch = np.stack([np.cos(a) * 1.35, -.72 + np.sin(a) * .62], 1)
    import forge as F
    out = np.vstack([[(-w, -.9)], [(-1.35, -.9)], arch[::-1], [(1.35, -.9)], [(w, -.9), (w, .10), (-w, .10)]])
    for s in (-1, 1):
        z = LANE_Z + s * 2.32
        S.add(F.holed(out, (), .34), "af_stone", (x0, 0, z))
        for k in range(13):                                       # the ring of wedge stones
            b = PI * (np.array([k + .04, k + .5, k + .96]) / 13)
            i_, o_ = np.stack([np.cos(b) * 1.35, -.72 + np.sin(b) * .62], 1), np.stack([np.cos(b) * 1.66, -.72 + np.sin(b) * .90], 1)
            S.add(extrude(np.vstack([i_, o_[::-1]]), .42 + .02 * (k % 2)), "af_cope", (x0, 0, z))
        h = .52 if s > 0 else .74                                 # the near wall is lower, the wheels stay in sight
        S.add(box(2 * w - .4, h, .34, .02), "af_stone", (x0, .08, z))
        n = 12
        for k in range(n):
            u = -w + .2 + (k + .5) * (2 * w - .4) / n
            S.add(box((2 * w - .4) / n - .012, .11, .46, .025), "af_cope", (x0 + u, .08 + h, z + .004 * (-1) ** k))
        for e in (-1, 1):
            S.add(box(.52, h + .42, .52, .035), "af_stone", (x0 + e * w, -.10, z))
            S.add(lathe([(.42, 0), (.42, .07), (.001, .24)], 4, False).move(rot=(0, 45, 0)), "af_cope", (x0 + e * w, h + .32, z))
    V = np.array([[(x0 + math.cos(b) * 1.35, -.72 + math.sin(b) * .62, z) for b in a] for z in (LANE_Z - 2.4, LANE_Z + 2.4)])
    m = sheet(V)
    m = _face(m, (0, -1, 0))
    S.add(m, "af_stone")
    for s in (-1, 1):
        S.add(_face(sheet(np.array([[(x0 + s * 1.35, y, z) for z in (LANE_Z - 2.4, LANE_Z + 2.4)] for y in (-1.3, -.70)])), (-s, 0, 0)), "af_stone")


def brook(S, L, seed=5):
    """running water, wet stones, reeds and ferns; it comes from the wood and runs under the lane"""
    r = np.random.default_rng(seed)
    zs = np.linspace(-23, 60, 84)
    V = np.array([[(brook_x(z) + u, -.70 - .004 * (z + 23) * .3, z) for u in np.linspace(-1.75, 1.75, 5)] for z in zs])
    m = _face(sheet(V), (0, 1, 0))
    m.uv = np.stack([np.tile(np.linspace(-1.75, 1.75, 5), 84), np.repeat(zs, 5)], 1)
    S.add(m, "af_water", shadow=False)
    n = 210                                                       # stones along both edges, some standing out of the water
    z, a = r.uniform(-20, 40, n), r.uniform(.07, .24, n)
    u = r.choice([-1, 1], n) * (1.50 + r.normal(0, .22, n))
    k = r.random(n) < .22
    u[k], a[k] = r.uniform(-1.0, 1.0, int(k.sum())), r.uniform(.24, .46, int(k.sum()))
    x = brook_x(z) + u
    y = np.maximum(bed(x, z), -.84)
    _stones(S, np.zeros((0, 3)), .1, 1)
    c, w = r.uniform(.60, 1.02, (n, 1)) * [[1, .98, .92]], np.stack([r.uniform(-15, 15, n), r.uniform(0, 360, n), r.uniform(-15, 15, n)], 1)
    for m, i in ((_KEEP["pebble"][0], ~k & (a < .16)), (_blob(1, 5, .78, 8, 5, .12), k), (_blob(1, 6, .74, 7, 4, .12), ~k & (a >= .16))):
        S.scatter(m, "af_pebble", np.stack([x, y + a * .22, z], 1)[i], w[i], np.stack([a * 1.2, a, a], 1)[i], c[i])
    n = 230
    z = r.uniform(-20, 34, n)
    z = z[np.abs(z - LANE_Z) > 2.8]
    n = len(z)
    u = np.where(r.random(n) < .5, -1, 1) * r.uniform(1.25, 2.2, n)
    x = brook_x(z) + u
    S.scatter(_clumps(6, .9, .040, .10, .30, 3, (301,))[0], "af_reed", np.stack([x, bed(x, z) - .02, z], 1), up=G._tilt(r, n, .15), spin=r.uniform(0, 360, n), scale=r.uniform(.6, 1.25, n), color=r.uniform(.72, 1.1, (n, 1)) * [[1, 1, .8]], shadow=False)


def fern_patch(S, p, seed=1, s=(.45, .8)):
    """ferns at (x, z) points"""
    r = np.random.default_rng(seed)
    p = np.asarray(p, float)
    n = len(p)
    if "fern" not in _KEEP:
        ms = []
        for k in range(8):                                        # arching fronds cut into leaflets
            a, e = k * TAU / 8 + .3 * (k % 2), 1.0 - .2 * (k % 3)
            d, q = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
            for j in range(6):
                t0, t1 = j / 6, (j + 1.25) / 6
                f = lambda t: d * (.10 + .85 * t) * e + np.array([0, .80 * t - .72 * t * t, 0]) * e
                w = .17 * (1 - t0) ** .7 * e
                c0, c1 = f(t0), f(t1)
                ms.append(Mesh([c0, c0 + q * w + d * .10 - [0, .03, 0], c1, c0 - q * w + d * .10 - [0, .03, 0]], [[0, 1, 2], [0, 2, 3]], np.tile([0, 1., 0], (4, 1)), [(.02, .1), (.23, .3), (.23, .45), (.02, .3)]))
        _KEEP["fern"] = _join(ms)
    S.scatter(_KEEP["fern"], "af_fern", np.stack([p[:, 0], bed(p[:, 0], p[:, 1]), p[:, 1]], 1), up=G._tilt(r, n, .10), spin=r.uniform(0, 360, n), scale=r.uniform(*s, n), color=r.uniform(.62, 1.12, (n, 1)) * [[1, 1, .8]], shadow=False)


def flag(S, at, h=7.5, node="flag", yaw=0):
    """white mast with an air force flag: sky blue, the Union Flag in the corner, the roundel. Node `flag` at the mast's top: rot y = wind"""
    o = Ob(S, at, yaw)
    o.add(cyl(.35, .14, .26, 12), "af_block", (0, -.03, 0))
    o.add(lathe([(.065, 0), (.035, h), (.001, h + .01)], 8), "af_white")
    o.add(sphere(.08, 9, 6), "af_brass", (0, h + .06, 0))
    o.add(_rod((.07, 1.0, .03), (.05, h - .1, .03), .006, 3), "af_rope")
    q = o.part(node, (0, h - 1.35, 0), (0, 18, 0))
    f = lambda u, v, d=0: (u * (1 - .04 * u), v - .07 * u * u + .03 * math.sin(u * 3.2 + v), .10 * math.sin(u * 3.6 + .5 * v) * min(1, u * 1.6) + d)
    us, vs = np.linspace(.04, 2.3, 26), np.linspace(0, 1.2, 9)
    m = sheet(np.array([[f(u, v) for u in us] for v in vs]))
    U, V = np.meshgrid(np.linspace(.002, .998, 26), np.linspace(.004, .996, 9))
    m.uv = np.stack([U.ravel(), V.ravel()], 1)
    q.add(_face(m, (0, 0, 1)), "af_flag")                         # the material shows both sides
    return o


def camo_net(S, at, yaw=0, w=8.0, d=6.0, h=2.7, seed=2):
    """camouflage net on poles: a real net of cords with hundreds of cloth strips woven in, pegged down at the sides"""
    o = Ob(S, at, yaw)
    r = np.random.default_rng(seed)
    nx, nz = 5, 4
    px, pz = np.linspace(-w / 2 + .9, w / 2 - .9, 3), np.linspace(-d / 2 + .8, d / 2 - .8, 3)
    def f(x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        g = np.full(np.broadcast(x, z).shape, 0.0)
        for i, a in enumerate(px):
            for j, b in enumerate(pz):
                k = h * (1.12 if i == 1 and j == 1 else .94)
                g = np.maximum(g, k - .62 * np.hypot(x - a, z - b) ** .82 * .62)
        e = np.maximum(np.abs(x) / (w / 2), np.abs(z) / (d / 2))
        return g * (1 - .38 * _s((e - .74) / .26))
    for a in px:
        for b in pz:
            y = float(f(a, b))
            o.add(_rod((a, -.1, b), (a, y + .12, b), .035, 6), "af_wood")
            o.add(cyl(.13, .03, None, 8), "af_wood", (a, y - .02, b))
    us, vs = np.linspace(-w / 2, w / 2, 15), np.linspace(-d / 2, d / 2, 12)
    P = []
    for v in vs:
        q = np.linspace(-w / 2, w / 2, 15)
        P.append(np.stack([q, f(q, q * 0 + v), q * 0 + v], 1))
    for u in us:
        q = np.linspace(-d / 2, d / 2, 12)
        P.append(np.stack([q * 0 + u, f(q * 0 + u, q), q], 1))
    o.line(P, .011, "af_rope")
    n = 540
    x, z = r.uniform(-w / 2, w / 2, n), r.uniform(-d / 2, d / 2, n)
    y = f(x, z)
    L = np.linspace(0, 1, 4)
    strip = _join([sheet(np.array([[(t * .60 - .30, .05 * math.sin(t * 5 + b), q * .070 + .03 * math.sin(t * 7 + b * 2)) for q in (-1, 1)] for t in L])).move(rot=(0, b * 63, 0)) for b in range(2)])
    c = r.integers(0, 3, n)
    M_ = o.m
    W_ = np.stack([x, y, z], 1) @ M_[:3, :3].T + M_[:3, 3]
    for k in range(3):
        S.scatter(strip, f"af_net{k + 1}", W_[c == k], np.stack([r.uniform(-24, 24, n), r.uniform(0, 360, n), r.uniform(-24, 24, n)], 1)[c == k], r.uniform(.7, 1.3, n)[c == k], r.uniform(.7, 1.15, (n, 1))[c == k] * [[1, 1, 1]])
    for k in range(12):
        a = k * TAU / 12
        q = np.array([math.cos(a), math.sin(a)])
        q /= max(abs(q[0]) / (w / 2), abs(q[1]) / (d / 2))
        e = q * 1.13
        o.add(tube([(q[0], float(f(q[0], q[1])), q[1]), (e[0], .03, e[1])], .008, 3, caps=False), "af_rope")
        o.add(_bar((e[0], -.08, e[1]), (e[0] * 1.01, .15, e[1] * 1.01), .035, .035), "af_wood")
    return o


# ---------------------------------------------------------------- the place, piece by piece
def _sheetland(S, x0, x1, z0, z1, mat, sx, sz, y=0.0):
    """a piece of ground on bed(); its picture is bent so that the repeat never lines up"""
    X, Z = np.meshgrid(np.linspace(x0, x1, max(2, int(round((x1 - x0) / sx)) + 1)), np.linspace(z0, z1, max(2, int(round((z1 - z0) / sz)) + 1)))
    m = _face(sheet(np.stack([X, bed(X, Z) + y, Z], 2)), (0, 1, 0))
    x, z = m.v[:, 0], m.v[:, 2]
    a, b = .83 * x - .56 * z, .56 * x + .83 * z
    m.uv = np.stack([a + 1.4 * np.sin(b * .19 + 1) + .8 * np.sin(a * .21 + b * .12), b + 1.5 * np.sin(a * .16 + 2) + .7 * np.sin(b * .27 - a * .10)], 1)
    S.add(m, mat, shadow=False)


def _band(S, path, w, mat, y=.02, tile=None, n=5, crown=0.0):
    """a road along (x, z) points on flat ground, its picture running along it"""
    p = _spline(path, 6) if len(path) > 2 else np.asarray(path, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(-1, 1, n)
    X, Z = p[:, 0:1] - t[:, 1:2] * u * w / 2, p[:, 1:2] + t[:, 0:1] * u * w / 2
    m = _face(sheet(np.stack([X, bed(X, Z) + y + crown * (1 - u * u) - .05 * (np.abs(u) > .99), Z], 2)), (0, 1, 0))
    m.uv = np.stack([np.tile(u * w / 2, len(p)), np.repeat(s, n)], 1)
    S.add(m, mat, shadow=False)


def _fringe(S, x0, x1, z0, z1, sx, sz, edge, d, w):
    """see-through strip of dark grass from z = edge towards d (1 or -1), about w wide. It lies 1.6 cm over the triangles of the _sheetland piece x0 .. x1, z0 .. z1, sx, sz"""
    nx, nz = max(2, int(round((x1 - x0) / sx)) + 1), max(2, int(round((z1 - z0) / sz)) + 1)
    gx, gz = np.linspace(x0, x1, nx), np.linspace(z0, z1, nz)
    H_ = bed(*np.meshgrid(gx, gz))
    X, Z = np.meshgrid(np.linspace(x0, x1, (nx - 1) * (1 if sx < 1 else 2) + 1), edge + d * np.linspace(0, 1, 6) * w * 1.35)
    u, v = (X - x0) / (gx[1] - gx[0]), (Z - z0) / (gz[1] - gz[0])
    i, j = np.clip(np.floor(u + 1e-9).astype(int), 0, nx - 2), np.clip(np.floor(v + 1e-9).astype(int), 0, nz - 2)
    u, v = u - i, v - j
    a, b, c, e = H_[j, i], H_[j, i + 1], H_[j + 1, i + 1], H_[j + 1, i]
    y = np.where(u >= v, a + (b - a) * u + (c - b) * v, a + (e - a) * v + (c - e) * u)
    m = _face(sheet(np.stack([X, y + .016, Z], 2)), (0, 1, 0))
    x = m.v[:, 0]
    k = np.abs(m.v[:, 2] - edge) / (w * (.60 + .75 * G.vn(x, x * 0 + edge, 7.0, 91)))              # its width changes along the lane
    m.uv = np.stack([x / 5.0 + .13 * np.sin(x * .11), np.clip(k, .001, .999)], 1)
    S.add(m, "af_edge", shadow=False)


def _ground(S):
    for x0, x1, sx in ((-125, -79, 4.0), (-65, 125, 5.0)):
        _sheetland(S, x0, x1, -27, 7.5, "af_turf", sx, 5.0)
        _sheetland(S, x0, x1, 7.5, 22.0, "af_thatch", sx, 3.6)
        _sheetland(S, x0, x1, 22.0, 78, "af_turf", sx, 3.5)
    _sheetland(S, -79, -65, -27, 7.5, "af_turf", .5, 1.2)
    _sheetland(S, -79, -65, 7.5, 22.0, "af_thatch", .5, 1.0)
    _sheetland(S, -79, -65, 22.0, 78, "af_turf", .5, 1.6)
    # the dark verge grass thins out into the bright grass on both sides (no ruler-straight line)
    for x0, x1, sx in ((-125, -79, 4.0), (-79, -65, .5), (-65, 125, 5.0)):
        _fringe(S, x0, x1, 22.0, 78, sx, 1.6 if sx < 1 else 3.5, 22.0, 1, 5.6)
        _fringe(S, x0, x1, -27, 7.5, sx, 1.2 if sx < 1 else 5.0, 7.5, -1, 3.6)
    m = _face(sheet(np.array([[(x, 0, z) for x in np.linspace(-135, 135, 10)] for z in np.linspace(-150, -27, 6)])), (0, 1, 0))
    a = math.radians(24)
    m.uv = np.stack([m.v[:, 0] * math.cos(a) - m.v[:, 2] * math.sin(a), m.v[:, 0] * math.sin(a) + m.v[:, 2] * math.cos(a)], 1)
    S.add(m, "af_mown", shadow=False)
    for x0, x1, z0, z1 in ((-330, 330, -330, -148), (-330, 330, 76, 330), (-330, -123, -148, 76), (123, 330, -148, 76)):     # fields all round; not under the near ground, where the brook lies deeper
        m = _face(sheet(np.array([[(x, -.10, z) for x in np.linspace(x0, x1, 5)] for z in np.linspace(z0, z1, 5)])), (0, 1, 0))
        m.uv = m.v[:, [0, 2]] + [31, 57]
        S.add(m, "af_fields", shadow=False)
    # see-through layer: soil, oil, trodden grass; only where there is some
    soil, oil, low = _worn()
    q = 1.0
    for k, (x0, x1, z0, z1, _) in enumerate(WORN):
        X, Z = np.arange(x0, x1 - 1e-6, q), np.arange(z0, z1 - 1e-6, q)
        V, U, I = [], [], []
        for z in Z:
            for x in X:
                if k == 0 and WORN[1][0] - 1e-6 <= x < WORN[1][1] - 1e-6 and WORN[1][2] - 1e-6 <= z < WORN[1][3] - 1e-6:
                    continue
                i, j = int(round((z - _WZ[0]) / _WQ)), int(round((x - _WX[0]) / _WQ))
                c = (slice(max(0, i - 2), i + 12), slice(max(0, j - 2), j + 12))
                if max(soil[c].max(initial=0), oil[c].max(initial=0), low[c].max(initial=0) * .6) < .12:
                    continue
                o = len(V)
                for a, b in ((0, 0), (0, 1), (1, 1), (1, 0)):
                    V.append((x + a * q, .030, z + b * q))
                    U.append(((x + a * q - x0) / (x1 - x0), 1 - (z + b * q - z0) / (z1 - z0)))
                I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
        S.add(Mesh(V, I, np.tile([0, 1., 0], (len(V), 1)), U), f"af_worn{k}", shadow=False)
    # stones and clods in the bare places
    r = np.random.default_rng(12)
    x, z = r.uniform(-46, 48, 60000), r.uniform(-19, 11, 60000)
    k = np.nonzero(_ask(0, x, z) > .55)[0][:430]
    _stones(S, np.stack([x[k], 0 * k + .02, z[k]], 1), .016, 13)


def _lawns(S, lo=-108, hi=108):
    ok = lambda x, z: (_ask(0, x, z) < .30) & (_ask(2, x, z) < .22 + .75 * G.vn(x, z, .30, 7)) & (np.abs(z - LANE_Z) > 2.1)
    _sow_grass(S, ok, (-46, 46, -10.5, 10.6), 2600, .20, 3, "lawn", (-6, 1.5), 15.0, 40)
    short = lambda x, z: (_ask(2, x, z) >= .30) & (_ask(0, x, z) < .35)
    _sow_grass(S, short, (-40, 40, -11, 8), 500, .09, 4, "lawn", (-6, -2), 14.0)
    back = lambda x, z: (_ask(0, x, z) < .3)
    _sow_grass(S, back, (-34, 34, -26.5, -14), 400, .24, 5, "lawn", (0, -17), 9.0)
    dry = lambda x, z: np.abs(x - brook_x(z)) > 2.0
    gap = lambda x, z: dry(x, z) & ~((x > -1.2) & (x < 5.8) & (z < 11.2))
    _sow_grass(S, lambda x, z: dry(x, z) & ~_foot(x, z), (lo, hi, 15.15, 19.7), int(8.1 * (hi - lo)), .46, 6, "long", straw=90)
    _sow_grass(S, gap, (lo, hi, 8.6, 10.95), int(3.8 * (hi - lo)), .40, 7, "long", straw=50)
    _sow_grass(S, dry, (lo, hi, 22.6, 36), int(1.0 * (hi - lo)), .62, 8, "long", (0, 22), 40.0)
    r = np.random.default_rng(9)                                  # the green strip in the middle of the lane and its ragged sides
    n = 1100
    n = int(n * (hi - lo) / 216)
    x = r.uniform(lo, hi, n)
    q = np.where(r.random(n) < .5, r.normal(0, .13, n), np.where(r.random(n) < .5, -1, 1) * (1.80 - np.abs(r.normal(0, .12, n))))
    k = (G.vn(x, q * 3, 1.3, 31) > .36) & ((np.abs(x - BROOK_X) > 5) | (np.abs(q) < 1))
    x, q = x[k], q[k]
    n = len(x)
    S.scatter(_clumps(5, .22, .036, .10, .62, 2, (102,))[0], "af_blade", np.stack([x, lane_y(x, LANE_Z + q) - .012, LANE_Z + q], 1), up=G._tilt(r, n, .22), spin=r.uniform(0, 360, n), scale=np.where(np.abs(q) < 1, r.uniform(.35, .65, n), r.uniform(.6, 1.15, n)), color=r.uniform(.62, 1.10, (n, 1)) * [[1.12, 1.0, .66]], shadow=False)
    flowers(S, ok, (-22, 22, -9, 10), 240, ("daisy", "clover", "butter", "daisy"), 21, 1.35, .75)
    flowers(S, back, (-14, 14, -24, -15), 90, ("daisy", "butter"), 22, 1.4, .6)
    flowers(S, lambda x, z: dry(x, z) & ~_foot(x, z), (lo, hi, 15.3, 19.0), int(1.15 * (hi - lo)), ("butter", "ox", "poppy", "corn", "ox", "poppy"), 23, 1.45, .75)
    if lo < 40 and hi > 40:
        flowers(S, dry, (-30, 52, 22.5, 37), 170, ("poppy", "ox", "butter", "poppy"), 25, 2.1, .8)
    flowers(S, gap, (lo, hi, 9.0, 10.9), int(.56 * (hi - lo)), ("poppy", "ox", "butter", "corn"), 24, 1.45, .7)


FOOT = ((-31.5, 17.4, .9), (28.0, 16.5, .5), (22.0, 18.6, 2.4), (80.0, 16.2, .7), (75.0, 17.2, 1.0), (72.6, 17.4, 1.0), (-17.0, 15.9, .4))


def _foot(x, z):
    """where something big stands in the near verge"""
    out = np.zeros(np.broadcast(x, z).shape, bool)
    for a, b, q in FOOT:
        out |= np.hypot(np.asarray(x) - a, np.asarray(z) - b) < q
    return out


def _lane(S):
    x = np.arange(-126, 126.1, 1.4)
    u = np.array([-2.18, -1.95, -1.78, -1.60, -1.40, -1.20, -1.00, -.88, -.75, -.62, -.48, -.32, -.15, 0, .15, .32, .48, .62, .75, .88, 1.00, 1.20, 1.40, 1.60, 1.78, 1.95, 2.18])
    X, U = np.meshgrid(x, u, indexing="ij")
    e = U + .13 * (G.vn(X, U * 0 + np.sign(U) * 40, 2.6, 6) - .5) * _s((np.abs(U) - 1.4) / .5)
    y = lane_y(X, LANE_Z + U) + .012 * (G.vn(X, U, 1.3, 8) - .5) * _s((1.7 - np.abs(U)) / .4)
    m = _face(sheet(np.stack([X, y, LANE_Z + e], 2)), (0, 1, 0))
    m.uv = np.stack([(U.ravel() + 2.2) / 4.4, X.ravel() / 8.8], 1)
    S.add(m, "af_lane", shadow=False)
    r = np.random.default_rng(15)
    n = 480                                                      # loose stones along the wheel lines
    x = r.uniform(-108, 108, n)
    u = np.where(r.random(n) < .5, -1, 1) * np.where(r.random(n) < .5, r.normal(1.32, .13, n), r.normal(.42, .07, n))
    _stones(S, np.stack([x, lane_y(x, LANE_Z + u), LANE_Z + u], 1), .015, 16, sink=.15)
    a = np.linspace(0, TAU, 25)[:-1]
    for k, (x, sd, L) in enumerate(((-101, 1, 1.2), (-93, -1, .9), (-84, 1, 1.5), (-61, -1, 1.3), (-55, 1, 1.0), (-41, -1, 1.1), (-33, 1, 1.6), (-22, 1, 1.0), (-11, -1, 1.4), (3, 1, 1.7), (12, -1, 1.0), (24, 1, 1.4), (37, -1, 1.7), (49, 1, 1.0), (61, -1, 1.4), (73, 1, 1.2), (87, -1, 1.5), (99, 1, 1.1))):
        q = L * (1 + .07 * np.sin(a * 2 + k) + .06 * np.sin(a * 5 + 2 * k))
        V = np.stack([x + np.cos(a) * q, np.full(24, .0455), LANE_Z + sd * .75 + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8 * .27 * (1 + .10 * np.sin(a * 3 + k))], 1)
        S.add(_face(Mesh(np.vstack([[(x, .0455, LANE_Z + sd * .75)], V]), [[0, 1 + j, 1 + (j + 1) % 24] for j in range(24)]), (0, 1, 0)), "af_puddle", shadow=False)
    for k, (x, z, L) in enumerate(((-23.6, 4.9, 1.3), (12.6, 4.2, 1.5), (-1.6, 5.4, 1.0))):
        q = L * (1 + .2 * np.sin(a * 2 + k) + .12 * np.sin(a * 5 + k))
        V = np.stack([x + np.cos(a) * q, np.full(24, .042), z + np.sin(a) * q * .32], 1)
        S.add(_face(Mesh(np.vstack([[(x, .042, z)], V]), [[0, 1 + j, 1 + (j + 1) % 24] for j in range(24)]), (0, 1, 0)), "af_puddle", shadow=False)


def _flight_line(S):
    B = Bags(5)
    for k, kind in enumerate(("timber", "bags", "bags", "timber", "bags", "timber")):
        with _Plain():
            blast_wall(S, B, BAYS[k], kind, 20 + k)
    P = lambda k, s, a, y=0.0: bay(k, s, a, y)
    yaw = BAY_YAW
    for k in range(6):
        S.spot(f"bay{k}", P(k, 0, WHEELS), yaw)
        S.spot(f"nose{k}", P(k, -1.9, 3.3))
    # bay 2: the one the story looks at
    platform(S, P(2, -1.58, 2.64), yaw)
    S.spot("platform_top", P(2, -1.44, 2.70, 1.10), yaw + 90)
    S.spot("platform_back", P(2, -1.50, 2.30, 1.10), yaw + 90)
    S.spot("platform_foot", P(2, -2.75, 2.64), yaw + 90)
    starter(S, P(2, 2.15, 4.2), yaw + 62, plug=P(2, .52, 2.7, 1.25))
    S.spot("starter_man", P(2, 2.6, 5.3))
    extinguisher(S, P(2, 3.6, 2.9), yaw - 30)
    toolbox(S, P(2, -2.75, 3.85), yaw + 70, node="toolbox")
    cowls(S, P(2, -4.9, 2.9), yaw - 12)
    for s, a, w in ((-3.5, 3.4, 20), (-3.25, 3.15, 70)):
        can(S, P(2, s, a), w)
    S.spot("pilot", P(2, -2.3, 5.2))
    S.spot("mechanic", P(2, -.95, 5.0))
    S.spot("fitter", P(2, 1.35, 3.5))
    S.spot("bike_stop", (-9.2, 0, 1.1), 0)
    # tools and stores round the other bays
    drums = [(-38.6, -4.6), (-39.3, -4.3), (-38.9, -3.9), (13.6, -9.6), (14.2, -9.2), (13.1, -9.0), (26.5, -9.6), (25.9, -9.3), (39.0, -5.2)]
    for k, (x, z) in enumerate(drums):
        drum(S, (x, 0, z), ("af_dgreen", "af_bluegrey", "af_red", "af_dgreen", "af_brown")[k % 5], k * 47, band="af_yellow" if k % 3 == 1 else None, near=False)
    for k, (x, y, z) in enumerate(((-12.95, 0, -13.35), (-12.95, 0, -12.70), (-12.95, .54, -13.03))):
        drum(S, (x, y, z), ("af_dgreen", "af_bluegrey", "af_dgreen")[k], 4 * k, True)
    for s in (-.94, 1.27):
        S.add(extrude([(0, 0), (.20, 0), (0, .16)], .5), "af_wood", (-12.95, 0, -13.03 + s * .72), (0, 90 if s < 0 else -90, 0))
    for x, y, z, w, op in ((-15.6, 0, -2.6, 12, False), (-15.5, .295, -2.62, 6, False), (-14.8, 0, -2.3, -18, True), (-15.3, 0, -1.8, 40, False), (15.4, 0, -3.0, 10, False), (15.3, .295, -3.0, 24, False), (36.9, 0, -2.4, -20, True), (-36.6, 0, -1.9, 15, False), (-36.6, .295, -1.9, 8, False)):
        ammo_box(S, (x, y, z), w, op, near=op)
    for x, z, w in ((9.2, -1.6, 10), (9.5, -1.5, 40), (-22.6, -2.0, 0), (-22.9, -2.2, 30), (-22.5, -2.3, 60), (29.3, -1.6, 15), (29.6, -1.4, 50)):
        can(S, (x, 0, z), w, "af_bluegrey" if w % 20 else "af_red")
    engine_stand(S, P(3, -3.5, 2.6), yaw + 14)
    stepladder(S, P(3, 1.75, 2.9), yaw + 90)
    toolbox(S, P(3, 2.6, 3.9), yaw + 30)
    stepladder(S, P(0, 1.75, 2.9), yaw + 90, near=False)
    toolbox(S, P(1, -2.5, 3.8), yaw - 20)
    extinguisher(S, P(1, 3.0, 3.2), yaw - 20, near=False)
    extinguisher(S, P(3, -1.7, 5.4), yaw + 60, near=False)
    extinguisher(S, P(5, -2.8, 3.4), yaw + 40, near=False)
    starter(S, P(4, 1.9, 4.6), yaw + 100, node=None, near=False)
    platform(S, P(5, 1.58, 2.64), yaw + 180, node=None, near=False)
    lorry(S, (43.8, 0, 1.2), 196, "tank", node="bowser")
    tractor(S, (-26.2, 0, -1.0), -72, node="tractor", near=False)
    lorry(S, (48.5, 0, -7.4), 24, "canvas", None, "af_dgreen", False, near=False)
    camo_net(S, (-45.2, 0, -8.5), 8, 8.4, 6.2, 2.75)
    for k in range(7):
        ammo_box(S, (-47.4 + k % 4 * .72, k // 4 * .295, -9.6 + .1 * (k % 2)), k * 5, near=False)
    for k in range(5):
        drum(S, (-44.4 + k % 3 * .66, 0, -9.8 + k // 3 * .7), "af_bluegrey" if k % 2 else "af_dgreen", k * 33, near=False)
    notice(S, (-12.7, 0, 1.5), 12, "board", tuple((getattr(S, "opt", None) or {}).get("board", ("FLYING", "FIELD"))), 2.25, (.44, .44), .72)
    S.spot("board", (-12.5, 0, 2.5))
    # the hut and what stands round it
    dispersal(S, (0, 0, -22))
    bell_post(S, (-4.1, 0, -18.7), 14)
    for k, (x, z, w, c) in enumerate(((.9, -18.4, -14, 1), (2.0, -18.0, 6, 2), (4.3, -18.2, 24, 1), (5.4, -17.7, 34, 2))):
        deckchair(S, (x, 0, z), w, f"af_deck{c}", f"deck{k}")
    gramophone(S, (3.15, 0, -18.5), 8)
    S.spot("hut_door", (-1.3, 0, -18.6))
    S.spot("bell", (-3.4, 0, -18.1))
    q = np.linspace(0, 1, 9)
    for j in range(5):                                            # sandbags at both corners of the hut
        for s in (-1, 1):
            p = np.stack([s * (3.55 + .85 * np.sin(q * PI / 2)), -19.2 - 2.4 * q ** 1.2], 1)[(0 if j < 3 else 1):]
            B.row(p, .085 + j * .15, .245 * (j % 2))
    for k, (x, z, w) in enumerate(((-18.5, -22.5, 10), (-25.4, -21.2, -14), (-31.5, -23.8, 22))):
        bell_tent(S, (x, 0, z), w, seed=k + 3)
    shelter(S, B, (14.5, 0, -21.5), -10)
    shelter(S, B, (28.5, 0, -21.5), 8)
    windsock(S, (9.0, 0, -26.5))
    B.flush(S)


WHEELS = 2.2                                                      # the main wheels of a parked plane stand so far ahead of its bay's middle: warbirds.parked puts them at `at`


@_plain
def shelter(S, B, at, yaw=0):
    """blast shelter: a long turfed mound with a timbered, sandbagged way in towards +z"""
    o = Ob(S, at, yaw)
    r = np.random.default_rng(int(abs(at[0]) * 10))
    a = np.linspace(0, PI, 13)
    V = np.array([[(math.cos(b) * (2.9 + .15 * math.sin(z * 2)) * k, max(-.05, 1.72 * math.sin(b) ** .85 * k + r.normal(0, .03)), z) for b in a] for z, k in ((-6.4, .15), (-5.8, .72), (-5, .95), (-3.6, 1), (-2, 1.02), (-.6, 1), (-.02, .98))])
    m = sheet(V).outward((0, -1, -3))
    m.uv = (m.v[:, [0, 2]] + m.v[:, 1:2] * [.6, .3]) * 1.8
    o.add(m, "af_turf")
    o.add(_face(Mesh(V[-1], [[0, j, j + 1] for j in range(1, 12)]), (0, 0, 1)), "af_boards")
    o.add(_b(-.62, .62, 0, 1.52, -.05, .06), "af_dark")
    for x in (-.70, .70):
        o.add(_up(_b(x - .09, x + .09, 0, 1.62, -.02, .22, .01)), "af_woodb")
    o.add(_b(-.95, .95, 1.52, 1.70, -.02, .26, .01), "af_woodb")
    for j in range(8):
        for s in (-1, 1):
            q = np.array([o.pt((s * x, 0, .20)) for x in np.linspace(.86, 2.75 - .20 * j, 6)])[:, [0, 2]]
            B.row(q, .085 + j * .15, .20 * (j % 2))
            if j < 6:
                q = np.array([o.pt((s * .98, 0, z)) for z in np.linspace(.40, 1.9 - .12 * j, 6)])[:, [0, 2]]
                B.row(q, .085 + j * .15, .20 * (j % 2))
    n = 60
    b, z = r.uniform(.25, PI - .25, n), r.uniform(-5.4, -.2, n)
    p = np.array([o.pt((math.cos(u) * 2.85, 1.70 * math.sin(u) ** .85, v)) for u, v in zip(b, z)])
    S.scatter(_clumps(6, .50, .034, .13, .60, 2, (205,))[0], "af_long", p, up=G._tilt(r, n, .25), spin=r.uniform(0, 360, n), scale=r.uniform(.4, .85, n), color=r.uniform(.72, 1.1, (n, 1)) * [[1.1, 1.0, .7]], shadow=False)


def _behind(S):
    _band(S, [(-150, -40), (-100, -34), (-40, -31), (10, -31), (60, -33), (100, -40), (150, -52)], 8.5, "af_conc", .035, crown=.02)
    _band(S, [(-36, -46.5), (-36, -28.5)], 30, "af_conc", .028)
    _band(S, [(16, -42), (15, -33)], 5, "af_conc", .030)
    hangar(S, (-36, 0, -60), near=False)
    hangar(S, (86, 0, -92), -24, False, near=False)
    watch_office(S, (15, 0, -47), -5, near=False)
    for x, z, w in ((31, -40.5, -6), (38, -41.5, -6), (45, -42.5, -6), (-72, -36, 14), (-80, -38, 14)):
        nissen(S, (x, 0, z), w, near=False)
    far_planes(S, [(-44, -40, -74), (-28, -39.5, -108), (-36, -62, -88), (0, -44, -64), (-2, -58, -60), (8, -70, -60), (24, -78, -58), (42, -82, -58), (60, -66, -120), (-66, -70, -40), (94, -36, -100)])
    lorry(S, (3, 0, -31.5), 176, "canvas", None, "af_bluegrey", False, near=False)
    for k, (x, z, w) in enumerate(((58, 3.2, 10), (64.5, -2.4, -16), (57.5, -6.5, 20), (66.5, 5.4, 0), (72, -8, 12))):
        bell_tent(S, (x, 0, z), w, seed=k + 9)
    for k, (x, z) in enumerate(((52, -2.4), (52.7, -2.8), (61.5, .8))):
        ammo_box(S, (x, 0, z), 30 * k, near=False)
    balloon(S, (-84, 40, -150), 30, "balloon")
    balloon(S, (44, 46, -175), -20, "balloon2")
    balloon(S, (130, 38, -70), 60, "balloon3")


def _ball(seed, seg, rings, squash, soft=.06):
    """a round, slightly uneven clump without the empty triangles at its poles"""
    m = G._lump(seed, seg, rings, soft, squash)
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    return Mesh(m.v, m.i[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-4], m.n, m.uv)


def _onleaves(C, n, size, seed, low=.2):
    """n pointed leaves (2 triangles each) on the outside of round clumps C = (x, y, z, radius); they stand out a little, so that the outline is leafy"""
    r = np.random.default_rng(seed)
    C = np.asarray(C, float)
    P, D = [], []
    while len(P) < n:
        c = C[r.choice(len(C), p=C[:, 3] ** 2 / (C[:, 3] ** 2).sum())]
        d = r.normal(0, 1, 3)
        d /= np.linalg.norm(d)
        x = c[:3] + d * c[3] * .97
        if x[1] < low or (np.linalg.norm(C[:, :3] - x, axis=1) < C[:, 3] * .93).any():
            continue
        P.append(x)
        D.append(d)
    V, N, U, I = [], [], [], []
    for k, (x, d) in enumerate(zip(P, D)):
        t = np.cross(d, r.normal(0, 1, 3))
        t = t / np.linalg.norm(t) + d * r.uniform(.25, .85) + [0, .15, 0]             # along the crown and outward
        t /= np.linalg.norm(t)
        s = np.cross(d, t)
        s /= np.linalg.norm(s) + 1e-9
        l, o, j = size * r.uniform(.75, 1.3), len(V), k % 4
        V += [x - t * l * .35, x + s * l * .34 + d * l * .10, x + t * l * .75, x - s * l * .34 + d * l * .10]
        N += [d * .8 + [0, .35, 0]] * 4
        a, b = j % 2 / 2, j // 2 / 2
        U += [(a + .25, b + .02), (a + .46, b + .24), (a + .25, b + .48), (a + .04, b + .24)]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    N = np.array(N)
    return Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), np.array(U))


def _crownm(seed):
    """a far tree 1 high: round clumps, pointed leaves over them, a trunk (three meshes)"""
    q = np.random.default_rng(seed)
    C = [(0, .55, 0, .31), (q.uniform(-.06, .06), .77, q.uniform(-.06, .06), .19)]
    for k in range(4):
        a = k * TAU / 4 + q.uniform(-.35, .35)
        C.append((math.cos(a) * .23, .43 + .13 * (k % 2) + q.uniform(-.04, .04), math.sin(a) * .23, q.uniform(.18, .23)))
    m = _join([_ball(seed + k, *((8, 5) if k == 0 else (6, 4)), .95).move(c[:3], (0, 40 * k, 0), c[3]) for k, c in enumerate(C)])
    n = m.v - [0, .45, 0]                                         # lit as one round crown
    n = m.n * .55 + n / np.linalg.norm(n, axis=1, keepdims=True) * .45
    m = Mesh(m.v, m.i, n / np.linalg.norm(n, axis=1, keepdims=True), np.stack([m.v[:, 0] + .6 * m.v[:, 2], m.v[:, 1] + .5 * m.v[:, 2]], 1) * 4.5)
    return m, _onleaves(C, 54, .132, seed + 7), cyl(.030, .32, .022, 5, cap=False)


def _crowns(S, p, size, seed, squash=.95, mats2=("af_crown1", "af_crown2"), key="crown", leafy=True):
    """far trees as lumpy crowns that stand on the ground: (x, z) points, size = height"""
    r = np.random.default_rng(seed)
    p = np.asarray(p, float)
    n = len(p)
    if not n:
        return
    h = np.broadcast_to(np.asarray(size, float), n) * r.uniform(.75, 1.25, n)
    if "crown" not in _KEEP:
        _KEEP["crown"] = [_crownm(60 + k) for k in range(3)]
        _KEEP["bush"] = [(G._lump(70 + k, 7, 4, .20, 1.0).move((0, .45, 0), scale=.55), None, None) for k in range(3)]
        for m, _, _ in _KEEP["bush"]:
            m.uv = m.v[:, [0, 1]] * 1.4 + m.v[:, 2:3]
    c = r.uniform(.72, 1.18, (n, 1)) * (np.array([[1.0, 1.0, .85]]) + r.uniform(-.10, .10, (n, 3)))
    k, m2 = r.integers(0, 3, n), r.integers(0, len(mats2), n)
    for j in range(3):
        for q in range(len(mats2)):
            i = (k == j) & (m2 == q)
            at, rot, sc = np.stack([p[:, 0], -.15 + 0 * h, p[:, 1]], 1)[i], np.stack([0 * h, r.uniform(0, 360, n), 0 * h], 1)[i], np.stack([h * r.uniform(.9, 1.2, n), h * squash, h * r.uniform(.9, 1.2, n)], 1)[i]
            core, leaves, trunk = _KEEP[key][j]
            S.scatter(core, mats2[q], at, rot, sc, c[i] * (1 if leaves is None else .86), shadow=False)
            if leaves is not None and leafy:
                S.scatter(leaves, ("af_leaf1", "af_leaf2")[q % 2], at, rot, sc, c[i] * .96, shadow=False)
            if trunk is not None:
                S.scatter(trunk, "af_bark", at, rot, sc, c[i] * .8, shadow=False)


def _far(S):
    import outdoors
    if "ball" not in _KEEP:                                       # the single trees on the hills
        m = _ball(77, 7, 5, .9)
        m.uv = np.stack([m.v[:, 0] + .6 * m.v[:, 2], m.v[:, 1] + .5 * m.v[:, 2]], 1) * 1.6
        _KEEP["ball"] = m + _onleaves([(0, 0, 0, 1.0)], 9, .46, 78, -.5)
    ball = _KEEP["ball"]
    outdoors.hills(S, "af1", "af_fields", 8, 165, 290, 19, (-180, 180), y=-1.2, trees=90, crowns=[(ball, "af_crown1")])
    outdoors.hills(S, "af2", "af_ridge", 21, 300, 410, 44, (-180, 180), sharp=.6, y=-2)
    r = np.random.default_rng(31)
    row = lambda x0, z0, x1, z1, n, j=1.6: np.stack([np.linspace(x0, x1, n) + r.normal(0, j, n), np.linspace(z0, z1, n) + r.normal(0, j, n)], 1)
    _crowns(S, np.vstack([row(-150, -112, -96, -126, 12), row(-74, -128, 20, -132, 18), row(34, -136, 90, -128, 9), row(100, -124, 150, -92, 10), row(-150, -108, -140, -50, 10), row(146, -90, 140, -14, 11)]), 10.5, 33)
    _crowns(S, np.vstack([row(-60, -133, 10, -138, 10), row(-150, -40, -128, -8, 7), row(-140, 30, -124, 74, 6), row(118, 26, 140, 70, 7)]), 8.5, 34)
    _crowns(S, np.vstack([row(-100, 48, -40, 44, 8), row(-30, 58, 60, 52, 10), row(66, 40, 112, 46, 6)]), 7.0, 35, leafy=False)      # behind the camera: without the leaves on them
    _crowns(S, np.vstack([row(-120, 40, -14, 39, 32, .5), row(52, 39, 120, 38, 20, .5), row(-52, 24, -46, 74, 18, .4), row(21, 44, 24, 74, 10, .4), row(74, 24, 70, 74, 18, .4)]), 2.0, 36, .8, key="bush")
    church(S, (-93, 0, -137), 70, near=False)
    church(S, (74, 0, -146), -60, True, near=False)
    v = [(-108, -132, 20, 0), (-101, -146, -10, 1), (-84, -146, 30, 0), (-78, -137, -20, 1), (-112, -142, 60, 1), (-71, -142, 10, 0), (62, -140, 0, 0), (58, -148, 30, 1), (88, -148, -14, 0), (84, -138, 10, 1), (96, -140, 40, 1), (-60, 66, 170, 0), (-49, 70, 190, 1), (36, 66, 180, 0), (48, 72, 160, 1)]
    for k, (x, z, w, q) in enumerate(v):
        cottage(S, (x, float(bed(x, z)) if z > 0 else 0, z), w, 8 + k % 3, 6, 3.4 + 1.8 * (k % 2), ("af_plaster", "af_brick")[q], "af_tiles", k, near=False)


def _open_stretch(S, L):
    """the lane beside the flight line: post and rail fence with an open gate, hedges, telephone box, milestone, signpost, farm gate, hay cart, letter box"""
    fence(S, (-46, 10.35), (-.9, 10.35), 1.0, 2, 41, near=False)
    fence(S, (5.9, 10.35), (56, 10.35), 1.0, 2, 42, near=False)
    for x, w in ((-.9, 82), (5.9, 98)):
        five_bar(S, (x, 0, 10.3), w, f"gate_{'l' if x < 0 else 'r'}", 2.9)
    hedge(S, L, [(-46, 9.5), (-39, 9.4), (-34, 9.7)], .85, .75, 51, 10, .33, back=False)
    hedge(S, L, [(33, 9.6), (39, 9.4), (45, 9.6)], .85, .75, 52, 10, .33, back=False)
    hedge(S, L, [(-46, 17.4), (-41, 17.6), (-36.4, 17.3)], 1.15, .9, 53, 27, .235)
    hedge(S, L, [(6.4, 17.2), (9.5, 17.4), (12.0, 17.3)], .80, .8, 54, 30, .22)
    hedge(S, L, [(31.0, 17.5), (35, 17.7), (39.5, 17.4)], 1.10, .9, 55, 27, .235)
    phone_box(S, (-31.5, 0, 17.4), 180)
    tree(S, L, (-25.4, 18.9), 8.2, 3.3, 61, 250, .60, "af_leaf1")
    tree(S, L, (44.0, 18.8), 8.8, 3.6, 62, 250, .60, "af_leaf2")
    fence(S, (-22.6, 17.3), (-6.4, 17.3), .95, 2, 43, gaps=((.40, .62),))
    milestone(S, (-17, 0, 15.75), 180, "7")
    finger_post(S, (2.4, 0, 16.6), 8)
    five_bar(S, (13.0, 0, 17.4), 0, "farmgate", 3.0)
    hedge(S, L, [(-12, 39.2), (10, 38.6), (30, 39.0), (52, 38.6)], 1.6, 1.3, 56, 3.4, .72, back=False)
    hedge(S, L, [(17.6, 24.4), (18.6, 31), (20.4, 37.6)], 1.3, 1.1, 57, 5.5, .50)
    for k, (x, z) in enumerate(((-39, 27), (-31, 31), (-22.5, 26.5), (-13, 32), (-3.5, 28), (6.5, 32.5), (27, 25.4), (34.5, 31), (44, 26.5), (53, 32))):
        haycock(S, (x, z), 1.5 + .25 * (k % 3), k)
    hay_cart(S, (22.0, 0, 18.7), 6)
    pillar_box(S, (28.0, 0, 16.5), 180)


def _wood_stretch(S, L, near=True):
    """a wood with a brook and a stone bridge; near=False: only its trees as seen from the airfield"""
    r = np.random.default_rng(80)
    bridge(S)
    brook(S, L)
    far = [(-53.5, 7.6), (-59.5, 5.0), (-64.6, 8.0), (-80.2, 7.2), (-86.0, 8.6), (-91.5, 5.4), (-98.5, 8.2), (-105.5, 6.2)]
    sides = [(-56.8, 18.4), (-66.3, 19.0), (-81.3, 18.4), (-90.5, 19.3), (-101.0, 18.0)]
    r = np.random.default_rng(81)
    for k, (x, z) in enumerate(far + sides if near else far[:3]):
        by = z > LANE_Z                                           # beside the lens: more and smaller leaves, the crown higher up
        tree(S, L, (x, z), r.uniform(9.5, 11), r.uniform(3.1, 3.9), 82 + k, 300 if by else 250, .54 if by else .60, ("af_leaf1", "af_leaf3", "af_leaf2")[k % 3], .46 if by else .36, .032, r.normal(0, .03))
    for k in range(20):
        x, z = -110 + k * 3.15 + r.uniform(-.8, .8), (-2.5, .8, -6.0)[k % 3] + r.uniform(-1, 1)
        if abs(x - brook_x(z)) < 2.4:
            continue
        tree(S, L, (x, z), r.uniform(8, 11.5), r.uniform(2.6, 3.4), 120 + k, 90 if near else 60, 1.05 if near else 1.25, ("af_leaf3", "af_leaf1")[k % 2], .22, .030, 0, near=False)
    for a, b in ((-110, -75), (-69, -50)):
        hedge(S, L, [(a, 2.4), ((a + b) / 2, 3.2), (b, 2.6)], 2.3, 1.4, int(-a), 4.0, .70, "af_leaf3", back=False)
    if not near:
        return
    p = np.stack([r.uniform(-108, -50, 150), np.where(r.random(150) < .62, r.uniform(5.5, 10.4, 150), r.uniform(15.6, 19.4, 150))], 1)[:74]
    p = p[np.abs(p[:, 0] - brook_x(p[:, 1])) > 2.3]
    fern_patch(S, p, 91)
    # logs beside the lane
    for k, (y, z, d) in enumerate(((.21, 17.0, 0), (.21, 17.44, .2), (.21, 17.88, -.1), (.58, 17.22, .15), (.58, 17.66, -.2))):
        m = cyl(.205, 3.4, .19, 12).move((-1.7, 0, 0), (0, 0, -90))
        m.uv = np.stack([m.v[:, 2] + m.v[:, 1], m.v[:, 0]], 1)
        S.add(m, "af_bark", (-95.6 + d, y, z), (0, r.normal(0, 1.2), 0))
        for s in (-1, 1):
            S.add(_disc(.172, 12, 0).move(rot=(0, 0, -90 * s)), "af_woodn", (-95.6 + d + s * 1.708, y, z))
    fence(S, (-62.5, 17.4), (-50.5, 17.4), .95, 2, 44)
    fence(S, (-62, 10.4), (-47, 10.35), 1.0, 2, 45, near=False)


def _gate_stretch(S, L):
    """the guarded gate: barrier, sentry box, guard house, flag, wire, concrete blocks, notice board"""
    gate_barrier(S, (80.0, 0, 10.45), -90, "barrier", 5.4)
    sentry_box(S, (82.2, 0, 9.4), 0)
    S.spot("sentry", (82.2, .10, 9.45))
    S.spot("sentry_out", (81.2, 0, 10.4))
    notice(S, (74.4, 0, 10.72), 4, "board_gate", ("AERODROME",), 3.0, (.42,), 1.02, "af_navy", "af_cream", seed=4)
    hedge(S, L, [(57.5, 9.4), (63, 9.2), (70.6, 9.4)], 1.65, 1.0, 71, 9, .38, back=False)
    hedge(S, L, [(56.5, 17.8), (60, 18.0), (64.4, 17.7)], 1.7, 1.1, 72, 21, .27)
    o = Ob(S, (92.5, 0, 3.0), -4)                                 # guard house
    o.add(_b(-4.2, 4.2, 0, 2.9, -2.6, 2.6), "af_brick")
    _pitched(o, -4.2, 4.2, -2.6, 2.6, 2.9, 1.7, "af_tiles", .35, .10, "af_woodw", "af_brick")
    for x in (-2.7, 1.1, 3.0):
        _pane(o, x, 1.0, 2.6, 1.15, 1.2, 3, 2)
    o.add(_b(-1.25, -.35, .10, 2.15, 2.6, 2.68, .01), "af_woodg")
    for a, b, c, d in ((-1.35, -1.25, .1, 2.25), (-.35, -.25, .1, 2.25), (-1.35, -.25, 2.15, 2.28)):
        o.add(_b(a, b, c, d, 2.58, 2.72, .01), "af_woodw")
    o.add(_b(-1.5, -.1, 0, .12, 2.6, 3.4, .02), "af_block")
    o.add(box(.62, 1.3, .62, .03), "af_brick", (2.6, 3.7, -.4))
    for k in (-.14, .14):
        o.add(cyl(.10, .34, .08, 8), "af_tiles", (2.6 + k, 5.0, -.4))
    B = Bags(8)
    for j in range(6):
        B.row([(89.0, 7.2), (90.6, 6.7), (92.8, 6.6), (94.6, 7.0)][: 4 if j < 5 else 3], .085 + j * .15, .245 * (j % 2))
    B.flush(S)
    flag(S, (87.0, 0, 6.4), 7.2)
    lorry(S, (101.5, 0, 4.0), 172, "canvas", None, "af_dgreen", False, near=False)
    nissen(S, (104, 0, -6), 4, near=False)
    nissen(S, (111, 0, -7), 4, near=False)
    for x0, x1, z in ((62.0, 78.6, 10.2), (84.4, 112.0, 10.2), (92.0, 106.0, 17.6)):      # concrete posts with barbed wire
        n = int((x1 - x0) / 2.75)
        X = np.linspace(x0, x1, n + 1)
        for x in X:
            S.add(box(.12, 1.95, .12, .015), "af_block", (x, -.25, z))
            S.add(_bar((x, 1.68, z), (x, 2.02, z + (.26 if z > 12 else -.26)), .10, .10, .01), "af_block")
        S.line([[(x, y + .02 * math.sin(k * 2.1), z + (.07 if y < 1.7 else (.27 if z > 12 else -.27))) for k, x in enumerate(np.linspace(x0, x1, n * 2 + 1))] for y in (.35, .75, 1.15, 1.55, 1.98)], .009, mat="af_wire")
        c = np.arange(x0 + .2, x1, .34)
        p = np.concatenate([np.stack([c + .08 * j, np.full(len(c), y), np.full(len(c), z + .07)], 1) for j, y in enumerate((.75, 1.15, 1.55))])
        S.scatter(_two(Mesh([(-.03, -.026, 0), (-.024, -.03, 0), (.028, .028, .006), (-.03, .026, 0), (-.024, .03, 0), (.028, -.028, -.006)], [[0, 1, 2], [3, 4, 5]])), "af_wire", p, shadow=False)
    for k, (x, z, w) in enumerate(((75.0, 17.2, 12), (72.6, 17.5, -8), (109.0, 17.0, 20), (106.6, 9.0, 5))):    # tank blocks
        S.add(extrude([(-.55, 0), (.55, 0), (.40, .95), (-.40, .95)], .95).move((0, 0, 0)), "af_block", (x, -.03, z), (0, w, 0))
        S.add(_rod((0, .9, 0), (0, 1.02, .1), .02, 5), "af_iron", (x, 0, z), (0, w, 0))
    for x, z in ((79.0, 16.5), (81.1, 16.6)):
        drum(S, (x, 0, z), "af_white", 0, band="af_red")
    tree(S, L, (95.5, 19.0), 8.4, 3.4, 63, 210, .66, "af_leaf1")
    tree(S, L, (68.0, 18.9), 7.6, 3.0, 64, 210, .66, "af_leaf3")


def fighterfield(S):
    """the whole airfield with its lane (see the top of the file). Planes are not in it: their main wheels belong on the spots bay0 .. bay5.
    S.opt["only"] = list of "line", "open", "wood", "gate" builds only the near things of these parts (the far world is always there), for shots that never see the others"""
    mats(S)
    S.room = [-112, 112, .1, 60, -27, 62]
    S.land = land
    HV.backdrop(S, ("field", "fieldmorn", "fieldgold", "fieldgrey"), 5, True)
    only = S.opt.get("only") or ("line", "open", "wood", "gate")
    L = Leaves()
    _ground(S)
    _lane(S)
    _flight_line(S)
    _behind(S)
    _far(S)
    if "open" in only:
        _open_stretch(S, L)
    _wood_stretch(S, L, "wood" in only)
    if "gate" in only:
        _gate_stretch(S, L)
    poles(S, (-107, -78.5, -48, -19.5, 9.5, 41, 70, 99), 19.8)
    lo = -108 if "wood" in only else -48 if "open" in only or "line" in only else 52
    hi = 108 if "gate" in only else 60 if "open" in only or "line" in only else -46
    _lawns(S, lo, hi)
    L.flush(S)
    for n, x in (("lane_open", 0.0), ("lane_wood", -72.0), ("lane_gate", 78.0), ("lane_tents", 58.0)):
        S.spot(n, (x, float(lane_y(x, LANE_Z - .75)), LANE_Z - .75), 0)


def stand_in(S, k, yaw=BAY_YAW, node=None):
    """a light fighter (900 triangles) for bay k, for rows seen from far; its propeller does not turn"""
    a = math.radians(yaw)
    at = bay(k, 0, WHEELS)
    at = (at[0] - .9 * math.cos(a), 0, at[2] + .9 * math.sin(a))
    if node:
        S.node(node, at, (0, yaw, 0))
    for m, mat in far_plane():
        S.add(m, mat, (0, 0, 0) if node else at, (0, 0, 0) if node else (0, yaw, 0), node=node)


def field_test(S):
    """field with planes in the bays, for looking only: real ones in the bays 1 to 3, stand-ins in the others"""
    fighterfield(S)
    real = S.opt.get("real", (1, 2, 3))
    try:
        import warbirds as warbirds
        for k in real:
            warbirds.parked(S, bay(k, 0, WHEELS), BAY_YAW, f"p{k}", cowl="open" if k == 2 else "shut")
    except Exception:                                             # the plane module is still being built
        real = ()
    for k in range(6):
        if k not in real:
            stand_in(S, k)
