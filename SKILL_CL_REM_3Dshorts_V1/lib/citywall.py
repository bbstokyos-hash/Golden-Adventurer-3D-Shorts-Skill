"""A city wall of dressed stone with a siege field before it: ancient Greek, but good for any old walled city. Metres, y up.

base(S)      camera room, looks greekday and greekout, painted sky, shared materials (prefix cw_), ground on both sides, dry ditch, sea, hills
wall(S)      the wall along z (inner face x = XI, outer face x = XO), two wall towers, end towers, battlements, wall walk at WALK, six loose blocks blk0..5 that
             close a hole in it (rest places BLK), broken pieces chip0..11 and a heap `rubble` (parked at y -60), clay pipes pipe0..5 on the hand cart `cart`
outside(S)   beaten road with wheel ruts, cleared ground with stones, dry grass, scrub, stakes, stumps, arrows, siege shields on wheels, old fire places,
             a burnt wreck, the far camp behind its palisade (gap 22 m wide, for the tower), ships on the shore, olive groves beyond
clear(x, z)  True where nothing big may lie: the tower's way and the standing places before the hole
land(x, z)   ground height: 0 everywhere, except in the dry ditch in front of the wall (filled in for |z| < 13)

A thing that rests in the hole: its sill is at y .85 less half a block; work the height out from the edge, or the stone shows inside a hollow thing.
"""
import math

import cv2
import numpy as np

import looks
import outdoors as O
import props as P
import land as L
import tex as T
from kit import Mesh, box, cyl, lathe, sphere, sheet, ground, tube, many, extrude

XI, XO = 1.2, 2.2                                                 # inner and outer face of the wall
LOOK = "greekday"
AWAY = (0.0, -60.0, 0.0)
Y0, CH, NC = .25, .60, 14                                         # top of the footing course, height of a course, courses up to the string course
YS = Y0 + CH * NC                                                 # 8.65: string course
WALK, TOP = 9.0, 10.6                                             # wall walk, top of the battlements
Z0, Z1 = -70.0, 70.0                                              # the wall runs from here to here
TOWERS = (-22.0, 26.0)                                            # middles of the two wall towers
TW, TX0, TX1, TH = 5.0, .4, 5.4, 12.25                            # a tower: width along z, its two x faces, height of its platform
STAIR = (-19.6, -14.6)                                            # along this stretch the town's stairs reach the wall walk: no corbels overhead
CRACKS = {1: ((-4.6, NC - 1, 4), (6.7, 9, 3), (2.9, NC - 1, 8), (-13.5, NC - 1, 6)), -1: ((3.6, NC - 1, 4), (-5.2, 8, 2), (9.0, NC - 1, 7))}     # side -> (z, from course, down to course)
CRACK_PATHS = []
JOINTS = {}                                                       # (side, course) -> upright joints of the stretch with the hole, for cracks and moss
HOLE = (-.75, .75, Y0, Y0 + 2 * CH)                               # z0 z1 y0 y1
BLK = [(XI + .5, Y0 + CH * (r + .5), -.5 + .5 * c) for r in range(2) for c in range(3)]      # rest places of blk0..5 (their middles)
CART = (-2.4, 0.0, 2.2)
DITCH = (5.2, 10.4, 1.3, 13.0)                                    # x0, x1, depth, half width of the filled-in causeway

LOOK_OUT = "greekout"                                             # the same day seen from the field: the sun lights the outer face of the wall (index_siege.py)


def land(x, z):
    """ground height in metres (0 nearly everywhere; the dry ditch outside the wall goes down to -1.3)"""
    x0, x1, dep, half = DITCH
    az = abs(z)
    k = min(1.0, max(0.0, (az - half) / 5.0)) * min(1.0, max(0.0, (78.0 - az) / 4.0))
    t = min(1.0, max(0.0, (x - x0) / 1.6)) * min(1.0, max(0.0, (x1 - x) / 1.6))
    if k <= 0 or t <= 0:
        return 0.0
    k, t = k * k * (3 - 2 * k), t * t * (3 - 2 * t)
    return -dep * k * t


# ------------------------------------------------------------------------------------------------ painters
def sky_paint(n=0, seed=4, top="#1a3a96", mid="#3a78cc", low="#a6d8ee", lit="#f6fbfb", tone="#cad8f1", body="#9fb4e2", clear=(78, 102)):
    """deep blue fading to a light horizon; clouds as drawn shapes with a hard edge, a lit top and two shade tones """
    H, W = 3072, 6144
    r = np.random.default_rng(seed)
    el = np.linspace(90, -90, H)
    f = np.interp(el, [0, 4, 14, 36, 60], [0, .12, .5, .92, 1])[:, None]
    c = [T.rgb(q) for q in (low, mid, top)]
    g = np.where(f < .5, c[0] + (c[1] - c[0]) * f * 2, c[1] + (c[2] - c[1]) * (f - .5) * 2).astype(np.float32)
    x = np.repeat(g[:, None], W, 1)
    px = W / 360
    K = []
    for k in range(17):
        K.append((k * 360 / 17 + r.uniform(-7, 7), r.uniform(3.5, 7), r.uniform(9, 15)))
    for k in range(12):
        K.append((k * 360 / 12 + r.uniform(-9, 9), r.uniform(13, 20), r.uniform(15, 24)))
    for k in range(9):
        K.append((k * 360 / 9 + r.uniform(-12, 12), r.uniform(29, 40), r.uniform(26, 36)))
    ss = 2
    for az, e0, wd in K:
        if clear[0] < az % 360 < clear[1] and 8 < e0 < 30:
            az += 22
        w = int(wd * px)
        h = int(w * .62)
        cw, ch = int(w * 1.3) * ss, int(h * 1.3) * ss
        n_ = int(r.integers(6, 10))
        u = np.sort(np.linspace(.12, .88, n_) + r.uniform(-.03, .03, n_))
        R = (.10 + .13 * np.sin(np.pi * u) ** 1.2 * r.uniform(.75, 1.25, n_)) * w * ss
        foot = ch * .80
        Pq = [(cw * .115 + q * w * ss, foot - R[i] * .55 - .10 * w * ss * math.sin(math.pi * q) * r.uniform(.3, 1.5), R[i]) for i, q in enumerate(u)]
        M = np.zeros((ch, cw), np.uint8)
        for a, b, q in Pq:
            cv2.circle(M, (int(a), int(b)), int(q), 255, -1)
        M[int(foot):] = 0
        a0, a1 = Pq[0][0] - Pq[0][2] * .75, Pq[-1][0] + Pq[-1][2] * .75
        for q in np.linspace(a0, a1, int(r.integers(7, 11))):
            zz = w * ss * r.uniform(.035, .062) * (1 if a0 < q < a1 else .7)
            cv2.ellipse(M, (int(q), int(foot - zz * .35)), (int(zz * 1.5), int(zz)), 0, 0, 360, 255, -1)
        L1, L2 = np.zeros_like(M), np.zeros_like(M)
        for a, b, q in Pq:
            cv2.circle(L1, (int(a - q * .10), int(b - q * .20)), int(q * .93), 255, -1)
            cv2.circle(L2, (int(a - q * .17), int(b - q * .34)), int(q * .80), 255, -1)
        L1[int(foot - .035 * w * ss):] = 0
        rows = np.linspace(0, 1, ch)[:, None, None]
        col = np.ones((ch, cw, 3), np.float32) * T.rgb(body)
        for m, q in ((L1, tone), (L2, lit)):
            m = cv2.bitwise_and(m, M)[..., None] / 255.0
            col = col * (1 - m) + T.rgb(q) * m
        col = col * (1 - .06 * rows)
        al = M.astype(np.float32) / 255
        sz = (cw // ss, ch // ss)
        col, al = cv2.resize(col, sz, interpolation=cv2.INTER_AREA), cv2.resize(al, sz, interpolation=cv2.INTER_AREA)
        y0 = int((90 - e0) / 180 * H - foot / ss)
        xs = (np.arange(sz[0]) + int(az * px) - sz[0] // 2) % W
        k_ = al[..., None] * np.interp(e0, [3, 14], [.80, 1.0])
        x[y0:y0 + sz[1]][:, xs] = x[y0:y0 + sz[1]][:, xs] * (1 - k_) + col * k_
    return T.done(x)


def tx_lime(n=2048, seed=411, base="#e3b973", dark="#c79552", light="#f2d59a", pits=620, tool=.10):
    """dressed limestone, close up: warm patches, faint bedding, chisel ticks, pock marks with a lit lip, hair cracks, a little lichen and rust"""
    r = np.random.default_rng(seed)
    f = np.clip(T.noise(n, 5, seed, 5) * .58 + T.noise(n, 36, seed + 1, 3) * .20 + .11 + T.strokes(n, 2600, n * .03, 6, .55, .35, seed + 2) * tool, 0, 1)
    x = T.paint(base, dark, light, f)
    bed = (T.noise(n, 3, seed + 7, 2, w=64)[:, :1] - .5)                                    # faint level beds of the stone
    x = x * (1 + .10 * cv2.resize(bed, (n, n), interpolation=cv2.INTER_CUBIC))[..., None]
    rust = np.clip((T.noise(n, 6, seed + 11, 4) - .70) * 3.0, 0, 1)[..., None] * .6
    x = x * (1 - rust) + x * np.array([1.05, .90, .70], np.float32) * rust
    grey = np.clip((T.noise(n, 7, seed + 13, 4) - .72) * 3.0, 0, 1)[..., None] * .6
    x = x * (1 - grey * .55) + (x.mean(2, keepdims=True) * np.array([.86, .84, .78], np.float32)) * grey * .55
    x = np.ascontiguousarray(T.done(x))
    dk, lt = T.hx(base, .58), T.hx(light, 1.10)
    for k in range(pits):                                         # pock marks: a dark hollow with a lit lower lip
        c = r.integers(0, n, 2)
        w = r.uniform(2, 6) if k % 9 else r.uniform(8, 17)
        ax = (int(w), int(w * r.uniform(.55, 1)))
        a = float(r.uniform(0, 180))
        cv2.ellipse(x, (int(c[0] + w * .3), int(c[1] + w * .45)), ax, a, 0, 360, lt, -1, cv2.LINE_AA)
        cv2.ellipse(x, (int(c[0]), int(c[1])), ax, a, 0, 360, dk, -1, cv2.LINE_AA)
    for _ in range(46):                                           # lichen: small pale and dark rosettes
        c, w = r.integers(0, n, 2), int(r.uniform(4, 13))
        col = T.hx("#f4ecd0") if r.random() < .5 else T.hx("#6f6a4c")
        for _ in range(5):
            cv2.circle(x, (int(c[0] + r.normal(0, w)), int(c[1] + r.normal(0, w))), int(w * r.uniform(.3, .7)), col, -1, cv2.LINE_AA)
    return T.cracks(x, n, 9, T.hx(base, .50), seed + 9, 46, 3)


def tx_ashlar(n=2048, seed=431, rows=6, base="#dcb26e"):
    """a whole face of cut blocks, for walls seen from far away: every block its own tone, a dark joint, a lit upper edge"""
    r = np.random.default_rng(seed)
    h = n // rows
    x = np.zeros((n, n, 3), np.float32)
    J = []
    for k in range(rows):
        js = [0]
        while js[-1] < n - n * .12:
            js.append(js[-1] + int(n * r.uniform(.10, .27)))
        js[-1] = n
        J.append(js)
        for a, b in zip(js[:-1], js[1:]):
            x[k * h:(k + 1) * h, a:b] = T.rgb(base) * r.uniform(.84, 1.10) * (1 + r.uniform(-.04, .04, 3))
    x *= (1 + .16 * (T.noise(n, 6, seed, 4) - .5))[..., None]
    y = (np.arange(n) % h)[:, None, None]
    x = x * (1 + .12 * np.exp(-((y - h * .08) / (h * .06)) ** 2) - .14 * np.exp(-((h - y) / (h * .08)) ** 2))
    x = np.ascontiguousarray(T.done(x))
    g = T.hx(base, .42)
    for k, js in enumerate(J):
        cv2.line(x, (0, k * h), (n, k * h), g, max(4, n // 300), cv2.LINE_AA)
        for j in js[:-1]:
            cv2.line(x, (j, k * h), (j, (k + 1) * h), g, max(4, n // 340), cv2.LINE_AA)
    return x


def tx_clay(n=1024, seed=451, base="#c2683a"):
    """fired terracotta: flame clouds from the kiln, fine turning lines round the pipe"""
    r = np.random.default_rng(seed)
    f = np.clip(T.noise(n, 4, seed, 4) * .7 + T.noise(n, 30, seed + 1, 3) * .2 + .05, 0, 1)
    x = T.paint(base, "#93482a", "#dd8a52", f)
    soot = np.clip((T.noise(n, 3, seed + 5, 3) - .68) * 3, 0, 1)[..., None]
    x = x * (1 - soot * .45)
    yy = np.arange(n)[:, None]
    x = x * (1 + .07 * np.sin(yy * 2 * np.pi / n * 46) + .04 * np.sin(yy * 2 * np.pi / n * 113 + 1))[..., None]
    x = np.ascontiguousarray(T.done(x))
    for _ in range(60):
        c = r.integers(0, n, 2)
        cv2.circle(x, (int(c[0]), int(c[1])), int(r.uniform(2, 5)), T.hx(base, .6), -1, cv2.LINE_AA)
    return x


def tx_earth(n=2048, seed=471, base="#d9c8a6", dark="#b5a280", light="#eee1c4", stones=260):
    """packed dry earth without big patches (so that the tile does not show from far): grain, brush marks, small stones with a lit side and a shadow, fine dry cracks"""
    r = np.random.default_rng(seed)
    f = np.clip(T.noise(n, 26, seed, 4) * .46 + T.noise(n, 90, seed + 1, 2) * .22 + .20 + T.strokes(n, 3000, 60, 8, .3, .6, seed + 2) * .13, 0, 1)
    x = np.ascontiguousarray(T.done(T.paint(base, dark, light, f)))
    for k in range(stones):
        c = r.integers(0, n, 2)
        a = r.uniform(2.5, 6) * (2.0 if k % 11 == 0 else 1)
        ax, rot, t = (int(a), int(a * r.uniform(.6, .9))), float(r.uniform(0, 180)), r.uniform(.8, 1.15)
        cv2.ellipse(x, (int(c[0] + a * .5), int(c[1] + a * .6)), ax, rot, 0, 360, T.hx(dark, .62), -1, cv2.LINE_AA)
        cv2.ellipse(x, (int(c[0]), int(c[1])), ax, rot, 0, 360, T.hx("#d8c4a0", t), -1, cv2.LINE_AA)
        cv2.ellipse(x, (int(c[0] - a * .2), int(c[1] - a * .25)), (int(ax[0] * .5), int(ax[1] * .5)), rot, 0, 360, T.hx("#efe2c4", t), -1, cv2.LINE_AA)
    return T.cracks(x, n, 34, T.hx(dark, .74), seed + 3, 26, 2)


def tx_fields(n=2048, k=7, seed=100):
    """dry farmland seen from far: stubble, ploughed earth, vines in rows, olive groves as dark dots, pale field walls"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(k), np.arange(k)), 2).reshape(-1, 2)
    p = (g + r.uniform(.12, .88, (k * k, 2))) / k
    P_ = np.vstack([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    q = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2) + .5) / n + (np.stack([T.noise(n, 5, seed + 1), T.noise(n, 5, seed + 2)], 2) - .5) * .03
    d, i = cKDTree(P_).query(q.reshape(-1, 2), k=2, p=1, workers=-1)
    e, c = ((d[:, 1] - d[:, 0]) * k).reshape(n, n), (i[:, 0] % (k * k)).reshape(n, n)
    pal = np.array([T.rgb(z) for z in ("#d6b468", "#c59c58", "#e0c684", "#b58c54", "#a59c58", "#8c9654", "#cba866", "#b8875a", "#d9bd7a")])
    kind = r.integers(0, len(pal), k * k)
    col = pal[kind][c]
    a = r.uniform(0, np.pi, k * k)[c]
    row = np.sin((q[..., 0] * np.cos(a) + q[..., 1] * np.sin(a)) * n / 4.4)
    x = col * (1 + .10 * np.where(r.random(k * k)[c] < .7, row, 0) + .14 * (T.noise(n, 9, seed + 3, 4) - .5))[..., None]
    h = np.clip((.07 + .04 * (T.noise(n, 60, seed + 4, 2) - .5) - e) / .02, 0, 1)[..., None]
    x = np.ascontiguousarray(T.done(x + (T.rgb("#e4d6b4") - x) * h * .8))
    grove = np.isin(kind, (4, 5))
    for j in np.nonzero(grove)[0]:                                # olive groves: trees in loose rows, each with its shadow
        cx, cy = p[j] * n
        for _ in range(60):
            u, v = cx + r.normal(0, n / k * .28), cy + r.normal(0, n / k * .28)
            w = int(r.uniform(5, 9))
            for ox in (-n, 0, n):
                for oy in (-n, 0, n):
                    cv2.circle(x, (int(u + ox + w * .5), int(v + oy + w * .5)), w, T.hx("#6f6a48"), -1, cv2.LINE_AA)
                    cv2.circle(x, (int(u + ox), int(v + oy)), w, T.hx("#66803e", r.uniform(.85, 1.15)), -1, cv2.LINE_AA)
    return x


def tx_sea(n=2048, seed=8, base="#2f9fb8", deep="#1f7fa6", lite="#e9fbf6"):
    """calm clear sea: wide soft patches and small hooked strokes"""
    r = np.random.default_rng(seed)
    m = np.clip((T.noise(n, 4, seed, 3) - .42) * 4, 0, 1)[..., None]
    x = np.ascontiguousarray((T.rgb(base) + (T.rgb(deep) - T.rgb(base)) * m * .75).astype(np.float32))
    for col, k, a, b in (("#176a90", 150, .012, .034), ("#5fc4d0", 90, .014, .040), (lite, 70, .008, .024)):
        c = tuple(float(v) for v in T.rgb(col))
        for _ in range(k):
            p, s, ang = r.uniform(0, n, 2), r.uniform(a, b) * n, r.uniform(-.5, .5)
            t = np.linspace(0, 1, 9)
            q = np.stack([(t - .5) * s, .26 * s * np.sin(t * 2.6)], 1) @ np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]]) + p
            for dx in (-n, 0, n):
                for dy in (-n, 0, n):
                    cv2.polylines(x, [np.int32(q + [dx, dy])], False, c, 5, cv2.LINE_AA)
    return T.done(x)


EARTH = (("cw_e0", "#dcd1b8"), ("cw_e1", "#d5cab0"), ("cw_e2", "#dccdb0"), ("cw_e3", "#cfc2a8"), ("cw_e4", "#d8c4a8"), ("cw_e5", "#c9bca0"))     # kept below the brightness of a sunlit face
TINTS = (("cw_w0", "#fff6e2"), ("cw_w1", "#f4dcb4"), ("cw_w2", "#ffe6c2"), ("cw_w3", "#ead6bc"), ("cw_w4", "#f8cfa0"), ("cw_w5", "#dec8a4"), ("cw_w6", "#ccb890"), ("cw_w7", "#bfb088"))
W_LOW, W_MID, W_TOP = (1, 2, 1, 2, 1, 3, 4, 4), (3, 3, 3, 2, 2, 2, .6, .2), (4, 2, 3, 2, 1, 1, .2, 0)


def mats(S):
    """the materials of wall and field (prefix cw_); safe to call more than once"""
    if "cw_w0" in S.mats:
        return
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    lime = g("cw_lime", tx_lime)
    for n, c in TINTS:
        S.mat(n, c, lime, 3.2, .88, bump=.55)
    S.mat("cw_cut", "#fff8e8", g("cw_cut", tx_lime, 1024, 417, "#ecca8c", "#d6ad6c", "#f8e0ac", 160, .22), 1.3, .9, bump=.6)       # a freshly broken or sawn side
    S.mat("cw_grey", "#d6c6ac", lime, 2.6, .9, bump=.55)                                     # footing, string course, copings: a harder, greyer stone
    S.mat("cw_grey2", "#d2c4aa", lime, 2.6, .9, bump=.55)
    S.mat("cw_mortar", "#3d2b24", rough=1)
    S.mat("cw_dark", "#2b2220", rough=1)
    S.mat("cw_core", "#ffffff", g("cw_core", T.stones, ("#c9a468", "#b08a58", "#d8bd8a", "#9c8a72"), 1024, 9, 461, "#8f7a5e"), 1.05, .95, bump=.9)
    S.mat("cw_far", "#ffffff", g("cw_ashlar", tx_ashlar), 3.6, .9, bump=.5)
    S.mat("cw_pave", "#ffffff", g("cw_pave", T.slabs, "#cdb084", "#6f5a40", 2048, 4, 433, True, .14, 6, 14), 3.2, .85, bump=.6)
    S.mat("cw_clay", "#ffffff", g("cw_clay", tx_clay), .9, .62, bump=.3)
    S.mat("cw_clay_in", "#1c0f0b", rough=1, kind="flat")
    S.mat("cw_rope", "#c9a468", rough=.95)
    S.mat("cw_iron", "#3a363e", rough=.45, metal=.6)
    S.mat("cw_rust", "#7a4a30", rough=.8, metal=.2)
    S.mat("cw_timber", "#ffffff", g("cw_timber", T.planks, "#9c6a3a", 1024, 6, 441, "#3f2616"), 1.5, .75, bump=.5)
    S.mat("cw_timber_d", "#ffffff", g("cw_timber_d", T.planks, "#6e4a2c", 1024, 6, 443, "#2c1a10"), 1.5, .8, bump=.5)
    S.mat("cw_tnew", "#ffffff", g("cw_tnew", T.planks, "#c99554", 1024, 6, 445, "#5a3a20"), 1.5, .75, bump=.5)
    S.mat("cw_shingle", "#ffffff", g("cw_shingle", T.shingles, "#8a5a38", 1024, 9, 447), 2.2, .85, bump=.7)
    earth = g("cw_earth", tx_earth)
    S.mat("cw_earth", "#dcd1b8", earth, 7.0, .95, bump=.45)
    for n, c in EARTH:
        S.mat(n, c, earth, 7.0, .95, bump=.45)
    S.mat("cw_fill", "#cdb894", earth, 5.0, .95, bump=.45)
    S.mat("cw_fields", "#ffffff", g("cw_fields", tx_fields), 120.0, .95)
    S.mat("cw_road", "#e2d8c0", g("cw_road", tx_earth, 2048, 473, "#eadcbc", "#d0c09c", "#f7edd2", 420), 5.0, .95, bump=.4)
    S.mat("cw_ditch", "#ffffff", g("cw_ditch", tx_earth, 1024, 475, "#b08a5c", "#8a6844", "#c9a878", 120), 4.0, .95, bump=.5)
    S.mat("cw_sand", "#ffffff", g("cw_sand", T.blotch, "#e6cf9e", "#d0b480", "#f4e4b8", 1024, 5, 477, 40, "#c9b48c"), 6.0, .95)
    S.mat("cw_sea", "#ffffff", g("cw_sea", tx_sea), 15.0, .40, flow=(-.004, .009))
    S.mat("cw_moss", "#6f8a3a", rough=.95)
    S.mat("cw_moss2", "#8a9a44", rough=.95)
    S.mat("cw_stone_a", "#cdb58c", rough=.95)
    S.mat("cw_stone_b", "#b39a78", rough=.95)
    S.mat("cw_chip", "#f0d8a6", rough=.95)
    S.mat("cw_ink", "#2a1c1a", kind="flat")
    S.mat("cw_road_f", "#e2d8c0", S.mats["cw_road"]["tex"], 5.0, .95, alpha=.55)
    S.mat("cw_rut", "#bcae8c", rough=1)
    S.mat("cw_rut_d", "#978870", rough=1)
    S.mat("cw_stone", "#cfc2a8", rough=.95)
    S.mat("cw_mossy", "#606e30", rough=1)
    S.mat("cw_ruststain", "#7a4a2c", rough=1, alpha=.35)
    S.mat("cw_scrub", "#a39c62", rough=1, leafy=True)
    S.mat("cw_scorch", "#4a3c38", rough=1, alpha=.62)
    S.mat("cw_tramp", "#d9cdb2", rough=1, alpha=.5)
    S.mat("cw_char", "#2c2523", rough=.9)
    S.mat("cw_ash", "#b9b2aa", rough=1)
    S.mat("cw_weed", "#8da04e", rough=.9, wind=.015, root=True, leafy=True)
    S.mat("cw_olive", "#74904e", rough=1, leafy=True)
    S.mat("cw_hide", "#a8794c", rough=.9)
    S.mat("cw_straw", "#dcc477", rough=.9, wind=.02, root=True, leafy=True)
    S.mat("cw_thorn", "#a3a56c", rough=.9, wind=.012, root=True, leafy=True)
    S.mat("cw_bush_d", "#6c7040", rough=.9)
    S.mat("cw_bush", "#96995a", rough=.9)
    S.mat("cw_bush_l", "#c4bd7c", rough=.9)
    S.mat("cw_brush", "#7a5c3c", rough=.95)
    S.mat("cw_stake", "#b0875a", rough=.9)
    S.mat("cw_cutwood", "#e0bb80", rough=.9)
    S.mat("cw_fletch", "#e9e2d0", rough=.9, leafy=True)
    S.mat("cw_tent_r", "#9a2238", rough=.9)
    S.mat("cw_tent_p", "#5e2c86", rough=.9)
    S.mat("cw_tent_c", "#c23a4a", rough=.9)
    S.mat("cw_gold", "#e3b64e", rough=.5, metal=.3)
    S.mat("cw_bronze", "#b8863c", rough=.4, metal=.6)
    S.mat("cw_ban_r", "#a8243a", rough=.9, wind=.10, root=True, leafy=True)
    S.mat("cw_ban_p", "#66309a", rough=.9, wind=.10, root=True, leafy=True)
    S.mat("cw_smoke", "#c9c0c4", rough=1, emit=.25)
    S.mat("cw_pitch", "#3a2c28", rough=.8)


INK = dict(keep_ink=True, edge=0)


# ------------------------------------------------------------------------------------------------ cut stone
class _Acc:
    """collects loose triangles per material; they become flat-shaded meshes"""

    def __init__(s):
        s.v = {}

    def tri(s, mat, pts):
        s.v.setdefault(mat, []).append(np.asarray(pts, float).reshape(-1, 3))

    def quad(s, mat, a, b, c, d):
        s.tri(mat, [a, b, c, a, c, d])

    def strip(s, mat, A, B):
        """between two closed loops of the same length (A outside and lower, B inside and higher)"""
        A2, B2 = np.roll(A, -1, 0), np.roll(B, -1, 0)
        s.tri(mat, np.stack([A, A2, B2, A, B2, B], 1))

    def mesh(s, mat):
        v = np.vstack(s.v[mat])
        return Mesh(v, np.arange(len(v)))

    def flush(s, S, node=None, shadow=True, ink=0.0):
        for mat in s.v:
            S.add(s.mesh(mat), mat, node=node, shadow=shadow, ink=ink, **(INK if ink else {}))
        s.v = {}


class _Face:
    """a flat wall face: O = a point on it, U = the level direction along it, N = outwards.  Local (u, y, d): d is how far a point stands out"""

    def __init__(s, O_, U, N):
        s.O, s.U, s.N = np.array(O_, float), np.array(U, float), np.array(N, float)

    def w(s, q):
        q = np.asarray(q, float).reshape(-1, 3)
        return s.O + q[:, :1] * s.U + q[:, 1:2] * [0, 1, 0] + q[:, 2:3] * s.N


def _ring(u0, u1, y0, y1, ins, d, chip=None, slope=(0, 0)):
    """a loop of 4 points (or 8 when corners are chipped off), counter-clockwise seen from outside"""
    a, b, c, e = u0 + ins, u1 - ins, y0 + ins, y1 - ins
    if chip is None:
        p = np.array([(a, c), (b, c), (b, e), (a, e)], float)
    else:
        k = chip
        p = np.array([(a + k[0], c), (b - k[1], c), (b, c + k[1]), (b, e - k[2]), (b - k[2], e), (a + k[3], e), (a, e - k[3]), (a, c + k[0])], float)
    dd = d + slope[0] * (p[:, 0] - (u0 + u1) / 2) + slope[1] * (p[:, 1] - (y0 + y1) / 2)
    return np.c_[p, dd]


def _block(acc, F, mat, u0, u1, y0, y1, r, lod=0, back=-.03, gap=.008, boss=None, chips=True, force=False):
    """one cut block on a face.  lod 0: a slanting joint, a drafted margin and a raised, dressed middle; 1: joint and flat face; 2: only its face"""
    if lod >= 2:
        acc.tri(mat, F.w(_ring(u0, u1, y0, y1, gap * 1.9, 0.0)[[0, 1, 2, 0, 2, 3]]))
        return
    w, h = u1 - u0, y1 - y0
    do = float(r.uniform(-.004, .007))
    sl = (float(r.normal(0, .004)) / max(w, .4), float(r.normal(0, .004)) / h)
    ch = None
    if lod == 0 and chips and (force or r.random() < .22):
        ch = np.where(r.random(4) < (.8 if force else .45), r.uniform(.02, .075, 4), .004)
    R0 = _ring(u0, u1, y0, y1, gap, back, None if ch is None else ch * .25)
    R2 = _ring(u0, u1, y0, y1, gap + .020, do, ch, sl)
    acc.strip(mat, F.w(R0), F.w(R2))
    if lod == 1:
        q = F.w(R2)
        acc.tri(mat, q[[0, 1, 2, 0, 2, 3]])
        return
    b = float(r.uniform(.004, .016)) if boss is None else boss
    if r.random() < .30:
        b = .0
    mg = float(r.uniform(.022, .042))
    R3 = _ring(u0, u1, y0, y1, gap + .020 + mg, do, None if ch is None else ch * .8, sl)
    R4 = _ring(u0, u1, y0, y1, gap + .020 + mg + .018, do + b, None if ch is None else ch * .7, sl)
    acc.strip(mat, F.w(R2), F.w(R3))
    acc.strip(mat, F.w(R3), F.w(R4))
    uc, yc = (u0 + u1) / 2, (y0 + y1) / 2
    top = lambda u, y: (u, y, do + b + float(r.uniform(-.004, .010)) * (b > 0) + sl[0] * (u - uc) + sl[1] * (y - yc))
    if ch is None and w > .8:                                     # a long block: its face is dressed to a low ridge
        A = F.w([top(u0 + w * r.uniform(.24, .36), yc + h * r.uniform(-.12, .12))])[0]
        B = F.w([top(u1 - w * r.uniform(.24, .36), yc + h * r.uniform(-.12, .12))])[0]
        q = F.w(R4)
        acc.tri(mat, [q[0], q[1], B, q[0], B, A, q[1], q[2], B, q[2], q[3], A, q[2], A, B, q[3], q[0], A])
    else:
        C = F.w([top(uc + w * r.uniform(-.12, .12), yc + h * r.uniform(-.12, .12))])[0]
        q = F.w(R4)
        q2 = np.roll(q, -1, 0)
        acc.tri(mat, np.stack([q, q2, np.repeat(C[None], len(q), 0)], 1))


def _tint(r, c, nc=NC):
    w = np.array(W_LOW if c <= 1 else W_TOP if c >= nc - 2 else W_MID, float)
    return TINTS[int(r.choice(len(TINTS), p=w / w.sum()))][0]


def _course(z0, z1, r, forced=(), prev=()):
    """the blocks of one course between z0 and z1: [(za, zb, kind)].  forced = cells that must be exactly there (kind says what they are)"""
    out, z = [], z0
    for fa, fb, kind in sorted(forced) + [(z1, z1, "end")]:
        while fa - z > 1e-6:
            rem = fa - z
            w = .5 if r.random() < .22 else float(r.uniform(.85, 1.55))
            if w < rem and any(abs(z + w - q) < .11 for q in prev):
                w += .16
            if rem - w < .42:
                w = rem
            out.append((z, z + w, None))
            z += w
        if kind != "end":
            out.append((fa, fb, kind))
            z = fb
    return out


def _lod(z, far=False):
    a = abs(z)
    return 2 if far or a > 30 else 1 if a > 10.5 else 0


def _facing(S, acc, F, za, zb, rows, r, forced=None, sign=1, lod=None, cav=None):
    """dresses the face F between za and zb (measured along z; sign = +1 when F.U is +z, -1 when it is -z) with courses of blocks.
    rows = [(y0, y1)]; forced = {row number: [(za, zb, kind)]}; kinds: "hole" nothing at all, "slit"/"put" a dark hollow, "block" one block exactly there.
    cav = list that receives the hollows (F, u0, u1, y0, y1, kind)"""
    prev = ()
    for c, (y0, y1) in enumerate(rows):
        cells = _course(za, zb, r, (forced or {}).get(c, ()), prev)
        prev = [b for _, b, _ in cells]
        run = None
        for a, b, kind in cells + [(zb, zb, "hole")]:
            if kind in ("hole", "slit", "put"):
                if run:
                    u = sorted((sign * run[0], sign * run[1]))
                    acc.tri("cw_mortar", F.w(_ring(u[0], u[1], y0, y1, 0, -.03)[[0, 1, 2, 0, 2, 3]]))
                    run = None
                if kind != "hole" and cav is not None and b > a:
                    u = sorted((sign * a, sign * b))
                    cav.append((F, u[0], u[1], y0, y1, kind))
                continue
            run = [run[0] if run else a, b]
            u = sorted((sign * a, sign * b))
            q = _lod((a + b) / 2) if lod is None else lod
            _block(acc, F, _tint(r, c, len(rows)), u[0], u[1], y0, y1, r, q)


def _hollow(acc, F, u0, u1, y0, y1, depth=.42, mat="cw_dark", lip="cw_mortar"):
    """a dark hole going into a face: four walls and a bottom"""
    A, B = _ring(u0, u1, y0, y1, 0, -.03), _ring(u0, u1, y0, y1, .012, -depth)
    acc.strip(lip, F.w(B)[::-1], F.w(A)[::-1])
    q = F.w(B)
    acc.tri(mat, q[[0, 1, 2, 0, 2, 3]])


# ------------------------------------------------------------------------------------------------ the wall
ROWS = [(Y0 + CH * k, Y0 + CH * (k + 1)) for k in range(NC)]
PUT = (4, 9)                                                      # courses with putlog holes (where the builders' scaffold poles sat)


def _forced(za, zb, r, hole=True):
    f = {}
    if hole and za < HOLE[0] and zb > HOLE[1]:
        f[0] = [(HOLE[0], HOLE[1], "hole")]
        f[1] = [(HOLE[0], HOLE[1], "hole")]
        f[2] = [(-1.2, 1.2, "block")]                             # the lintel that carries the wall over the hole
    for c in PUT:
        z = za + 1.4 + float(r.uniform(0, 1))
        f[c] = []
        while z < zb - 1.2:
            f[c].append((z, z + .15, "putlog"))
            z += 2.7
    return f


def _curtain(S, r):
    """the two faces of the wall between the towers, the footing, the string course, the wall walk and the battlements"""
    acc, cav = _Acc(), []
    Fi, Fo = _Face((XI, 0, 0), (0, 0, 1), (-1, 0, 0)), _Face((XO, 0, 0), (0, 0, -1), (1, 0, 0))
    spans = [(Z0 + TW / 2, TOWERS[0] - TW / 2), (TOWERS[0] + TW / 2, TOWERS[1] - TW / 2), (TOWERS[1] + TW / 2, Z1 - TW / 2)]
    for za, zb in spans:
        for F, sg in ((Fi, 1), (Fo, -1)):
            f = _forced(za, zb, r)
            rows = list(ROWS)
            lay, prev = [], ()
            for c in range(len(rows)):
                lay.append(_course(za, zb, r, f.get(c, ()), prev))
                prev = [b for _, b, _ in lay[-1]]
                if za < 0 < zb:
                    JOINTS[sg, c] = list(prev)[:-1]
            wide = set()                                          # upright joints that a settlement crack has pulled open
            if za < 0 < zb:
                for z, c0, c1 in CRACKS[sg]:
                    path = _crack_path(sg, z, c0, c1)
                    wide |= {(c, round(q, 4)) for c, q in path}
                    CRACK_PATHS.append((sg, path))
            # a putlog hole takes the upper 15 cm of its cell; a small block fills the rest
            for c, (y0, y1) in enumerate(rows):
                cells = lay[c]
                run = None
                for a, b, kind in cells + [(zb, zb, "hole")]:
                    ea, eb = .017 * ((c, round(a, 4)) in wide), .017 * ((c, round(b, 4)) in wide)
                    u = sorted((sg * (a + ea), sg * (b - eb)))
                    if kind == "hole":
                        if run:
                            v = sorted((sg * run[0], sg * run[1]))
                            acc.tri("cw_mortar", F.w(_ring(v[0], v[1], y0, y1, 0, -.03)[[0, 1, 2, 0, 2, 3]]))
                            run = None
                        continue
                    q = _lod((a + b) / 2)
                    if kind == "putlog":
                        if q < 2:
                            if run:
                                v = sorted((sg * run[0], sg * run[1]))
                                acc.tri("cw_mortar", F.w(_ring(v[0], v[1], y0, y1, 0, -.03)[[0, 1, 2, 0, 2, 3]]))
                                run = None
                            acc.tri("cw_mortar", F.w(_ring(u[0], u[1], y0, y1 - .15, 0, -.03)[[0, 1, 2, 0, 2, 3]]))
                            _block(acc, F, _tint(r, c), u[0] - .004, u[1] + .004, y0, y1 - .15, r, 1)
                            _hollow(acc, F, u[0], u[1], y1 - .15, y1, .30)
                        else:
                            run = [run[0] if run else a, b]
                            acc.tri("cw_dark", F.w(_ring(u[0], u[1], y1 - .15, y1, 0, .002)[[0, 1, 2, 0, 2, 3]]))
                            _block(acc, F, _tint(r, c), u[0], u[1], y0, y1 - .15, r, 2)
                        continue
                    run = [run[0] if run else a, b]
                    _block(acc, F, _tint(r, c), u[0], u[1], y0, y1, r, q, chips=kind is None, force=bool(ea or eb))
    # above the courses: inside a plain band behind the corbels; outside the string course and two courses of parapet
    for za, zb in spans:
        _facing(S, acc, Fi, za, zb, [(YS, WALK - .1)], r, sign=1, lod=2)
        _facing(S, acc, Fo, za, zb, [(YS + .25, YS + .80), (YS + .80, YS + 1.35)], r, sign=-1)
        Fp = _Face((XO - .36, 0, 0), (0, 0, 1), (-1, 0, 0))       # the inner side of the parapet
        _facing(S, acc, Fp, za, zb, [(WALK, WALK + .5), (WALK + .5, YS + 1.35)], r, sign=1, lod=2)
    acc.flush(S)
    # the string course: a moulded band in a harder stone, in lengths with joints
    prof = [(0, 0), (.075, .045), (.075, .13), (.115, .17), (.115, .25), (0, .25)]
    m = extrude(prof, 2.38)
    for za, zb in spans:
        zs = np.arange(za + 1.2, zb - .01, 2.4)
        for k, z in enumerate(zs):
            S.add(m, "cw_grey" if k % 2 else "cw_grey2", (XO, YS, z), (0, 0, 0))
    # footing course: long blocks that stand out a little, both sides
    for za, zb in spans:
        z = za
        k = 0
        while z < zb - .01:
            w = min(float(r.uniform(1.5, 2.3)), zb - z)
            if zb - z - w < .6:
                w = zb - z
            S.add(box(XO - XI + .16, Y0, w - .012, .022), "cw_grey" if k % 2 else "cw_grey2", ((XI + XO) / 2, 0, z + w / 2))
            z += w
            k += 1
    # wall walk: corbels inside, slabs across, cap course on the parapet, merlons with copings
    cor = extrude([(0, 0), (0, .36), (.48, .36), (.48, .30), (.30, .20), (.12, .06)], .24)        # x towards the town, thickness along z
    cs, sl, cp, ml, mc, nar = [], [], [], [], [], []
    for za, zb in spans:
        n = int(round((zb - za) / 1.5))
        st = (zb - za) / n
        for k in range(n):
            z = za + st * (k + .5)
            if STAIR[0] < z < STAIR[1]:                         # here the walk is only as wide as the wall: the town's stairs come up along its inner face
                nar.append(((.5 * (XI + XO - .36), WALK - .10, z), (0, 0, 0), ((XO - .36 - XI) / (XO - .36 - XI + .5), 1, (st - .014) / 1.5)))
                continue
            sl.append(((.5 * (XI - .50 + XO - .36), WALK - .10, z), (0, 0, 0), (1, 1, (st - .014) / 1.5)))
            for dz in (-st * .25, st * .25):
                if not STAIR[0] < z + dz < STAIR[1]:
                    cs.append(((XI, YS - .02, z + dz), (0, 180, 0), 1))
        n = int(round((zb - za) / 2.0))
        st = (zb - za) / n
        for k in range(n):
            z = za + st * (k + .5)
            cp.append(((XO - .18, YS + 1.35, z), (0, 0, 0), (1, 1, (st - .012) / 2.0)))
            ml.append(((XO - .18, YS + 1.41, z - st * .5 + .58), (0, 0, 0), 1))
            mc.append(((XO - .18, YS + 1.41 + .52, z - st * .5 + .58), (0, 0, 0), 1))
    S.add(many(cor, cs), "cw_grey2")
    S.add(many(box(XO - .36 - (XI - .50), .10, 1.5, .018), nar), "cw_grey")
    S.add(many(box(XO - .36 - (XI - .50), .10, 1.5, .018), sl[::2]), "cw_grey")
    S.add(many(box(XO - .36 - (XI - .50), .10, 1.5, .018), sl[1::2]), "cw_w3")
    S.add(many(box(.42, .06, 2.0, .015), cp), "cw_grey")
    for k, t in enumerate(("cw_w0", "cw_w1", "cw_w4")):
        S.add(many(box(.36, .52, 1.12, .022), ml[k::3]), t)
    S.add(many(box(.44, .07, 1.20, .02), mc), "cw_grey2")
    # the solid body under the walk, so nothing can be seen through
    bw, xm = XO - XI - .06, (XI + XO) / 2
    S.add(box(bw, WALK - .12, HOLE[0] - .05 - Z0, 0), "cw_mortar", (xm, 0, (Z0 + HOLE[0] - .05) / 2))
    S.add(box(bw, WALK - .12, Z1 - HOLE[1] - .05, 0), "cw_mortar", (xm, 0, (Z1 + HOLE[1] + .05) / 2))
    S.add(box(bw, WALK - .12 - HOLE[3] - .05, HOLE[1] - HOLE[0] + .12, 0), "cw_mortar", (xm, HOLE[3] + .05, 0))
    S.add(box(bw, HOLE[2] - .05, HOLE[1] - HOLE[0] + .12, 0), "cw_mortar", (xm, 0, 0))
    return cav


def _opening(S):
    """what shows when the six blocks are out: the wall is two skins of cut stone with a core of rubble and mortar"""
    z0, z1, y0, y1 = HOLE
    acc = _Acc()
    xs = (XI + .03, XI + .31, XO - .31, XO - .03)
    for zz, sg in ((z0, 1), (z1, -1)):                             # the two jambs (their faces look into the hole)
        F = _Face((0, 0, zz), (sg, 0, 0), (0, 0, sg))
        us = sorted(sg * x for x in xs)
        for k in range(3):
            for c in range(2):
                ya, yb = y0 + CH * c, y0 + CH * (c + 1)
                if k == 1:
                    acc.tri("cw_core", F.w(_ring(us[1], us[2], ya, yb, 0, -.012)[[0, 1, 2, 0, 2, 3]]))
                else:
                    acc.tri("cw_mortar", F.w(_ring(us[k], us[k + 1], ya, yb, 0, -.02)[[0, 1, 2, 0, 2, 3]]))
                    _block(acc, F, "cw_cut", us[k], us[k + 1], ya, yb, np.random.default_rng(31 + k + 7 * c + int(zz * 4)), 1, back=-.02, gap=.006)
    for yy, up in ((y0, 1), (y1, -1)):                             # sill and the underside of the lintel
        F = _Face((0, yy, 0), (1, 0, 0), (0, 0, 0))
        F.N = np.array((0, up, 0), float)
        Fz = np.array((0, 0, -up), float)                          # the face's own "y" runs along z

        def w(q, F=F, Fz=Fz):
            q = np.asarray(q, float).reshape(-1, 3)
            return F.O + q[:, :1] * F.U + q[:, 1:2] * Fz + q[:, 2:3] * F.N
        G = type("G", (), {"w": staticmethod(w)})
        zs = sorted((z0 * -up, z1 * -up))
        for k in range(3):
            if k == 1:
                acc.tri("cw_core", G.w(_ring(xs[1], xs[2], zs[0], zs[1], 0, -.010)[[0, 1, 2, 0, 2, 3]]))
            else:
                acc.tri("cw_mortar", G.w(_ring(xs[k], xs[k + 1], zs[0], zs[1], 0, -.02)[[0, 1, 2, 0, 2, 3]]))
                for j in range(3 if up > 0 else 1):
                    za, zb = (zs[0] + (zs[1] - zs[0]) * j / 3, zs[0] + (zs[1] - zs[0]) * (j + 1) / 3) if up > 0 else zs
                    _block(acc, G, "cw_cut" if up < 0 else "cw_grey", xs[k], xs[k + 1], za, zb, np.random.default_rng(51 + k + 5 * j), 1, back=-.02, gap=.006)
    acc.flush(S)
    # rubble of the core: real lumps set in the mortar, on both jambs, the sill and under the lintel
    r = np.random.default_rng(77)
    lump = [_stone(np.random.default_rng(700 + k), 10) for k in range(3)]
    for j, m in enumerate(lump):
        sp = []
        for _ in range(26):
            x = float(r.uniform(xs[1] + .03, xs[2] - .03))
            s = float(r.uniform(.035, .075))
            side = int(r.integers(0, 4))
            if side == 0:
                at = (x, float(r.uniform(y0 + .05, y1 - .05)), z0 + .004)
            elif side == 1:
                at = (x, float(r.uniform(y0 + .05, y1 - .05)), z1 - .004)
            elif side == 2:
                at = (x, y0 + .004, float(r.uniform(z0 + .05, z1 - .05)))
            else:
                at = (x, y1 - .004, float(r.uniform(z0 + .05, z1 - .05)))
            sp.append((at, (float(r.uniform(0, 360)), float(r.uniform(0, 360)), 0), (s, s * float(r.uniform(.6, 1)), s)))
        S.add(many(m, sp), ("cw_stone_a", "cw_stone_b", "cw_w5")[j])


def _stone(r, n=12, flat=1.0, jag=.25):
    """a broken stone of radius about 1: the hull of a few random points"""
    from scipy.spatial import ConvexHull
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d * r.uniform(1 - jag, 1 + jag, (n, 1)) * [1, flat, 1]
    h = ConvexHull(p)
    tri = []
    for s, e in zip(h.simplices, h.equations):
        a, b, c = p[s]
        if np.cross(b - a, c - a) @ e[:3] < 0:
            b, c = c, b
        tri += [a, b, c]
    v = np.array(tri)
    return Mesh(v, np.arange(len(v)))


def _loose(S, r):
    """blk0..5: whole stones, a metre deep.  Both ends are dressed like the wall faces; the four sides are rough from the saw, the long edges chipped"""
    for k, at in enumerate(BLK):
        name = f"blk{k}"
        S.node(name, at)
        q = np.random.default_rng(900 + k)
        acc = _Acc()
        hw, hh, hd = .25, CH / 2, (XO - XI) / 2
        tint = ("cw_w1", "cw_w4", "cw_w0", "cw_w2", "cw_w5", "cw_w1")[k]
        Fi, Fo = _Face((-hd, 0, 0), (0, 0, 1), (-1, 0, 0)), _Face((hd, 0, 0), (0, 0, -1), (1, 0, 0))
        _block(acc, Fi, tint, -hw, hw, -hh, hh, q, 0, chips=False)
        _block(acc, Fo, tint, -hw, hw, -hh, hh, q, 0, chips=False)
        # the body between the two ends: eight-sided in section, the four small sides are the chipped long edges
        xs = np.array([-hd + .03, -hd + .22, -.08, .17, hd - .21, hd - .03])
        a, b = hw - .008, hh - .008
        loops = []
        for i, x in enumerate(xs):
            c = np.array([.004, .004, .004, .004]) if i in (0, len(xs) - 1) else q.uniform(.012, .05, 4)
            j = (lambda: float(q.normal(0, .004))) if 0 < i < len(xs) - 1 else (lambda: 0.0)
            # counter-clockwise seen from +x: z to the left... points (y, z)
            p = [(-b + j(), a - c[0]), (-b + j(), -a + c[1]), (-b + c[1], -a + j()), (b - c[2], -a + j()), (b + j(), -a + c[2]), (b + j(), a - c[3]), (b - c[3], a + j()), (-b + c[0], a + j())]
            loops.append(np.array([(x, y, z) for y, z in p]))
        for A, B in zip(loops[:-1], loops[1:]):
            acc.strip("cw_cut", A, B)
        for mat in list(acc.v):
            m = acc.mesh(mat).outward((0, 0, 0)) if mat == "cw_cut" else acc.mesh(mat)
            S.add(m, mat, node=name, ink=.005, **INK)
        acc.v = {}


def _chips(S):
    """chip0..11: small broken pieces for the plan to throw; `rubble`: a heap of them to lay on the ground. All parked at y = -60"""
    for k in range(12):
        q = np.random.default_rng(1200 + k)
        s = (.05, .07, .09, .12, .06, .15, .08, .10, .045, .13, .07, .18)[k]
        flat = (.5, .8, .35, .6, 1.0, .45, .7, .3, .9, .55, .4, .5)[k]
        S.node(f"chip{k}", (-3.3 + .6 * k, AWAY[1], 0))
        S.add(_stone(q, int(q.integers(7, 12)), flat, .32), ("cw_chip", "cw_cut", "cw_w1")[k % 3], (0, 0, 0), (0, 0, 0), (s * 1.3, s, s), node=f"chip{k}", ink=.006, **INK)
    S.node("rubble", AWAY)
    q = np.random.default_rng(1300)
    for j, mat in enumerate(("cw_chip", "cw_w1", "cw_w5")):
        m = _stone(np.random.default_rng(1310 + j), 9, .6, .3)
        sp = []
        for _ in range(16):
            a, d = float(q.uniform(0, 6.28)), abs(float(q.normal(0, .42)))
            s = float(q.uniform(.04, .13)) * (1.25 - min(1, d))
            sp.append(((math.cos(a) * d, s * .35 + .10 * max(0, .5 - d), math.sin(a) * d * .8), (float(q.uniform(0, 360)), float(q.uniform(0, 360)), 0), (s * 1.3, s * .8, s)))
        S.add(many(m, sp), mat, node="rubble")
    S.add(lathe([(.001, .13), (.25, .10), (.5, .04), (.8, .006)], 12), "cw_chip", (0, -.004, 0), (0, 0, 0), (1, 1, .8), node="rubble", shadow=False)


def _tower(S, zc, r, far=False, roof=True):
    """a square wall tower: coursed stone, arrow slits, a door on to the wall walk on both sides, battlements, a timber roof on posts"""
    acc, cav = _Acc(), []
    z0, z1 = zc - TW / 2, zc + TW / 2
    nc = int(round((TH - Y0) / CH))
    rows = [(Y0 + CH * k, Y0 + CH * (k + 1)) for k in range(nc)]
    lod = 2 if far else 1
    faces = [(_Face((TX1, 0, 0), (0, 0, -1), (1, 0, 0)), z0, z1, -1, "out"), (_Face((TX0, 0, 0), (0, 0, 1), (-1, 0, 0)), z0, z1, 1, "in"),
             (_Face((0, 0, z1), (1, 0, 0), (0, 0, 1)), TX0, TX1, 1, "s"), (_Face((0, 0, z0), (-1, 0, 0), (0, 0, -1)), TX0, TX1, -1, "n")]
    for F, a, b, sg, kind in faces:
        f = {}
        m = (a + b) / 2
        if not far:
            if kind == "out":
                for c in (5, 6, 12, 13):
                    f[c] = [(m - .07, m + .07, "slit")]
                for c in (9, 10):
                    f[c] = [(m - 1.4, m - 1.26, "slit"), (m + 1.26, m + 1.4, "slit")]
            elif kind in ("s", "n"):
                for c in (16, 17):
                    f[c] = [(3.9, 4.04, "slit")]
                for c in (14, 15, 16, 17):                         # the door to the wall walk
                    f.setdefault(c, []).append((XI + .04, XI + .66, "slit"))
            else:
                for c in (7, 8, 15, 16):
                    f[c] = [(m - .07, m + .07, "slit")]
        _facing(S, acc, F, a, b, rows, r, f, sg, lod, cav)
    seen = {}
    for F, u0, u1, y0, y1, kind in cav:                            # hollows of two courses join into one tall slit
        key = (id(F), round(u0, 3))
        if key in seen and abs(seen[key][4] - y0) < 1e-6:
            seen[key][4] = y1
        else:
            seen[(key[0], key[1], y0)] = seen[key] = [F, u0, u1, y0, y1]
    done = set()
    for v in seen.values():
        if id(v) in done:
            continue
        done.add(id(v))
        _hollow(acc, v[0], v[1], v[2], v[3], v[4], .5)
    acc.flush(S)
    cx = (TX0 + TX1) / 2
    S.add(box(TX1 - TX0 - .06, TH, TW - .06, 0), "cw_mortar", (cx, 0, zc))
    S.add(box(TX1 - TX0 + .16, Y0, TW + .16, .025), "cw_grey", (cx, 0, zc))                      # footing
    S.add(box(TX1 - TX0 + .22, .22, TW + .22, .03), "cw_grey2", (cx, TH - .05, zc))              # a projecting band under the battlements
    S.add(box(TX1 - TX0 - .5, .08, TW - .5, 0), "cw_pave", (cx, TH + .10, zc))                   # the platform
    ml = []
    for s in (-1, 1):
        for k in range(3):
            ml.append(((TX0 + .22 + (TX1 - TX0 - .44) * (.5 + .5 * s), TH + .17, zc + (k - 1) * 1.72), (0, 0, 0), 1))
            ml.append(((cx + (k - 1) * 1.72, TH + .17, zc + s * (TW / 2 - .22)), (0, 90, 0), 1))
    S.add(many(box(.44, .5, 5.0, .02), [((TX0 + .22, TH + .17, zc), (0, 0, 0), 1), ((TX1 - .22, TH + .17, zc), (0, 0, 0), 1), ((cx, TH + .17, z0 + .22), (0, 90, 0), 1), ((cx, TH + .17, z1 - .22), (0, 90, 0), 1)]), "cw_w3")
    S.add(many(box(.44, .62, 1.0, .022), [(p_[0][:1] + (TH + .67,) + p_[0][2:], p_[1], 1) for p_ in ml]), "cw_w1")
    S.add(many(box(.52, .07, 1.08, .02), [(p_[0][:1] + (TH + 1.29,) + p_[0][2:], p_[1], 1) for p_ in ml]), "cw_grey2")
    if not far:
        for F, a, b, sg, kind in faces:                           # timber door frames on the wall-walk doors
            if kind in ("s", "n"):
                zf = z1 + .02 if kind == "s" else z0 - .02
                for x in (XI + .02, XI + .68):
                    S.add(box(.09, TH - WALK + .25 - 1.1, .12, .012), "cw_timber_d", (x, WALK, zf))
                S.add(box(.86, .12, .14, .012), "cw_timber_d", (XI + .35, WALK + 2.02, zf))
    if roof:                                                      # timber roof: four posts, plates, a hipped roof of wooden shingles with wide eaves
        y = TH + 1.36
        for sx in (-1, 1):
            for sz in (-1, 1):
                S.add(box(.2, 1.15, .2, .02), "cw_timber_d", (cx + sx * (TX1 - TX0 - .5) / 2, y - .9, zc + sz * (TW - .5) / 2))
        e, hr = TW / 2 + .55, 1.9
        yb = y + .25
        for k in range(4):
            c_, s_ = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
            rot = lambda p: (cx + p[0] * c_ - p[2] * s_, p[1], zc + p[0] * s_ + p[2] * c_)
            tri = [rot((-e, yb, e)), rot((e, yb, e)), rot((0, yb + hr, 0))]
            m = Mesh(tri, [[0, 1, 2]])
            m.uv = np.array([(-e, 0), (e, 0), (0, math.hypot(hr, e))])
            S.add(m, "cw_shingle")
            S.add(Mesh(tri, [[2, 1, 0]]), "cw_timber_d", (0, -.06, 0), shadow=False)
            S.add(box(2 * e + .1, .16, .12, .015), "cw_timber_d", rot((0, yb - .12, e)), (0, -90 * k, 0))
            S.add(box(TW - .3, .16, .16, .015), "cw_timber", rot((0, y + .09, (TW - .5) / 2)), (0, -90 * k, 0))
            for q in np.linspace(-e + .3, e - .3, 7):              # rafter ends under the eaves
                S.add(box(.09, .11, .55, .008), "cw_timber", rot((q, yb - .13, e - .32)), (0, -90 * k, 0))
        S.add(cyl(.07, .7, .02, 8), "cw_timber_d", (cx, yb + hr - .1, zc))


def _pipe():
    """one clay pipe, 2.6 m long along x, its middle at the zero: a socket collar at the -x end, a narrower spigot at +x, thrown ridges.  Returns (outside, bore, rope rings)"""
    Lh = 1.3
    prof = [(-Lh, .118), (-Lh + .02, .128), (-Lh + .10, .128), (-Lh + .13, .116), (-Lh + .20, .112), (-Lh + .23, .096), (-Lh + .30, .092), (-.60, .090), (-.585, .098), (-.555, .098), (-.54, .090),
            (.30, .088), (.315, .096), (.345, .096), (.36, .088), (Lh - .16, .085), (Lh - .14, .078), (Lh - .02, .074), (Lh, .070)]
    out = lathe([(r_, x) for x, r_ in prof], 20).move((0, 0, 0), (0, 0, -90))
    ins = [(-Lh, .118), (-Lh, .098), (-Lh + .12, .096), (-Lh + .14, .066), (Lh - .2, .058), (Lh, .058), (Lh, .070)]
    bore = lathe([(r_, x) for x, r_ in ins][::-1], 14).move((0, 0, 0), (0, 0, -90))
    bore = bore + cyl(.068, .012, seg=12).move((0, -.006, 0)).move((0, 0, 0), (0, 0, -90))      # a dark stop in the middle: nobody looks through the pipe and takes the far light for a hole in it
    a = np.linspace(0, 2 * math.pi, 11)
    ring = lambda x, R: tube(np.stack([np.full(11, x) + .008 * np.sin(a * 3), np.cos(a) * R, np.sin(a) * R], 1), .014, 4, False)
    rope = ring(-.47, .103) + ring(-.44, .103) + ring(.46, .101) + ring(.49, .101)
    return out, bore, rope


def _wheel(S, node, r=.56):
    """a spoked cart wheel in the node's own space: axis along x, middle at the zero"""
    a = np.linspace(0, 2 * math.pi, 29)
    fel = lathe([(r - .10, -.035), (r, -.035), (r, .035), (r - .10, .035), (r - .10, -.035)], 28).move((0, 0, 0), (0, 0, -90))
    S.add(fel, "cw_timber", node=node, ink=.008, **INK)
    S.add(lathe([(r + .001, -.04), (r + .014, -.04), (r + .014, .04), (r + .001, .04)], 28).move((0, 0, 0), (0, 0, -90)), "cw_iron", node=node)
    S.add(lathe([(.001, -.11), (.07, -.11), (.11, -.06), (.11, .06), (.07, .11), (.001, .11)], 12).move((0, 0, 0), (0, 0, -90)), "cw_timber_d", node=node, ink=.006, **INK)
    S.add(cyl(.03, .30, seg=8).move((0, -.15, 0)).move((0, 0, 0), (0, 0, -90)), "cw_iron", node=node)
    sp = [((0, 0, 0), (k * 45.0, 0, 0), 1) for k in range(8)]
    S.add(many(box(.05, r - .17, .075, .012).move((0, .09, 0)), sp), "cw_tnew", node=node, ink=.005, **INK)


def _cart(S):
    """the mason's hand cart, long axis along z (handles towards +z): node `cart`, wheels `cart_w0` (at -x) and `cart_w1`; the six pipes lie on it as nodes of their own"""
    S.node("cart", CART)
    A = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), ink=.008: S.add(m, mat, at, rot, node="cart", ink=ink, **INK)
    R, yb = .56, .70
    for sx in (-1, 1):
        A(box(.09, .11, 3.5, .015), "cw_timber", (sx * .42, yb - .11, .35))                       # the two long shafts, running out into handles
        A(cyl(.036, .34, seg=8).move((0, -.17, 0)), "cw_tnew", (sx * .42, yb - .055, 2.0), (90, 0, 0), ink=.005)
        for z in (-.95, .95):                                      # side stakes that keep the pipes from rolling off
            A(box(.07, .62, .07, .012), "cw_timber_d", (sx * .50, yb - .06, z))
        A(box(.06, .07, 2.02, .01), "cw_timber_d", (sx * .50, yb + .44, 0))
        S.node(f"cart_w{(sx + 1) // 2}", (sx * .62, R, 0), parent="cart")
        _wheel(S, f"cart_w{(sx + 1) // 2}", R)
    for z in (-1.15, -.55, 0, .55, 1.15):                         # cross boards of the bed
        A(box(1.04, .05, .24, .012), "cw_tnew" if int(z * 10) % 2 else "cw_timber", (0, yb, z))
    A(cyl(.045, 1.36, seg=10).move((0, -.68, 0)), "cw_timber_d", (0, R, 0), (0, 0, 90), ink=.005)  # axle
    for sx in (-1, 1):
        A(box(.10, .16, .30, .015), "cw_timber_d", (sx * .42, R - .02, 0))                        # axle blocks
    A(box(.07, yb - .10, .07, .012), "cw_timber_d", (-.36, 0, 1.55), (-12, 0, 0))                  # prop legs that hold it level
    A(box(.07, yb - .10, .07, .012), "cw_timber_d", (.36, 0, 1.55), (-12, 0, 0))
    for z in (-.8, .8):                                            # cradle blocks under the pipes
        A(box(.96, .06, .10, .01), "cw_timber_d", (0, yb + .05, z))
    out, bore, rope = _pipe()
    y0 = yb + .11 + .128
    rest = [(-.27, y0), (0, y0), (.27, y0), (-.135, y0 + .225), (.135, y0 + .225), (0, y0 + .45)]
    for k, (dx, y) in enumerate(rest):
        S.node(f"pipe{k}", (CART[0] + dx, y, CART[2] + .12 * (k % 2) - .06), (0, 90, 0))           # own x axis along -z: the collar end looks towards +z
        S.add(out, "cw_clay", node=f"pipe{k}", ink=.008, **INK)
        S.add(bore, "cw_clay_in", node=f"pipe{k}", shadow=False)
        S.add(rope, "cw_rope", node=f"pipe{k}")
    S.spot("cart", (CART[0] - .9, 0, CART[2]))


def _crack_path(sg, z, c0, c1):
    """a settlement crack runs down the joints in steps: [(course, z of the upright joint it takes)] from course c0 down to c1"""
    out = []
    for c in range(c0, c1 - 1, -1):
        js = [q for q in JOINTS.get((sg, c), ()) if abs(q - z) < 1.7 and not (c < 3 and abs(q) < 1.3)]
        if not js:
            break
        z = min(js, key=lambda q: abs(q - z))
        out.append((c, z))
    return out


def _cracks(S):
    """the dark ragged line of every crack, lying in the opened joints"""
    Fi, Fo = _Face((XI, 0, 0), (0, 0, 1), (-1, 0, 0)), _Face((XO, 0, 0), (0, 0, -1), (1, 0, 0))
    for n, (sg, path) in enumerate(CRACK_PATHS):
        if len(path) < 2:
            continue
        q = np.random.default_rng(40 + n)
        pts = []
        for c, z in path:
            pts += [(z, ROWS[c][1]), (z, ROWS[c][0])]
        fine = []
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 6)[:-1]:
                fine.append((a[0] + (b[0] - a[0]) * t + float(q.normal(0, .005)), a[1] + (b[1] - a[1]) * t + float(q.normal(0, .005))))
        fine.append((pts[-1][0] + .05, pts[-1][1] - .16))            # it dies out in the face of the block below
        loc = np.array([(sg * zz, y, -.006) for zz, y in fine])
        S.line([(Fi if sg > 0 else Fo).w(loc)], .013, mat="cw_ink")


def _ringbolt(S, F, u, y):
    """an iron tethering ring hanging from a staple in the wall"""
    a = np.linspace(0, 2 * math.pi, 15)
    ring = np.stack([u + .075 * np.sin(a), y - .075 * np.cos(a) - .012, np.full(15, .034) + .010 * np.cos(a)], 1)
    S.add(tube(F.w(ring), .012, 5, False), "cw_iron", ink=.004, **INK)
    st = np.array([(u - .028, y + .075, -.02), (u - .028, y + .075, .045), (u, y + .068, .062), (u + .028, y + .075, .045), (u + .028, y + .075, -.02)])
    S.add(tube(F.w(st), .010, 5, False), "cw_iron")
    S.add(Mesh(F.w([(u - .03, y - .16, .012), (u + .03, y - .16, .012), (u + .022, y + .05, .012), (u - .022, y + .05, .012)]), [[0, 1, 2], [0, 2, 3]]), "cw_ruststain", shadow=False)


def _dress(S, r):
    """what age has done to the wall: moss on the footing and in the low joints, cracks, iron rings, weeds at its foot"""
    Fi, Fo = _Face((XI, 0, 0), (0, 0, 1), (-1, 0, 0)), _Face((XO, 0, 0), (0, 0, -1), (1, 0, 0))
    lumps = [sphere(1, 5, 3), sphere(1, 4, 3)]
    at = []
    for F, sg in ((Fi, 1), (Fo, -1)):
        cen = r.uniform(-34, 34, 26)
        for _ in range(190):
            z = float(cen[int(r.integers(26))] + r.normal(0, 1.1))
            if abs(z) < .9 and r.random() < .8:
                continue
            k = r.random()
            if k < .55:                                            # on the ledge of the footing
                loc = (sg * z, Y0 + .004, float(r.uniform(.0, .07)))
            elif k < .85:                                          # in the bed joints of the two lowest courses
                loc = (sg * z, Y0 + CH * int(r.integers(1, 3)) + float(r.normal(0, .008)), float(r.uniform(-.02, .004)))
            else:                                                  # where footing and ground meet
                loc = (sg * z, .012, .085 + float(r.uniform(0, .05)))
            at.append(F.w([loc])[0])
    at = np.array(at)
    n = len(at)
    sz = np.clip(r.lognormal(math.log(.042), .5, n), .018, .10)
    for k, m in enumerate(lumps):
        q = np.arange(n) % 2 == k
        nq = int(q.sum())
        S.scatter(m, "cw_mossy", at[q], np.c_[np.zeros(nq), r.uniform(0, 360, nq), np.zeros(nq)], np.c_[sz[q] * r.uniform(1, 1.9, nq), sz[q] * .62, sz[q] * r.uniform(1, 1.9, nq)], _shade(r, nq, .6, 1.2, .10), shadow=False)
    _cracks(S)
    for F, u, y in ((Fi, -3.4, 1.22), (Fi, 3.05, 1.22), (Fi, 7.3, 1.22), (Fi, -8.2, 1.22), (Fo, 2.6, 1.22), (Fo, -4.1, 1.22)):
        _ringbolt(S, F, u, y)
    T3 = [_tuft(np.random.default_rng(3200 + k), 6) for k in range(2)]
    P_ = np.vstack([_sow(r, 150, XO + .1, XO + .55, -40, 40, lambda x, z: abs(z) > .85), _sow(r, 70, XO + .1, XO + .7, -9, 9, lambda x, z: abs(z) > .85)])
    n = len(P_)
    h = np.clip(r.lognormal(math.log(.2), .4, n), .09, .5)
    for k, m in enumerate(T3):
        q = np.arange(n) % 2 == k
        nq = int(q.sum())
        S.scatter(m, ("cw_weed", "cw_straw")[k], _on(P_[q]), np.c_[np.zeros(nq), r.uniform(0, 360, nq), np.zeros(nq)], np.c_[h[q], h[q], h[q]], _shade(r, nq, .8, 1.15, .05), shadow=False)


def wall(S):
    mats(S)
    CRACK_PATHS.clear()
    r = np.random.default_rng(305)
    _curtain(S, r)
    _dress(S, r)
    _opening(S)
    _loose(S, r)
    _chips(S)
    for zc in TOWERS:
        _tower(S, zc, np.random.default_rng(int(zc) + 400))
    for zc in (Z0, Z1):
        _tower(S, zc, np.random.default_rng(int(zc) + 500), far=True)
    _cart(S)
    S.spot("hole_in", (XI - .9, 0, 0))
    S.spot("hole_out", (XO + 1.0, 0, 0))


# ------------------------------------------------------------------------------------------------ ground, sea, far land
def _near_ground(S):
    """the cleared ground outside, with the ditch.  Beyond the ditch it is laid in small uneven patches of six tones, so that it never looks like one sheet"""
    xs = np.array([1.7, 3, 4.4, 5.2, 5.6, 6.0, 6.4, 6.8, 7.8, 8.8, 9.2, 9.6, 10.0, 10.4, 11.5], float)
    zs = np.linspace(-78, 84, 82)
    acc = _Acc()
    for i in range(len(xs) - 1):
        for j in range(len(zs) - 1):
            q = [(xs[i], land(xs[i], zs[j]), zs[j]), (xs[i], land(xs[i], zs[j + 1]), zs[j + 1]), (xs[i + 1], land(xs[i + 1], zs[j + 1]), zs[j + 1]), (xs[i + 1], land(xs[i + 1], zs[j]), zs[j])]
            xc, zc = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            mat = "cw_ditch" if land(xc, zc) < -.2 else "cw_fill" if (DITCH[0] <= xc <= DITCH[1] and abs(zc) < DITCH[3] + 1.5) else "cw_e1"
            acc.quad(mat, *q)
    r = np.random.default_rng(88)
    nx, nz = 72, 64
    X, Z = np.meshgrid(np.linspace(11.5, 200, nx + 1), np.linspace(-78, 84, nz + 1), indexing="ij")
    jx, jz = r.uniform(-.38, .38, X.shape) * (188.5 / nx), r.uniform(-.38, .38, X.shape) * (162 / nz)
    jx[[0, -1]], jz[[0, -1]], jx[:, [0, -1]], jz[:, [0, -1]] = 0, 0, 0, 0
    X, Z = X + jx, Z + jz
    f = cv2.resize(T.noise(64, 5, 91, 3), (nz, nx), interpolation=cv2.INTER_CUBIC)
    lev = np.clip((f * 6.4 - .2 + r.normal(0, .5, f.shape)).astype(int), 0, 5)
    for i in range(nx):
        for j in range(nz):
            acc.quad(EARTH[lev[i, j]][0], (X[i, j], 0, Z[i, j]), (X[i, j + 1], 0, Z[i, j + 1]), (X[i + 1, j + 1], 0, Z[i + 1, j + 1]), (X[i + 1, j], 0, Z[i + 1, j]))
    for mat in acc.v:
        m = acc.mesh(mat)
        m.uv = m.v[:, [0, 2]]
        S.add(m, mat)


def _hills(S, mat, seed, r0, r1, h, arc, y=-2.0, sharp=.8, n=110, rows=8):
    """one row of far hills (as outdoors.hills, with fewer triangles)"""
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6, 8)
    a = np.radians(np.linspace(*arc, n))
    f = lambda q, t: .5 + .5 * sum(np.sin(q * k * 2.1 + p + t * .9) / k ** sharp for k, p in zip((1, 2, 4, 7, 12), ph)) / 2.2
    u = np.linspace(0, 1, n)
    end = np.clip(np.minimum(u, 1 - u) / .10, 0, 1)
    end = end * end * (3 - 2 * end)                                # the row sinks to nothing at both its ends: no cut-off cliff
    G = []
    for t in np.linspace(0, 1, rows):
        R = r0 + (r1 - r0) * t
        G.append(np.stack([np.sin(a) * R, y + h * end * math.sin(math.pi * .5 * min(1, t * 1.25)) * (.25 + .75 * np.clip(f(a, t), 0, 1.2)), -np.cos(a) * R], 1))
    m = sheet(np.array(G)).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, mat, shadow=False)


def base(S):
    """camera room, look, sky, shared materials, the ground on both sides of the wall, sea, hills"""
    O._base(S, (LOOK, LOOK_OUT), [-70, 215, .25, 70, -100, 100])
    for k in (LOOK, LOOK_OUT):
        S.mat("sky_" + k, "#ffffff", T.get(S.texdir, "cw_sky", sky_paint), 1.0, kind="sky")
    mats(S)
    S.land = land
    y = -.02                                                      # the plain ground lies 2 cm low: the town's paving goes on top of it
    for x0, x1, z0, z1, mat in ((-430, 1.7, -430, 92, "cw_earth"), (1.7, 430, -430, -78, "cw_fields"), (200, 430, -78, 92, "cw_fields"), (1.7, 200, 84, 92, "cw_earth")):
        m = ground(x1 - x0, z1 - z0, 1, y=y).move(((x0 + x1) / 2, 0, (z0 + z1) / 2))
        m.uv = m.v[:, [0, 2]]
        S.add(m, mat, shadow=False)
    _near_ground(S)
    xs = np.linspace(-430, 430, 90)                               # the beach on the +z side
    wob = 2.2 * np.sin(xs * .031) + 1.3 * np.sin(xs * .083 + 1)
    rows = [np.stack([xs, np.full_like(xs, yy), zz + wob * k], 1) for zz, yy, k in ((91.5, -.015, 0), (93.5, -.10, .6), (97, -.42, 1), (106, -1.3, 1))]
    m = sheet(np.array(rows))
    m.uv = m.v[:, [0, 2]]
    S.add(m.outward((0, -999, 100)), "cw_sand", shadow=False)
    S.add(ground(900, 360, 1, y=-.40), "cw_sea", (0, 0, 88 + 180), shadow=False)
    S.mat("cw_hill_a", "#ffffff", T.get(S.texdir, "cw_hilltex", T.blotch, "#b08f5c", "#8a7448", "#cdb07a", 1024, 5, 483, 0), 90.0, 1)
    S.mat("cw_hill_b", "#9a8a72", rough=1)
    S.mat("cw_hill_c", "#8ea2c2", rough=1)
    S.mat("cw_hill_d", "#a9bfd8", rough=1)
    _hills(S, "cw_hill_a", 5, 215, 275, 34, (-150, 118))
    _hills(S, "cw_hill_b", 8, 268, 335, 62, (-150, 118), sharp=.7)
    _hills(S, "cw_hill_c", 3, 328, 398, 96, (-150, 120), sharp=.65)
    _hills(S, "cw_hill_d", 11, 330, 400, 30, (150, 215), sharp=.7, n=50)                        # the coast across the sea


def _sow(r, n, x0, x1, z0, z1, ok=None, clump=0, spread=1.6, cen=None):
    """n random spots in a rectangle, many of them in loose drifts; ok(x, z) -> False keeps a spot empty"""
    cen = cen or [(float(r.uniform(x0, x1)), float(r.uniform(z0, z1))) for _ in range(clump)]
    out, tries = [], 0
    while len(out) < n and tries < n * 12:
        tries += 1
        if cen and r.random() < .62:
            c = cen[int(r.integers(len(cen)))]
            x, z = c[0] + float(r.normal(0, spread)), c[1] + float(r.normal(0, spread))
        else:
            x, z = float(r.uniform(x0, x1)), float(r.uniform(z0, z1))
        if x0 <= x <= x1 and z0 <= z <= z1 and (ok is None or ok(x, z)):
            out.append((x, z))
    return np.array(out, float).reshape(-1, 2)


def _on(p, dy=0.0):
    """(x, z) spots -> (x, ground height + dy, z)"""
    p = np.asarray(p, float).reshape(-1, 2)
    return np.stack([p[:, 0], np.array([land(x, z) for x, z in p]) + dy, p[:, 1]], 1)


def _shade(r, n, lo=.78, hi=1.18, hue=.05):
    return r.uniform(lo, hi, (n, 1)) * (1 + r.uniform(-hue, hue, (n, 3)))


def _tuft(r, blades=7, h=1.0):
    """a clump of dry grass about 1 high: thin bent blades, their roots at uv v = 0"""
    V, I, UV = [], [], []
    for _ in range(blades):
        a, L_, w = r.uniform(0, 6.28), h * r.uniform(.5, 1.2), h * r.uniform(.05, .085)
        b = np.array([r.normal(0, h * .10), 0, r.normal(0, h * .10)])
        d = np.array([math.cos(a), 0, math.sin(a)])
        e = np.array([-d[2], 0, d[0]]) * w
        ben = r.uniform(.25, .7)
        mid, tip = b + d * L_ * .16 * ben + [0, L_ * .55, 0], b + d * L_ * .62 * ben + [0, L_, 0]
        o = len(V)
        V += [b - e, b + e, mid + e * .75, mid - e * .75, tip]
        UV += [(0, 0), (.1, 0), (.1, .55), (0, .55), (.05, 1)]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 3, o + 2, o + 4]]
    return Mesh(V, I, np.tile([.15, .97, .15], (len(V), 1)), UV)


def clear(x, z, big=True):
    """True where nothing (big) may lie: the tower's way, the standing places at the hole"""
    if x > XO and abs(z) < (10.6 if big else 0):
        return True
    if XO < x < 6.5 and abs(z) < 2.6:
        return True
    return False


def _road(S):
    """the beaten road from the hole to the camp: paler packed earth with soft ragged edges and two cart ruts"""
    xs = np.r_[np.linspace(XO + .04, 40, 70), np.linspace(41.5, 132, 46)]
    half = 2.3 + .22 * np.sin(xs * .35) + .12 * np.sin(xs * .93 + 1)
    y = .012 + np.clip((xs - 30) / 60, 0, 1) * .02
    row = lambda o, dy=0.0: np.stack([xs, y + dy, o], 1)
    m = sheet(np.array([row(-half), row(half)]))
    m.uv = m.v[:, [0, 2]]
    S.add(m.outward((0, -999, 0)), "cw_road", shadow=False)
    for sg in (-1, 1):
        wob = .30 + .16 * np.sin(xs * 1.3 + sg) + .10 * np.sin(xs * 3.1)
        m = sheet(np.array([row(sg * half, -.002), row(sg * (half + wob), -.009)]))
        m.uv = m.v[:, [0, 2]]
        S.add(m.outward((0, -999, 0)), "cw_road_f", shadow=False)
    for zc, ph in ((-.74, 0.0), (.70, 1.7)):                     # ruts: a groove with a soft pushed-up edge
        c = zc + .05 * np.sin(xs * .31 + ph) + .02 * np.sin(xs * 1.7 + ph)
        wob = 1 + .18 * np.sin(xs * 2.3 + ph) + .10 * np.sin(xs * 5.7)
        fade = np.clip((xs - 5.5) / 5, 0, 1)
        rw = lambda o, dy: np.stack([xs, y + dy * fade - .004 * (1 - fade), c + o * wob], 1)
        m = sheet(np.array([rw(-.19, -.004), rw(-.12, .016), rw(-.075, .008), rw(.075, .008), rw(.12, .016), rw(.19, -.004)]))
        m.uv = m.v[:, [0, 2]]
        S.add(m.outward((0, -999, 0)), "cw_road", shadow=False)
        S.add(sheet(np.array([rw(-.068, .0105), rw(.068, .0105)])).outward((0, -999, 0)), "cw_rut", shadow=False)
        S.add(sheet(np.array([rw(.038, .0125), rw(.072, .0135)])).outward((0, -999, 0)), "cw_rut_d", shadow=False)


def _stones(S, r):
    """loose stones, pebbles and chips: thick at the wall's foot, along the ditch and in drifts over the cleared ground"""
    kinds = [_stone(np.random.default_rng(2100 + k), 9, f, .28) for k, f in enumerate((.6, .8, .45))]
    peb = [_stone(np.random.default_rng(2200 + k), 6, f, .2) for k, f in enumerate((.55, .8))]
    okb = lambda x, z: not clear(x, z)
    oks = lambda x, z: not (XO < x < 4.2 and abs(z) < 1.0)
    P_ = np.vstack([_sow(r, 90, 2.3, 60, -45, 45, okb, 14, 2.2), _sow(r, 120, 12, 128, -62, 62, okb, 22, 3.5), _sow(r, 60, 16, 70, -48, 30, okb, 10, 2.5), _sow(r, 40, 60, 128, -60, 60, okb, 8, 3), _sow(r, 44, 4.6, 11, -70, 70, lambda x, z: abs(z) > 13.5, 0)])
    sz = np.clip(r.lognormal(math.log(.19), .42, len(P_)), .10, .5)
    Q_ = np.vstack([_sow(r, 420, 2.3, 70, -45, 45, oks, 46, 1.5), _sow(r, 110, 2.25, 3.4, -32, 32, oks, 0), _sow(r, 70, 2.26, 3.3, -10, 10, oks, 0), _sow(r, 90, 70, 128, -50, 50, None, 12, 3)])
    sq = np.clip(r.lognormal(math.log(.065), .40, len(Q_)), .03, .14)
    for k, m in enumerate(kinds):
        for pts, s_ in ((P_[k::3], sz[k::3]), (Q_[k::3], sq[k::3])):
            n = len(pts)
            S.scatter(m, "cw_stone", _on(pts, 0) + np.c_[np.zeros(n), s_ * .22, np.zeros(n)], np.c_[r.uniform(-12, 12, n), r.uniform(0, 360, n), r.uniform(-12, 12, n)],
                      np.c_[s_ * r.uniform(.9, 1.4, n), s_ * r.uniform(.55, .85, n), s_], _shade(r, n, .58, 1.12, .07), shadow=True)
    # before the hole: lumps of the wall's own stone, fallen from above over the years; none where people stand (hole_out)
    F_ = _sow(r, 34, 2.32, 6.0, -3.6, 3.6, lambda x, z: (x - 3.2) ** 2 + z * z > .55 ** 2 and not (x < 2.9 and abs(z) < .95), 6, .6)
    n = len(F_)
    sf = np.clip(r.lognormal(math.log(.075), .4, n), .04, .15)
    lump = _stone(np.random.default_rng(2150), 14, .75, .22)
    S.scatter(lump, "cw_chip", _on(F_, 0) + np.c_[np.zeros(n), sf * .3, np.zeros(n)], np.c_[r.uniform(-15, 15, n), r.uniform(0, 360, n), r.uniform(-15, 15, n)], np.c_[sf * r.uniform(1, 1.4, n), sf * r.uniform(.6, .85, n), sf], _shade(r, n, .7, 1.05, .05), shadow=True)
    R_ = np.vstack([_sow(r, 700, 2.3, 58, -40, 40, None, 60, 1.2), _sow(r, 160, 2.25, 4.0, -24, 24, None, 0), _sow(r, 120, 2.25, 5.5, -3, 3, None, 9, .5)])
    sr = r.uniform(.018, .045, len(R_))
    for k, m in enumerate(peb):
        pts, s_ = R_[k::2], sr[k::2]
        n = len(pts)
        S.scatter(m, "cw_stone", _on(pts, 0) + np.c_[np.zeros(n), s_ * .3, np.zeros(n)], np.c_[np.zeros(n), r.uniform(0, 360, n), np.zeros(n)], np.c_[s_ * 1.3, s_ * .6, s_], _shade(r, n, .75, 1.25, .08), shadow=False)


def _grass(S, r):
    """dry grass by the hundred: bleached straw clumps, taller seed stalks, a few grey-green thorn tufts"""
    T3 = [_tuft(np.random.default_rng(2300 + k), b) for k, b in enumerate((7, 9, 6))]
    edge = [(float(x), float(s * (2.9 + r.uniform(0, 1.2)))) for x in np.arange(3, 128, 2.2) for s in (-1, 1)]
    lips = [(float(x), float(z)) for z in np.arange(-76, 77, 3.0) if abs(z) > 14 for x in (4.9, 10.8)]
    A_ = np.vstack([_sow(r, 760, 2.3, 72, -46, 46, None, 0, 1.2, cen=edge[:64] + lips), _sow(r, 520, 2.3, 72, -46, 46, None, 70, 1.5),
                    _sow(r, 200, 72, 128, -62, 62, None, 0, 1.6, cen=edge[64:]), _sow(r, 130, 2.28, 3.0, -40, 40), _sow(r, 110, 6.6, 9.0, -76, 76, lambda x, z: abs(z) > 17)])
    A_ = A_[[not (XO < x < 6.0 and abs(z) < 1.6) for x, z in A_]]
    n = len(A_)
    h = np.clip(r.lognormal(math.log(.25), .42, n), .11, .75)
    col = _shade(r, n, .78, 1.15, .04)
    k3 = r.integers(0, 3, n)
    for k, m in enumerate(T3):
        q = k3 == k
        nq = int(q.sum())
        S.scatter(m, "cw_straw" if k < 2 else "cw_thorn", _on(A_[q]), np.c_[np.zeros(nq), r.uniform(0, 360, nq), np.zeros(nq)], np.c_[h[q] * r.uniform(1.2, 2.0, nq), h[q], h[q] * r.uniform(1.2, 2.0, nq)], col[q], shadow=False)


def _stump(r, R=.32, h=.45):
    """an old tree stump with spreading roots and a slanting axe cut: (bark, cut top)"""
    seg = 14
    th = np.linspace(0, 2 * math.pi, seg + 1)
    k, ph = int(r.integers(4, 7)), float(r.uniform(0, 6.28))
    G = []
    for y in (-.05, .05, .13, .26, h):
        fl = 1 + .9 * math.exp(-max(y, 0) / .09) * (.25 + .75 * np.abs(np.cos(k * th / 2 + ph)) ** 3)
        rr = R * fl * (1 + .05 * np.sin(3 * th + y * 9))
        G.append(np.stack([np.cos(th) * rr, np.full_like(th, y) + (y == h) * .10 * np.cos(th + ph), -np.sin(th) * rr], 1))
    side = sheet(np.array(G))
    side.uv = np.stack([np.tile(th * R, 5), np.repeat([0, .1, .18, .31, h + .05], seg + 1)], 1)
    ring = G[-1][:-1]
    V = np.vstack([[ring.mean(0) + [0, .015, 0]], ring])
    top = Mesh(V, [[0, 1 + j, 1 + (j + 1) % seg] for j in range(seg)])
    return side, top


def _stumps(S, r):
    spots = [(15, -19, .34), (22, 16, .30), (31, -27, .40), (27, -13.5, .26), (44, 19, .36), (38, 31, .30), (52, -17, .33), (18, 34, .28), (58, 27, .38), (13.5, 14.5, .25), (70, -24, .36), (84, 18, .32), (9.5, -31, .0), (47, -36, .3), (99, -15, .34), (33, 13, .24)]
    for k, (x, z, R) in enumerate(spots):
        if not R:
            continue
        q = np.random.default_rng(2400 + k)
        side, top = _stump(q, R, float(q.uniform(.3, .6)))
        yaw = float(q.uniform(0, 360))
        S.add(side, "bark", (x, land(x, z), z), (0, yaw, 0))
        S.add(top, "cw_cutwood", (x, land(x, z), z), (0, yaw, 0))
        if k % 3 == 0:                                            # the trunk was dragged off; a cut length of it still lies here
            a = float(q.uniform(0, 6.28))
            S.add(cyl(R * .7, 1.6, R * .62, 10).move((0, -.8, 0)), "bark", (x + math.cos(a) * 1.7, R * .66, z + math.sin(a) * 1.7), (float(q.uniform(0, 360)), 0, 90))
        ch = [((x + float(q.normal(0, .7)), .012, z + float(q.normal(0, .7))), (float(q.uniform(-8, 8)), float(q.uniform(0, 360)), 0), float(q.uniform(.6, 1.5))) for _ in range(9)]
        S.add(many(box(.10, .018, .045, 0), ch), "cw_cutwood", shadow=False)


def _stakes(S, r):
    """two rows of sharpened stakes along the outer lip of the ditch, leaning towards the enemy; none where the ditch was filled in"""
    m = lathe([(.058, -.25), (.052, 1.25), (.001, 1.62)], 6)
    pts, rot = [], []
    for row, x0 in enumerate((11.3, 12.25)):
        for z in np.arange(-69 + row * .45, 69.1, .9):
            if abs(z) < 14.2 or (abs(z) > 42 and int(z / .9) % 2):
                continue
            pts.append((x0 + float(r.normal(0, .10)), 0.0, float(z + r.normal(0, .12))))
            rot.append((float(r.normal(0, 7)), 0, -42 + float(r.normal(0, 6))))
    n = len(pts)
    S.scatter(m, "cw_stake", np.array(pts), np.array(rot), np.c_[np.ones(n), r.uniform(.85, 1.15, n), np.ones(n)], _shade(r, n, .7, 1.15, .05))
    # fascines: the bundles of brushwood the besiegers threw into the ditch, still showing at the edges of their filling
    f = cyl(.24, 1.9, .22, 9).move((0, -.95, 0))
    sp = []
    for sg in (-1, 1):
        for k in range(9):
            x, z = 5.6 + k * .55 + float(r.normal(0, .1)), sg * (13.3 + float(r.uniform(0, 1.6)))
            sp.append(((x, land(x, z) + .16, z), (float(r.uniform(0, 360)), float(r.uniform(-12, 12)), 90), float(r.uniform(.8, 1.1))))
    S.add(many(f, sp), "cw_brush")
    S.add(many(lathe([(.25, -.03), (.25, .03)], 9), [((p[0][0], p[0][1], p[0][2]), p[1], p[2]) for p in sp]), "cw_rope", shadow=False)


def _bushes(S, r):
    for k, (x, z, R) in enumerate(((16, -12.2, .5), (24, 12.5, .7), (36, -15, .6), (8.2, 20, .55), (41, 24, .8), (29, -33, .9), (55, -12.5, .6), (63, 15, .75), (20, -40, .9), (12, 41, .8), (75, -30, 1.0), (49, 40, .9), (90, 22, .8), (3.3, -17, .4), (3.1, 12.4, .35), (7.6, -47, .6))):
        y = land(x, z)
        L.spray(S, (x, y + R * .55, z), R, 22, R * .5, 2500 + k, ("cw_bush_d", "cw_bush", "cw_bush_l"), .62)
        S.add(tube([(x, y - .05, z), (x + R * .15, y + R * .4, z + R * .1), (x + R * .4, y + R * .8, z - R * .2)], .025, 4), "cw_brush")
        S.add(tube([(x, y - .05, z), (x - R * .2, y + R * .45, z - R * .15), (x - R * .5, y + R * .75, z + R * .25)], .02, 4), "cw_brush")


def _arrows(S, r):
    """spent arrows: standing in the ground before the wall, a few stuck in its joints"""
    sh = cyl(.007, .72, seg=4)
    fl = Mesh([(0, .56, 0), (.035, .60, 0), (.035, .72, 0), (0, .70, 0)], [[0, 1, 2], [0, 2, 3]])
    fl = fl + fl.move((0, 0, 0), (0, 120, 0)) + fl.move((0, 0, 0), (0, 240, 0))
    P_ = _sow(r, 34, 2.8, 30, -22, 22, lambda x, z: not (XO < x < 6.5 and abs(z) < 2.6), 5, 2.5)
    n = len(P_)
    at, rot = _on(P_, -.10), np.c_[r.normal(0, 9, n), r.uniform(0, 360, n), 24 + r.normal(0, 12, n)]
    for z, y in ((-3.3, 2.38), (1.9, 3.61), (4.7, 1.47), (-6.1, 4.2), (6.4, 5.4), (-1.6, 5.42)):
        at = np.vstack([at, [(XO - .07, y, z)]])
        rot = np.vstack([rot, [(float(r.normal(0, 8)), 0, -62 + float(r.normal(0, 6)))]])
    S.scatter(sh, "cw_stake", at, rot, 1.0, None, shadow=False)
    S.scatter(fl, "cw_fletch", at, rot, 1.0, None, shadow=False)


def _tent_mesh(L_=4.2, w=3.2, h=2.5):
    """a ridge tent, ridge along x: (cloth, trim band along the foot, dark door at the -x end)"""
    k = .16
    A, B, C = np.array((-L_ / 2, 0, -w / 2)), np.array((-L_ / 2, 0, w / 2)), np.array((-L_ / 2, h, 0))
    D, E, F_ = A + (L_, 0, 0), B + (L_, 0, 0), C + (L_, 0, 0)
    mix = lambda p, q, t: p + (q - p) * t
    quad = lambda a, b, c, d: [a, b, c, a, c, d]
    cloth = quad(mix(B, C, k), mix(E, F_, k), F_, C) + quad(mix(D, F_, k), mix(A, C, k), C, F_) + [A, B, C, E, D, F_]
    trim = quad(B, E, mix(E, F_, k), mix(B, C, k)) + quad(D, A, mix(A, C, k), mix(D, F_, k))
    x = -L_ / 2 - .14
    door = quad((x, 0, -w * .13), (x, 0, w * .13), (x, h * .62, w * .03), (x, h * .62, -w * .03)) + quad((x, 0, w * .13), (-L_ / 2, 0, w * .2), (-L_ / 2, h * .66, w * .04), (x, h * .62, w * .03)) + quad((-L_ / 2, 0, -w * .2), (x, 0, -w * .13), (x, h * .62, -w * .03), (-L_ / 2, h * .66, -w * .04))
    mk = lambda v: Mesh(np.array(v, float), np.arange(len(v)))
    return mk(cloth), mk(trim), mk(door)


def _camp(S, r):
    """the king's camp from x = 130: palisade with a gate, rows of wine-red and purple tents, the king's pavilion, banners, stone throwers, smoke"""
    # palisade
    log = lathe([(.17, -.1), (.16, 2.5), (.01, 2.95)], 5)
    zs = np.array([z for z in np.arange(-64, 64.1, .42) if abs(z) > 11.2])           # the gap is as wide as the tower's way, and nothing spans it: the tower is 40 m high
    n = len(zs)
    S.scatter(log, "cw_stake", np.c_[130 + r.normal(0, .05, n), np.zeros(n), zs], np.c_[r.normal(0, 2.5, n), r.uniform(0, 360, n), r.normal(0, 2.5, n)], np.c_[np.ones(n), r.uniform(.86, 1.14, n), np.ones(n)], _shade(r, n, .62, 1.1, .05))
    for sg in (-1, 1):
        S.add(box(.14, .2, 52.8, 0), "cw_timber_d", (129.8, 1.7, sg * 37.6))
        S.add(box(.5, 6.4, .5, .03), "cw_timber_d", (130, 0, sg * 11.0))
        S.add(sphere(.3, 8, 5), "cw_gold", (130, 6.6, sg * 11.0))
        for k in range(3):                                        # watch platforms behind the palisade
            z = sg * (18 + k * 19)
            S.add(box(2.4, .14, 2.4, 0), "cw_timber", (132, 3.4, z))
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                S.add(box(.16, 3.4, .16, 0), "cw_timber_d", (132 + a * 1.1, 0, z + b * 1.1))
            S.add(box(.1, .9, 2.4, 0), "cw_timber", (130.9, 3.5, z))
    # tents in rows
    tm = [_tent_mesh(4.2, 3.2, 2.5), _tent_mesh(5.0, 3.6, 2.9)]
    spots = []
    for i, x in enumerate((137, 145.5, 154, 162.5, 171, 179.5, 188)):
        for z in np.arange(-58, 58.1, 7.2):
            if abs(z + (i % 2) * 3.4) < 12.5 or (145 < x < 160 and -28 < z < -9):
                continue
            spots.append((x + float(r.normal(0, .5)), float(z + (i % 2) * 3.4 + r.normal(0, .5)), float(r.normal(0, 7))))
    spots = np.array(spots)
    kind = r.integers(0, 4, len(spots))
    for k in range(4):
        q = kind == k
        nq = int(q.sum())
        cl, tr, dr = tm[k % 2]
        at, rot = np.c_[spots[q, 0], np.zeros(nq), spots[q, 1]], np.c_[np.zeros(nq), spots[q, 2], np.zeros(nq)]
        sc = r.uniform(.85, 1.15, nq)
        S.scatter(cl, ("cw_tent_r", "cw_tent_p", "cw_tent_r", "cw_tent_c")[k], at, rot, sc, _shade(r, nq, .85, 1.12, .03))
        S.scatter(tr, ("cw_gold", "cw_gold", "cw_tent_p", "cw_tent_r")[k], at, rot, sc, None)
        S.scatter(dr, "cw_dark", at, rot, sc, None, shadow=False)
    # round pavilions of the officers and the king's great tent
    for k, (x, z, R, h, a, b) in enumerate(((152, -18, 4.6, 7.2, "cw_tent_p", "cw_gold"), (141, 15.5, 2.4, 4.2, "cw_tent_r", "cw_gold"), (160, 17, 2.6, 4.4, "cw_tent_p", "cw_tent_c"), (141, -30, 2.2, 3.9, "cw_tent_c", "cw_gold"), (166, -36, 2.5, 4.3, "cw_tent_r", "cw_tent_p"), (174, 40, 2.4, 4.1, "cw_tent_p", "cw_gold"))):
        S.add(lathe([(R, 0), (R, h * .36)], 12, False), a, (x, 0, z))
        S.add(lathe([(R * 1.07, h * .30), (R * 1.07, h * .38)], 12, False), b, (x, 0, z))
        S.add(lathe([(R * 1.07, h * .38), (R * .5, h * .74), (.12, h)], 12, False), a if k else "cw_tent_p", (x, 0, z))
        S.add(cyl(.05, h * .22, seg=5), "cw_timber_d", (x, h, z))
        S.add(sphere(.2 + R * .03, 8, 6), "cw_gold", (x, h * 1.22, z))
        S.add(box(.14, h * .30, R * .5, 0), "cw_dark", (x - R - .02, 0, z))
    # banners on tall poles: along the palisade, at the gate, round the king's tent
    ban = []
    for z in (-58, -44, -30, -18, -11.8, 11.8, 18, 30, 44, 58):
        ban.append((130.4, z, 8.5 if abs(z) > 12 else 10.5))
    ban += [(146.5, -13, 9.5), (146.5, -23, 9.5), (158, -12.5, 8), (170, 13, 8), (150, 30, 8), (183, -20, 8)]
    for k, (x, z, h) in enumerate(ban):
        S.add(cyl(.07, h, .045, 6), "cw_timber_d", (x, 0, z))
        S.add(box(.06, .06, 1.3, 0), "cw_timber_d", (x, h - .5, z))
        S.add(sphere(.13, 6, 5), "cw_gold", (x, h + .05, z))
        G = np.array([[(x - .04 + .10 * math.sin(i * 1.7 + j * 2.1 + k), h - .5 - 3.2 * i / 5, z - .55 + 1.1 * j / 2) for j in range(3)] for i in range(6)])
        m = sheet(G)
        m.uv = np.array([(j / 2, i / 5) for i in range(6) for j in range(3)], float)
        S.add(m, ("cw_ban_r", "cw_ban_p")[k % 2], shadow=False)
    # stone throwers in front of the palisade
    for k, (x, z, yaw) in enumerate(((121, -22, 6), (122.5, 27, -8), (118, -43, 10), (119.5, 47, -12))):
        _thrower(S, (x, 0, z), yaw, r)
    # smoke of the cooking fires: thin columns bent by the sea wind
    for k, (x, z) in enumerate(((143, -40), (158, 33), (176, -8), (186, 22))):
        t, puffs = 0.0, []
        while t < 1:
            rad = (.75 + 3.3 * t ** 1.1) * (1 + .16 * math.sin(t * 23 + k * 2))
            puffs.append(((x + 13 * t ** 2 + float(r.normal(0, rad * .22)), .5 + 34 * t, z - 8 * t ** 2 + float(r.normal(0, rad * .22))), (0, float(r.uniform(0, 360)), 0), (rad, rad * .9, rad)))
            t += rad * .8 / 34
        S.add(many(sphere(1, 6, 4), puffs), "cw_smoke", shadow=False)
        S.add(tube([(x, .0, z), (x + .1, .9, z)], [.7, .3], 6), "cw_dark", shadow=False)


def _thrower(S, at, yaw, r):
    """a stone thrower (a great crossbow on a stand): spring frame with two rope bundles, two arms, a long slider, a windlass, a heap of round stones"""
    A_ = L.frame(S, at, yaw)
    b = lambda w, h, d, mat, p, rot=(0, 0, 0): A_(box(w, h, d, 0), mat, p, rot)
    for sz in (-1, 1):
        b(4.6, .22, .22, "cw_timber_d", (.4, 0, sz * .9))                      # ground beams
        b(.2, 2.6, .2, "cw_timber", (-1.2, 0, sz * .9), (0, 0, -8))            # front legs
        b(.18, 1.5, .18, "cw_timber", (1.6, 0, sz * .9), (0, 0, 14))           # back legs
        b(.2, 1.9, .2, "cw_timber_d", (-1.55, 1.95, sz * 1.25))                # spring frame uprights
        b(.2, 1.9, .2, "cw_timber_d", (-1.55, 1.95, sz * .45))
        A_(cyl(.17, 1.75, seg=7), "cw_rope", (-1.55, 2.02, sz * .85))          # the twisted rope bundle
        b(1.9, .12, .12, "cw_tnew", (-2.2, 2.85, sz * 1.55), (0, sz * 62, 0))    # the arm
    b(.26, .2, 3.2, "cw_timber_d", (-1.55, 1.9, 0))
    b(.26, .2, 3.2, "cw_timber_d", (-1.55, 3.82, 0))
    b(5.2, .2, .34, "cw_tnew", (.5, 2.2, 0), (0, 0, -18))                      # the slider, rising towards the wall
    b(.3, .3, 2.0, "cw_timber", (2.6, 1.2, 0))                                 # windlass
    A_(cyl(.14, 1.9, seg=7).move((0, -.95, 0)), "cw_timber_d", (2.75, 1.65, 0), (90, 0, 0))
    q = [((3.6 + float(r.normal(0, .5)), .16 + .3 * (k % 4 == 0), 1.9 + float(r.normal(0, .45))), (0, 0, 0), float(r.uniform(.8, 1.1))) for k in range(14)]
    A_(many(sphere(.2, 6, 4), q), "cw_stone_a")


def _ship(S, at, yaw, r, L_=24.0, B=4.4, band="cw_tent_r"):
    """a war galley drawn up on the beach, stern to the land (its -x end): dark pitched hull, a coloured top strake, curled stern, ram, mast lowered, props"""
    A_ = L.frame(S, at, yaw)
    ts = np.linspace(0, 1, 13)
    rows = []
    for t in ts:
        b = B / 2 * math.sin(math.pi * min(1, max(0, t * .94 + .03))) ** .55
        keel = .15 + 2.2 * max(0, .12 - t) / .12 * .9 + 1.0 * max(0, t - .9) / .1 * .2
        sheer = 2.5 + 2.4 * max(0, .16 - t) / .16 + .5 * max(0, t - .8) / .2
        row = []
        for u in np.linspace(-1, 1, 9):
            a = abs(u)
            row.append(((t - .5) * L_, keel + (sheer - keel) * (1 - math.cos(a * math.pi / 2)) ** .8, math.copysign(b * math.sin(a * math.pi / 2) ** .7, u)))
        rows.append(row)
    G = np.array(rows)
    A_(sheet(G[:, 1:8]).outward((0, 9, 0)), "cw_pitch")
    for c0, c1 in ((0, 1), (7, 8)):
        A_(sheet(G[:, c0:c1 + 1]).outward((0, 9, 0)), band)
    A_(sheet(np.stack([G[:, 0] - [0, .25, 0], G[:, 8] - [0, .25, 0]], 1)).outward((0, -9, 0)), "cw_timber")       # the deck
    A_(tube([(-L_ / 2 + .3, 4.6, 0), (-L_ / 2 - .5, 6.0, 0), (-L_ / 2 - .2, 7.2, 0), (-L_ / 2 + .9, 7.6, 0), (-L_ / 2 + 1.8, 7.0, 0)], [.22, .18, .14, .10, .06], 6), band)      # the curled stern
    A_(tube([(L_ / 2 - .8, 1.1, 0), (L_ / 2 + .9, .75, 0), (L_ / 2 + 2.0, .7, 0)], [.34, .26, .10], 6), "cw_bronze")                                                            # the ram
    A_(tube([(L_ / 2 - .5, 3.0, 0), (L_ / 2 + .3, 4.3, 0), (L_ / 2 - .1, 5.2, 0)], [.2, .15, .08], 6), band)
    A_(cyl(.16, L_ * .62, .11, 7).move((0, -L_ * .31, 0)), "cw_tnew", (-.5, 3.05, .35), (0, 0, 90))                # the mast, lowered on to the deck
    A_(cyl(.09, L_ * .5, .07, 6).move((0, -L_ * .25, 0)), "cw_tnew", (.5, 3.2, -.45), (0, 0, 90))
    for sg in (-1, 1):
        for x in (-6, -1, 4):                                     # props under the bilge
            A_(tube([(x, 0, sg * (B / 2 + 1.5)), (x, 1.7, sg * (B / 2 - .25))], .09, 5), "cw_timber_d")
        A_(many(box(.34, .14, .06, 0), [(((t - .5) * L_, 1.75, sg * (B / 2 * .96)), (0, 0, 0), 1) for t in np.linspace(.22, .8, 14)]), "cw_dark", shadow=False)   # oar ports


def _mantlet(S, at, yaw, r):
    """a siege shield left on the field: a leaning wall of planks under a raw hide, on two small solid wheels, with its prop; arrows stand in it"""
    A_ = L.frame(S, at, yaw)
    for k in range(6):
        A_(box(.07, 2.15 + float(r.uniform(-.08, .08)), .36, .012), ("cw_timber", "cw_timber_d", "cw_tnew")[k % 3], (0, .22, -.95 + .38 * k), (0, 0, 14))
    for y in (.75, 1.75):
        A_(box(.09, .12, 2.4, .012), "cw_timber_d", (.10 - y * .25, y, 0))
    A_(box(.035, 1.25, 2.1, .01), "cw_hide", (-.34, 1.12, 0), (0, 0, 14))
    A_(tube([(.2, 1.9, 0), (1.5, 0, 0)], .05, 6), "cw_timber_d")
    for sz in (-1, 1):
        A_(cyl(.3, .12, seg=12).move((0, -.06, 0)), "cw_timber", (.05, .3, sz * 1.22), (90, 0, 0))
        A_(cyl(.07, .2, seg=6).move((0, -.1, 0)), "cw_timber_d", (.05, .3, sz * 1.22), (90, 0, 0))
    A_(box(.10, .10, 2.6, .01), "cw_timber_d", (.05, .25, 0))


def _works(S, r):
    """what the besiegers left on the cleared ground, outside the tower's way: shields on wheels, a scaling ladder, bundles, stone shot"""
    for x, z, yaw in ((33, -14.2, 8), (47, 15.4, -14), (59, -16.5, 20), (25, 17.5, -30)):
        _mantlet(S, (x, 0, z), yaw, r)
    A_ = L.frame(S, (21, 0, -15.5), 24)                            # a scaling ladder dropped in the retreat
    for sz in (-.3, .3):
        A_(cyl(.045, 7.2, seg=6).move((0, -3.6, 0)), "cw_timber", (0, .06, sz), (0, 0, 90))
    A_(many(cyl(.028, .64, seg=5).move((0, -.32, 0)), [((x, .07, 0), (90, 0, 0), 1) for x in np.arange(-3.3, 3.31, .44)]), "cw_tnew")
    for x, z in ((40, -12.8), (52, 13.2), (16, 12.6)):            # heaps of round stone shot
        q = [((x + float(r.normal(0, .35)), .17 + .26 * (k % 5 == 0), z + float(r.normal(0, .35))), (0, 0, 0), float(r.uniform(.8, 1.1))) for k in range(12)]
        S.add(many(sphere(.19, 7, 5), q), "cw_stone_a")
    pts = np.vstack([_sow(r, 110, 20, 215, -205, -86, None, 12, 9), _sow(r, 40, 205, 330, -120, 90, None, 6, 9)])        # olive groves on the farmland beyond
    n = len(pts)
    sc = r.uniform(1.9, 3.3, n)
    for k in range(2):
        q = np.arange(n) % 2 == k
        nq = int(q.sum())
        S.scatter(_crown(np.random.default_rng(3300 + k)), "cw_olive", np.c_[pts[q, 0], sc[q] * 1.05, pts[q, 1]], np.c_[np.zeros(nq), r.uniform(0, 360, nq), np.zeros(nq)], np.c_[sc[q] * 1.25, sc[q] * .9, sc[q] * 1.25], _shade(r, nq, .72, 1.18, .08), shadow=False)
    S.scatter(cyl(.2, 1.0, seg=5, cap=False), "cw_brush", np.c_[pts[:, 0], np.zeros(n), pts[:, 1]], None, np.c_[np.ones(n), sc * .8, np.ones(n)], None, shadow=False)


def _crown(r, n=9, size=.72):
    """a tree crown of radius 1 made of fans of pointed leaves, for trees that stand far away (one mesh, to be scattered)"""
    V, I, N = [], [], []
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 1] = np.abs(d[:, 1]) * .8 - .12
    for c in d:
        up = np.cross(c, r.normal(0, 1, 3))
        up /= np.linalg.norm(up)
        sd = np.cross(c, up)
        p = c * [1, .75, 1] * r.uniform(.5, .9)
        for a in (-.8, 0, .8):
            v = up * math.cos(a) + sd * math.sin(a)
            w = np.cross(c, v)
            L_ = size * r.uniform(.8, 1.25)
            o = len(V)
            V += [p, p + v * L_ * .5 + c * L_ * .3 + w * L_ * .3, p + v * L_ + c * L_ * .35, p + v * L_ * .5 + c * L_ * .3 - w * L_ * .3]
            I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
            N += [c + [0, .5, 0]] * 4
    N = np.array(N)
    return Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True))


def _stain(S, x, z, R, mat, r, y=.012):
    """a mark on the flat ground with a ragged rim (burnt, or trodden pale): it lies 12 mm up, and never on the road"""
    a = np.linspace(0, 2 * math.pi, 17)[:-1]
    rad = R * r.uniform(.68, 1.15, 16)
    v = [(x, y, z)] + [(x + rad[k] * math.cos(a[k]) * 1.25, y, z + rad[k] * math.sin(a[k])) for k in range(16)]
    S.add(Mesh(v, [[0, 1 + (k + 1) % 16, 1 + k] for k in range(16)]).outward((x, -999, z)), mat, shadow=False)


def _field(S, r):
    """so that the cleared ground is not bare: dry scrub, old fire places, trodden places, the burnt wreck of an engine from an earlier attack"""
    okb = lambda x, z: not clear(x, z) and not (DITCH[0] - 1 < x < DITCH[1] + 2.4)
    P_ = np.vstack([_sow(r, 64, 3.0, 126, -60, 60, okb, 16, 4), _sow(r, 40, 16, 70, -48, 30, okb, 10, 3), _sow(r, 14, 12.8, 60, -14, 14, lambda x, z: abs(z) > 10.8)])
    n = len(P_)
    R = np.clip(r.lognormal(math.log(.36), .35, n), .2, .75)
    for k in range(2):
        q = np.arange(n) % 2 == k
        nq = int(q.sum())
        S.scatter(_crown(np.random.default_rng(3400 + k), 9, .8), "cw_scrub", np.c_[P_[q, 0], R[q] * .42, P_[q, 1]], np.c_[np.zeros(nq), r.uniform(0, 360, nq), np.zeros(nq)],
                  np.c_[R[q] * r.uniform(1, 1.5, nq), R[q] * .8, R[q] * r.uniform(1, 1.5, nq)], _shade(r, nq, .7, 1.15, .07), shadow=True)
    S.scatter(cyl(.03, .5, seg=4, cap=False), "cw_brush", np.c_[P_[:, 0], np.zeros(n), P_[:, 1]], None, np.c_[np.ones(n), R, np.ones(n)], None, shadow=False)
    fires = ((31, -11.6), (45.5, 12.4), (22, 21), (57, -22), (70, 18), (88, -14), (15.5, -24), (102, 13))
    for k, (x, z) in enumerate(fires):                            # old watch fires: a burnt ring, ash, a few charred sticks, stones round it
        _stain(S, x, z, float(r.uniform(.8, 1.3)), "cw_scorch", r)
        S.add(sphere(1, 7, 4), "cw_ash", (x, .0, z), (0, 0, 0), (.42, .07, .38), shadow=False)
        S.add(many(cyl(.03, .7, seg=5).move((0, -.35, 0)), [((x + float(r.normal(0, .14)), .07, z + float(r.normal(0, .14))), (90, float(r.uniform(0, 180)), float(r.uniform(-8, 8))), 1) for _ in range(5)]), "cw_char")
        S.add(many(sphere(.09, 5, 3), [((x + .58 * math.cos(a), .04, z + .52 * math.sin(a)), (0, 0, 0), float(r.uniform(.8, 1.3))) for a in np.arange(0, 6.2, .62)]), "cw_stone_b")
    for x, z, R_ in ((120, 0, 5.5), (112, -5, 3.2), (113, 6, 3.4), (97, -8.4, 2.4), (84, 9, 2.6), (33, -12.6, 1.8), (47, 13.6, 1.8), (59, -14.6, 1.8)):      # trodden pale by many feet
        if abs(z) > 3.4 + R_ * 1.45:                             # never over the road: two flat things at one height would flicker
            _stain(S, x, z, R_, "cw_tramp", r)
    # the wreck: a wheeled shed for a ram, burnt in a sally; only charred posts, fallen beams and one wheel are left
    A_ = L.frame(S, (34, 0, -25), 28)
    _stain(S, 34, -25, 3.6, "cw_scorch", r)
    for k, (px, pz, h, lean) in enumerate(((-1.6, -1.0, 1.9, 8), (1.6, -1.0, 1.3, -14), (-1.6, 1.0, 1.0, 20), (1.6, 1.0, 2.2, -5))):
        A_(box(.2, h, .2, .02), "cw_char", (px, -.05, pz), (lean, 0, lean * .6))
    for k, (px, pz, L_, yaw, tilt, y) in enumerate(((0, -1.0, 3.6, 0, 16, .55), (-.4, .3, 3.0, 70, 0, .12), (.9, .5, 2.6, -30, 0, .1), (-1.0, .9, 2.2, 15, 26, .5), (.3, -.2, 3.3, 100, 0, .26), (1.4, 0, 2.0, 88, 30, .5))):
        A_(box(L_, .17, .19, .02), "cw_char" if k % 3 else "cw_timber_d", (px, y, pz), (0, yaw, tilt))
    A_(cyl(.55, .13, seg=14).move((0, -.065, 0)), "cw_char", (-1.9, .5, -.2), (78, 20, 0))
    A_(cyl(.1, .3, seg=6).move((0, -.15, 0)), "cw_timber_d", (-1.9, .5, -.2), (78, 20, 0))
    A_(sphere(1, 8, 4, squash=.1), "cw_ash", (.2, 0, .1), (0, 0, 0), scale=1.4, shadow=False)


def outside(S):
    """everything beyond the wall: road, cleared ground, far camp, ships"""
    mats(S)
    r = np.random.default_rng(1305)
    _road(S)
    _stones(S, r)
    _grass(S, r)
    _stumps(S, r)
    _stakes(S, r)
    _bushes(S, r)
    _arrows(S, r)
    _works(S, r)
    _field(S, r)
    _camp(S, r)
    for k, (x, z, yaw) in enumerate(((104, 97.5, -84), (116, 98.5, -93), (128, 97, -88), (141, 98.5, -96), (154, 97.5, -86), (168, 99, -92))):
        _ship(S, (x, -.15, z), yaw, r, 22 + (k % 3) * 2.0, 4.2, ("cw_tent_r", "cw_tent_p")[k % 2])
