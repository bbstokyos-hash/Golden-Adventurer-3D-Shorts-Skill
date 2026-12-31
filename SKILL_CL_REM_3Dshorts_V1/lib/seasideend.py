"""The seaside end of an old one-rail railway. The whole place with train, wagon and piano is in railcountry.py.

seasidehalt   the line runs along x at z = 0 and ends at x = 0. Far side (-z): low platform, station, the beach, the ocean with
              rolling breakers, a green headland with the last wall of a castle. Near side (+z): station yard, a stone wall with the
              farm gate, the little pasture and shed of the calves, the village and hills behind.
looks         sea88 (bright afternoon), seagold (golden evening, low sun over the water)
parts         gate, rampF, rampN, buffers, sea0..sea5 (breakers), swash0, swash1 (foam at the edge of the sand), gullA, gullB
sea_run(t0)   ready plan keys that make the breakers roll in and the foam run up the sand: "nodes": {**seaside.sea_run(), ...}
"""
import math

import numpy as np

import land as L
import looks
import outdoors as O
import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, tube



import groundwork as G
import trees as TR
import monorail as TN

RAIL, SEA, WX = 1.00, -1.15, -4.0                                 # rail top, water level, where the wagon stands
GATE = (7.25, 6.5)                                                # hinge of the farm gate; closed it reaches 2.45 m towards -x
vn = G.vn


def _ss(a, b, x):
    q = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


# ------------------------------------------------------------------ the shape of the land
def H(x, z):
    """height of the ground: level round the line, the beach falls gently into the sea, the farmland rises softly"""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    d = np.maximum(0, -6.5 - z)
    beach = -.036 * d - .0009 * np.maximum(0, d - 33) ** 2 + .06 * (vn(x, z, 7, 3) - .5) * _ss(1, 6, d) * _ss(21.5, 16, d)        # a true plane where the foam runs
    up = np.maximum(0, z - 15)
    land = _ss(0, 26, up) * (2.4 + 1.6 * vn(x, z, 26, 5)) + .02 * np.maximum(0, up - 26)
    return beach + land


def yard(x, z):
    """1 where the worn gravel of the station yard lies, 0 on grass"""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    n = 1.5 * (vn(x, z, 2.2, 11) - .5) + .7 * (vn(x, z, .7, 12) - .5)
    main = _ss(5.9, 4.8, z + n) * _ss(-5.9, -5.3, z) * _ss(13.5, 11, x + n) * _ss(-24, -21, x + n)
    strip = _ss(2.0, 1.3, np.abs(z) + n * .4)
    a, b = np.array([-3.4, 4.0]), np.array([6.0, 7.6])            # the path from the yard to the gate
    t = np.clip(((x - a[0]) * (b - a)[0] + (z - a[1]) * (b - a)[1]) / ((b - a) ** 2).sum(), 0, 1)
    path = _ss(1.75, .95, np.hypot(x - a[0] - t * (b - a)[0], z - a[1] - t * (b - a)[1]) + n * .5)
    path = np.maximum(path, _ss(1.7, 1.0, np.abs(x - 6.0) + n * .4) * _ss(9.4, 8.2, z + n) * _ss(3, 4, z))
    road = _ss(2.6, 1.9, np.abs(x - 16.5 - 1.2 * np.sin(z * .16)) + n * .5) * _ss(-6, -5, z)
    walk = _ss(.95, .50, np.abs(x + 5.9 + .22 * (z - 5) + .5 * np.sin(z * .55)) + n * .3) * _ss(4, 5, z) * _ss(17.5, 16, z)      # trodden way to the cottages
    return np.maximum.reduce([main, strip, path, road, walk])


HEAD = np.array([(-6.5, -60), (-8.5, -69), (-22, -77), (-60, -84), (-104, -78), (-124, -44), (-104, -19), (-66, -17), (-48, -26), (-37, -39), (-25, -47), (-13, -52)], float)


# ------------------------------------------------------------------ painted surfaces
def _t_sand(n=2048, seed=21):
    im = T.blotch("#e3bd7c", "#c99a58", "#f4d9a2", n, 6, seed, 420, "#fff0cc").astype(np.float32)
    y, x = np.mgrid[0:n, 0:n] / n
    f = np.sin((y * 34 + .8 * T.noise(n, 5, seed + 1, 3) * 3) * 2 * math.pi)                         # wind ripples, soft
    k = np.clip(T.noise(n, 3, seed + 2, 2) * 2.2 - .75, 0, 1)
    return T.done(im * (1 + .040 * f * k)[..., None])


def _t_wet(n=1024, w=2048, seed=31):
    """damp sand towards the water: 40 m along the shore, v = 0 at the dry end, 1 in the sea. RGBA"""
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, w))                                             # picture rows run from the top (v = 1)
    a = T.noise(n, 5, seed, 4, w)
    t = v + .16 * (a - .5)
    al = np.clip((t - .30) / .26, 0, 1) * .80
    im = T.paint("#a87f52", "#86643f", "#c59f6c", np.clip(a * .6 + .3 * (1 - v) + .1, 0, 1)).astype(np.float32)
    for c in (.30, .47):                                                                            # lines of foam scum and weed left by the last tides
        q = np.exp(-((t - c - .05 * (T.noise(n, 9, seed + 3, 3, w) - .5)) / .006) ** 2) * (T.noise(n, 60, seed + 4, 2, w) > .42)
        im += (T.rgb("#6b4a2c") - im) * (.8 * q)[..., None]
        al = np.maximum(al, .75 * q)
    return np.dstack([T.done(im), T.done(al * 255)])


def _cells(n, w, k, seed):
    """a net of foam: bright along the borders of cells, tileable"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    m = int(k * k * w / n)
    p = r.uniform(0, 1, (m, 2)) * [w / n, 1]
    q = np.vstack([p + [a * w / n, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    y, x = np.mgrid[0:n, 0:w] / n
    wx, wy = T.noise(n, 12, seed + 1, 3, w) - .5, T.noise(n, 12, seed + 2, 3, w) - .5
    d, _ = cKDTree(q).query(np.stack([(x + wx * .10).ravel(), (y + wy * .10).ravel()], 1), k=2)
    return ((d[:, 1] - d[:, 0]) * k).reshape(n, w)


def _t_shallow(n=1024, w=2048, seed=41):
    """the colours of the water near the beach, 60 m along the shore, 46 m out. v = 0 at the sand. RGBA"""
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, w))
    a = T.noise(n, 5, seed, 4, w)
    t = np.clip(v + .14 * (a - .5), 0, 1)
    im = T.paint("#3fb6b4", "#1f8fb0", "#bfe0b8", np.clip(1.0 - t * 1.5, 0, 1)).astype(np.float32)
    al = np.clip(1 - t / .92, 0, 1) ** .7 * .80
    c = _cells(n, w, 30, seed + 5)
    big = T.noise(n, 7, seed + 6, 3, w)
    lace = np.clip((.20 - c) / .10, 0, 1) * np.clip((big - .34) * 5, 0, 1) * np.clip(1.15 - t * 1.5, 0, 1) * np.clip(t * 14, .5, 1)
    edge = np.clip(1 - np.abs(t - .055) / .045, 0, 1) * (.55 + .45 * (T.noise(n, 50, seed + 7, 2, w) > .40))
    f = np.clip(np.maximum(lace, edge), 0, 1)
    im += (T.rgb("#fbfffa") - im) * f[..., None]
    al = np.maximum(al, f * .95) * np.clip(v * 60, 0, 1)
    return np.dstack([T.done(im), T.done(al * 255)])


def _t_foam(n=512, w=1024, seed=51):
    """broken water: v = 1 solid white at the crest, torn threads at v = 0. RGBA"""
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, w))
    c = _cells(n, w, 13, seed)
    a = T.noise(n, 9, seed + 1, 4, w)
    al = np.clip(((v * 1.5 + a * .9 - .78) - np.clip(c, 0, .9) * (1.15 - v)) * 4.5, 0, 1)
    sh = np.clip(.60 + .5 * T.noise(n, 26, seed + 2, 3, w) + .15 * v, 0, 1)
    im = T.rgb("#a9d3da") + (T.rgb("#ffffff") - T.rgb("#a9d3da")) * sh[..., None]
    return np.dstack([T.done(im), T.done(al * 255)])


def _t_caps(n=1024, seed=61):
    """small whitecaps and long bright threads for the open sea, 90 m. RGBA"""
    a = T.noise(n, 5, seed, 3)
    y, x = np.mgrid[0:n, 0:n] / n
    b = np.clip(np.sin((y * 11 + .9 * a + .25 * T.noise(n, 11, seed + 3, 2)) * 2 * math.pi) - .90, 0, 1) * 10
    k = np.clip((T.noise(n, 13, seed + 1, 2) - .56) * 9, 0, 1) * np.clip((T.noise(n, 70, seed + 2, 2) - .32) * 6, 0, 1)
    al = np.clip(b * k, 0, 1) * .85
    return np.dstack([np.full((n, n, 3), 250, np.uint8), T.done(al * 255)])


def _t_cliff(n=2048, seed=71):
    im = T.strata("#8d7a62", "#54463f", "#c0a985", n, seed).astype(np.float32)
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, n))
    g = np.clip((v + .8 * (T.noise(n, 9, seed + 1, 4) - .5) + .30 * (T.noise(n, 70, seed + 7, 3) - .5) - .78) * 16, 0, 1) * .92                    # grass hanging over the edge
    im += (T.paint("#6f9a3c", "#466d2a", "#a3c052", np.clip(.5 + (T.noise(n, 60, seed + 2, 4) - .5) * 1.8, 0, 1)) - im) * g[..., None]
    w = np.clip((.16 - v + .10 * (T.noise(n, 9, seed + 3, 3) - .5)) * 9, 0, 1) * .75                  # wet, weedy foot
    im += (T.rgb("#3b3a34") - im) * w[..., None]
    return T.done(im)


def mats(S):
    g = lambda n, f, *a, **k: T.get(S.texdir, "sea88_" + n, f, *a, **k)
    G.mats(S), TR.mats(S), L.mats(S)
    S.mats["turf"]["color"], S.mats["blade"]["color"] = "#8fbf45", "#9ccf4a"
    S.mat("ss_sand", "#e6dccf", g("sand", _t_sand), 9.0, .95, bump=.45)
    S.mat("ss_wet", "#ffffff", g("wet", _t_wet), 1.0, .32, alpha=.99)
    S.mat("ss_gravel", "#ffffff", g("gravel2", T.blotch, "#b39b79", "#8d7659", "#cdb894", 2048, 9, 22, 260, "#c3b08e"), 5.0, .96, bump=.7)
    S.mat("ss_sea", "#ffffff", g("sea", T.water, "#12608f", "#1d83b0", "#9fdcea"), 16.0, .16, bump=.6, flow=(.004, .011), wind=.34)
    S.mat("ss_far", "#ffffff", g("sea", T.water, "#12608f", "#1d83b0", "#9fdcea"), 16.0, .16, bump=.6, flow=(.004, .011))
    S.mat("ss_shallow", "#ffffff", g("shallow", _t_shallow), 1.0, .22, alpha=.99, wind=.34)
    S.mat("ss_caps", "#ffffff", g("caps", _t_caps), 90.0, .6, alpha=.99, wind=.34, flow=(.0006, .0035))
    S.mat("ss_wave", "#4fb3bd", g("sea", T.water, "#12608f", "#1d83b0", "#9fdcea"), 7.0, .16, bump=.5, emit=.05, flow=(.004, .02), wind=.16)
    S.mat("ss_foam", "#ffffff", g("foam", _t_foam), 1.0, .85, alpha=.99, emit=.10, wind=.16)
    S.mat("ss_cliff", "#ffffff", g("cliff2", _t_cliff), 1.0, .95, bump=.8)
    S.mat("ss_rock", "#ffffff", g("rock", T.blotch, "#6f675f", "#44403f", "#a39a8a", 1024, 5, 23, 60, "#c4bba6"), 1.6, .8, bump=.8)
    S.mat("ss_stone", "#ffffff", g("stone", T.blotch, "#a49c8e", "#746c63", "#cfc7b4", 1024, 6, 24, 160, "#e3dcc6"), 1.3, .95, bump=.8)
    S.mat("ss_castle", "#ffffff", g("castle2", T.blotch, "#a9a498", "#7b766f", "#d2ccbd", 1024, 5, 25, 120, "#bfc08a"), 2.2, .95, bump=.8)
    S.mat("ss_dark", "#4a413c", rough=.98)
    S.mat("ss_slate", "#ffffff", g("slate", T.shingles, "#5c6678", seed=26), 2.4, .7, bump=.7)
    S.mat("ss_thatch", "#ffffff", g("thatch", T.planks, "#c19a52", 1024, 18, 27, "#8a6a34", False), 1.6, .95, bump=.9)
    S.mat("ss_hay", "#ffffff", g("hay", T.sacks, "#dcb65c"), .7, .95, bump=.7)
    S.mat("ss_tar", "#2c2a2e", rough=.45)
    S.mat("ss_deck", "#ffffff", g("deck", T.planks, "#b48a5c", seed=28), 1.8, .8, bump=.5)
    S.mat("ss_ribs", "#ffffff", g("ribs", T.ribs, "#8f3f34", seed=29), 2.4, .7, .1, bump=.5)
    S.mat("ss_glass", "#2f4350", rough=.15, metal=.2)
    pl = g("plaster", T.blotch, "#f3efe8", "#d6cfc2", "#ffffff", 1024, 5, 30, 40, "#cfc8ba")
    for n, c in (("cream", "#f6e7c4"), ("green", "#2f6b4c"), ("rose", "#e79a8c"), ("blue", "#7fb0c9"), ("ochre", "#e6b45c"), ("mint", "#a9cda0"), ("white", "#f7f2e6"), ("lilac", "#b9a4cc"), ("brick", "#b2553f"), ("navy", "#2c4c86"), ("red", "#d2402f"), ("gold", "#f2bd3c")):
        S.mat("ss_" + n, c, pl, 3.0, .85, bump=.3)
        S.mat("sst_" + n, c, pl, 3.0, .85, bump=.3, emit=.13)    # house fronts: they mostly stand in the shade
        S.mat("ssf_" + n, c, rough=.85, emit=.10, wind=.035)    # cloth that stirs in the wind; both sides are real faces
    S.mat("ss_marram", "#b9c06a", S.mats["blade"]["tex"], 1.0, .85, wind=.08, root=True, leafy=True)
    S.mat("ss_weed", "#5a4a26", rough=.6)
    S.mat("ss_wing", "#cfd8e2", rough=.7)
    S.mat("ss_straw", "#e9c768", rough=.85, leafy=True)
    S.mat("ss_beam", "#ffffff", g("beam", T.planks, "#8a5a36", 1024, 1, 33, "#8a5a36", False), 1.1, .7, bump=.4)          # one timber, no joints
    S.mat("ss_post", "#ffffff", g("post", lambda: np.rot90(T.planks("#8a5a36", 1024, 1, 34, "#8a5a36", False)).copy()), 1.1, .7, bump=.4)   # the same standing up
    S.mat("ss_shell", "#fdeee0", rough=.5)
    S.mat("ss_fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 90.0, .95)
    S.mat("ss_h2", "#7fa884", rough=1)
    S.mat("ss_h3", "#88a9c4", rough=1)


# ------------------------------------------------------------------ helpers
def _grid(x0, x1, z0, z1, st, h, uv=None):
    x, z = np.meshgrid(np.linspace(x0, x1, int(round((x1 - x0) / st)) + 1), np.linspace(z0, z1, int(round((z1 - z0) / st)) + 1))
    m = G._up(sheet(np.stack([x, h(x, z), z], 2)))
    m.uv = np.stack(uv(m.v[:, 0], m.v[:, 2]), 1) if uv else m.v[:, [0, 2]]
    return m


def _roof(A, w, d, h, rise, mat, over=.35, th=.10):
    p, s = math.degrees(math.atan2(rise, d / 2)), math.hypot(rise, d / 2)
    for q in (1, -1):
        A(box(w + 2 * over, th, s + over, .02), mat, (0, h + rise / 2 - over * .5 * math.sin(math.radians(p)), q * (d / 4 + over * .5 * math.cos(math.radians(p)))), (q * p, 0, 0), ink=.02)
    A(tube([(-w / 2 - over, h + rise + th, 0), (w / 2 + over, h + rise + th, 0)], .09, 7), mat, ink=.01)


def _gable(A, w, d, h, rise, mat):
    A(extrude([(-d / 2, 0), (d / 2, 0), (0, rise)], w), mat, (0, h, 0), (0, 90, 0))


def _chimney(A, x, y, z, mat="ss_brick", h=1.1, pots=2):
    A(box(.85, h, .55, .02), mat, (x, y, z), ink=.02)
    A(box(1.0, .14, .70, .02), mat, (x, y + h, z), ink=.02)
    for k in range(pots):
        A(cyl(.12, .42, .09, 10), "clay", (x - .22 + .44 * k, y + h + .12, z), ink=.01)


def terrace(S, at, yaw, cols, w=5.2, d=6.5, seed=1, flowers=False):
    """a row of rendered seaside houses, two floors, slate roofs; front towards +z at yaw 0"""
    r = np.random.default_rng(seed)
    n = len(cols)
    for k, c in enumerate(cols):
        a = math.radians(yaw)
        ox = (k - (n - 1) / 2) * w
        q = (at[0] + ox * math.cos(a), at[1], at[2] - ox * math.sin(a))
        A = L.frame(S, q, yaw)
        h = 5.4 + r.uniform(-.35, .5)
        A(box(w, h, d, .02), "sst_" + c, ink=.03)
        A(box(w + .02, .55, d + .06, .02), "ss_stone")
        _gable(A, w - .04, d, h, 2.3, "sst_" + c)
        _roof(A, w, d, h, 2.3, "ss_slate", .06)
        _chimney(A, w / 2 - .5, h + 1.6, 0)
        for x in (-1.45, 1.45):
            L.window(A, x, 3.35, d / 2, .95, 1.45)
            if flowers:
                A(box(1.0, .18, .22, .015), "wood_dark", (x, 3.09, d / 2 + .16), ink=.01)
                j = np.linspace(-.4, .4, 6)
                sx, sz, ca, sa = x + j, d / 2 + .16 + .05 * (-1) ** np.arange(6), math.cos(a), math.sin(a)
                G.flowers(S, np.stack([q[0] + sx * ca + sz * sa, np.full(6, q[1] + 3.24), q[2] - sx * sa + sz * ca], 1), ("poppy", "daisy", "dandelion")[k % 3], None, 1.15, seed=k)
        if k % 2:                                                 # a bay window on the ground floor
            A(box(2.3, .85, .8, .03), "sst_" + c, (-1.1, .3, d / 2 + .3), ink=.02)
            A(box(2.24, 1.7, .74, .03), "ss_white", (-1.1, 1.12, d / 2 + .3), ink=.02)
            A(box(2.5, .16, 1.0, .03), "ss_slate", (-1.1, 2.8, d / 2 + .3), ink=.02)
            for x in (-1.75, -1.1, -.45):
                L.window(A, x, 1.28, d / 2 + .67, .52, 1.28, bars=(1, 2))
        else:
            L.window(A, -1.35, 1.0, d / 2, 1.05, 1.5)
        L.door(A, 1.35, .12, d / 2, 1.0, 2.15, ("wood_red", "wood_teal", "ss_navy", "ss_green")[(k + seed) % 4])
        A(box(1.5, .14, .8, .02), "ss_stone", (1.35, 0, d / 2 + .4))
        A(box(w, .12, .16, .01), "ss_white", (0, h - .10, d / 2 + .04))


def cottage(S, at, yaw=0, w=8.0, d=4.6, wall="ss_white", doorm="ss_red", stack=True):
    """whitewashed cottage under a thick rounded thatch"""
    A = L.frame(S, at, yaw)
    A(box(w, 2.3, d, .06), wall, ink=.03)
    A(box(w + .06, .35, d + .06, .03), "ss_stone")
    _gable(A, w - .1, d, 2.3, 2.0, wall)
    t = np.linspace(-1, 1, 17)
    prof = np.stack([t * (d / 2 + .5), 2.05 + 2.45 * (1 - np.abs(t) ** 1.55)], 1)
    V = np.stack([np.stack([np.full(17, x), prof[:, 1] + dy, prof[:, 0]], 1) for x, dy in ((-w / 2 - .4, -.16), (-w / 2 - .34, 0), (-w / 4, .02), (0, -.03), (w / 4, .02), (w / 2 + .34, 0), (w / 2 + .4, -.16))])
    m = sheet(V)
    m.uv = np.stack([np.tile(prof[:, 0] * 1.4, 7), m.v[:, 0]], 1)
    if m.n[:, 1].mean() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    A(P.both(m), "ss_thatch")
    for s in (-1, 1):
        A(tube(np.stack([np.full(17, s * (w / 2 + .3)), prof[:, 1] - .10, prof[:, 0]], 1), .13, 6), "ss_thatch")
        A(tube([(-w / 2 - .3, 2.02, s * (d / 2 + .47)), (w / 2 + .3, 2.02, s * (d / 2 + .47))], .12, 6), "ss_thatch")
    A(tube([(-w / 2 - .2, 4.5, 0), (w / 2 + .2, 4.5, 0)], .15, 7), "ss_hay")
    if stack:
        _chimney(A, w * .28, 4.1, 0, "ss_white", .9, 1)
    L.window(A, -w * .27, .85, d / 2, .8, .9, bars=(2, 2))
    L.window(A, w * .28, .85, d / 2, .8, .9, bars=(2, 2))
    L.door(A, 0, .08, d / 2, .95, 1.95, doorm, glass=False)


def _stones(seed, n=6):
    return [G._lump(seed + k, 7, 4, .14, .62) for k in range(n)]


def _pebble(seed):
    return G._lump(seed, 6, 3, .12, .62)


def drywall(S, path, h=1.05, seed=1, big=1.0):
    """field wall of loose stones along (x, z) points, with a row of upright cope stones; big = coarser stones for walls far away"""
    r = np.random.default_rng(seed)
    p = np.asarray(path, float)
    at, sc, rot, col = [], [], [], []
    for a, b in zip(p[:-1], p[1:]):
        n = float(np.hypot(*(b - a)))
        d = (b - a) / n
        yaw = -math.degrees(math.atan2(d[1], d[0]))
        c = (a + b) / 2
        A = L.frame(S, (c[0], float(H(*c)) - .1, c[1]), yaw)
        A(box(n - .24, h * .92 + .1, .22, .02), "ss_dark")
        y = 0.0
        while y < h - .08:
            hh = r.uniform(.15, .21) * big
            for s in (-1, 1):
                u = r.uniform(0, .2)
                while u < n:
                    w = r.uniform(.22, .46) * big
                    q = a + d * (u + w / 2) + np.array([-d[1], d[0]]) * s * (.17 - .05 * y / h)
                    at.append((q[0], float(H(*q)) + y + hh * .45, q[1]))
                    sc.append((w * .60, hh * .95, .17))
                    rot.append((r.normal(0, 4), yaw + r.normal(0, 5), r.normal(0, 5)))
                    u += w * .94
            for e in (.12, n - .12):                              # through stones close the ends
                q = a + d * e
                at.append((q[0], float(H(*q)) + y + hh * .45, q[1]))
                sc.append((.17, hh * .95, .23 - .05 * y / h))
                rot.append((r.normal(0, 3), yaw + r.normal(0, 4), r.normal(0, 3)))
            y += hh * .92
        u = 0
        while u < n:                                              # cope stones on edge
            w = r.uniform(.13, .22) * big
            q = a + d * (u + w / 2)
            at.append((q[0], float(H(*q)) + h + .06, q[1]))
            sc.append((w * .58, r.uniform(.17, .26), .25))
            rot.append((r.normal(0, 5), yaw + r.normal(0, 6), r.normal(0, 9)))
            u += w
    at, sc, rot = np.array(at), np.array(sc), np.array(rot)
    col = r.uniform(.72, 1.14, (len(at), 1)) * (1 + r.normal(0, .035, (len(at), 3)))
    k = r.integers(0, 4, len(at))
    for j, m in enumerate(_stones(30 + seed, 4)):
        S.scatter(m, "ss_stone", at[k == j], rot=rot[k == j], scale=sc[k == j], color=col[k == j])


def wheel(r=.45, w=.06, n=10):
    m = lathe([(r - .06, -w / 2), (r, -w / 2), (r, w / 2), (r - .06, w / 2), (r - .06, -w / 2)], 22) + cyl(.07, w * 2.2, seg=10).move((0, -w * 1.1, 0))
    for k in range(n // 2):
        m = m + box(2 * r - .08, w * .5, .035, 0, False).move((0, 0, 0), (0, k * 360 / n, 0))
    return m.move((0, 0, 0), (90, 0, 0))                          # turns about z


# ------------------------------------------------------------------ the sea
CREST = np.array([(-5.5, -.06), (-3.6, .10), (-2.2, .36), (-1.1, .72), (-.40, .95), (.02, 1.0), (.24, .92), (.34, .74), (.30, .52), (.34, .30), (.62, .10), (1.3, -.06)])
ROLL = [(-37.5, .10), (-40.5, .55), (-45.5, .85), (-53.0, .95), (-64.0, .85), (-80.0, .60), (-98.0, .05)]      # (z, height) a breaker passes, last to first


def breaker(S, name, seed, at):
    """one long wave: swelling back, hollow turquoise face, a torn white crest. Node pivot on the water at its crest; rolls towards +z"""
    r = np.random.default_rng(seed)
    x = np.linspace(-105, 105, 130)
    q = vn(x, x * 0, 15, seed) * .65 + vn(x, x * 0, 5, seed + 1) * .35
    a = np.clip((q - .16) * 1.7, .06, 1.15) * _ss(105, 80, np.abs(x))
    zc = 3.2 * (vn(x, x * 0, 34, seed + 2) - .5) + .9 * (vn(x, x * 0, 8, seed + 3) - .5)
    S.node(name, at[:3], scale=(1, at[3], 1))
    V = np.stack([np.stack([x, a * y - .05 * (1 - a), zc + z * (.55 + .45 * a)], 1) for z, y in CREST])
    m = sheet(V)
    m = m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    m.uv = np.stack([m.v[:, 0], np.repeat(np.r_[0, np.cumsum(np.hypot(*np.diff(CREST, axis=0).T))], len(x))], 1)
    S.add(m, "ss_wave", node=name, shadow=False)
    f = _ss(.30, .62, a + .25 * (vn(x, x * 0, 3, seed + 5) - .5))                                    # where it breaks
    lump = lambda k: .10 * (vn(x, x * 0 + k * 3.1, .9, seed + 7) - .3)
    front = np.array([(-.62, .90), (-.25, 1.03), (.06, 1.10), (.34, 1.02), (.52, .82), (.56, .58), (.62, .36), (.95, .17), (1.7, .06), (2.9, .035)])
    W = np.stack([np.stack([x, a * y * (.25 + .75 * f) - .05 * (1 - a) + f * lump(k) * (1.4 if k < 6 else .4) - .25 * (1 - f), zc + z * (.55 + .45 * a) + f * lump(k + 20) * 2], 1) for k, (z, y) in enumerate(front)])
    m = sheet(W)
    m = m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    m.uv = np.stack([m.v[:, 0] / 5.0, np.repeat(np.linspace(.97, .02, len(front)) ** .8, len(x))], 1)
    S.add(P.both(m), "ss_foam", node=name, shadow=False)
    B = np.stack([np.stack([x, a * y - .05 * (1 - a) - .25 * (1 - f) + .05, zc + z * (.55 + .45 * a)], 1) for z, y in ((-.5, .92), (-1.2, .69), (-2.4, .32), (-4.2, .05))])      # threads left on its back
    m = sheet(B)
    m = m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    m.uv = np.stack([m.v[:, 0] / 6.0 + .4, np.repeat([.62, .42, .25, .03], len(x))], 1)
    S.add(m, "ss_foam", node=name, shadow=False)


def _roll(u):
    """place and height of a breaker at u = 0 (far out) .. 1 (spent on the sand)"""
    z, h = np.array(ROLL)[::-1].T
    t = np.linspace(0, 1, len(z))
    return float(np.interp(u, t, z)), float(np.interp(u, t, h))


WAVES, PERIOD = 6, 34.0                                           # breakers under way, seconds from far out to the sand
_U = [(k + .55) / WAVES for k in range(WAVES)]
EDGE = -34.6                                                      # where the resting foam line lies on the sand


def sea_run(t0=0.0, secs=12.0):
    """plan keys: the six breakers roll in one behind the other, two thin sheets of foam run up the sand and slide back.
    t0 = where in the sea's own time this shot starts (give shots that follow each other in one scene the running seconds), secs = length"""
    o = {}
    for k in range(WAVES):
        u, keys = (_U[k] + t0 / PERIOD) % 1, []
        z, h = _roll(u)
        keys.append(dict(at=-5, pos=[0, SEA, z], scale=[1, max(h, .03), 1]))
        t, st = 0.0, 1 / (len(ROLL) - 1)
        while t < secs:
            nx = (math.floor(u / st + 1e-6) + 1) * st
            dt = (nx - u) * PERIOD
            z, h = _roll(min(nx, 1))
            keys.append(dict(at=round(t, 3), dur=round(dt, 3), pos=[0, SEA, round(z, 2)], scale=[1, max(h, .03), 1], ease="linear"))
            t, u = t + dt, nx
            if nx > .999:
                z, h = _roll(0)
                keys.append(dict(at=round(t + .001, 3), pos=[0, SEA, z], scale=[1, .03, 1]))
                t, u = t + .001, 0.0
        o[f"sea{k}"] = keys
    per = PERIOD / WAVES
    for k in range(2):
        ph = ((t0 + k * per * .5) % per)
        keys, t = [dict(at=-5, pos=[0, 0, 0])], -ph
        pos = lambda d: [0, round(.036 * d, 4), round(d, 3)]      # along the slope of the sand
        while t < secs:
            keys += [dict(at=round(t, 3), dur=round(per * .42, 3), pos=pos(3.0), ease="out"), dict(at=round(t + per * .46, 3), dur=round(per * .52, 3), pos=pos(-1.4), ease="smooth")]
            t += per
        o[f"swash{k}"] = keys
    return o


def ocean(S):
    S.node("sea", (0, SEA, 0), (0, 180, 0))                       # turned round, so that the built-in swell runs towards the shore
    fl = lambda x, z: x * 0
    S.add(_grid(-230, 230, 27, 163, 4.0, fl), "ss_sea", node="sea", shadow=False)
    S.add(_grid(-416, 416, 160, 416, 64, lambda x, z: x * 0 - .02), "ss_far", node="sea", shadow=False)
    S.add(_grid(-230, 230, 46, 162, 4.0, lambda x, z: x * 0 + .065), "ss_caps", node="sea", shadow=False)
    S.add(_grid(-150, 150, 31, 77, 3.0, lambda x, z: x * 0 + .035, lambda x, z: (x / 60, (z - 31) / 46)), "ss_shallow", node="sea", shadow=False)
    for k in range(WAVES):
        z, h = _roll(_U[k])
        breaker(S, f"sea{k}", 100 + 10 * k, (0, SEA, z, h))
    for k in range(2):                                            # thin foam on the sand
        S.node(f"swash{k}", (0, 0, 0))
        x = np.linspace(-60, 80, 420)
        e = EDGE + 1.5 * k + 1.9 * (vn(x, x * 0, 9, 300 + k) - .5) + 1.0 * (vn(x, x * 0, 2.6, 302 + k) - .5) + .34 * np.abs(np.sin(x * 1.05 + 2.2 * vn(x, x * 0, 4, 304 + k)))
        V = np.stack([np.stack([x, H(x, e - w) + .068 + .022 * k - .035 * (w < .01), e - w], 1) for w in (0, .06, .32, 1.5, 4.6)])
        m = G._up(sheet(V))
        m.uv = np.stack([m.v[:, 0] / 4.2 + .3 * k, np.repeat([.74, .68, .47, .31, .03], len(x))], 1)
        S.add(m, "ss_foam", node=f"swash{k}", shadow=False)


# ------------------------------------------------------------------ headland and castle
def headland(S):
    p = HEAD
    a = np.linspace(0, len(p), 281)
    q = np.vstack([p, p[:1]])
    c = np.stack([np.interp(a, np.arange(len(q)), q[:, k]) for k in (0, 1)], 1)
    for _ in range(26):                                           # round the corners
        c[:-1] = .5 * c[:-1] + .25 * np.roll(c[:-1], 1, 0) + .25 * np.roll(c[:-1], -1, 0)
        c[-1] = c[0]
    t = np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mid = c[:-1].mean(0)
    if ((c[:-1] - mid) * nrm).sum() < 0:
        nrm = -nrm
    nrm = np.vstack([nrm, nrm[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    ang = s / s[-1] * 2 * math.pi
    ring = lambda k, sd: vn(np.cos(ang) * 20 * k, np.sin(ang) * 20 * k, 1.0, sd) - .5                # noise that closes on itself
    top = 7.2 + 4.0 * _ss(-14, -70, c[:, 0]) + 1.2 * ring(.25, 1)
    rows, uv = [], []
    for v in np.linspace(0, 1, 17):
        out = 3.6 * (1 - v) ** 1.3 + (3.0 * ring(.8, 2) + 1.8 * ring(2.6, 3)) * (1 - .55 * v) + .9 * math.sin(v * 19) * (.5 + ring(1.2, 4))
        y = -2.6 + (top + 2.6) * v
        rows.append(np.stack([c[:, 0] + nrm[:, 0] * out, y, c[:, 1] + nrm[:, 1] * out], 1))
        uv.append(np.stack([s / s[-1] * 14, np.full(len(s), v * .98 + .01)], 1))
    m = sheet(np.array(rows))
    m.uv = np.array(uv).reshape(-1, 2)
    S.add(m.outward((mid[0], 0, mid[1])), "ss_cliff", shadow=False)
    rim = rows[-1]
    M = np.array([(-22 + -70 * k, 0, -61 + 8 * k) for k in np.clip((-14 - c[:, 0]) / 90, 0, 1)])      # the spine of the plateau
    R = []
    lip = rim + np.stack([nrm[:, 0] * .45, np.full(len(c), -.26), nrm[:, 1] * .45], 1)                  # the turf hangs over the edge, no gap
    R.append(lip)
    for v in np.linspace(0, 1, 9):
        g = rim * (1 - v) + M * v
        if v == 0:
            g = rim + np.stack([nrm[:, 0] * .38, np.full(len(c), .02), nrm[:, 1] * .38], 1)
        g[:, 1] = rim[:, 1] + 2.0 * math.sin(v * math.pi / 2) + .5 * (vn(g[:, 0], g[:, 2], 6, 9) - .5) * min(1, v * 4) + (.12 if v == 0 else 0)
        R.append(g)
    m = G._up(sheet(np.array(R)))
    m.uv = m.v[:, [0, 2]] * .5
    S.add(m, "turf", shadow=False)
    r = np.random.default_rng(4)
    k = r.integers(0, 280, 650)                                   # rough grass along the rim, seen against the sky
    f = r.uniform(0, .30, 650)[:, None]
    g = rim[k] * (1 - f) + M[k] * f
    g[:, 1] = rim[k, 1] + 2.0 * np.sin(f[:, 0] * math.pi / 2) - .1
    S.scatter(G._clump(5, 6, .9, .13, .5, .5, 2), "blade", g, rot=np.stack([k * 0, r.uniform(0, 360, 650), k * 0], 1), scale=r.uniform(.7, 1.5, 650), shadow=False)
    k = r.integers(0, 280, 560)                                   # and hanging over the edge
    g = rim[k] + np.stack([nrm[k, 0] * .30, r.uniform(-.22, .05, 560), nrm[k, 1] * .30], 1)
    S.scatter(G._clump(6, 5, .8, .13, .3, .7, 2), "blade", g, up=np.stack([nrm[k, 0], r.uniform(-.1, .6, 560), nrm[k, 1]], 1), spin=r.uniform(0, 360, 560), scale=r.uniform(.6, 1.2, 560), shadow=False)
    # rocks at its foot and in the surf
    at, sc = [], []
    for _ in range(150):
        k = int(r.integers(0, 280))
        o = r.uniform(3, 9)
        x, z = c[k] + nrm[k] * o
        at.append((x, max(SEA, float(H(x, z))) - .1, z))
        w = r.uniform(.5, 2.0) * (1.4 - o / 10)
        sc.append((w, w * r.uniform(.5, .9), w * r.uniform(.7, 1)))
    k = np.arange(150) % 3
    for j, m in enumerate(_stones(60, 3)):
        S.scatter(m, "ss_rock", np.array(at)[k == j], rot=r.uniform(0, 360, (int((k == j).sum()), 1)) * [0, 1, 0], scale=np.array(sc)[k == j])


CASTLE = (-13.6, 8.2, -59.5)


def castle(S, at=CASTLE, yaw=14):
    """the one wall that is left: courses of real blocks, tall broken windows, ragged top and sides, a stub of the side wall"""
    r = np.random.default_rng(8)
    left = lambda y: -4.6 + .05 * y + .16 * math.sin(y * 1.3)
    right = lambda y: 4.5 - .10 * y - .35 * _ss(4, 5.5, y) + .18 * math.sin(y * 2.1)
    top = lambda x: float(np.interp(x, [-4.6, -3.6, -2.4, -1.5, -.9, 0, .8, 1.5, 2.4, 3.2, 4.2], [11.2, 12.3, 12.0, 10.7, 10.3, 10.2, 9.9, 8.6, 8.9, 7.2, 5.4]))
    hole = lambda x, y: ((abs(x - .2) < .85 - .55 * max(0, y - 7.4)) and 5.0 < y < 8.8) or (abs(x + 2.7) < .40 and 7.0 < y < 8.9) or (abs(x + .9) < 1.1 and y < 2.9 - .75 * (x + .9) ** 2)
    parts, tufts, y = {0: [], 1: [], 2: []}, [], -.6
    A = L.frame(S, at, yaw)
    while y < 12.6:
        h, yy = r.uniform(.30, .66), max(y, .1)
        x, x1 = left(yy) + r.uniform(-.16, .16), right(yy) + r.uniform(-.16, .16)
        while x < x1 - .2:
            w = min(r.uniform(.45, 1.5), x1 - x)
            c = x + w / 2
            if yy + h * .5 < top(c) and not hole(c, yy + h / 2):
                d = 1.75 - .035 * y + r.uniform(-.07, .10)
                parts[int(r.integers(0, 3))].append(box(w - .015, h * .985, d, .07).move((c, y, r.uniform(-.06, .06)), (0, r.normal(0, 1.2), r.normal(0, .8))))
                if yy + h * 1.6 > top(c) and r.random() < .6:     # grass on the broken top
                    tufts.append((c, y + h - .03, r.uniform(-.5, .5)))
            x += w
        y += h
    for k, (m, c) in enumerate((("ss_castle", "#ffffff"), ("ss_castle2", "#dcd6d0"), ("ss_castle3", "#bdbabd"))):
        S.mat(m, c, S.mats["ss_castle"]["tex"], 2.2, .95, bump=.8)
        A(G._stack(parts[k]), m)
    for j in range(10):
        for k in range(max(1, int(4.6 - j * .42))):
            A(box(.96 * 1.25, .44, .97, .045), ("ss_castle", "ss_castle2", "ss_castle3")[(j + k) % 3], (left(max(j * .44, .1)) + .62, j * .44 - .3, -1.36 - k * .97), (0, r.normal(0, 1), 0))
    for k in range(34):                                           # fallen blocks round the foot
        q, x = r.uniform(.25, .60), r.uniform(-5.2, 5.0)
        A(box(q * 1.4, q, q, .05), ("ss_castle", "ss_castle2")[k % 2], (x, -.10, r.choice([-1, 1]) * r.uniform(1.2, 2.6)), (r.uniform(-14, 14), r.uniform(0, 360), r.uniform(-14, 14)))
    g, a = np.array(tufts), math.radians(yaw)
    w = np.stack([at[0] + g[:, 0] * math.cos(a) + g[:, 2] * math.sin(a), at[1] + g[:, 1], at[2] - g[:, 0] * math.sin(a) + g[:, 2] * math.cos(a)], 1)
    S.scatter(G._clump(6, 6, .55, .08, .25, .6, 2), "blade", w, scale=r.uniform(.6, 1.1, len(w)), shadow=False)


# ------------------------------------------------------------------ the beach
def bathing_box(S, at, yaw, c1, c2="white", door=1):
    """a changing hut on four wheels, painted boards, steps down to the sand"""
    A = L.frame(S, at, yaw)
    w, d, h, b = 1.7, 2.2, 1.95, .62
    A(box(w - .06, h, d - .06, .01), "ss_" + c2, (0, b, 0))
    n = 8
    for k in range(n):                                            # real boards, two colours
        c = "ss_" + (c1 if k % 2 else c2)
        x, z = -w / 2 + w * (k + .5) / n, -d / 2 + d * (k + .5) / n
        for s in (-1, 1):
            A(box(w / n - .015, h + (rise := .55 * (1 - abs(x) / (w / 2))), .05, 0), c, (x, b, s * d / 2))
            A(box(.05, h, d / n - .015, 0), c, (s * w / 2, b, z))
    A(extrude([(-w / 2, 0), (w / 2, 0), (0, .55)], d - .04), "ss_" + c1, (0, b + h - .02, 0))
    p, sl = math.degrees(math.atan2(.55, w / 2)), math.hypot(.55, w / 2) + .16
    for s in (-1, 1):
        A(box(sl, .07, d + .34, .01), "ss_" + c1, (s * (w / 4 + .06), b + h + .55 / 2 - .02, 0), (0, 0, -s * p), ink=.015)
        for q in (-.72, .72):
            A(wheel(.40), "wood_dark", (s * (w / 2 + .04), .40, q), (0, 90, 0), ink=.012)
    for q in (-.72, .72):
        A(tube([(-w / 2, .40, q), (w / 2, .40, q)], .035, 6), "iron")
    A(box(w - .1, .12, d, .01), "wood_dark", (0, b - .12, 0), ink=.01)
    A(box(.74, 1.62, .05, .01), "ss_" + c1, (0, b + .04, d / 2 + .035), ink=.012)
    A(box(.30, .22, .06, .01), "ss_glass", (0, b + 1.22, d / 2 + .05))
    A(sphere(.035, 8, 5), "brass", (.27, b + .85, d / 2 + .09))
    for k in range(3):
        A(box(.72, .05, .24, .01), "wood", (0, .12 + .17 * k, d / 2 + .72 - .23 * k), ink=.008)
    for s in (-1, 1):
        A(box(.05, .08, .95, 0), "wood_dark", (s * .36, .32, d / 2 + .46), (36, 0, 0))
        A(tube([(s * .30, b - .08, -d / 2), (s * .30, .30, -d / 2 - 1.1)], .035, 6), "wood_dark")


def tent(S, at, c1, c2="white", r0=1.45, h=2.7, n=16, open_=3):
    """round striped beach tent with a scalloped edge and a pennant"""
    A = L.frame(S, at, 0)
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        c = "ssf_" + (c1 if k % 2 else c2)
        t = np.linspace(a0, a1, 4)
        ring = lambda r, y: np.stack([np.cos(t) * r, np.full(4, y), np.sin(t) * r], 1)
        A(P.both(sheet(np.array([ring(.04, h), ring(r0 * .42, h * .80), ring(r0 * 1.04, h * .60)]))), c)
        A(P.both(sheet(np.array([ring(r0 * 1.05, h * .605), np.stack([np.cos(t) * r0 * 1.07, h * .52 - .07 * np.sin(np.linspace(0, math.pi, 4)), np.sin(t) * r0 * 1.07], 1)]))), "ssf_" + (c2 if k % 2 else c1))
        if not n // 4 - open_ // 2 <= k <= n // 4 + open_ // 2:   # the front (towards +z) is open
            A(P.both(sheet(np.array([ring(r0, h * .60), ring(r0 * 1.10, 0)]))), c)
        if k % 2 == 0:
            A(tube([(math.cos(a0) * r0 * 1.05, h * .55, math.sin(a0) * r0 * 1.05), (math.cos(a0) * r0 * 1.85, .02, math.sin(a0) * r0 * 1.85)], .012, 4), "rope")
    A(cyl(.035, h + .55, seg=8), "wood")
    A(P.both(Mesh([(0, h + .5, 0), (.6, h + .36, .05), (0, h + .22, 0)], [[0, 1, 2]])), "ssf_" + c1)


def deckchair(S, at, yaw, c):
    A = L.frame(S, at, yaw)
    for s in (-.28, .28):
        A(tube([(s, .02, .55), (s, 1.02, -.45)], .022, 6), "wood", ink=.006)
        A(tube([(s * .9, .02, -.50), (s * .9, .52, .42)], .022, 6), "wood", ink=.006)
    t = np.linspace(0, 1, 9)
    pr = np.stack([.50 * (1 - t) + -.43 * t, .40 * (1 - t) + 1.0 * t - .24 * np.sin(t * math.pi) - .06 * np.sin(t * math.pi * 2)], 1)
    for k in range(5):
        x0 = -.26 + .104 * k
        A(P.both(sheet(np.array([np.stack([np.full(9, x), pr[:, 1], pr[:, 0]], 1) for x in (x0, x0 + .104)]))), "ss_" + (c if k % 2 == 0 else "white"))


def parasol(S, at, c, tilt=(8, 0, -14), R=1.15, h=2.0):
    n = 12
    m = {0: [], 1: []}
    for k in range(n):
        t = np.linspace(2 * math.pi * k / n, 2 * math.pi * (k + 1) / n, 4)
        m[k % 2].append(P.both(sheet(np.array([np.stack([np.cos(t) * R * q, h - .42 * q ** 1.8 - (.06 * np.sin(np.linspace(0, math.pi, 4)) * (q == 1)), np.sin(t) * R * q], 1) for q in (.02, .4, .75, 1)]))))
    for j, q in ((0, c), (1, "white")):
        S.add(G._stack(m[j]), "ssf_" + q, at, tilt)
    S.add(cyl(.022, h + .1, seg=7), "wood", at, tilt)


def beach(S):
    z0 = lambda x: -7.1 - .9 * vn(x, x * 0, 5, 13) - .3 * vn(x, x * 0, 1.3, 14)
    x = np.linspace(-170, 190, 251)
    k = np.r_[0, .10, .35, np.linspace(1, 62, 54)]
    e = z0(x)
    V = np.stack([np.stack([x, H(x, e - q) - .10 * (q == 0) + .015 * min(q, 1), e - q], 1) for q in k])
    m = G._up(sheet(V))
    X, Z = m.v[:, 0], m.v[:, 2]
    m.uv = np.stack([X * .92 + Z * .3 + 1.2 * np.sin(Z * .21), Z * .92 - X * .3 + 1.3 * np.sin(X * .13)], 1)
    S.add(m, "ss_sand", shadow=False)
    m = _grid(-150, 170, -40, -20, 1.4, lambda x, z: H(x, z) + .043, lambda x, z: (x / 40, .01 + .98 * (-20 - z) / 20))
    n = len(m.v)                                                  # see-through things are drawn in the order of their middles, far ones first: an empty corner out at sea makes the damp sand come before the foam on it
    S.add(Mesh(np.vstack([m.v, np.tile([10.0, -3.0, -92.0], (3, 1))]), np.vstack([m.i, [[n, n + 1, n + 2]]]), np.vstack([m.n, np.tile([0, 1.0, 0], (3, 1))]), np.vstack([m.uv, np.zeros((3, 2))])), "ss_wet", shadow=False)
    r = np.random.default_rng(17)
    # marram grass on little sand hummocks between platform and beach: low, so that the sea stays in sight
    n = 1900
    x, z = r.uniform(-60, 60, n), -7.4 - np.abs(r.normal(0, 1.5, n))
    keep = (vn(x, z, 3.2, 18) + .25 * (np.abs(x + 2) > 16) > .47) & ~((np.abs(x + 9.5) < 1.1))
    x, z = x[keep], z[keep]
    c = r.uniform(.75, 1.2, (len(x), 1)) * [1, 1, .9]
    for j in range(3):
        q = np.arange(len(x)) % 3 == j
        S.scatter(G._clump(70 + j, 6, .55, .025, .10, .75, 2), "ss_marram", np.stack([x, H(x, z), z], 1)[q], rot=np.stack([z[q] * 0, r.uniform(0, 360, q.sum()), z[q] * 0], 1), scale=r.uniform(.6, 1.15, q.sum()), color=c[q], shadow=False)
    # pebbles, shells, weed
    n = 1500
    x, z = r.uniform(-45, 50, n), r.uniform(-33, -8, n)
    band = np.exp(-((z + 26.5 + 1.4 * np.sin(x * .3)) / .9) ** 2) + np.exp(-((z + 30.6 + np.sin(x * .23)) / .6) ** 2)
    k = r.random(n) < .12 + band
    x, z = x[k], z[k]
    j = r.integers(0, 3, len(x))
    ms = [_pebble(90 + k) for k in range(3)]
    for q, mt, s0, s1 in ((0, "gw_pebble", .04, .13), (1, "ss_shell", .03, .07), (2, "ss_weed", .10, .34)):
        i = j == q
        s = r.uniform(s0, s1, i.sum())
        S.scatter(ms[q], mt, np.stack([x[i], H(x[i], z[i]) + .035, z[i]], 1), rot=r.uniform(0, 360, (i.sum(), 1)) * [0, 1, 0], scale=np.stack([s, s * (.6 if q < 2 else .16), s * .8], 1), color=r.uniform(.7, 1.15, (i.sum(), 1)) * [1, 1, 1], shadow=False)
    # trails of footprints
    A_, N_ = [], []
    for (x0, z_0), (x1, z1), w in (((-9.5, -8), (-6, -30), 1.5), ((-9.2, -8), (3, -20), 1.0), ((3, -21), (12, -31), 1.3), ((-20, -29), (24, -31.5), .8), ((8, -14), (-2, -29), 1.2), ((-12, -14), (-24, -27), 1.0)):
        n = int(math.hypot(x1 - x0, z1 - z_0) / .62)
        t = np.linspace(0, 1, n)
        dx, dz = x1 - x0, z1 - z_0
        ln = math.hypot(dx, dz)
        sd = np.where(np.arange(n) % 2 == 0, .11, -.11) + w * np.sin(t * 5)
        A_ += [np.stack([x0 + dx * t - dz / ln * sd, x0 * 0 + t * 0, z_0 + dz * t + dx / ln * sd], 1)]
        N_ += [np.full(n, math.degrees(math.atan2(dx, dz)))]
    A_, N_ = np.vstack(A_), np.hstack(N_)
    k = A_[:, 2] > -28.4                                          # the sea has washed the lowest ones away
    A_, N_ = A_[k], N_[k]
    A_[:, 1] = H(A_[:, 0], A_[:, 2]) + .066
    S.mat("ss_print", "#a87c48", rough=1)
    foot = lathe([(.001, 0), (1, 0)], 10).move(scale=(.075, 1, .15))
    S.scatter(G._up(foot), "ss_print", A_, rot=np.stack([N_ * 0, N_, N_ * 0], 1), shadow=False)
    # huts, tents, chairs
    hy = lambda x, z: float(H(x, z)) + .02
    for x, z, y, c in ((1.4, -19.5, 14, "red"), (4.6, -20.4, 6, "navy"), (7.9, -20.2, -4, "green"), (11.2, -21.0, -10, "gold"), (-19.6, -23, 26, "navy"), (-23.0, -21.4, 32, "red"), (17.6, -24.4, -24, "red"), (-3.0, -31.0, 168, "gold")):
        bathing_box(S, (x, hy(x, z), z), y, c)
    for x, z, c, s in ((-9.4, -19.0, "red", 1.5), (-13.4, -21.8, "navy", 1.35), (-6.6, -24.2, "gold", 1.25), (14.6, -15.6, "navy", 1.5), (21, -19, "red", 1.4), (28, -24, "gold", 1.4), (-30, -22, "red", 1.4)):
        tent(S, (x, hy(x, z), z), c, r0=s, h=1.85 * s)
    for x, z, y, c in ((-1.4, -15.2, 170, "red"), (-.2, -15.6, 195, "navy"), (9.2, -13.8, 160, "green"), (-11.6, -15.4, 200, "gold"), (-4.6, -20.2, 175, "red")):
        deckchair(S, (x, hy(x, z), z), y, c)
    parasol(S, (-.8, hy(-.8, -16.1), -16.1), "red")
    parasol(S, (10.2, hy(10.2, -14.4), -14.4), "green")
    parasol(S, (-5.4, hy(-5.4, -20.8), -20.8), "navy", (-6, 0, 12))
    for x, z, c, y in ((1.2, -14.6, "red", 20), (-3.4, -17.6, "gold", -15), (8.0, -15.4, "navy", 8)):
        S.add(box(1.1, .03, 1.7, .01), "ss_" + c, (x, hy(x, z) + .02, z), (2, y, 0))                 # rugs
        S.add(box(1.1, .032, .16, .01), "ss_white", (x, hy(x, z) + .022, z), (2, y, 0))
        A = L.frame(S, (x + .2, hy(x, z) + .05, z + .3), y)       # picnic basket
        A(box(.46, .26, .32, .03), "ss_hay", ink=.01)
        A(box(.49, .05, .35, .02), "wood", (0, .26, 0), (0, 0, 4), ink=.008)
        A(tube([(-.22, .2, 0), (-.16, .45, 0), (.16, .45, 0), (.22, .2, 0)], .016, 5), "wood_dark")
    c = (-2.9, hy(-2.9, -14.0), -14.0)                            # a sand castle with buckets
    for dx, dz, q in ((0, 0, .34), (.42, .1, .22), (-.40, .14, .24), (.08, .44, .2), (.05, -.42, .22)):
        S.add(cyl(q * .62, q * 1.3, q * .46, 12), "ss_sand", (c[0] + dx, c[1], c[2] + dz))
    S.add(cyl(.012, .34, seg=5), "wood", (c[0], c[1] + .42, c[2]))
    S.add(P.both(Mesh([(0, .76, 0), (.2, .70, 0), (0, .64, 0)], [[0, 1, 2]])), "ssf_red", c)
    for dx, dz, m, t in ((.85, .3, "ss_red", 0), (-.9, .4, "ss_navy", 84)):
        S.add(P.both(cyl(.10, .22, .14, 14, cap=False)) + cyl(.10, .015, seg=14), m, (c[0] + dx, c[1] + (.12 if t else 0), c[2] + dz), (0, 0, t), ink=.006)
    # tarred rowing boats on the sand, pots and nets
    for k, (x, z, y) in enumerate(((21.0, -13.2, 24), (24.2, -14.6, 12), (-26.6, -13.6, 160))):
        P.boat(S, (x, hy(x, z) + .05, z), 4.6, y, "ss_tar", f"boat{k}", oars=False)
    for k in range(9):
        a = 18.2 + (k % 5) * .62
        A = L.frame(S, (a, hy(a, -11.4) + .42 * (k // 5), -11.4 + .2 * (k % 2)), 9 * k)
        for q in (-.24, 0, .24):
            A(tube([(q, 0, -.2), (q, .26, -.18), (q, .38, 0), (q, .26, .18), (q, 0, .2)], .014, 5), "wood")
        for y, zz in ((.02, .2), (.02, -.2), (.2, .19), (.2, -.19), (.38, 0)):
            A(tube([(-.26, y, zz), (.26, y, zz)], .012, 4), "wood_dark")
    P.net(S, (22.4, hy(22.4, -11.6), -11.6), .9)
    # dark rocks with weed at the right end of the beach
    pt = [(r.normal(38, 6), r.normal(-31, 3.4), r.uniform(.4, 1.7)) for _ in range(46)] + [(r.normal(9, 4), r.normal(-35, 1.2), r.uniform(.2, .6)) for _ in range(12)]
    for j, m in enumerate(_stones(120, 3)):
        q = np.array(pt[j::3])
        S.scatter(m, "ss_rock", np.stack([q[:, 0], H(q[:, 0], q[:, 1]) + q[:, 2] * .2, q[:, 1]], 1), rot=r.uniform(0, 360, (len(q), 1)) * [0, 1, 0], scale=q[:, 2:] * [1, .7, .9])
    for x, z, y in ((-5.2, -27.4, 30), (-3.9, -27.9, -40), (6.2, -28.6, 90), (-14, -28.3, 150), (13.6, -28.0, 10), (-9.2, -11.6, 60)):
        P.gull(S, (x, hy(x, z), z), y, 1.25)


# ------------------------------------------------------------------ the station
def platform(S):
    x0, x1, zf, zb = -18.4, 3.4, -2.62, -5.45
    n = int((x1 - x0) / .235)
    r = np.random.default_rng(6)
    at = np.stack([x0 + .235 * (np.arange(n) + .5), np.full(n, .405) + r.uniform(-.003, .003, n), np.full(n, (zf + zb) / 2)], 1)
    t = r.uniform(.80, 1.12, (n, 1))
    S.scatter(box(zf - zb, .045, .222, .006).move((0, 0, 0), (0, 90, 0)), "ss_deck", at, scale=1.0, color=t * [1, 1, 1])
    A = L.frame(S, (0, 0, 0), 0)
    for z in (zf - .08, (zf + zb) / 2, zb + .08):
        A(box(x1 - x0, .16, .12, .01), "wood_dark", ((x0 + x1) / 2, .24, z), ink=.012)
    A(box(x1 - x0 + .04, .05, .12, .01), "ss_white", ((x0 + x1) / 2, .405, zf + .035), ink=.008)     # white edge
    for x in np.arange(x0 + .2, x1, 1.05):
        for z in (zf - .08, zb + .08):
            A(box(.16, .30, .16, .01), "ss_post", (x, -.03, z), ink=.01)
    A(box(x1 - x0 - .1, .25, .05, 0), "ss_dark", ((x0 + x1) / 2, 0, zf - .30))
    for x in np.arange(x0 + .6, x1, 1.7):                         # low white fence towards the beach
        if -10.4 < x < -8.6 or x < -12:
            continue
        A(box(.10, 1.0, .10, .015), "ss_white", (x, .44, zb + .06), ink=.01)
        A(sphere(.07, 8, 6), "ss_white", (x, 1.48, zb + .06))
    for a, b in ((-11.6, -10.6), (-8.4, x1 - .3)):
        for y in (.72, 1.12):
            A(box(b - a, .07, .045, .008), "ss_white", ((a + b) / 2, y, zb + .06), ink=.008)
    for k in range(3):                                            # steps at the seaward gap and at the end
        A(box(1.7, .12, .32, .01), "ss_deck", (-9.5, .30 - .13 * k, zb - .16 - .30 * k), ink=.01)
        A(box(.32, .12, 1.7, .01), "ss_deck", (x1 + .17 + .30 * k, .30 - .13 * k, -4.0), ink=.01)


def station(S):
    """little wooden seaside station with a canopy; the platform is its floor"""
    at, w, d, h = (-15.2, .45, -7.35), 6.2, 3.6, 2.75
    A = L.frame(S, at, 0)
    A(box(w + .2, .5, d + .2, .02), "ss_stone", (0, -.5, 0))
    A(box(w, h, d, .02), "ss_cream", ink=.03)
    for s in (-1, 1):                                             # upright battens
        for x in np.arange(-w / 2 + .15, w / 2, .30):
            A(box(.045, h, .035, 0), "ss_cream", (x, 0, s * (d / 2 + .012)))
        for z in np.arange(-d / 2 + .15, d / 2, .30):
            A(box(.035, h, .045, 0), "ss_cream", (s * (w / 2 + .012), 0, z))
        for q in (-1, 1):
            A(box(.17, h, .17, .015), "ss_green", (s * w / 2, 0, q * d / 2), ink=.012)
        A(box(w + .1, .85, .07, .01), "ss_green", (0, 0, s * (d / 2 + .02)), ink=.012)
        A(box(.07, .85, d + .1, .01), "ss_green", (s * (w / 2 + .02), 0, 0), ink=.012)
    _gable(A, w - .04, d, h, 1.5, "ss_cream")
    _roof(A, w, d, h, 1.5, "ss_slate", .45)
    for s in (-1, 1):                                             # cut barge boards
        for q in (-1, 1):
            p = math.degrees(math.atan2(1.5, d / 2))
            A(box(.05, .20, math.hypot(1.5, d / 2) + .45, .008), "ss_white", (s * (w / 2 + .46), h + .75 - .26, q * (d / 4 + .17)), (q * p, 0, 0), ink=.01)
        A(cyl(.05, .7, .02, 8), "ss_white", (s * (w / 2 + .46), h + 1.45, 0))
    _chimney(A, 1.7, h + .8, -.3)
    L.door(A, 0, 0, d / 2 + .03, 1.0, 2.05, "ss_green")
    for x in (-1.9, 1.9):
        L.window(A, x, .92, d / 2 + .03, 1.0, 1.25)
    L.window(A, w / 2 + .03, .95, -.8, .8, 1.15, yaw=90)
    A(box(w + .5, .08, 1.9, .02), "ss_slate", (0, h - .12, d / 2 + .88), (6, 0, 0), ink=.02)       # canopy
    for k in range(24):                                           # its toothed edge
        A(extrude([(-.12, 0), (.12, 0), (.12, -.16), (0, -.28), (-.12, -.16)], .035), "ss_white" if k % 2 else "ss_green", (-w / 2 - .13 + (w + .26) * (k + .5) / 24, h - .20, d / 2 + 1.83))
    for x in (-2.7, 2.7):
        A(cyl(.055, h - .2, .045, 10), "ss_green", (x, 0, d / 2 + 1.62), ink=.01)
        for s in (-1, 1):
            A(tube([(x, h - .85, d / 2 + 1.62), (x + s * .25, h - .55, d / 2 + 1.62), (x + s * .55, h - .24, d / 2 + 1.62)], .022, 6), "ss_green")
    for x in (-1.35, 1.35, 2.3):                                  # hanging flower baskets
        A(tube([(x, h - .2, d / 2 + 1.5), (x, h - .6, d / 2 + 1.5)], .008, 4), "iron")
        P.bush(S, (at[0] + x, at[1] + h - .92, at[2] + d / 2 + 1.5), .22, int(x * 10 + 40), "petal_red")
    P.board(S, S.opt.get("sign", "SEAVIEW"), (at[0] + w / 2 + .10, at[1] + 1.98 + .35, at[2] - .1), 2.7, 90, name="ss_sign2", bg="#1f4f3c", fg="#fff3d2", ratio=.20, size=.70)
    P.board(S, S.opt.get("sign", "SEAVIEW"), (-7.6, .45, -5.05), 2.6, 0, name="ss_sign", bg="#1f4f3c", fg="#fff3d2", posts=1.55, ratio=.20, size=.70)
    for s in (-1, 1):
        S.add(sphere(.09, 10, 7), "ss_white", (-7.6 + s * .985, 2.575, -5.12), ink=.01)


def lamp(S, at):
    A = L.frame(S, at, 0)
    A(lathe([(.13, 0), (.13, .12), (.06, .25), (.045, 2.5), (.09, 2.55), (.04, 2.62)], 12), "ss_green", ink=.012)
    A(tube([(-.22, 2.3, 0), (.22, 2.3, 0)], .018, 6), "ss_green")
    A(lathe([(.09, 2.62), (.16, 3.0)], 6, False), "lamp_glass", ink=.008)
    A(lathe([(.20, 3.0), (.05, 3.2), (.03, 3.3), (.001, 3.32)], 6, False), "ss_green", ink=.01)
    S.lamp((at[0], at[1] + 2.8, at[2] + .3), "#ffc27a", 4, 7, looks=("seagold",))


def trunk(S, at, w=.8, h=.45, d=.5, yaw=0, mat="wood_red"):
    A = L.frame(S, at, yaw)
    A(box(w, h, d, .03), mat, ink=.012)
    for x in (-w * .32, w * .32):
        A(box(.05, h + .02, d + .02, .01), "wood_dark", (x, 0, 0), ink=.006)
    A(box(w + .02, .03, d + .02, .01), "brass", (0, h * .68, 0))
    A(box(.09, .11, .03, .01), "brass", (0, h * .58, d / 2 + .01))


def churn(S, at, s=1.0):
    S.add(lathe([(.001, .02), (.19, 0), (.20, .05), (.19, .50), (.11, .66), (.11, .74), (.14, .76), (.14, .82), (.001, .84)], 18), "silver", at, scale=s, ink=.012)
    S.add(tube([(.19, .42, 0), (.27, .46, 0), (.25, .58, 0), (.15, .60, 0)], .014, 5), "silver", at, scale=s)


def cart(S, at, yaw, col="ss_navy"):
    """donkey cart resting on its shafts"""
    A = L.frame(S, at, yaw)
    A(box(1.9, .08, 1.1, .01), "wood", (0, .78, 0), (0, 0, -5), ink=.012)
    for s in (-1, 1):
        A(box(1.9, .34, .05, .01), col, (0, .84, s * .55), (0, 0, -5), ink=.012)
        A(wheel(.62, .08, 12), "ss_red", (-.05, .62, s * .72), ink=.014)
        A(tube([(.9, .74, s * .42), (1.8, .5, s * .36), (2.7, .08, s * .34)], .04, 7), "wood_dark", ink=.01)
    A(box(.05, .34, 1.1, .01), col, (-.94, .92, 0), (0, 0, -5), ink=.012)
    for k in range(4):
        P_ = (-.55 + .36 * k, .98, (-1) ** k * .2)
        A(sphere(.27, 12, 8, .7), ("sack", "ss_hay")[k % 2], P_, (0, 40 * k, 0), ink=.012)


def yard_things(S):
    for x in (-11.4, .9):
        lamp(S, (x, .45, -5.05))
    pole = [(-20.0, 3.9, -5.6), (-11.8, 3.9, -5.72), (-3.6, 3.7, -5.72), (3.9, 3.9, -5.6)]
    for x, y, z in pole[1:]:
        S.add(cyl(.045, y + .1, .035, 8), "ss_white", (x, 0, z), ink=.01)
        S.add(sphere(.075, 8, 6), "gold", (x, y + .14, z))
    for a, b in list(zip(pole[1:], pole[2:])) + [(pole[3], (13.6, 4.0, -6.0))]:
        n = int(math.dist(a, b) / .46)
        p = sag(a, b, .55, 2 * n + 1)
        S.add(tube(p, .010, 4), "rope")
        d = (np.array(b) - a) * [1, 0, 1]
        d /= np.linalg.norm(d)
        for k in range(n):
            c, o = p[2 * k + 1], np.cross(d, [0, 1, 0])
            t = np.linspace(0, 1, 4)
            f = np.stack([np.stack([c + d * s * .15 * (1 - q) + [0, -.32 * q, 0] + o * (.05 * math.sin(q * 3 + k) + .03 * s) for q in t]) for s in (-1, 0, 1)])
            S.add(P.both(sheet(f)), "ssf_" + ("red", "gold", "navy", "white", "green")[k % 5])
    S.add(cyl(.05, 4.0, .035, 8), "ss_white", (13.6, 0, -6.0), ink=.01)
    # luggage and goods on the platform, away from the loading place
    A = L.frame(S, (-11.0, .45, -4.3), 12)                        # two-wheeled barrow with trunks
    A(box(1.5, .06, .75, .01), "wood", (0, .42, 0), ink=.012)
    for s in (-1, 1):
        A(wheel(.26, .05, 8), "iron", (-.4, .26, s * .42), ink=.01)
        A(tube([(.7, .44, s * .28), (1.25, .62, s * .28), (1.4, .78, s * .28)], .025, 6), "wood_dark", ink=.008)
        A(box(.05, .42, .05, 0), "wood_dark", (.55, 0, s * .3))
    trunk(S, (-11.2, .93, -4.32), .95, .42, .55, 10)
    trunk(S, (-11.05, 1.35, -4.28), .62, .30, .42, 24, "ss_navy")
    trunk(S, (-12.6, .45, -4.7), .7, .5, .46, -14, "ss_ochre")
    S.add(cyl(.16, .22, seg=16), "ss_red", (-12.55, .95, -4.7), ink=.01)                               # hat box
    for x, z in ((1.75, -4.75), (2.2, -4.6), (1.95, -4.3), (2.55, -4.95)):
        churn(S, (x, .45, z))
    A = L.frame(S, (-1.6, .45, -5.0), 0)                          # bench
    for k in range(3):
        A(box(1.5, .04, .11, .01), "ss_green", (0, .44, -.13 + .13 * k), ink=.008)
        A(box(1.5, .11, .035, .01), "ss_green", (0, .58 + .15 * k, -.24 - .03 * k), (-10, 0, 0), ink=.008)
    for x in (-.62, .62):
        A(tube([(x, 0, .15), (x, .44, .12), (x, .44, -.2), (x, 0, -.24)], .025, 6), "iron")
        A(tube([(x, .44, -.2), (x, 1.02, -.32)], .025, 6), "iron")
    for x, z, k in ((.1, -5.0, 1), (-3.7, -5.05, 2), (3.0, -3.1, 3)):   # flower tubs
        P.barrel(S, (x, .45, z), .42, "wood_dark")
        P.bush(S, (x, .80, z), .34, k + 5, ("petal_red", "petal_pink", "petal_yellow")[k % 3])
    # near side of the yard
    P.sack_pile(S, (-10.6, 0, 5.0), 3, 4, 10, s=.9)
    for x, z, s, y in ((-13.0, 5.3, .9, 12), (-13.9, 5.6, .75, 40), (-13.2, 5.4, .6, 60)):
        P.crate(S, (x, .85 if s == .6 else 0, z), s, y)
    P.barrel(S, (-14.9, 0, 5.1), .95)
    P.barrel(S, (-15.6, 0, 5.5), .95)
    cart(S, (11.6, 0, 3.7), 158)
    for x, z, y in ((-19.6, 4.9, 6), (-20.4, 5.6, -8)):           # stacked sleepers
        for k in range(6):
            S.add(box(2.2, .16, .22, .02), "wood_dark", (x, .17 * (k // 3), z + .25 * (k % 3)), (0, y, 0), ink=.01)


def buffers(S, at=(1.55, 0, 0)):
    """end of the line: a braced timber block with two iron buffers; low, so that the end-on camera looks over it"""
    S.node("buffers", at)
    A = L.frame(S, (0, 0, 0), 0, "buffers")
    for z in (-.62, .62):
        A(box(.24, .92, .24, .02), "ss_post", (0, 0, z), ink=.015)
        A(box(.16, 1.2, .16, .02), "ss_post", (.80, -.02, z), (0, 0, 48), ink=.012)
        A(cyl(.075, .26, seg=12), "iron", (-.12, .66, z), (0, 0, 90), ink=.01)
        A(cyl(.17, .06, seg=18), "ss_red", (-.36, .66, z), (0, 0, 90), ink=.012)
    A(box(.26, .28, 1.56, .02), "ss_red", (0, .53, 0), ink=.015)
    A(box(.27, .06, 1.58, .01), "ss_white", (0, .64, 0))
    A(box(1.3, .16, .2, .02), "ss_beam", (.5, 0, .62)), A(box(1.3, .16, .2, .02), "ss_beam", (.5, 0, -.62))


RAMP_RUN, RAMP_TOP = 2.60, .40                                    # length on the ground and height of the yard ramp at the wagon


def ramps(S):
    """rampF: gangway from the platform to the far bay. rampN: cleated ramp from the yard up to the near bay. Node origin = middle of the
    edge at the wagon, on the ground. Both stay a little under the bay floor (y .45), so the wagon's side gate (2.8 wide, .6 long) folds
    down flat on top of them: wg_gateN rot x 98, wg_gateF rot x -88. The handrails begin beyond the tip of the folded gate"""
    S.node("rampF", (WX, 0, -1.74))
    A = L.frame(S, (0, 0, 0), 0, "rampF")
    for k in range(8):
        A(box(.17, .045, .725, .008), "wood", (-.66 + .188 * k, .38, -.4075), ink=.008)
    for z in (-.24, -.64):
        A(box(1.56, .07, .09, .008), "ss_beam", (0, .312, z), ink=.008)
        for x in (-.66, .66):
            A(box(.09, .32, .09, .01), "ss_post", (x, 0, z), ink=.008)
    for x in (-.785, .785):
        A(box(.05, .09, .725, .008), "ss_red", (x, .335, -.4075), ink=.008)
    S.node("rampN", (WX, 0, 1.76))
    A = L.frame(S, (0, 0, 0), 0, "rampN")
    n, run, rise = 9, RAMP_RUN, RAMP_TOP - .01
    p, ln = math.degrees(math.atan2(rise, run)), math.hypot(run, rise)
    top = lambda z: RAMP_TOP - rise * z / run
    for x in np.linspace(-.66, .66, 8):
        A(box(.178, .05, ln, .008), "wood", (float(x), top(run / 2) - .051, run / 2), (p, 0, 0), ink=.008)
    for k in range(n):
        z = .70 + (run - .82) * k / (n - 1)                       # none where the gate comes to lie
        A(box(1.42, .035, .06, .008), "ss_beam", (0, top(z) - .008, z), (p, 0, 0), ink=.006)
    for x in (-.80, .80):
        A(box(.07, .16, ln, .01), "ss_beam", (x, top(run / 2) - .172, run / 2), (p, 0, 0), ink=.01)
        for z in (.68, 1.56, 2.44):
            A(box(.07, .80, .07, .01), "ss_post", (x, max(0, top(z) - .10), z), ink=.008)
        A(tube([(x, top(.60) + .72, .60), (x, top(2.52) + .72, 2.52)], .032, 7), "ss_beam", ink=.008)
        A(box(.08, .30, .08, .01), "ss_post", (x * .9, 0, .14), ink=.008)


def engine_shed(S, at=(-29, 0, 9.6), yaw=0):
    """corrugated shed on a stone base, its open end towards +x"""
    A = L.frame(S, at, yaw)
    w, d, h = 10.0, 5.4, 3.3
    A(box(w, .7, .3, .02), "ss_stone", (0, 0, d / 2)), A(box(w, .7, .3, .02), "ss_stone", (0, 0, -d / 2)), A(box(.3, h, d, .02), "ss_ribs", (-w / 2, 0, 0))
    for s in (-1, 1):
        A(box(w, h - .7, .12, .01), "ss_ribs", (0, .7, s * d / 2), ink=.03)
        for x in np.linspace(-w / 2, w / 2, 6):
            A(box(.16, h, .18, .01), "wood_dark", (float(x), 0, s * (d / 2 + .06)), ink=.01)
        for x in (-3, 0, 3):
            A(box(1.2, 1.0, .06, .01), "ss_glass", (x, 1.6, s * (d / 2 + .07)))
            A(box(1.36, .08, .10, .01), "ss_white", (x, 1.54, s * (d / 2 + .09))), A(box(1.36, .08, .10, .01), "ss_white", (x, 2.58, s * (d / 2 + .09)))
            for q in (-.6, 0, .6):
                A(box(.06, 1.04, .08, 0), "ss_white", (x + q, 1.58, s * (d / 2 + .09)))
    A(extrude([(-d / 2, 0), (d / 2, 0), (0, 1.7)], .12), "ss_ribs", (w / 2, h, 0), (0, 90, 0), ink=.02)
    A(box(.16, .24, d + .2, .01), "wood_dark", (w / 2 + .06, h - .12, 0), ink=.015)
    _roof(A, w, d, h, 1.7, "ss_slate", .35)
    A(box(3.0, .5, .8, .02), "wood_dark", (0, h + 1.6, 0), ink=.02)                                    # smoke vent
    for s in (-1, 1):
        A(box(3.3, .07, .7, .01), "ss_slate", (0, h + 2.22, s * .28), (s * 28, 0, 0))
        A(box(1.9, 3.0, .08, .01), "ss_green", (w / 2 + .85, 0, s * (d / 2 + .25)), (0, s * -62, 0), ink=.02)      # open doors
    A(box(w - .4, .04, d - .4, 0), "ss_dark", (0, .0, 0)), A(box(.05, h - .1, d - .3, 0), "ss_dark", (-1.5, .05, 0))
    for k in range(40):                                           # coal heap beside it
        q = np.random.default_rng(k)
        S.add(_stones(3, 1)[0], "ss_tar", (at[0] + 7.6 + q.normal(0, .8), .1 + .5 * math.exp(-q.uniform(0, 3)), at[2] + 3.6 + q.normal(0, .6)), (0, k * 40, 0), q.uniform(.2, .42))


def water_tank(S, at=(-22.6, 0, 6.8)):
    A = L.frame(S, at, 8)
    for x in (-.8, .8):
        for z in (-.8, .8):
            A(box(.2, 3.4, .2, .02), "wood_dark", (x, 0, z), ink=.015)
        A(box(.1, .12, 2.6, .01), "wood_dark", (x, 1.5, 0), (52, 0, 0))
    A(box(2.3, .16, 2.3, .02), "wood_dark", (0, 3.4, 0), ink=.015)
    A(cyl(1.12, 1.5, 1.05, 24), "wood", (0, 3.56, 0), ink=.02)
    for y in (3.7, 4.25, 4.8):
        A(lathe([(1.13, y), (1.15, y + .03), (1.13, y + .07)], 24), "iron")
    A(lathe([(1.22, 5.04), (.001, 5.6)], 24), "ss_slate", ink=.02)
    A(tube([(0, 3.75, -1.05), (0, 3.7, -1.9), (0, 3.4, -2.2), (0, 2.6, -2.25)], .09, 8), "iron", ink=.01)


def signal(S, at=(-17.6, 0, 2.6)):
    A = L.frame(S, at, 0)
    A(box(.18, 5.0, .18, .02), "ss_white", ink=.012)
    A(box(.22, .7, .22, .02), "ss_tar")
    A(cyl(.05, .5, .02, 8), "ss_red", (0, 5.0, 0))
    A(box(.06, .26, 1.3, .01), "ss_red", (.12, 4.4, .62), (-28, 0, 0), ink=.012)
    A(box(.065, .27, .12, 0), "ss_white", (.12, 4.597, .99), (-28, 0, 0))
    A(box(.16, .22, .16, .01), "iron", (.14, 4.2, 0))


# ------------------------------------------------------------------ the farm of the two calves
def gate(S):
    """five-barred timber gate on node `gate`, hinge at GATE, closed towards -x. rot y +95 opens it into the pasture, -95 towards the line"""
    for x in (GATE[0] + .16, GATE[0] - 2.62):
        S.add(box(.24, 1.42, .24, .03), "ss_stone", (x, 0, GATE[1]), ink=.02)
        S.add(lathe([(.17, 0), (.10, .12), (.001, .16)], 8), "ss_stone", (x, 1.42, GATE[1]))
    S.node("gate", (GATE[0], 0, GATE[1]))
    A = L.frame(S, (0, 0, 0), 0, "gate")
    W = 2.42
    for y, t in ((.18, .10), (.40, .09), (.63, .09), (.88, .09), (1.12, .11)):
        A(box(W, t, .045, .01), "wood_grey", (-W / 2 - .02, y, 0), ink=.010)
    for x in (.0, W):
        A(box(.10, 1.22, .08, .012), "wood_grey", (-.02 - x + (.05 if x else -.05), .10, 0), ink=.012)
    A(box(math.hypot(W, .9), .08, .035, .008), "wood_grey", (-W / 2 - .02, .64, .045), (0, 0, -math.degrees(math.atan2(.9, W))), ink=.008)
    A(box(.08, 1.0, .035, .008), "wood_grey", (-W / 2, .2, -.045), ink=.008)
    for y in (.44, 1.16):
        A(box(.42, .05, .012, 0), "iron", (-.20, y - .03, .034))
        A(cyl(.03, .12, seg=8), "iron", (.0, y - .06, 0))
    A(tube([(-W + .02, .98, .04), (-W - .12, .98, .04), (-W - .12, .88, .04)], .014, 5), "iron")


def farm(S):
    x0, x1, z0, z1 = 2.6, 19.0 - 5.6, GATE[1], 20.0
    drywall(S, [(GATE[0] - 2.75, z0), (x0, z0)], seed=1)
    drywall(S, [(x0, z0 + .1), (x0 - .2, 13), (x0, z1)], seed=2, big=1.2)
    drywall(S, [(GATE[0] + .30, z0), (x1, z0 + .2)], seed=3)
    drywall(S, [(x1, z0 + .3), (x1 + .2, 13), (x1, z1)], seed=4, big=1.3)
    drywall(S, [(x0, z1), (x1, z1)], seed=5, big=1.5)
    # shed: stone back and sides, open front towards -z (the gate), thatched lean-to roof
    A = L.frame(S, (9.9, float(H(9.9, 15.4)), 15.4), 180)
    A(box(4.6, 2.2, .35, .03), "ss_white", (0, 0, -1.35), ink=.02)
    for s in (-1, 1):
        A(extrude([(-1.5, 0), (1.5, 0), (1.5, 2.45), (-1.5, 1.95)], .32), "ss_white", (s * 2.2, 0, 0), (0, -90, 0), ink=.02)
        A(box(.16, 2.35, .16, .015), "wood_dark", (s * 2.0, 0, 1.45), ink=.012)
    A(box(.16, 2.35, .16, .015), "wood_dark", (.3, 0, 1.45), ink=.012)
    A(box(4.7, .16, .18, .015), "wood_dark", (0, 2.32, 1.45), ink=.012)
    A(box(5.3, .24, 3.9, .08), "ss_thatch", (0, 2.22, .05), (-10, 0, 0), ink=.02)
    A(box(4.2, .05, 2.6, 0), "ss_hay", (0, .02, .05))
    A(box(4.1, 2.0, .04, 0), "sst_cream", (0, .05, -1.14))
    for k in range(7):
        q = np.random.default_rng(k)
        A(sphere(.5, 12, 8, .7), "ss_hay", (-1.4 + .42 * k + q.normal(0, .1), .2 + .25 * (k % 2), -.7 + q.normal(0, .1)), (0, 50 * k, 0))
    gy = lambda x, z: float(H(x, z))
    hx, hz = 11.7, 11.3                                           # haystack with a rope net, straws sticking out
    A = L.frame(S, (hx, gy(hx, hz), hz), 0)
    q = np.random.default_rng(12)
    t, a_ = q.uniform(0, 1, 1100) ** .8, q.uniform(0, 6.283, 1100)
    R_, Y_ = np.interp(t, [0, .2, .45, .75, .93, 1], [1.27, 1.46, 1.41, .97, .38, .05]), np.interp(t, [0, .2, .45, .75, .93, 1], [0, .5, 1.1, 1.8, 2.25, 2.32])
    up = np.stack([np.cos(a_), .15 + 1.1 * t - .5 * (t < .35), np.sin(a_)], 1) + q.normal(0, .45, (1100, 3))
    S.scatter(G._blade((0, 0, 0), 0, 1.0, .06, .35, 2, 2, .2), "ss_straw", np.stack([hx + np.cos(a_) * R_ * .985, gy(hx, hz) + Y_, hz + np.sin(a_) * R_ * .985], 1), up=up, spin=q.uniform(0, 360, 1100), scale=q.uniform(.18, .38, 1100), color=q.uniform(.7, 1.15, (1100, 1)) * [1, 1, 1], shadow=False)
    A(lathe([(1.25, 0), (1.45, .5), (1.40, 1.1), (.95, 1.8), (.35, 2.25), (.001, 2.32)], 20), "ss_hay", ink=.03)
    for k in range(6):
        a = k * math.pi / 3
        A(tube([(math.cos(a) * r_, y, math.sin(a) * r_) for r_, y in ((.05, 2.36), (.42, 2.24), (1.0, 1.82), (1.45, 1.1), (1.5, .5))], .018, 4), "rope")
    A = L.frame(S, (4.0, gy(4.0, 8.6), 8.6), 90)                  # trough
    A(box(1.5, .42, .52, .04), "ss_stone", ink=.015)
    A(box(1.32, .02, .36, 0), "puddle", (0, .43, 0), shadow=False)
    for x, z, y in ((11.2, 8.4, 0), (11.9, 8.2, 30)):
        churn(S, (x, 0, z), .95)
    A = L.frame(S, (9.4, 0, 9.2), -70)                           # wheelbarrow with hay
    A(box(.9, .30, .6, .03), "wood", (0, .36, 0), ink=.012)
    A(wheel(.24, .06, 8), "wood_dark", (.68, .24, 0), ink=.01)
    A(sphere(.42, 12, 8, .6), "ss_hay", (0, .70, 0))
    for s in (-1, 1):
        A(tube([(.68, .24, s * .12), (-.4, .42, s * .27), (-1.0, .52, s * .29)], .025, 6), "wood_dark")
        A(box(.05, .36, .05, 0), "wood_dark", (-.35, 0, s * .24))


def green(S):
    """grass, flowers, bushes, pebbles"""
    shed = lambda x, z: (np.abs(x - 9.9) < 2.7) & (np.abs(z - 15.2) < 1.8)
    grass = lambda x, z: (yard(x, z) < .30) & ~shed(x, z) & (z > 2) & ~((np.abs(np.asarray(x) + 29) < 6) & (np.abs(np.asarray(z) - 9.6) < 3.4))
    gH = lambda x, z: H(x, z) - .03
    past = lambda x, z: (x > 2.8) & (x < 13.2) & (z > 6.7) & (z < 19.8)
    G.lawn(S, lambda x, z: grass(x, z) & ~past(x, z), gH, box=(-17, 18, 3.4, 15), n=6000, h=.18, seed=3, focus=(-3, 6), fall=9, under=False)
    G._under(S, lambda x, z: grass(x, z) & ~past(x, z) & (yard(x, z) < .12), gH, (-17, 18, 3.4, 15), None, .24)     # finer than the usual layer: soft edges
    G.lawn(S, lambda x, z: grass(x, z) & past(x, z), gH, box=(2.8, 13.2, 6.7, 19.8), n=4300, h=.25, seed=4)
    G.lawn(S, lambda x, z: grass(x, z) & ~((np.abs(x) < 17.5) & (z < 15)) & ~past(x, z), gH, box=(-48, 44, 3, 34), n=1500, h=.42, seed=5, under=False)
    G.lawn(S, lambda x, z: (yard(x, z) < .3) & (z < -5.6) & (z > -7.7), gH, box=(-50, 50, -7.8, -5.5), n=1500, h=.25, seed=6, under=False)
    G.lawn(S, lambda x, z: (yard(x, z) < .3) & (np.abs(z) < 5.4) & (np.abs(z) > 1.9), gH, box=(-48, -20, -5.4, 5.4), n=1400, h=.23, seed=7, under=False)
    for kind, n, sd, bx, ins in (("daisy", 200, 1, (-17, 16, 4, 15), grass), ("dandelion", 100, 2, (-17, 16, 4, 15), grass), ("dandelion", 120, 3, (2.8, 13.2, 6.7, 19.8), lambda x, z: grass(x, z) & past(x, z)),
                                 ("clover", 110, 4, (2.8, 13.2, 6.7, 19.8), lambda x, z: grass(x, z) & past(x, z)), ("poppy", 60, 5, (-16, 2, 6, 14), grass), ("blue", 60, 6, (-30, 20, -7.4, -5.8), lambda x, z: (z < -5.8))):
        G.flowers(S, G.sprinkle(ins, bx, n, sd, .8), kind, gH, s=1.15)
    r = np.random.default_rng(9)
    n = 2600                                                      # pebbles in the yard and along the line
    x, z = r.uniform(-24, 14, n), r.uniform(-2.4, 5, n)
    k = (yard(x, z) > .55) & (r.random(n) < .30 + .6 * (np.abs(z) < 1.2) + .5 * (yard(x, z) < .85))
    x, z = x[k], z[k]
    s = r.uniform(.018, .055, len(x)) * np.where(np.abs(z) < 1.2, 1.3, 1)
    S.scatter(_pebble(5), "gw_pebble", np.stack([x, s * .2, z], 1), rot=r.uniform(0, 360, (len(x), 1)) * [0, 1, 0], scale=np.stack([s, s * .7, s * .85], 1), color=r.uniform(.65, 1.2, (len(x), 1)) * [1, .97, .92], shadow=False)
    x, z = r.uniform(-12, 9, 60000), r.uniform(3.6, 12, 60000)     # rough grass right along the edge of the lawns, so no cut line shows
    k = np.where((yard(x, z) < .34) & np.any([yard(x + .34 * math.cos(a), z + .34 * math.sin(a)) > .34 for a in np.arange(6) * math.pi / 3], 0))[0]
    k = k[(z[k] > 3.6) & ~shed(x[k], z[k])][:1600]
    S.scatter(G._clump(9, 5, .24, .040, .11, .62, 2), "blade", np.stack([x[k], H(x[k], z[k]) - .03, z[k]], 1), rot=np.stack([k * 0, r.uniform(0, 360, len(k)), k * 0], 1), scale=r.uniform(.6, 1.15, len(k)), shadow=False)
    n = 420                                                       # small tufts and lost straws in the gravel
    x, z = r.uniform(-22, 13, n), r.uniform(-2.4, 5.8, n)
    q = yard(x, z)
    k = (q > .45) & (r.random(n) < np.where((np.abs(z) > 1.0) & (q > .97), .10, .75)) & (np.abs(z) > .7)
    S.scatter(G._clump(8, 6, .15, .016, .04, .6, 2), "blade", np.stack([x, x * 0 - .005, z], 1)[k], rot=np.stack([x * 0, r.uniform(0, 360, n), x * 0], 1)[k], scale=r.uniform(.5, 1.1, n)[k], shadow=False)
    n = 500
    x, z = WX + r.normal(0, 2.6, n), 3.2 + r.normal(0, 1.5, n)
    k = (z > 1.9) & (np.abs(x - WX) > .85) & (yard(x, z) > .9)
    S.scatter(box(.20, .006, .010, 0), "ss_straw", np.stack([x, x * 0 + .008, z], 1)[k], rot=np.stack([x * 0, r.uniform(0, 360, n), r.uniform(-3, 3, n)], 1)[k], scale=r.uniform(.5, 1.1, n)[k], shadow=False)
    for x, z, q, b in ((-8.0, 13.4, .9, "yellow"), (-10.2, 14.6, 1.2, "yellow"), (-17.4, 9.0, 1.0, "red"), (1.4, 11.6, .7, "red"), (14.6, 9.8, .9, "yellow"), (14.8, 14.6, 1.1, "red"), (14.4, 6.0, .6, "yellow"), (-40, 6.2, 1.2, "yellow"),
                       (-44, -6.2, 1.3, "yellow"), (-37, -6.6, 1.0, "yellow"), (26, -6.4, 1.0, "yellow")):
        TR.shrub(S, (x, float(H(x, z)) - .05, z), q, int(abs(x * 10)) % 97, b, dense=.22)


def village(S):
    y = lambda x, z: float(H(x, z)) - .05
    terrace(S, (-6, y(-6, 37), 37), 180, ("rose", "cream", "blue", "ochre", "white"), seed=1)
    terrace(S, (26, y(26, 33), 33), 180, ("mint", "white", "lilac"), seed=2)
    terrace(S, (33.5, y(33.5, 13), 13), -90, ("cream", "rose", "white", "blue"), seed=3, flowers=True)
    terrace(S, (30.5, y(30.5, -8) + .2, -4.2), -96, ("ochre", "mint"), seed=4, flowers=True)
    cottage(S, (-27, y(-27, 24), 24), 172), cottage(S, (-14.5, y(-14.5, 22), 21.5), 188, 7.0, doorm="ss_green")
    cottage(S, (-52, y(-52, 12), 11.5), 118, 8.5, doorm="ss_navy"), cottage(S, (-60, y(-60, -9), 24), 100, 8)
    for a, b, s in (((-20, 17.4), (-6, 18.6), 11), ((-48, 7.2), (-37, 7.0), 12), ((19.6, 6), (20.4, 22), 13)):
        drywall(S, [a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + .3), b], .95, s, 1.9)
    # promenade wall between the road end and the beach
    A = L.frame(S, (20.4, -.1, -7.2), 0)
    A(box(18, .95, .5, .03), "ss_stone", ink=.02), A(box(18.2, .14, .7, .03), "ss_white", (0, .95, 0), ink=.015)
    for x in np.linspace(-8.6, 8.6, 9):
        A(box(.5, 1.25, .62, .03), "ss_white", (float(x), 0, 0), ink=.012)
    TR.tree_wall(S, [(-44, 30), (-34, 36), (-23, 38)], h=7.5, seed=5)
    TR.tree_wall(S, [(8, 40), (14, 42), (18, 41)], h=8, seed=6)
    TR.tree_wall(S, [(41, 24), (44, 8), (43, -4)], h=8, seed=7)
    TR.tree_wall(S, [(-78, -4), (-76, 6), (-70, 18)], h=7, seed=8)
    L.telegraph(S, [(-82, 0, -6.6), (-64, 0, -6.6), (-47, 0, -6.6), (-32, 0, -6.6), (-19.6, 0, -6.6)], 6.2, wires=2)


def _crown():
    """a small far tree, radius 1: dark core and pointed leaf tufts"""
    r = np.random.default_rng(77)
    V, I, N = [], [], []
    for i in range(54):
        y = 1 - (i + .5) / 54 * 1.7
        q = math.sqrt(max(0, 1 - y * y))
        d = np.array([math.cos(i * 2.39996) * q, y, math.sin(i * 2.39996) * q])
        a = np.cross(d, [.3, 1, .2])
        a /= np.linalg.norm(a)
        b, c = np.cross(d, a), d * r.uniform(.74, 1.02)
        t, z, k = r.uniform(0, 6.283), r.uniform(.30, .46), len(V)
        for j in range(6):
            u = t + j * math.pi / 3
            V.append(c + (a * math.cos(u) + b * math.sin(u)) * z * (1 if j % 2 else .5) + d * .12 * (j % 2))
            N.append(d * .8 + [0, .5, 0])
        I += [[k, k + j, k + j + 1] for j in range(1, 5)]
    return Mesh(V, I, N)


def _hills(S, mat, seed, r0, r1, h, arc, y, trees=0):
    """rolling land far away that sinks to nothing at both ends of its arc, so no cut edge ever shows"""
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6, 8)
    a = np.radians(np.linspace(*arc, 160))
    end = np.sin(np.clip(np.minimum(a - a[0], a[-1] - a) / .30, 0, 1) * math.pi / 2) ** 1.4
    rows = []
    for t in np.linspace(0, 1, 18):
        f = .5 + .5 * sum(np.sin(a * k * 2.1 + p + t * .9) / k ** .7 for k, p in zip((1, 2, 4, 7, 12), ph)) / 2.2
        R = r0 + (r1 - r0) * t
        rows.append(np.stack([np.sin(a) * R, y + (h * math.sin(math.pi * .5 * min(1, t * 1.25)) * (.25 + .75 * np.clip(f, 0, 1.2)) + 1.5) * end - 1.5, -np.cos(a) * R], 1))
    V = np.array(rows)
    m = sheet(V).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, mat, shadow=False)
    if trees:
        i, j = r.integers(1, 13, trees), r.integers(14, 146, trees)
        k = r.random(trees) < .6                                  # most of them stand in lines along the hedges
        j = np.where(k, (j // 9) * 9, j)
        s = r.uniform(1.5, 3.0, trees)
        S.scatter(_crown(), "ss_faroak", V[i, j] + np.stack([r.uniform(-1.5, 1.5, trees), s * .62, r.uniform(-1.5, 1.5, trees)], 1), rot=r.uniform(0, 360, (trees, 1)) * [0, 1, 0], scale=np.stack([s, s * .85, s], 1), color=r.uniform(.75, 1.2, (trees, 1)) * [1, 1, .9], shadow=False)


def far(S):
    S.mat("ss_faroak", "#4f8a3c", rough=.9, leafy=True)
    _hills(S, "ss_fields", 14, 62, 140, 15, (84, 276), -1.0, trees=110)
    _hills(S, "ss_h2", 5, 145, 230, 34, (62, 298), -3, trees=0)
    _hills(S, "ss_h3", 23, 250, 350, 66, (56, 304), -4)
    _hills(S, "ss_h2", 31, 215, 270, 17, (30, 84), -3)                      # the coast across the bay
    _hills(S, "ss_h3", 37, 330, 400, 34, (17, 74), -4)


def _flying(S, at, yaw, s, bank=0.0):
    """a gliding gull: spindle body, white head, long bent wings with dark tips, tail fan. Flies along its own +x"""
    A = lambda m, mat: S.add(m, mat, at, (0, yaw, 0), s)
    A(lathe([(.001, -.30), (.05, -.22), (.10, -.05), (.095, .10), (.06, .22), (.001, .27)], 12).move((0, 0, 0), (0, 0, -90)), "white")
    A(sphere(.068, 10, 7).move((.27, .035, 0)), "white")
    A(lathe([(.022, 0), (.001, .10)], 6).move((.33, .025, 0), (0, 0, -96)), "yellow")
    A(P.both(sheet(np.array([[(-.26, .01, z * .04), (-.44, .01, z * .11)] for z in (-1, 0, 1)]))), "white")
    for z in (-1, 1):
        A(sphere(.012, 5, 4).move((.31, .055, .05 * z)), "ink")
        t = np.linspace(0, 1, 10)
        y, x = .03 + .20 * np.sin(t * 2.3) + z * bank * .3 * t, .13 + .10 * np.sin(t * math.pi) - .26 * t ** 2
        w = .19 * (1 - .75 * t ** 1.6)
        V = np.stack([np.stack([x + q * w, y + .012 * (q == 0), z * (.06 + .84 * t)], 1) for q in (0, -.5, -1)])
        A(P.both(sheet(V[:, :8])), "ss_wing")
        A(P.both(sheet(V[:, 7:])), "ss_tar")


def seasidehalt(S):
    O._base(S, ("seabright", "seagold"), [-58, 40, .25, 40, -32, 34])
    mats(S)
    S.mat("lamp_glass", "#ffe9b8", rough=.3, emit=.25)
    gH = lambda x, z: H(x, z) - .03
    G.terrain(S, gH, -170, 170, -8.6, 112, step=2.0)
    for x0, x1, z0, z1, st in ((-26, 20, -6.0, 17.6, .36), (-90, -26, -2.6, 2.6, .5)):
        S.add(_grid(x0, x1, z0, z1, st, lambda x, z: H(x, z) - .10 + .10 * _ss(.15, .75, yard(x, z)) - .075 * ((np.asarray(z) > 1.72) & (np.asarray(z) < 5.12) & (np.asarray(x) > -13.6) & (np.asarray(x) < 9.7)), lambda x, z: (x + .6 * np.sin(z * .7), z + .6 * np.sin(x * .4))), "ss_gravel", shadow=False)
    beach(S), ocean(S), headland(S), castle(S)
    platform(S), station(S), yard_things(S), buffers(S), ramps(S), engine_shed(S), water_tank(S), signal(S)
    gate(S), farm(S), green(S), village(S), far(S)
    TN.mats(S)
    TN.line(S, -88, 1.2, detail=(-22, 1.2))
    for k, (n, at, y) in enumerate((("gullA", (-2, 7.5, -26), 0), ("gullB", (9, 10, -34), 120))):       # gulls circling: key them with spin
        S.node(n, at, (0, y, 0))
        S.into = n
        for a, R, h in ((0, 4.5, 0), (2.2, 8.0, 1.9), (4.1, 11.0, -1.5)):
            _flying(S, (math.cos(a) * R, h, math.sin(a) * R), 90 - math.degrees(a) + 180, 1.5, .1 + .2 * (k + h))
        S.into = None
    for n, at in (("wagon", (WX, 0, 0)), ("near", (WX, 0, 2.6)), ("rampfoot", (WX, 0, 4.7)), ("platform", (WX, .45, -3.6)), ("platform_l", (-7.6, .45, -3.7)), ("platform_r", (-.6, .45, -3.7)), ("end", (4.6, 0, 0)),
                  ("yard", (-7.4, 0, 3.6)), ("yard_r", (.4, 0, 3.6)), ("gate", (6.0, 0, 5.4)), ("pasture", (6.0, 0, 8.4)), ("shed", (9.6, 0, 12.6)), ("path", (1.4, 0, 5.0)), ("beach", (-1.0, float(H(-1, -18)), -18.0)), ("shore", (0, float(H(0, -30)), -30)),
                  ("headland", (-19, 9.0, -60))):
        S.spot(n, at)


