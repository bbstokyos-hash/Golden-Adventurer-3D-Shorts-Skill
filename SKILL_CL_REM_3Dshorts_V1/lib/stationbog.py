"""Two places of an old one-rail railway inland. Metres, y up; the line runs along x at z = 0, rail top at y = 1.00 (monorail.py makes the line and the vehicles).

hillstation  a small country station: planked platform on the far side (-z), stone house with a canopy, goods shed, water tower, cobbled yard on the
             near side (+z), a thatched cottage behind a farm gate at the right, town houses and a church behind the buffers at the left end
bog          the open line x -60..60 (and hazy ends beyond): turf banks, turf stacks, dark pools, heather, gorse, a road with a double drawbridge at x = 20
Moving parts: hillstation  rampF, rampN, gate, washing, spout, clock_min, clock_hr;   bog  bridgeN, bridgeF with their ropes and weights (bridge_keys)
The whole places with train, wagon and piano on them are in railcountry.py.
"""
import math

import numpy as np

import land as L
import looks
import outdoors as O
import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, trs, tube



import groundwork as G
import trees as TR
RAIL, DECK = 1.00, .45
vn = G.vn


# ------------------------------------------------------------------ paint
def _lane_tex():
    x = G._clay().astype(np.float32)
    l = x.mean(2, keepdims=True)
    return T.done((x * .30 + l * .70 * np.array([1.16, 1.0, .82], np.float32)) * 1.22)


def _straw_tex(n=1024, seed=711):
    f = .52 + .36 * T.strokes(n, 9000, 90, 4, math.pi / 2, .10, seed) + (T.noise(n, 7, seed, 4) - .5) * .45
    y = np.mgrid[0:n, 0:n][0] / n * 5 % 1                            # five courses of thatch down the slope
    return T.done(T.paint("#c79f56", "#76582e", "#efd391", np.clip(f - .20 * np.exp(-y / .05), 0, 1).astype(np.float32)))


def _rubble_tex(cols, gap, k, seed, n=1024):
    x = T.stones(cols, n, k, seed, gap).astype(np.float32)
    return T.done(x * (.86 + .28 * T.noise(n, 60, seed + 3, 3))[..., None])


def _grain_tex(n=1024, seed=733):
    """sawn, weathered timber: grain along u only, so that a board never looks like several paving stones"""
    f = .50 + .30 * T.strokes(n, 5200, 520, 4, 0, .012, seed) + .22 * T.strokes(n, 260, 760, 16, 0, .01, seed + 1) + (T.noise(n, 5, seed, 3) - .5) * .34
    x = T.paint("#b09068", "#6f5338", "#d9bf97", np.clip(f, 0, 1).astype(np.float32))
    return T.done(x)


def mats(S):
    if "inl_rock" in S.mats:
        return
    G.mats(S), TR.mats(S), L.mats(S)
    S.mats["thatch"].update(rough=1.0, bump=0)                    # matted grass must not glitter against the light
    S.mats["thatch"].pop("gls", None), S.mats["thatch"].pop("nrm", None)
    g = lambda n, f, *a, **k: T.get(S.texdir, "inl_" + n, f, *a, **k)
    S.mat("inl_rubble", "#ffffff", g("rubble1", _rubble_tex, ("#b3a797", "#978d86", "#c9ae8c", "#8c909a", "#bda58f"), "#cfc2a8", 9, 701), 2.7, .95, bump=.9)
    S.mat("inl_ashlar", "#d9cdb6", g("ashlar1", T.blotch, "#e6dcc8", "#b9ab92", "#fff8ea", 1024, 6, 703, 220, "#a79a82"), 1.6, .9, bump=.5)
    S.mat("inl_lime", "#ffffff", g("lime1", T.blotch, "#f6f0e2", "#d8cdb6", "#fffdf6", 1024, 6, 704, 60, "#c9bda4"), 3.0, .95, bump=.4)
    S.mat("inl_slate", "#8792a8", g("slate1", T.blotch, "#d6d6da", "#a3a4ae", "#f6f4f0", 1024, 7, 705, 120, "#ffffff"), .9, .55, bump=.5)
    S.mat("inl_slate_d", "#4c5468", rough=.8)
    S.mat("inl_thatch", "#ffffff", g("thatch2", _straw_tex), 2.2, .95, bump=.9)
    S.mat("inl_straw", "#d9b268", rough=.95)
    S.mat("inl_ballast", "#ffffff", g("ballast1", _rubble_tex, ("#a99c8c", "#87807c", "#bfa88a", "#75737a"), "#5a4c42", 34, 706), 2.0, .95, bump=.9)
    S.mat("inl_rock", "#c4bbae", g("rock1", T.blotch, "#d8d4cc", "#a09a94", "#f8f4ea", 1024, 5, 707, 260, "#e7dd9a"), .8, .95, bump=.7)
    S.mat("inl_dark", "#33282a", rough=.98)
    S.mat("inl_gap", "#75685e", rough=.98)
    S.mat("inl_brick", "#ffffff", S.mats["brick"]["tex"], 1.5, .9, bump=.5)
    S.mat("inl_lane", "#ffffff", g("lane1", _lane_tex), 1.0, .95, bump=.9)
    S.mat("inl_peat", "#ffffff", g("peat1", T.blotch, "#5a3d2d", "#301f1a", "#80593e", 1024, 7, 708, 260, "#9a7452"), 1.8, .95, bump=.9)
    S.mat("inl_turf", "#6b4732", g("turfsod", T.blotch, "#d8c8bc", "#8f7a70", "#fff4e8", 512, 6, 709, 200, "#ffffff"), .5, .98, bump=.8)
    S.mat("inl_green", "#2f6a4e", g("planksg", T.planks, "#e9e6df", 1024, 6, 712, "#8a8a80"), 1.6, .6, bump=.4)
    S.mat("inl_ox", "#ffffff", g("oxide", T.planks, "#a4553a", 1024, 8, 713, "#3f1e18", False), 2.0, .8, bump=.6)
    S.mat("inl_cream", "#f6e9c8", rough=.6)
    S.mat("inl_board", "#ffffff", g("deckgrain", _grain_tex), 1.7, .85, bump=.6)
    S.mat("inl_tin", "#d5dbe2", rough=.32, metal=.55)
    S.mat("inl_brown", "#7a4a2c", rough=.55)
    S.mat("inl_blue", "#4f86b4", rough=.55)
    S.mat("inl_doorred", "#c23a2a", rough=.5)
    S.mat("inl_cloth", "#fff7e8", rough=.95)
    S.mat("inl_glass", "#ffeec0", rough=.15, alpha=.45)
    S.mat("inl_fields", "#e4f5b8", g("fields0", T.fields), 105.0, .95)
    S.mat("inl_core", "#2f6b34", rough=1)
    S.mat("inl_hill2", "#a8d08a", g("fields0", T.fields), 210.0, 1)
    S.mat("inl_hill3", "#86a8c4", rough=1)


# ------------------------------------------------------------------ helpers
class _F:
    """an object's own space: A(mesh, mat, place, turn) one piece, A.put(mesh, mat, places, turns, scales, tones) many copies"""

    def __init__(s, S, at, yaw=0, node=None):
        s.S, s.at, s.yaw, s.node = S, np.asarray(at, float), yaw, node
        s.R = trs((0, 0, 0), (0, yaw, 0))[:3, :3]

    def __call__(s, m, mat, p=(0, 0, 0), r=(0, 0, 0), **k):
        s.S.add(m.move(p, r), mat, s.at, (0, s.yaw, 0), node=s.node, **k)

    def put(s, m, mat, p, rot=(0, 0, 0), scale=1.0, color=None, shadow=True):
        p = np.asarray(p, float).reshape(-1, 3)
        q = np.broadcast_to(np.asarray(rot, float), (len(p), 3)) + [0, s.yaw, 0]
        s.S.scatter(m, mat, p @ s.R.T + s.at, q, scale, color, node=s.node, shadow=shadow)

    def w(s, p):
        return tuple(s.R @ np.asarray(p, float) + s.at)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _tone(r, n, a=.80, b=1.15, hue=.06):
    return np.clip(r.uniform(a, b, (n, 1)) * (1 + r.normal(0, hue, (n, 1)) * [[1, .2, -1]]), .3, 1.6)


def _chunk(seed, b=.17, jit=.09):
    """a rough squared stone, 1 x 1 x 1 round its middle: 44 triangles"""
    r = np.random.default_rng(seed)
    m = box(1, 1, 1, b, base=False)
    _, inv = np.unique(np.round(m.v, 3), axis=0, return_inverse=True)
    v = m.v + r.normal(0, jit * .6, (inv.max() + 1, 3))[inv.ravel()]
    return Mesh(v, m.i, uv=m.uv + r.uniform(0, 3, 2))


def _slab(w, h, d, seed=0):
    """plain board: 12 triangles, its own patch of the texture"""
    m = box(w, h, d, 0)
    m.uv = m.uv + np.random.default_rng(seed).uniform(0, 5, 2)
    m.e = []
    return m


def _own(m, k):
    """the same mesh with its own patch of the texture"""
    m.uv = m.uv + np.random.default_rng(900 + k).uniform(0, 5, 2)
    return m


def _yaw(d):
    return math.degrees(math.atan2(-d[1], d[0]))


def drywall(S, path, h=1.05, w=.52, seed=1, H=None, size=(.36, .19), node=None, moss=True):
    """dry stone wall along (x, z) points: a dark core, rough stones in courses on both faces, upright cope stones. About 1,700 triangles a metre"""
    mats(S)
    r = np.random.default_rng(seed + 40)
    H = H or G._flat
    p = np.asarray(path, float)
    X, Rr, Sc = [], [], []
    for a, b in zip(p, p[1:]):
        n = float(np.hypot(*(b - a)))
        d = (b - a) / n
        s = np.array([-d[1], d[0]])
        yaw = _yaw(d)
        m = max(1, int(n / 2.0))
        for k in range(m):                                         # the core follows the ground in short pieces
            c = a + d * n * (k + .5) / m
            y = float(H(np.array([c[0]]), np.array([c[1]]))[0])
            S.add(box(n / m + .06, h - .02, w * .74, .02), "inl_gap", (c[0], y - .08, c[1]), (0, yaw, 0), node=node)
        rows = max(2, int(h / size[1]))
        for j in range(rows):
            k = max(1, int(n / size[0]))
            for sd in (-1, 1):
                u = (np.arange(k) + .5 + (.5 if j % 2 else 0) + r.uniform(-.2, .2, k)) / k * n
                u = np.clip(u, .1, n - .1)
                off = sd * w * .5 * (1 - .22 * (j + .5) / rows) + r.uniform(-.03, .03, k)
                q = a + d * u[:, None] + s * off[:, None]
                X.append(np.stack([q[:, 0], H(q[:, 0], q[:, 1]) + (j + .5) * h / rows + r.uniform(-.015, .015, k), q[:, 1]], 1))
                Rr.append(np.stack([r.uniform(-6, 6, k), yaw + r.uniform(-7, 7, k), r.uniform(-6, 6, k)], 1))
                Sc.append(np.stack([size[0] * r.uniform(.82, 1.28, k), h / rows * r.uniform(.92, 1.18, k), r.uniform(.20, .30, k)], 1))
        k = max(1, int(n / (size[0] * .55)))
        u = (np.arange(k) + .5) / k * n
        q = a + d * u[:, None]
        X.append(np.stack([q[:, 0], H(q[:, 0], q[:, 1]) + h + .08, q[:, 1]], 1))
        Rr.append(np.stack([r.uniform(-8, 8, k), yaw + r.uniform(-9, 9, k), r.uniform(-20, 20, k)], 1))
        Sc.append(np.stack([size[0] * r.uniform(.38, .55, k), size[1] * r.uniform(1.2, 1.7, k), w * r.uniform(.72, .95, k)], 1))
    X, Rr, Sc = np.vstack(X), np.vstack(Rr), np.vstack(Sc)
    k = r.integers(0, 4, len(X))
    col = _tone(r, len(X), .66, 1.14, .05)
    for j in range(4):
        S.scatter(_chunk(j + seed % 5 * 4), "inl_rock", X[k == j], Rr[k == j], Sc[k == j], col[k == j], node=node)
    if moss:
        tot = float(np.hypot(*np.diff(p, axis=0).T).sum())
        q = _walk(p, int(tot * 8), r, w * .5 + .10, .10)
        clumps(S, q[:, 0], q[:, 1], H, .30, seed=seed + 7, node=node)


def _walk(p, n, r, off, jit=.05):
    """n places along both sides of a line"""
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = r.uniform(0, s[-1], n)
    q = np.stack([np.interp(u, s, p[:, k]) for k in (0, 1)], 1)
    i = np.clip(np.searchsorted(s, u) - 1, 0, len(p) - 2)
    d = (p[i + 1] - p[i]) / np.maximum(s[i + 1] - s[i], 1e-6)[:, None]
    return q + np.stack([-d[:, 1], d[:, 0]], 1) * (np.where(r.random(n) < .5, -1, 1) * off + r.normal(0, jit, n))[:, None]


def clumps(S, x, z, H=None, h=.3, mat="blade", seed=1, tone=((1.25, 1.06, .6), (.74, .95, .95)), node=None, wide=1.0, nb=5):
    """separate tufts of grass, reeds or rushes: 10 to 15 triangles each"""
    r = np.random.default_rng(seed + 60)
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = len(x)
    y = (H or G._flat)(x, z)
    t = np.clip(vn(x, z, 2.4, seed) + r.normal(0, .16, n), 0, 1)[:, None]
    c = (np.array(tone[0]) * t + np.array(tone[1]) * (1 - t)) * r.uniform(.78, 1.12, (n, 1))
    s = h / .22 * r.uniform(.7, 1.3, n)
    k = r.integers(0, 3, n)
    for j in range(3):
        q = k == j
        S.scatter(G._clump(900 + j, nb, .22, .024, .058, .42, 2), mat, np.stack([x, y - .01, z], 1)[q], up=G._tilt(r, n, .14)[q], spin=r.uniform(0, 360, int(q.sum())),
                  scale=np.stack([s ** .5 * wide, s, s ** .5 * wide], 1)[q], color=c[q], node=node, shadow=False)


def _terr(S, H, xs, zs, mat, node=None, inside=None):
    """ground over uneven rows of x and z; its picture is bent so that no repeat lines up"""
    X, Z = np.meshgrid(np.unique(np.round(xs, 3)), np.unique(np.round(zs, 3)))
    m = G._up(sheet(np.stack([X, H(X, Z), Z], 2)))
    x, z = m.v[:, 0], m.v[:, 2]
    if inside is not None:
        k = np.broadcast_to(np.asarray(inside(x, z), bool), len(x))
        m = Mesh(m.v, m.i[k[m.i].all(1)], m.n)
    a, b = .83 * x - .56 * z, .56 * x + .83 * z
    m.uv = np.stack([a + 2.1 * np.sin(b * .19 + 1) + np.sin(a * .33 + b * .12), b + 2.3 * np.sin(a * .16 + 2) + .9 * np.sin(b * .37 - a * .10)], 1)
    S.add(m, mat, shadow=False, node=node)


def _crowns(nt=60):
    """a small far tree of radius 1: dark core and pointed tufts (nt of them)"""
    r = np.random.default_rng(77)
    V, I, N = [], [], []
    for i in range(nt):
        y = 1 - (i + .5) / nt * 1.8
        g = math.sqrt(max(0, 1 - y * y))
        d = np.array([math.cos(i * 2.39996) * g, y, math.sin(i * 2.39996) * g])
        a = np.cross(d, [.3, 1, .2])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        c, t, z = d * r.uniform(.80, 1.02), r.uniform(0, 6.283), r.uniform(.28, .42) * (60 / nt) ** .5
        k = len(V)
        for j in range(8):
            q, rr = t + j * math.pi / 4, z * (1 if j % 2 else .52)
            V.append(c + (a * math.cos(q) + b * math.sin(q)) * rr + d * .10 * (j % 2))
            N.append(d * .8 + [0, .5, 0])
        I += [[k, k + j, k + j + 1] for j in range(1, 7)]
    V, N = np.array(V), np.array(N)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return [(sphere(.84, 8, 6, .92), "inl_core"), (Mesh(V, np.array(I), N, V[:, [0, 2]] * .5), "leaf_bg")]


def _ballast(S, x0, x1, half=1.52, n=1500, seed=3, H=None, near=1e9):
    """the bed of the line: broken stone at y = 0 with loose pieces along it, weeds at its rims"""
    r = np.random.default_rng(seed)
    f = lambda x, z: np.zeros(np.shape(x)) - .05 * _smooth((np.abs(z) - half + .25 + .22 * (vn(x, z, .8, 5) - .5) * 2) / .3)
    _terr(S, f, np.arange(x0, x1 + .1, .7), np.r_[np.linspace(-half - .35, -half + .4, 7), 0, np.linspace(half - .4, half + .35, 7)], "inl_ballast")
    x, z = r.uniform(x0, x1, n), np.clip(r.normal(0, .8, n), -half, half)
    s = r.uniform(.03, .075, n)
    for j in range(2):
        q = np.arange(n) % 2 == j
        S.scatter(_chunk(60 + j, .22, .12), "inl_rock", np.stack([x, s * .25, z], 1)[q], np.stack([r.uniform(-30, 30, n), r.uniform(0, 360, n), r.uniform(-30, 30, n)], 1)[q], (np.stack([s * 1.3, s * .8, s], 1) * 1.3)[q], _tone(r, n, .55, 1.1)[q], shadow=False)
    m = int((min(x1, near) - max(x0, -near)) * 7)
    x = r.uniform(max(x0, -near), min(x1, near), m)
    clumps(S, x, r.choice([-1, 1], m) * (half + r.normal(.04, .14, m)), None, .22, seed=seed)
    m //= 5
    clumps(S, r.uniform(x0, x1, m), r.choice([-1, 1], m) * r.uniform(.75, 1.4, m), None, .12, seed=seed + 1)


# ------------------------------------------------------------------ buildings
def _roof(A, w, d, y0, rise, over=.35, side=.30, mat="slate", y_off=0.0, seed=1):
    """two slopes. mat slate: every slate is a piece of its own; tin: ribbed iron sheets; plain: painted slates for far houses"""
    r = np.random.default_rng(seed)
    e = d / 2 + over
    p = math.atan2(rise, d / 2)
    top = y0 + rise + .10
    ye = top - math.tan(p) * e
    s = math.hypot(e, top - ye)
    dg = math.degrees(p)
    for z in (-1, 1):
        V = np.array([[(x, ye, z * e), (x, top, 0)] for x in (-w / 2 - side, w / 2 + side)])
        m = sheet(V).outward((0, 0, 0))
        m.uv = np.array([[q[0], 0 if abs(q[2]) > .01 else s] for q in m.v])
        A(m, {"slate": "inl_slate_d", "tin": "ribs_red", "plain": "roof_grey"}[mat], ink=.03)
        A(sheet(V - [0, .13, 0]).outward((0, 99, 0)), "inl_brown")
        A(box(w + side * 2, .14, .06, .01), "inl_cream", (0, ye - .14, z * e), ink=.010)
        for x in (-1, 1):                                          # barge boards
            A(box(.07, .24, s, .01), "inl_cream", (x * (w / 2 + side), (ye + top) / 2 - .17, z * e / 2), (z * dg, 0, 0), ink=.010)
        if mat == "slate":
            n, k = int(s / .235), int((w + side * 2) / .30)
            j, i = np.meshgrid(np.arange(n), np.arange(k + 1), indexing="ij")
            x = -w / 2 - side + (i + .5 * (j % 2)) * (w + side * 2) / k
            ok = np.abs(x) < w / 2 + side - .10
            x, j = x[ok], j[ok]
            u = (j + .62) * s / n                                 # metres up from the eave
            c = np.stack([x + r.normal(0, .006, len(x)), ye + u * math.sin(p), z * (e - u * math.cos(p))], 1) + np.array([0, math.cos(p), z * math.sin(p)]) * .030
            g = r.integers(0, 3, len(x))
            col = _tone(r, len(x), .74, 1.16, .05)
            for q in range(3):
                h = g == q
                rot = np.stack([np.full(h.sum(), dg - 3.2) + r.normal(0, .7, h.sum()), np.full(h.sum(), 0.0 if z > 0 else 180.0), r.normal(0, .8, h.sum())], 1)
                A.put(_slab(.288, .020, .335, q), "inl_slate", c[h], rot, 1.0, col[h])
        elif mat == "tin":
            for x in np.linspace(-w / 2 - side, w / 2 + side, max(2, int(w / .9))):
                A(box(.05, .035, s, .008), "ribs_red", (x, (ye + top) / 2, z * e / 2), (z * dg, 0, 0))
    n = int((w + side * 2) / .36)
    for k in range(n):                                             # ridge tiles
        A(lathe([(.13, 0), (.14, .34)], 8, True, 180).move((0, 0, 0), (0, 0, -90)), "clay" if mat == "slate" else "inl_slate_d", (-w / 2 - side + k * .36, top + .01, 0), (0, 0, 0), ink=.006)
    return ye, top, e


def _walls(A, w, d, h, rise, mat, base=.0, tile=1.0):
    g = extrude([(-d / 2, base), (d / 2, base), (d / 2, h), (0, h + rise), (-d / 2, h)], w).move((0, 0, 0), (0, 90, 0))
    g.uv = np.where(np.abs(g.n[:, :1]) > .5, g.v[:, [2, 1]], g.v[:, [0, 1]]) * tile
    A(g, mat, ink=.03)


def _quoins(A, w, d, h, mat="inl_ashlar", step=.42):
    for x in (-1, 1):
        for z in (-1, 1):
            for k in range(int(h / step)):
                a, b = (.52, .30) if k % 2 else (.30, .52)
                A(box(a, step - .03, b, .025), mat, (x * (w / 2 - a / 2 + .035), k * step + .01, z * (d / 2 - b / 2 + .035)), ink=.008)


def _chimney(A, x, z, y0, y1, w=.75, d=.55, mat="inl_rubble", pots=2):
    A(box(w, y1 - y0, d, .02), mat, (x, y0, z), ink=.02)
    A(box(w + .14, .10, d + .14, .02), "inl_ashlar", (x, y1 - .28, z), ink=.01)
    A(box(w + .20, .14, d + .20, .02), "inl_ashlar", (x, y1, z), ink=.012)
    for q in np.linspace(-w * .25, w * .25, pots) if pots > 1 else (0,):
        A(lathe([(.09, 0), (.12, .05), (.095, .10), (.09, .34), (.12, .36), (.12, .41), (.08, .41), (.08, .2)], 12), "clay", (x + q, y1 + .14, z), ink=.008)
    return y1 + .55


def _win(A, x, y, z, w=1.0, h=1.5, yaw=0, frame="inl_cream", sur="inl_ashlar", bars=(2, 3)):
    """window in a dressed stone surround, set on the wall"""
    q = trs((x, y, z), (0, yaw, 0))
    B = lambda m, mt, p, **k: A(m, mt, (q @ [*p, 1])[:3], (0, yaw, 0), **k)
    for s in (-1, 1):
        for k in range(int(h / .36) + 1):
            t = .24 if k % 2 else .16
            B(box(t, .34, .10, .015), sur, (s * (w / 2 + t / 2 + .02), min(k * .36, h - .30), .02), ink=.006)
    B(box(w + .50, .26, .12, .02), sur, (0, h + .03, .02), ink=.008)
    B(box(w + .36, .12, .24, .02), sur, (0, -.13, .05), ink=.008)
    L.window(A, x, y, z, w, h, frame, yaw=yaw, bars=bars)


def _door(A, x, y, z, w=1.0, h=2.15, mat="inl_green", light=True, sur="inl_ashlar"):
    for s in (-1, 1):
        for k in range(int((h + .4) / .38)):
            t = .28 if k % 2 else .18
            A(box(t, .36, .10, .015), sur, (x + s * (w / 2 + t / 2 + .09), y + k * .38, z + .02), ink=.006)
    A(box(w + .74, .28, .13, .02), sur, (x, y + h + (.46 if light else .10), z + .02), ink=.008)
    L.door(A, x, y, z + .02, w, h, mat, "inl_cream", glass=False)
    if light:
        A(box(w + .16, .40, .06, .01), "inl_cream", (x, y + h + .08, z + .03), ink=.008)
        A(Mesh([(x - w / 2, y + h + .15, z + .075), (x + w / 2, y + h + .15, z + .075), (x + w / 2, y + h + .42, z + .075), (x - w / 2, y + h + .42, z + .075)], [[0, 1, 2], [0, 2, 3]], uv=[[0, .5], [1, .5], [1, .8], [0, .8]]), "window", shadow=False)
        for q in (-.17, .17):
            A(box(.03, .3, .03, .004), "inl_cream", (x + q * w, y + h + .13, z + .085))
    A(box(w + .5, .12, .42, .02), "inl_ashlar", (x, y - .10, z + .16), ink=.01)


def basket(S, at, r=.27, seed=1, colors=("red", "pink", "white"), drop=.55):
    """hanging basket: wire bowl with moss, three chains, a round of flowers"""
    A = _F(S, at)
    A(lathe([(.02, -r * .82), (r * .55, -r * .66), (r * .88, -r * .30), (r * .96, 0), (r * .2, .02)], 14), "gw_moss", ink=.008)
    a = np.linspace(0, 2 * math.pi, 17)
    for k, y in ((.98, 0), (.80, -r * .42)):
        A(tube(np.stack([np.cos(a) * r * k, np.full(17, y), np.sin(a) * r * k], 1), .012, 5), "iron")
    for k in range(3):
        q = k * 2.094
        A(tube([(math.cos(q) * r * .95, 0, math.sin(q) * r * .95), (0, drop, 0)], .007, 4), "iron")
    TR.shrub(S, (at[0], at[1] + .0, at[2]), r * 1.12, seed, colors[seed % len(colors)], squash=.62)
    g = np.random.default_rng(seed + 5)                            # trailing leaves and blossom
    n = 26
    b = g.uniform(0, 6.283, n)
    p = np.stack([np.cos(b) * r * 1.02, -g.uniform(0, r * 1.25, n), np.sin(b) * r * 1.02], 1)
    m = TR._roses(TR._OVAL, 5, 1, 9)[0]
    A.put(m, "leaf_shrub", p, np.stack([g.uniform(40, 110, n), np.degrees(-b) + 90, g.uniform(0, 360, n)], 1), .13, _tone(g, n, .7, 1.2))
    A.put(TR._flower(7, 5, 26), TR._petals(S, colors[(seed + 1) % len(colors)]), p[::3] * [1.06, 1, 1.06], np.stack([np.full(len(p[::3]), 70.), np.degrees(-b[::3]) + 90, g.uniform(0, 360, len(p[::3]))], 1), .13)


def lamp(S, at, yaw=0, h=2.9):
    """cast iron platform lamp with a glazed lantern"""
    A = _F(S, at, yaw)
    A(lathe([(.17, 0), (.17, .10), (.12, .16), (.13, .30), (.075, .42), (.06, .55), (.075, .60), (.05, .66), (.042, h - .5), (.075, h - .46), (.045, h - .40), (.035, h - .06), (.12, h), (.12, h + .03)], 14), "inl_green", ink=.012)
    A(tube([(-.34, h - .62, 0), (.34, h - .62, 0)], .018, 6), "inl_green")
    for x in (-.34, .34):
        A(sphere(.035, 8, 5), "brass", (x, h - .62, 0))
    A(lathe([(.105, 0), (.17, .40)], 6, False), "inl_glass", (0, h + .03, 0), shadow=False)
    for k in range(6):
        q = k * math.pi / 3
        A(tube([(math.cos(q) * .108, h + .03, math.sin(q) * .108), (math.cos(q) * .175, h + .43, math.sin(q) * .175)], .011, 5), "iron")
    A(lathe([(.21, h + .42), (.19, h + .47), (.08, h + .60), (.07, h + .67), (.09, h + .69), (.03, h + .74), (.001, h + .82)], 12), "inl_green", ink=.010)
    A(sphere(.05, 9, 6, 1.4), "lamp_on", (0, h + .20, 0), shadow=False)
    S.lamp(A.w((0, h + .1, .3)), "#ffc57a", 5, 8)


def churn(S, at, yaw=0, s=1.0, node=None):
    A = _F(S, at, yaw, node)
    A(lathe([(.001, 0), (.19, 0), (.205, .02), (.20, .06), (.205, .10), (.20, .13), (.195, .46), (.205, .47), (.195, .49), (.125, .63), (.115, .72), (.15, .77), (.15, .79), (.13, .79)], 22).move(scale=s), "inl_tin", ink=.012)
    A(lathe([(.152, .765), (.156, .80), (.06, .825), (.05, .86), (.02, .865), (.001, .865)], 18).move(scale=s), "inl_tin", ink=.008)
    for q in (-1, 1):
        A(tube(np.array([(q * .195, .45, 0), (q * .27, .47, 0), (q * .28, .56, 0), (q * .17, .585, 0)]) * s, .013 * s, 6), "steel_grey", ink=.005)
    A(box(.14 * s, .09 * s, .012, .004), "brass", (0, .30 * s, .200 * s), ink=.004)


def trunk(S, at, yaw=0, w=.85, h=.46, d=.48, col="inl_brown", node=None):
    """travelling trunk with straps, corners and a lock"""
    A = _F(S, at, yaw, node)
    A(box(w, h * .72, d, .03), col, ink=.014)
    A(box(w + .02, h * .28, d + .02, .05), col, (0, h * .73, 0), ink=.012)
    for x in (-w * .28, w * .28):
        A(box(.055, h + .02, d + .05, .012), "wood_dark", (x, 0, 0), ink=.006)
        A(box(.08, .05, .02, .004), "brass", (x, h * .62, d / 2 + .030))
    for x in (-1, 1):
        for y in (0, h * .60):
            for z in (-1, 1):
                A(box(.09, .09, .09, .02), "brass", (x * (w / 2 - .03), y, z * (d / 2 - .03)))
    A(box(.11, .09, .03, .006), "brass", (0, h * .62, d / 2 + .012), ink=.004)
    A(tube([(-.10, h * .45, d / 2 + .01), (-.08, h * .40, d / 2 + .06), (.08, h * .40, d / 2 + .06), (.10, h * .45, d / 2 + .01)], .012, 5), "wood_dark")


def _spoked(A, p, r=.5, w=.07, n=10, mat="wood_red", rim="iron"):
    """wooden wheel, axle along z"""
    x, y, z = p
    a = np.linspace(0, 2 * math.pi, 33)
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    A(tube(ring * (r - .035), .038, 7).move(scale=(1, 1, w / .076)), mat, p, ink=.010)
    A(tube(ring * r, .018, 6).move(scale=(1, 1, w / .036)), rim, p)
    A(cyl(.085, .22, .07, 14).move((0, 0, -.11), (90, 0, 0)), mat, p, ink=.010)
    A(cyl(.04, .26, seg=10).move((0, 0, -.13), (90, 0, 0)), rim, p)
    for k in range(n):
        q = k * 2 * math.pi / n
        A(tube([(0, 0, 0), (math.cos(q) * (r - .05), math.sin(q) * (r - .05), 0)], [.028, .019], 6), mat, p)


def trolley(S, at, yaw=0, node=None):
    """flat station barrow with two wheels, legs and handles; its top is at y = .52"""
    A = _F(S, at, yaw, node)
    for z in (-.33, .33):
        A(tube([(-.85, .47, z), (.7, .47, z), (1.25, .66, z * .85)], .035, 7), "wood_dark", ink=.010)
        A(box(.06, .44, .06, .01), "wood_dark", (.55, 0, z), ink=.008)
        _spoked(A, (-.45, .30, z * 1.36), .30, .055, 8, "wood_red")
    for k in range(9):
        A(_own(box(.155, .035, .84, .008), 30 + k), "inl_board", (-.78 + k * .175, .485, 0), ink=.006)
    A(tube([(-.45, .30, -.48), (-.45, .30, .48)], .022, 6), "iron")
    A(tube([(.55, .16, -.33), (.55, .16, .33)], .02, 6), "wood_dark")


def sod(n=4):
    """turf bricks as cut and dried, .28 long"""
    out = []
    for k in range(n):
        r = np.random.default_rng(300 + k)
        m = box(.29, .10, .12, 0, base=False)
        _, inv = np.unique(np.round(m.v, 3), axis=0, return_inverse=True)
        m = Mesh(m.v + r.normal(0, .011, (inv.max() + 1, 3))[inv.ravel()], m.i, uv=m.uv + r.uniform(0, 2, 2))
        out.append(m)
    return out


def _sods(A, p, rot, r, a=.62, b=1.25, s=1.0):
    p, rot = np.asarray(p, float), np.asarray(rot, float)
    k = r.integers(0, 4, len(p))
    c = _tone(r, len(p), a, b, .07)
    for j, m in enumerate(sod()):
        A.put(m, "inl_turf", p[k == j], rot[k == j], s * r.uniform(.88, 1.12, (int((k == j).sum()), 3)), c[k == j])


def turf_stack(S, at, yaw=0, L_=3.0, w=1.3, h=1.35, seed=1, node=None):
    """a clamp of dried turf: laid outer rows, sloping sides, a rounded heap on top. About 90 triangles for a tenth of a metre"""
    mats(S)
    A = _F(S, at, yaw, node)
    r = np.random.default_rng(seed + 80)
    A(extrude([(-w / 2 + .05, 0), (w / 2 - .05, 0), (w / 2 - .17, h - .02), (0, h + .24), (-w / 2 + .17, h - .02)], L_ - .2).move((0, 0, 0), (0, 90, 0)), "inl_dark")
    P_, R_ = [], []
    rows = int(h / .105)
    for j in range(rows):
        y, k = (j + .5) * h / rows, .14 * (j + .5) / rows
        for sd in (-1, 1):                                         # sods lie with their ends or sides outwards, row by row
            stp = .150 if j % 2 else .300
            for x in np.arange(-L_ / 2 + stp / 2 + k * .5, L_ / 2 - k * .5, stp):
                P_.append((x + r.normal(0, .012), y, sd * (w / 2 - k - .06 + r.normal(0, .015))))
                R_.append((r.normal(0, 3), (90 if j % 2 else 0) + r.normal(0, 5), r.normal(0, 3)))
            for z in np.arange(-w / 2 + k + .12, w / 2 - k - .05, stp):
                P_.append((sd * (L_ / 2 - k - .04 + r.normal(0, .015)), y, z))
                R_.append((r.normal(0, 3), (0 if j % 2 else 90) + r.normal(0, 5), r.normal(0, 3)))
    n = int(L_ * w * 34)
    x, z = r.uniform(-L_ / 2 + .1, L_ / 2 - .1, n), r.uniform(-w / 2 + .14, w / 2 - .14, n)
    P_ += list(np.stack([x, h + .30 * (1 - np.abs(z) / (w / 2 - .1)) + r.normal(0, .03, n), z], 1))
    R_ += list(np.stack([r.uniform(-28, 28, n), r.uniform(0, 360, n), r.uniform(-24, 24, n)], 1))
    n = int(L_ * 7)
    q = r.choice([-1, 1], n)
    P_ += list(np.stack([r.uniform(-L_ / 2, L_ / 2, n), np.full(n, .05), q * (w / 2 + np.abs(r.normal(.08, .16, n)))], 1))
    R_ += list(np.stack([r.uniform(-8, 8, n), r.uniform(0, 360, n), r.uniform(-8, 8, n)], 1))
    _sods(A, P_, R_, r)


def cart(S, at, yaw=0, load="turf", node=None, tilt=0):
    """two-wheeled farm cart, shafts towards +x resting on a prop; load: turf, hay or None"""
    mats(S)
    A = _F(S, at, yaw, node)
    for z in (-.55, .55):
        A(tube([(-1.0, .74, z), (.9, .74, z), (2.35, .62, z * .75)], .045, 8), "wood_dark", ink=.012)
        _spoked(A, (0, .60, z * 1.38), .60, .075, 12, "inl_doorred")
        for x in (-.95, -.3, .3, .9):
            A(box(.06, .50, .05, .01), "wood_dark", (x, .80, z * 1.06), ink=.007)
        for y in (.86, 1.02, 1.18):
            A(box(1.95, .12, .035, .008), "wood_teal", (0, y, z * 1.02), ink=.007)
    for k in range(10):
        A(box(.19, .035, 1.12, .008), "wood", (-.90 + k * .2, .79, 0), ink=.005)
    for x in (-.97, .95):
        for y in (.86, 1.02, 1.18):
            A(box(.035, .12, 1.08, .008), "wood_teal", (x, y, 0), ink=.007)
    A(tube([(0, .60, -.80), (0, .60, .80)], .035, 8), "iron")
    A(tube([(1.7, .64, .40), (1.75, 0, .44)], .03, 6), "wood_dark", ink=.008)
    A(tube([(1.7, .64, -.40), (1.75, 0, -.44)], .03, 6), "wood_dark", ink=.008)
    r = np.random.default_rng(int(abs(at[0]) * 10) + 3)
    if load == "turf":
        A(box(1.8, .42, .98, .08), "inl_dark", (0, .82, 0))
        n = 150
        x, z = r.uniform(-.85, .85, n), r.uniform(-.46, .46, n)
        _sods(A, np.stack([x, 1.24 + .34 * (1 - (x / .95) ** 2) * (1 - (z / .62) ** 2) + r.normal(0, .03, n), z], 1), np.stack([r.uniform(-26, 26, n), r.uniform(0, 360, n), r.uniform(-26, 26, n)], 1), r)
        A(sphere(1, 12, 6, 1).move(scale=(.86, .40, .44)), "inl_dark", (0, 1.18, 0))
    elif load == "hay":
        haystack(S, A.w((0, 1.0, 0)), .80, .95, 5, node, sx=1.2)


def haystack(S, at, r0=1.5, h=2.4, seed=1, node=None, sx=1.0, ropes=False):
    """a cock of hay: shaggy straw over a rounded heap"""
    A = _F(S, at, 0, node)
    r = np.random.default_rng(seed + 90)
    prof = np.array([(.92, 0), (1.0, .14), (.95, .36), (.74, .62), (.42, .85), (.14, .97), (.001, 1.0)])
    A(lathe(prof * [r0 * .95, h * .97], 18).move(scale=(sx, 1, 1)), "inl_thatch", ink=.02)
    n = int(520 * r0 * h / 2)
    t, b = r.random(n) ** 1.2, r.uniform(0, 6.283, n)
    q = np.interp(t, prof[:, 1], prof[:, 0]) * r0
    p = np.stack([np.cos(b) * q * sx, t * h, np.sin(b) * q], 1)
    up = np.stack([np.cos(b) * .75, -.9 + .5 * r.random(n), np.sin(b) * .75], 1)
    c = _tone(r, n, .75, 1.3)
    for j in range(2):
        k = np.arange(n) % 2 == j
        S.scatter(G._clump(930 + j, 4, .30, .016, .08, .30, 1), "straw", p[k] + A.at, up=up[k], spin=r.uniform(0, 360, int(k.sum())), scale=r.uniform(.8, 1.4, int(k.sum())), color=c[k], node=node)
    if ropes:
        for k in range(3):
            q = k * 1.047
            A(tube([(math.cos(q) * r0 * u * 1.02, h * np.interp(abs(u), prof[::-1, 0], prof[::-1, 1]) + .03, math.sin(q) * r0 * u * 1.02) for u in np.linspace(-.98, .98, 17)], .018, 5), "rope")
            for s in (-1, 1):
                A(_chunk(3).move(scale=.17), "inl_rock", (math.cos(q) * r0 * s * 1.05, h * .10, math.sin(q) * r0 * s * 1.05))


def cottage(S, at, yaw=0, w=7.4, d=4.4, h=2.25, seed=1, detail=True, door="inl_doorred", frame="inl_blue"):
    """whitewashed cabin with a thick rounded thatch, half door and small deep windows; front towards its own +z"""
    mats(S)
    A = _F(S, at, yaw)
    r = np.random.default_rng(seed + 20)
    rise = d * .44
    prof = lambda u: h + .10 + rise * (1 - np.abs(u) ** 1.7 / (1 + .15 * np.abs(u)) * 1.15)
    u = np.linspace(-.97, .97, 15)
    pol = [(-d / 2, 0), (d / 2, 0)] + [(q * d / 2, float(prof(q)) - .06) for q in u[::-1]]
    g = extrude(pol, w).move((0, 0, 0), (0, 90, 0))
    g.uv = np.where(np.abs(g.n[:, :1]) > .5, g.v[:, [2, 1]], g.v[:, [0, 1]])
    A(g, "inl_lime", ink=.03)
    A(box(w + .10, .34, d + .10, .03), "inl_rock", ink=.012)
    ev = 1.24                                                      # how far the thatch reaches over, in half depths
    u = np.linspace(-ev, ev, 33)
    X = np.linspace(-w / 2 - .22, w / 2 + .22, 25)
    sagx = .05 * np.sin(X * 1.7 + seed) - .16 * (np.abs(X) / (w / 2 + .22)) ** 10
    top = np.stack([np.stack([np.full(33, x), prof(u) + .22 + s, u * d / 2], 1) for x, s in zip(X, sagx)])
    m = sheet(top).outward((0, -9, 0))
    m.uv = np.stack([m.v[:, 0], np.tile(np.abs(u) * d * .62, len(X))], 1)
    A(m, "inl_thatch", ink=.02)
    sec = [(q * d / 2, float(prof(q)) + .19) for q in u] + [(q * d / 2, float(prof(q)) - .10) for q in u[::-1]]
    A(extrude(sec, w + .42).move((0, 0, 0), (0, 90, 0)), "inl_thatch")
    n = int(w * 90)                                                # straw ends along eaves, gables and ridge
    x, sd = r.uniform(-w / 2 - .2, w / 2 + .2, n), r.choice([-1., 1.], n)
    z = sd * ev * d / 2
    A.put(_slab(.022, .20, .016, 2), "inl_straw", np.stack([x, np.full(n, float(prof(ev))) - .10 + r.uniform(-.07, .10, n), z + sd * r.uniform(-.05, .03, n)], 1), np.stack([-sd * r.uniform(20, 50, n), r.uniform(-12, 12, n), r.normal(0, 14, n)], 1), 1.0, _tone(r, n, .60, 1.2), shadow=False)
    rd = [(x, float(prof(0)) + .245, 0) for x in np.linspace(-w / 2 - .15, w / 2 + .15, 12)]
    A(tube(rd, .10, 8), "inl_thatch", ink=.012)
    for sd in (-1, 1):                                             # hazel rods pinned in a lattice along the ridge
        f = lambda q: (float(prof(q)) + .25, sd * q * d / 2)
        for q in (.10, .26):
            A(tube([(x, f(q)[0], f(q)[1]) for x in np.linspace(-w / 2 - .1, w / 2 + .1, 12)], .014, 5), "rope")
        for k in range(int(w / .42)):
            x = -w / 2 + k * .42
            A(tube([(x, *f(.10)), (x + .21, *f(.26))], .011, 4), "rope")
            A(tube([(x + .21, *f(.26)), (x + .42, *f(.10))], .011, 4), "rope")
    for x in ((-w / 2 + .5, w * .18) if detail else (w * .2,)):
        A(box(.66, 1.35, .58, .04), "inl_lime", (x, float(prof(0)) - .35, 0), ink=.016)
        A(box(.78, .13, .70, .03), "inl_rock", (x, float(prof(0)) + 1.0, 0), ink=.010)
        A(cyl(.12, .26, .10, 12), "clay", (x, float(prof(0)) + 1.13, 0), ink=.008)
    z = d / 2
    dx = -.35                                                      # half door
    A(box(1.16, 2.02, .16, .02), frame, (dx, .02, z - .02), ink=.012)
    A(box(.94, 1.00, .06, .01), door, (dx, .10, z + .06), ink=.010)
    A(box(.94, .82, .03, .01), "inl_dark", (dx, 1.12, z + .055))
    A(box(1.00, .07, .12, .012), door, (dx, 1.08, z + .08), ink=.008)
    for k in range(5):
        A(box(.17, .92, .02, .005), door, (dx - .375 + k * .1875, .14, z + .095), ink=.004)
    A(box(1.5, .12, .55, .03), "inl_rock", (dx, .0, z + .30), ink=.012)
    for x in (-2.55, 1.35, 2.75):
        if abs(x) > w / 2 - .5:
            continue
        A(box(1.02, 1.02, .05, .02), "inl_dark", (x, .86, z - .01))
        L.window(A, x, .92, z, .74, .86, frame, bars=(2, 2))
        A(box(1.0, .10, .24, .02), "inl_rock", (x, .80, z + .06), ink=.008)
        if detail:
            for q in (-.22, .06, .28):
                TR.shrub(S, A.w((x + q, .90, z + .12)), .11, int(x * 10 + q * 50) + 40, ("red", "pink", "white")[int(q * 10) % 3])
    L.window(A, w / 2, 1.0, 0, .62, .70, frame, yaw=90)
    L.window(A, -w / 2, 1.0, 0, .62, .70, frame, yaw=-90)
    return A


def town_house(S, at, yaw=0, w=7, d=6, floors=2, col="#efe0c2", seed=1, detail=False):
    """painted house of the town, for the middle distance"""
    k = "inl_wall_" + col[1:]
    if k not in S.mats:
        S.mat(k, col, T.get(S.texdir, "inl_lime1", T.blotch, "#f6f0e2", "#d8cdb6", "#fffdf6", 1024, 6, 704, 60, "#c9bda4"), 3.0, .95, bump=.3)
    A = _F(S, at, yaw)
    h, rise = 2.9 * floors + .3, d * .40
    _walls(A, w, d, h, rise, k)
    _quoins(A, w, d, h, "inl_cream", .7)
    _roof(A, w, d, h, rise, .25, .12, "slate" if detail else "plain", seed=seed)
    for x in (-w / 2 + .5, w / 2 - .5):
        _chimney(A, x, 0, h + rise - .5, h + rise + 1.1, .55, .95, "inl_brick", 2)
    n = max(2, int(w / 2.3))
    for f in range(floors):
        for i in range(n):
            x = (i - (n - 1) / 2) * w / n
            if f == 0 and i == seed % n:
                L.door(A, x, .1, d / 2, 1.0, 2.1, L.paintm(S, ("#2f6a4e", "#b5382a", "#2c4f86", "#6a3a7a")[seed % 4]), "inl_cream", glass=False)
                continue
            L.window(A, x, .95 + f * 2.9, d / 2, .95, 1.45, "inl_cream", bars=(2, 2))
    for f in range(floors):
        for s in (-1, 1):
            L.window(A, s * w / 2, .95 + f * 2.9, 0, .85, 1.35, "inl_cream", yaw=90 * s, bars=(2, 2))


def church(S, at, yaw=0, k=1.0):
    """grey stone church: square tower with corner pinnacles and a slim spire, nave behind"""
    A0 = _F(S, at, yaw)
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **q: A0(m.move(p, r).move(scale=k), mat, **q)
    A(box(5.2, 15, 5.2, .06), "inl_rubble", ink=.05)
    for y in (5.0, 10.2, 14.7):
        A(box(5.6, .30, 5.6, .04), "inl_ashlar", (0, y, 0), ink=.03)
    for x in (-1, 1):
        for z in (-1, 1):
            A(box(.95, 15.4, .95, .05), "inl_ashlar", (x * 2.5, 0, z * 2.5), ink=.03)
            A(lathe([(.52, 15.4), (.52, 16.2), (.62, 16.3), (.30, 17.2), (.001, 18.6)], 6, False), "inl_ashlar", (x * 2.5, 0, z * 2.5), ink=.03)
    a = np.linspace(0, math.pi, 9)
    for q in range(4):
        R = trs((0, 0, 0), (0, q * 90, 0))
        for y, w, h in ((11.0, .9, 1.9), (6.2, .7, 1.8), (1.2, 1.0, 2.2)):
            pts = [(-w, 0), (w, 0)] + [(w * math.cos(b), h + w * 1.25 * math.sin(b)) for b in a]
            for s, m, e in ((1.22, "inl_ashlar", .10), (1.0, "inl_dark", .16)):
                A(extrude(np.array(pts) * s, .2).move((0, y - (s - 1) * 1.2, 2.58 + e)).move((0, 0, 0), (0, q * 90, 0)), m, ink=.02)
        for j in range(5):
            A(box(1.05, .9, .5, .04).move((-2.0 + j * 1.0 if j % 2 == 0 else -2.0 + j, 15.0, 2.45)).move((0, 0, 0), (0, q * 90, 0)), "inl_ashlar") if j % 2 == 0 else None
        del R
    A(lathe([(2.1, 15.0), (1.9, 16.0), (.001, 25.0)], 8, False), "inl_slate", ink=.05)
    A(tube([(0, 24.6, 0), (0, 26.6, 0)], .07, 6), "iron")
    A(box(1.1, .12, .12, .02), "iron", (0, 25.8, 0))
    N = _F(S, A0.w((0, 0, -10.2 * k)), yaw + 90)
    _walls(N, 15 * k, 8 * k, 5.6 * k, 4.2 * k, "inl_rubble")
    _roof(N, 15 * k, 8 * k, 5.6 * k, 4.2 * k, .3, .2, "plain")
    for s in (-1, 1):
        for x in (-4.6, -1.6, 1.6, 4.6):
            L.window(N, x * k, 1.6 * k, s * 4 * k, 1.1 * k, 2.6 * k, "inl_cream", yaw=0 if s > 0 else 180, arch=True)


# ------------------------------------------------------------------ the line itself (from train.py, or plain stand-ins until it exists)
def line(S, x0, x1, detail=(-16, 16)):
    try:
        import monorail as train
        train.mats(S)
        return train.line(S, x0, x1, detail=detail)
    except (ImportError, AttributeError) as e:
        print("inland: plain stand-in for train.line:", e)
    S.mat("inl_iron", "#5a5f66", rough=.5, metal=.3)
    x = np.arange(math.ceil(x0), x1 + .01, 1.0)
    p = lambda y, z: np.stack([x, np.full(len(x), y), np.full(len(x), z)], 1)
    for s in (-1, 1):
        S.scatter(tube([(0, .06, s * .60), (0, .94, s * .05)], .035, 6), "inl_iron", p(0, 0))
    S.scatter(box(.05, .05, .78, .01), "inl_iron", p(.38, 0))
    S.scatter(box(.24, .09, 1.55, .02), "wood_dark", p(-.02, 0))
    for y, z, h, w in ((.90, 0, .10, .07), (.37, .34, .07, .04), (.37, -.34, .07, .04)):
        S.add(box(x1 - x0, h, w, .01), "inl_iron", ((x0 + x1) / 2, y, z), ink=.008)


def buffers(S, x, dirn=1):
    """timber stop at the end of the line; dirn = the side the train stands on"""
    A = _F(S, (x, 0, 0), 0 if dirn > 0 else 180)
    for z in (-.95, .95):
        A(box(.28, 1.75, .28, .03), "wood_dark", (0, 0, z), ink=.018)
        A(tube([(-1.6, .05, z), (-.1, 1.25, z)], .11, 8), "wood_dark", ink=.016)
        A(cyl(.05, .4, seg=10).move((0, 0, 0), (0, 0, -90)), "iron", (.14, 1.15, z))
        A(lathe([(.001, .10), (.17, .08), (.20, .03), (.20, 0), (.001, 0)], 18).move((0, 0, 0), (0, 0, -90)), "iron", (.50, 1.15, z), ink=.010)
    A(box(.34, .42, 2.5, .03), "inl_doorred", (.02, .95, 0), ink=.02)
    A(box(.36, .10, 2.52, .02), "inl_cream", (.02, 1.10, 0))
    A(box(.30, .24, 2.3, .03), "wood_dark", (0, .35, 0), ink=.016)
    A(lathe([(.09, 0), (.09, .16), (.05, .22), (.05, .26)], 12), "iron", (0, 1.38, 0), ink=.008)
    A(sphere(.07, 10, 7), "red", (.06, 1.46, 0))


# ------------------------------------------------------------------ hillstation
GATE = (10.0, 0, 4.05)                                            # hinge; the leaf runs 2.5 m towards +z
CHIMNEYS = {}


def _lowel(x, z):
    """level round the station, gently rising fields behind and in front"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    y = .9 * _smooth((np.abs(z) - 15) / 26) + .05 * np.sin(x * .31 + z * .2) * _smooth((np.abs(z) - 11) / 4)
    return y + .35 * (vn(x, z, 14, 3) - .5) * _smooth((np.abs(z) - 13) / 6)


LANE = [(9.2, 5.3), (12.0, 5.0), (15, 3.75), (20, 3.5), (30, 4.6), (42, 8.5), (62, 14)]


def _near_lane(x, z, w=1.35):
    p = np.asarray(LANE, float)
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    d = np.full(x.shape, 1e9)
    for a, b in zip(p, p[1:]):
        v = b - a
        t = np.clip(((x - a[0]) * v[0] + (z - a[1]) * v[1]) / (v @ v), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * v[0], z - a[1] - t * v[1]))
    return d < w


def _yard(x, z, g=0.0):
    x, z = np.asarray(x), np.asarray(z)
    return (x > -12.6 - g) & (x < 9.3 + g) & (z > 1.6 - g) & (z < 7.1 + g)


def ramp_near(S, x=0.0, name="rampN"):
    """loading ramp from the yard (z 4.62, y 0) to the near bay (z 1.80, y .50); pivot at its foot"""
    n, a = 2.86, math.degrees(math.atan2(.50, 2.82))
    S.node(name, (x, 0, 4.62))
    A = _F(S, (0, 0, 0), 0, name)
    q = lambda u, y: (0, y + u * math.sin(math.radians(a)), -u * math.cos(math.radians(a)))
    r = np.random.default_rng(12)
    for sx in (-.74, .74):
        A(box(.10, .13, n, .015).move((0, -.15, -n / 2)).move((sx, 0, 0), (a, 0, 0)), "wood_dark", (0, .02, 0), ink=.012)
        A(box(.09, .10, n - .1, .015).move((0, .02, -n / 2)).move((sx * 1.12, 0, 0), (a, 0, 0)), "wood_dark", (0, .02, 0), ink=.010)
        A(box(.11, .40, .11, .015), "wood_dark", (sx, 0, -2.62), ink=.010)
    A(box(1.6, .09, .09, .012), "wood_dark", (0, .20, -2.62), ink=.010)
    k = 13
    for j in range(k):
        A(_own(box(1.72, .045, n / k - .014, .010), j), "inl_board", (r.normal(0, .008), .02 + q((j + .5) * n / k, 0)[1] - .035, q((j + .5) * n / k, 0)[2]), (a, r.normal(0, .3), 0), ink=.006)
    for u in np.arange(.35, n - .1, .42):
        p = q(u, 0)
        A(box(1.36, .030, .055, .008), "wood_dark", (0, p[1] + .030, p[2]), (a, 0, 0), ink=.004)
    for sx in (-.45, .45):                                         # iron hooks at the upper end
        A(box(.07, .02, .34, .004), "iron", (sx, .02 + q(n - .16, 0)[1] + .014, q(n - .16, 0)[2]), (a, 0, 0))


def ramp_far(S, x=0.0, name="rampF"):
    """boarding bridge from the platform edge (y .47) to the far bay (z -1.80); pivot on the platform"""
    S.node(name, (x, DECK + .02, -2.98))
    A = _F(S, (0, 0, 0), 0, name)
    for j in range(6):
        A(_own(box(1.70, .045, .186, .010), 20 + j), "inl_board", (0, 0, .10 + j * .196), ink=.006)
    for sx in (-.80, .80):
        A(box(.09, .07, 1.17, .015), "wood_dark", (sx, .047, .59), ink=.010)
        A(box(.06, .012, 1.10, .003), "iron", (sx * .5, .050, .59))
    for z in (.30, .72, 1.02):
        A(box(1.40, .026, .05, .008), "wood_dark", (0, .047, z), ink=.004)


def _platform(S):
    x0, x1, z0, z1 = -14.2, 14.2, -6.72, -2.60
    r = np.random.default_rng(21)
    A = _F(S, (0, 0, 0))
    A(box(x1 - x0 - .3, .37, z1 - z0 - .30, .01), "inl_dark", ((x0 + x1) / 2, 0, (z0 + z1) / 2 - .10))
    n = int((x1 - x0) / .205)
    x = x0 + (np.arange(n) + .5) * (x1 - x0) / n
    k = r.integers(0, 5, n)
    c = _tone(r, n, .78, 1.16, .05)
    for j in range(5):
        q = k == j
        b = _slab(.196, .055, z1 - z0, j)
        b.uv = b.uv[:, ::-1]                                       # the grain runs along the board
        A.put(b, "inl_board", np.stack([x, r.normal(DECK - .055, .0025, n), np.full(n, (z0 + z1) / 2)], 1)[q], (0, 0, 0), 1.0, c[q])
    for z in (z0 + .16, -5.3, -4.0, z1 - .20):                     # cut nails, two a board on every joist
        for q in (-.055, .055):
            A.put(_slab(.015, .012, .015), "inl_dark", np.stack([x + q + r.normal(0, .004, n), np.full(n, DECK - .006), z + r.normal(0, .008, n)], 1), shadow=False)
    A(box(x1 - x0, .15, .09, .015), "wood_dark", ((x0 + x1) / 2, .235, z1 - .05), ink=.012)     # edge beam, posts and braces below it
    A(box(x1 - x0, .026, .10, .004), "inl_cream", ((x0 + x1) / 2, DECK - .003, z1 - .10))
    for u in np.arange(x0 + .1, x1 + .1, 1.75):
        A(box(.15, .24, .15, .015), "wood_dark", (u, 0, z1 - .09), ink=.010)
        A(box(.26, .06, .30, .015), "inl_ashlar", (u, -.02, z1 - .09))
    for s in (-1, 1):                                              # sloping ends
        X = x1 if s > 0 else x0
        for j in range(8):
            b = box(.225, .05, z1 - z0, .008)
            b.uv = b.uv[:, ::-1] + [j * .37, s * .6 + j * .21]
            A(b, "inl_board", (X + s * (.12 + j * .232), DECK - .06 - .049 * (j + .5), (z0 + z1) / 2), (0, 0, -s * 12), ink=.005)
        A(extrude([(0, 0), (1.80, 0), (0, .375)], z1 - z0 - .10), "inl_dark", (X, 0, (z0 + z1) / 2), (0, 0 if s > 0 else 180, 0))
        for z in (z0 + .03, z1 - .03):                             # the beam that carries the boards of the slope
            A(box(1.92, .15, .07, .012), "wood_dark", (X + s * .97, .055, z), (0, 0, -s * 12), ink=.010)
    q = _walk([(x0, z1 + .10), (x1, z1 + .10)], 300, r, .03, .06)
    clumps(S, q[:, 0], q[:, 1], None, .20, seed=22)


def station_house(S, at=(-4.4, 0, -9.35)):
    """stone station house, front towards the line, with a timber canopy over the platform; its right gable carries the name"""
    A = _F(S, at)
    w, d, h, rise = 11.0, 5.2, 3.75, 2.15
    z = d / 2
    _walls(A, w, d, h, rise, "inl_rubble")
    A(box(w + .14, .62, d + .14, .03), "inl_ashlar", ink=.014)
    _quoins(A, w, d, h)
    ye, top, e = _roof(A, w, d, h, rise, .42, .34, "slate", seed=5)
    for x, zz, k in ((-w / 2 + .45, 0, 2), (.6, .0, 3), (w / 2 - .45, 0, 2)):
        y = _chimney(A, x, zz, top - .7, top + 1.05, .95 if k == 3 else .60, .60 if k == 3 else .95, "inl_brick", k)
        CHIMNEYS[f"station{k}{x > 0}"] = A.w((x, y, zz))
    y = DECK + .02
    for x, k in ((-4.35, "w"), (-2.45, "d"), (-.55, "w"), (1.35, "d"), (3.25, "w"), (4.65, "s")):
        if k == "d":
            _door(A, x, y, z, 1.02, 2.10, "inl_green")
        elif k == "w":
            _win(A, x, y + .86, z, 1.05, 1.55)
        else:
            A(box(.62, .74, .20, .02), "inl_green", (x, y + 1.0, z), ink=.012)                 # letter and parcel box
            A(box(.40, .05, .03, .005), "brass", (x, y + 1.52, z + .11), ink=.004)
            A(box(.70, .06, .28, .02), "inl_green", (x, y + 1.74, z + .02), ink=.008)
    for s in (-1, 1):
        _win(A, s * w / 2, 1.25, -1.15, 1.0, 1.55, 90 * s)
        A(lathe([(.62, 0), (.62, .12), (.42, .12), (.42, 0)], 24).move((0, 0, 0), (0, 0, -90 * s)), "inl_ashlar", (s * w / 2, h + .55, 0), ink=.010)      # round window
        A(lathe([(.42, .03), (.001, .03)], 24).move((0, 0, 0), (0, 0, -90 * s)), "pane", (s * w / 2, h + .55, 0))
        A(box(.07, .84, .05, .005), "inl_cream", (s * (w / 2 + .05), h + .13, 0))
        A(box(.07, .05, .84, .005), "inl_cream", (s * (w / 2 + .05), h + .525, 0))
    # canopy
    x0, x1, yb, yf, dep = -5.35, 4.1, 3.42, 3.10, 1.75
    pit = math.degrees(math.atan2(yb - yf, dep))
    n = int((x1 - x0) / .42)
    for k in range(n):
        x = x0 + (k + .5) * (x1 - x0) / n
        A(box((x1 - x0) / n - .02, .035, dep + .12, .006), "inl_slate", (x, (yb + yf) / 2 + .10, z + dep / 2), (pit, 0, 0))
        A(box(.045, .07, dep + .14, .008), "inl_slate_d", (x - (x1 - x0) / n / 2, (yb + yf) / 2 + .09, z + dep / 2), (pit, 0, 0))
    A(box(x1 - x0, .16, .12, .015), "inl_green", ((x0 + x1) / 2, yf - .06, z + dep - .10), ink=.010)
    A(box(x1 - x0, .14, .10, .015), "inl_green", ((x0 + x1) / 2, yb - .10, z + .05), ink=.010)
    pk = extrude([(-.075, 0), (0, -.09), (.075, 0), (.075, .22), (-.075, .22)], .025)
    nn = int((x1 - x0) / .16)
    for j, m in enumerate(("inl_cream", "inl_green")):
        A.put(pk, m, [(x0 + (k + .5) * .16, yf - .12, z + dep + .035) for k in range(nn) if k % 2 == j])
    for zz in np.arange(z + .2, z + dep, .16):
        for x in (x0, x1):
            k = int(round(zz / .16)) % 2
            A(pk.move((0, 0, 0), (0, 90, 0)), ("inl_cream", "inl_green")[k], (x, yf - .02 + (z + dep - zz) * .16, zz))
    px = (-5.0, -1.95, .85, 3.75)
    for x in px:
        A(lathe([(.13, 0), (.13, .10), (.09, .16), (.095, .34), (.06, .42), (.052, 2.1), (.075, 2.14), (.05, 2.2), (.05, yf - y - .05)], 12), "inl_green", (x, y - .02, z + dep - .10), ink=.012)
        for s in (-1, 1):
            t = np.linspace(0, math.pi / 2, 7)
            if x0 < x + s * .5 < x1:
                A(tube([(x + s * (.05 + .50 * (1 - math.cos(q))), yf - .62 + .52 * math.sin(q), z + dep - .10) for q in t], .022, 6), "inl_green", ink=.006)
        t = np.linspace(0, math.pi / 2, 7)
        A(tube([(x, yf - .52 + .52 * math.sin(q), z + dep - .14 - .50 * (1 - math.cos(q))) for q in t], .022, 6), "inl_green")
    for j, (a, b) in enumerate(zip(px, px[1:])):                   # baskets between the posts
        basket(S, A.w(((a + b) / 2, yf - .72, z + dep - .10)), .29, j + 1)
    # clock on a bracket at the gable end of the canopy
    cx, cy, cz = A.w((2.32, 2.72, z + .52))
    A(tube([(2.32, 2.95, z + .02), (2.32, 2.95, z + .52)], .025, 6), "iron")
    S.add(lathe([(.001, -.09), (.25, -.09), (.28, -.05), (.28, .05), (.25, .09), (.001, .09)], 26).move((0, 0, 0), (90, 0, 0)), "inl_green", (cx, cy, cz), ink=.010)
    S.add(lathe([(.235, 0), (.001, .002)], 26).move((0, 0, 0), (90, 0, 0)), "white", (cx, cy, cz + .096))
    S.line([[(cx + math.sin(q) * .185, cy + math.cos(q) * .185, cz + .101), (cx + math.sin(q) * .215, cy + math.cos(q) * .215, cz + .101)] for q in np.arange(12) * math.pi / 6], .010)
    for nm, ln, wd, zz, ro in (("clock_hr", .115, .022, .108, -285), ("clock_min", .185, .014, .118, -60)):
        S.node(nm, (cx, cy, cz + zz), (0, 0, ro))
        S.add(box(wd, ln, .008, .001), "iron", (0, -.02, 0), node=nm)
    P.board(S, S.opt.get("sign", "BROOKFIELD"), A.w((w / 2 + .10, 2.98, -.02)), 2.9, 90, name="inl_sign_g", bg="#1e4a3a", fg="#fff2cf", ratio=.19, size=.74)
    return A


def goods_shed(S, at=(11.3, 0, -10.0)):
    A = _F(S, at)
    w, d, h, rise = 6.4, 5.6, 3.5, 1.7
    z = d / 2
    _walls(A, w, d, h, rise, "inl_ox")
    A(box(w + .12, .50, d + .12, .03), "inl_rubble", ink=.014)
    ye, top, e = _roof(A, w, d, h, rise, .45, .30, "tin", seed=8)
    for x in (-1, 1):
        for zz in (-1, 1):
            A(box(.20, h, .20, .015), "wood_dark", (x * w / 2, 0, zz * z), ink=.012)
    A(box(2.7, 2.55, .06, .01), "inl_dark", (-.35, DECK + .02, z + .01))           # the open door
    for s, x in ((-1, -2.45),):
        for k in range(8):
            A(box(.180, 2.60, .05, .008), "inl_ox", (x - .66 + k * .188, DECK + .04, z + .13), ink=.005)
        for y in (.65, 1.65, 2.75):
            A(box(1.50, .15, .05, .01), "wood_dark", (x, y, z + .18), ink=.007)
        A(box(1.75, .13, .04, .01), "wood_dark", (x, 1.70, z + .185), (0, 0, 40))
    A(box(4.6, .07, .07, .01), "iron", (-1.0, 3.18, z + .14), ink=.006)
    for x in (-3.0, -1.9):
        A(cyl(.09, .04, seg=12).move((0, 0, 0), (90, 0, 0)), "iron", (x, 3.14, z + .18))
    for x in (1.10, -1.78):
        A(box(.16, 2.7, .14, .012), "inl_cream", (x, DECK, z + .06), ink=.008)
    A(box(3.05, .18, .14, .012), "inl_cream", (-.35, DECK + 2.62, z + .06), ink=.008)
    L.window(A, 2.20, 1.55, z, .95, 1.1, "inl_cream", bars=(3, 2))
    A(tube([(-.35, h + .75, z + .02), (-.35, h + .75, z + 1.25)], .07, 8), "wood_dark", ink=.010)       # hoist beam over the door
    A(cyl(.11, .10, seg=14).move((-.05, 0, 0), (0, 0, 90)), "iron", (-.35, h + .60, z + 1.05), ink=.006)
    A(tube([(-.35, h + .55, z + 1.05), (-.35, h - .30, z + 1.05)], .016, 5), "rope")
    A(tube([(-.35, h - .30, z + 1.05), (-.29, h - .38, z + 1.05), (-.35, h - .47, z + 1.05), (-.42, h - .40, z + 1.05)], .018, 6), "iron")
    for p, yw, s in (((-.76, DECK + .03, z - .02), 5, 1), ((.06, DECK + .03, z - .02), -8, 1)):
        P.sack(S, A.w((p[0], p[1], p[2] + .32)), yw, .95)
    P.sack(S, A.w((-.35, DECK + .28, z + .30)), 10, .9)
    return A


def water_tower(S, at=(-19.0, 0, -4.9)):
    """round stone foot, riveted iron tank, a swinging spout (node `spout`, turn on y)"""
    A = _F(S, at)
    A(lathe([(1.62, 0), (1.62, .25), (1.45, .30), (1.36, 2.7), (1.60, 2.78), (1.60, 2.98), (.1, 2.98)], 26), "inl_rubble", ink=.03)
    A(lathe([(1.86, 3.0), (1.92, 3.04), (1.92, 4.75), (1.98, 4.80), (1.98, 4.88), (1.84, 4.88), (1.84, 4.5), (.01, 4.5)], 30), "steel_red", ink=.03)
    for y in (3.10, 3.88, 4.66):
        A(lathe([(1.925, y), (1.955, y + .02), (1.955, y + .08), (1.925, y + .10)], 30), "inl_ox")
        a = np.arange(44) * 2 * math.pi / 44
        A.put(sphere(.026, 6, 4), "inl_ox", np.stack([np.cos(a) * 1.955, np.full(44, y + .05), np.sin(a) * 1.955], 1))
    A(box(.9, 1.9, .12, .015), "inl_green", (0, 0, 1.44), (-2.2, 0, 0), ink=.010)
    A(box(1.16, .20, .20, .02), "inl_ashlar", (0, 1.95, 1.42), ink=.008)
    for x in (-.22, .22):
        A(tube([(1.95 * math.cos(.5) + 0, 0, 0), (1.95 * math.cos(.5), 4.9, 0)], .02, 5), "iron", (-3.6, 0, x))
    for y in np.arange(.3, 4.8, .32):
        A(tube([(-1.89, y, -.22), (-1.89, y, .22)], .014, 5), "iron")
    px, pz = 1.00, 1.95
    yw = math.degrees(math.atan2(px, pz))
    A(lathe([(.10, 0), (.10, .06), (.065, .10), (.065, .88), (.10, .92), (.10, .98), (.03, 1.04)], 14), "iron", (px, 3.10, pz), ink=.010)      # upright pipe on which the arm turns
    for y in (3.14, 3.98):                                         # brackets and wall plates on the tank
        A(box(.09, .07, .36, .012), "iron", (px * .925, y, pz * .925), (0, yw, 0), ink=.008)
        A(box(.30, .20, .05, .012), "iron", (px * .885, y - .065, pz * .885), (0, yw, 0), ink=.008)
    x, y, z = A.w((px, 3.2, pz))
    S.node("spout", (x, y, z), (0, -70, 0))
    S.add(tube([(0, .02, 0), (0, .02, .5), (0, .02, 1.5), (0, -.25, 1.75), (0, -.75, 1.78)], [.10, .085, .085, .08, .08], 10), "iron", node="spout", ink=.012)
    S.add(tube([(0, -.72, 1.78), (0, -1.10, 1.78)], [.095, .11], 10), "wood_dark", node="spout", ink=.010)
    S.add(tube([(0, .75, .02), (0, .10, 1.45)], .014, 5), "iron", node="spout")


def farm_gate(S, at=GATE, L_=2.50):
    """five-barred gate, node `gate`: hinge on y, leaf towards +z; rot [0, 95, 0] swings it open towards the cottage"""
    for z in (at[2] - .50, at[2] + L_ + .50):                      # round whitewashed pillars with pointed caps
        S.add(lathe([(.46, 0), (.44, 1.50), (.50, 1.54), (.50, 1.62), (.30, 1.86), (.001, 2.02)], 20), "inl_lime", (at[0], 0, z), ink=.018)
        S.add(lathe([(.47, .0), (.475, .22), (.46, .24)], 20), "inl_rock", (at[0], 0, z))
    S.node("gate", at)
    A = _F(S, (0, 0, 0), 0, "gate")
    A(box(.10, 1.32, .10, .015), "inl_board", (0, .10, .05), ink=.012)
    A(box(.08, 1.12, .08, .015), "inl_board", (0, .14, L_ - .06), ink=.010)
    for k, y in enumerate((.22, .44, .66, .90, 1.16)):
        A(box(.045, .095, L_, .010), "inl_board", (0, y, L_ / 2), ink=.008)
    q = math.degrees(math.atan2(.86, L_ - .2))
    A(box(.035, .09, math.hypot(.86, L_ - .2), .010), "inl_board", (.045, .70, L_ / 2), (-q, 0, 0), ink=.006)
    A(box(.035, 1.04, .08, .008), "inl_board", (.045, .20, L_ / 2), ink=.006)
    for y in (.32, 1.18):
        A(box(.07, .05, .60, .008), "iron", (.03, y + .01, .28))
        A(tube([(0, y + .03, 0), (0, y + .03, -.10)], .022, 6), "iron")
    A(tube([(.05, 1.12, L_ - .10), (.12, 1.20, L_ - .10), (.12, 1.26, L_ - .02)], .014, 5), "iron")


def washing(S, a=(11.7, 8.0), b=(11.4, 12.2), h=1.95):
    """clothes line by the cottage; node `washing` hangs from the rope: "swing": [[7, 0, 0], [0, 0, 0], 3]"""
    a, b = np.array([a[0], 0, a[1]], float), np.array([b[0], 0, b[1]], float)
    for p in (a, b):
        S.add(tube([p, p + [0, h + .15, 0]], [.05, .035], 7), "wood_grey", ink=.010)
    S.add(tube(sag(a + [0, h, 0], b + [0, h, 0], .16, 14), .010, 5), "rope")
    c = (a + b) / 2
    d = (b - a) / np.linalg.norm(b - a)
    yaw = _yaw(d[[0, 2]])
    S.node("washing", (c[0], h - .14, c[2]), (0, yaw, 0))
    for x, w, q, m in ((-1.35, .95, 1.15, "inl_cloth"), (-.35, .55, .75, "cloth_blue"), (.42, .55, .80, "inl_cloth"), (1.35, .90, 1.05, "cloth_red")):
        u, v = np.meshgrid(np.linspace(-.5, .5, 11), np.linspace(0, 1, 7), indexing="ij")
        V = np.stack([x + u * w * (1 - .05 * v), -v * q + .07 * x * x * .5 - .02, .035 * np.sin(u * 13 + x) * (.3 + v) + .05 * v], 2)
        m0 = sheet(V)
        m0.uv = np.stack([u.ravel() * w * 1.4, v.ravel() * q * .2], 1)
        S.add(P.both(m0), m, node="washing")
        for s in (-1, 1):
            S.add(box(.025, .09, .03, .005), "wood", (x + s * w * .44, -.06 + .07 * x * x * .5, 0), node="washing")


def _backdrop_town(S):
    church(S, (-74, .4, -13), 90, .95)
    cols = ("#f0d9b0", "#cfe0e2", "#f2c4b0", "#e9e2d2", "#c9d8b4", "#f3e2a4", "#d8c8e0")
    for k, (x, z, yw, w, f) in enumerate(((-44.0, -9.40, 90, 7.5, 2), (-44.4, -1.62, 90, 7.8, 2), (-43.95, 6.20, 90, 7.6, 2), (-42.5, 14.6, 106, 7.2, 1), (-40.5, -17.4, 62, 7.4, 2),
                                          (-54, -20, 70, 8, 2), (-56, 3, 90, 9, 3), (-54, 14, 98, 8, 2))):
        town_house(S, (x, .1, z), yw, w, 6, f, cols[k % 7], k + 1)


def hillstation(S):
    O._base(S, ("railmorning",), [-34, 60, .18, 45, -6.2, 46])
    mats(S)
    H = _lowel
    xs = np.r_[np.linspace(-190, -60, 14), np.arange(-58, 62, 1.6), np.linspace(64, 190, 14)]
    zs = np.r_[np.linspace(-190, -45, 14), np.arange(-43, 47, 1.6), np.linspace(50, 190, 14)]
    bed = lambda x, z: (np.abs(z) < 1.66) & (np.asarray(x) > -31)
    plat = lambda x, z: (np.abs(x) < 16.1) & (np.asarray(z) < -2.5) & (np.asarray(z) > -6.9)
    built = lambda x, z: ((np.asarray(x) > -10.1) & (np.asarray(x) < 1.3) & (np.asarray(z) < -6.6) & (np.asarray(z) > -12.1)) | ((np.asarray(x) > 7.9) & (np.asarray(x) < 14.7) & (np.asarray(z) < -7) & (np.asarray(z) > -13))
    cot = lambda x, z: (np.hypot((np.asarray(x) - 15.6) / 2.7, (np.asarray(z) - 9.4) / 4.1) < 1)
    off = lambda x, z: bed(x, z) | plat(x, z) | built(x, z) | cot(x, z) | _yard(x, z) | _near_lane(x, z)
    _terr(S, lambda x, z: H(x, z) - .075 - .06 * (_yard(x, z, .3) | bed(x, z)), xs, zs, "turf")
    grass = lambda x, z: ~off(x, z)
    tall = lambda x, z: grass(x, z) & (np.abs(z) > 2.05)          # the bays hang to |z| 1.70 and swing lower when they lean
    G.lawn(S, grass, lambda x, z: H(x, z) - .06, box=(-17, 21, -9, 14.5), n=12500, h=.215, seed=4)
    G.meadow(S, lambda x, z: tall(x, z) & ~((np.asarray(x) > -16.2) & (np.asarray(x) < 20.2) & (np.asarray(z) > -8.2) & (np.asarray(z) < 13.6)), lambda x, z: H(x, z) - .085, box=(-36, 44, -22, 36), n=9000, h=.42, seed=5, focus=(0, 6), fall=20)
    drift = lambda x, z: tall(x, z) & (vn(x, z, 2.6, 17) > .50) & (np.asarray(z) > 9.2)
    G.meadow(S, drift, lambda x, z: H(x, z) - .06, box=(-13, 17, 9.2, 17), n=2600, h=.36, seed=14, under=False)      # taller drifts in front, so that wide views have a foreground
    for kind, n, sd in (("daisy", 170, 11), ("poppy", 130, 12), ("clover", 120, 13), ("blue", 90, 15)):
        G.flowers(S, G.sprinkle(drift, (-13, 17, 9.2, 17), n, 30 + sd, .6), kind, lambda x, z: H(x, z) - .06)
    for kind, n, sd in (("daisy", 260, 1), ("dandelion", 150, 2), ("poppy", 120, 3), ("clover", 150, 4), ("blue", 90, 6)):
        G.flowers(S, G.sprinkle(tall, (-15, 20, -9, 15), n, 30 + sd, .85), kind, lambda x, z: H(x, z) - .06)
    _ballast(S, -30.5, 74)
    G.cobbles(S, [(-12.6, 4.35), (-1, 4.35), (9.3, 4.35)], 5.5, lambda x, z: np.full(np.broadcast(x, z).shape, -.047), seed=6)
    S.mats["clay"].update({k: S.mats["inl_lane"][k] for k in ("tex", "nrm", "gls") if k in S.mats["inl_lane"]})
    G.dirt_road(S, LANE, 2.5, lambda x, z: H(x, z) - .05, seed=3)
    line(S, -27, 96, detail=(-13, 13))
    buffers(S, -27.4)
    _platform(S)
    station_house(S)
    goods_shed(S)
    water_tower(S)
    ramp_near(S)
    ramp_far(S)
    # platform life
    P.board(S, S.opt.get("sign", "BROOKFIELD"), (4.75, DECK, -5.75), 3.1, 0, name="inl_sign", bg="#1e4a3a", fg="#fff2cf", posts=1.72, ratio=.21, size=.74)
    for x in (-12.2, 7.1, 13.3):
        lamp(S, (x, DECK, -5.75))
    for x, z, yw in ((-9.3, -3.35, 20), (-8.75, -3.55, 80), (-9.05, -3.95, 140), (-8.4, -3.2, 200), (6.0, -5.9, 10)):
        churn(S, (x, DECK, z), yw)
    trolley(S, (-6.9, DECK, -4.25), 14)
    trunk(S, (-7.25, DECK + .525, -4.12), 8, .85, .44, .46, "inl_brown")
    trunk(S, (-6.45, DECK + .525, -4.35), 28, .56, .34, .38, "inl_doorred")
    trunk(S, (-7.2, DECK + .985, -4.14), 20, .56, .28, .34, "inl_blue")
    P.bench(S, (-3.4 + .4, DECK, -6.15), 0)
    P.crate(S, (8.3, DECK, -5.2), .72, 12)
    P.crate(S, (9.15, DECK, -5.45), .62, -9)
    P.crate(S, (8.6, DECK + .73, -5.3), .52, 30)
    for x, z in ((12.0, -5.2), (12.65, -4.7), (12.75, -5.45)):
        P.barrel(S, (x, DECK, z), .82)
    P.sack_pile(S, (10.6, DECK, -4.6), 3, 3, 4, s=.85)
    for k, (x, z) in enumerate(((-10.6, -5.95), (2.0, -6.0), (6.6, -6.3))):
        S.add(lathe([(.20, 0), (.26, .30), (.29, .32), (.29, .38), (.25, .38), (.24, .32), (.001, .32)], 18), "clay", (x, DECK, z), ink=.012)
        TR.shrub(S, (x, DECK + .34, z), .34, 60 + k, ("red", "violet", "pink")[k])
    L.picket(S, (1.7, 0, -7.05), (7.8, 0, -7.05), 1.05, "inl_cream")
    for k, x in enumerate(np.arange(2.1, 7.7, .8)):
        TR.shrub(S, (x, .0, -7.75 - .25 * (k % 2)), .42 + .1 * (k % 3), 70 + k, ("pink", "white", "violet", "red", "yellow")[k % 5])
    # the yard
    for x, z, yw in ((-7.9, 5.9, 0), (-7.4, 6.25, 60), (-8.35, 6.35, 100), (-6.8, 5.85, 30)):
        churn(S, (x, 0, z), yw)
    cart(S, (-10.4, 0, 3.9), 12, "turf")
    P.barrel(S, (-6.0, 0, 6.7), .95)
    P.crate(S, (3.4, 0, 6.75), .70, 20)
    P.sack(S, (4.25, 0, 6.45), 30, .95)
    P.sack(S, (4.10, 0, 6.90), -20, .95)
    P.sack(S, (4.20, .30, 6.70), 10, .9)
    haystack(S, (-14.6, -.05, 11.0), 1.5, 2.5, 1, ropes=True)
    haystack(S, (-18.4, -.05, 12.6), 1.4, 2.2, 2, ropes=True)
    n = 420                                                        # straw and hay dropped on the setts
    r = np.random.default_rng(31)
    x, z = r.normal(-2, 6, n), r.uniform(1.9, 6.9, n)
    k = (x > -12) & (x < 9)
    S.scatter(_slab(.13, .006, .010), "inl_straw", np.stack([x, np.full(n, .022), z], 1)[k], np.stack([np.zeros(n), r.uniform(0, 360, n), r.normal(0, 4, n)], 1)[k], r.uniform(.6, 1.4, n)[k], _tone(r, n)[k], shadow=False)
    # walls, gate, cottage
    drywall(S, [(10.0, 2.45), (10.0, 3.2)], .98, seed=1)
    drywall(S, [(10.0, 7.4), (10.05, 10.2), (9.8, 13.6)], 1.05, seed=2)
    drywall(S, [(10.0, 2.45), (16, 2.25), (24, 2.35), (34, 2.8)], .72, seed=3, size=(.42, .22))
    drywall(S, [(-13.4, 7.6), (-13.6, 9.0)], .95, seed=4)
    drywall(S, [(17.4, -4.6), (30, -4.5), (46, -4.6)], .85, seed=5, size=(.46, .24))
    drywall(S, [(-31, 9.4), (-24, 9.0), (-13.6, 9.0)], .95, seed=6, size=(.42, .22), H=H)
    farm_gate(S)
    cottage(S, (15.6, 0, 9.4), -82)
    turf_stack(S, (13.35, 0, 14.6), 12, 2.6, 1.1, 1.15, 3)
    washing(S)
    P.barrel(S, (12.55, 0, 6.3), .85)
    churn(S, (12.7, 0, 10.9), 30)
    for x, z, q, c in ((12.75, 7.15, .34, "red"), (12.9, 12.0, .4, "pink"), (18.5, 5.6, .7, "yellow"), (10.8, 13.3, .55, None), (10.7, 2.95, .42, "violet"), (-13.9, 5.6, .7, None), (-13.4, 3.4, .6, "white")):
        TR.shrub(S, (x, -.03, z), q, int(x * 10) % 97, c)
    # trees
    for at, h, sd, kd in (((-13.6, 0, -11.4), 7.6, 3, "oak"), ((4.6, 0, -13.6), 7.2, 4, "maple"), ((18.8, 0, -9.0), 8.0, 5, "oak"), ((21.5, 0, 11.4), 7.6, 6, "oak"), ((-20.5, 0, 9.9), 7.4, 7, "maple"), ((-25.4, 0, -9.0), 8.2, 8, "maple")):
        TR.street_tree(S, at, h=h, seed=sd, kind=kd)
    TR.tree_wall(S, [(-44, -30), (-27, -26), (-11, -25)], h=9, seed=3, step=5.2)
    TR.tree_wall(S, [(9, -25), (27, -23), (52, -25)], h=8.5, seed=4, step=5)
    TR.tree_wall(S, [(28, 20), (44, 25), (62, 25)], h=8.5, seed=5, step=5)
    TR.tree_wall(S, [(-52, 25), (-36, 30), (-20, 35)], h=8.5, seed=6, step=5)
    L.telegraph(S, [(-52, 0, -14.4), (-34, 0, -14.4), (-16.4, 0, -14.4), (1.9, 0, -14.4), (16.4, 0, -14.0), (30, .1, -6.4), (45, .1, -6.0), (60, .1, -6.0), (75, .1, -6.0), (92, .1, -6)], 6.4, None)
    _backdrop_town(S)
    drywall(S, [(-37.4, -15), (-36.6, -2.6)], .8, seed=7, size=(.52, .26))
    drywall(S, [(-36.6, 2.6), (-37.2, 15)], .8, seed=8, size=(.52, .26))
    for k, (x, z) in enumerate(((-38.6, -11), (-38.4, -6.6), (-38.2, 5.0), (-38.6, 9.6), (-35.7, -4.2), (-35.6, 4.0))):
        TR.shrub(S, (x, -.03, z), .8 if k < 4 else .55, 80 + k, ("pink", "white", "yellow", "violet", "red", "white")[k], dense=.7)
    cottage(S, (31, .3, -15), 20, 6.6, 4.2, 2.2, 4, False, "inl_green", "inl_cream")
    cottage(S, (47, .6, 18.5), -150, 6.6, 4.2, 2.2, 5, False, "inl_doorred", "inl_blue")
    cw = _crowns(34)
    for q in range(5):                                             # hedges of the fields behind
        z = -(17.5 + q * 7)
        x = np.arange(-60, 74, 3.1)
        g = np.random.default_rng(60 + q)
        p = np.stack([x + g.uniform(-1, 1, len(x)), H(x, np.full(len(x), z)) + .4, z + np.sin(x * .1 + q) * 2 + g.uniform(-.4, .4, len(x))], 1)[g.random(len(x)) < .8]
        for m, mt in cw:
            S.scatter(m, mt, p, np.stack([p[:, 0] * 0, g.uniform(0, 360, len(p)), p[:, 0] * 0], 1), np.stack([g.uniform(1.3, 2.0, len(p)), g.uniform(.8, 1.3, len(p)), g.uniform(1.0, 1.4, len(p))], 1), _tone(g, len(p), .8, 1.1), shadow=False)
    O.hills(S, "h1", "inl_fields", 4, 88, 165, 20, (-180, 180), trees=230, y=-1.0, crowns=cw)
    O.hills(S, "h2", "inl_hill2", 5, 160, 250, 42, (-180, 180), sharp=.7, y=-6)
    O.hills(S, "h3", "inl_hill3", 23, 255, 350, 78, (-180, 180), sharp=.5, y=-8)
    for n, p in dict(wagon=(0, 0, 0), yard=(0, 0, 4.9), ramp_top=(0, .5, 1.75), platform=(0, DECK, -4.2), platform_edge=(0, DECK, -3.1), sign=(4.75, DECK, -4.6), door=(-3.05, DECK, -5.5), farm=(12.4, 0, 5.3), gate=(9.2, 0, 5.3), cottage=(12.3, 0, 8.6),
                     line_east=(24, 0, 0), line_west=(-20, 0, 0)).items():
        S.spot(n, p)


# ------------------------------------------------------------------ bog
BRIDGE = 20.0
POOLS = ((-6.5, 8.6, 4.2, 2.3), (6.0, -9.0, 5.0, 2.6), (-41, 9.2, 5.5, 2.8), (39, -9.5, 5.0, 2.6), (-20, 15.5, 6, 2.6), (50, 9, 4, 2.2), (-52, -10, 4.5, 2.4), (9, 17, 5, 2.4))
CUTS = ((-36.0, -13.0, -12.2, -6.6), (27.0, 45.0, 12.6, 7.0), (-4, 14, 24, 19))       # x0, x1, z of the high face, z where the floor begins to rise again


def _pool(x, z):
    """0 outside, up to 1 in the middle of a pool"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = np.full(np.broadcast(x, z).shape, 9.0)
    for px, pz, a, b in POOLS:
        an = np.arctan2((z - pz) / b, (x - px) / a)
        d = np.minimum(d, np.hypot((x - px) / a, (z - pz) / b) / (1 + .13 * np.sin(an * 3 + px) + .07 * np.sin(an * 7 + pz)))
    return d


def _cut(x, z):
    """depth share of the turf cuttings, 1 = floor"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    y = np.zeros(np.broadcast(x, z).shape)
    for x0, x1, zf, zb in CUTS:
        s = np.sign(zf - zb)
        u = (zf - z) * s                                           # metres in front of the high face
        q = (u > 0) * _smooth((abs(zf - zb) - u) / 2.4) * _smooth((x - x0) / 1.6) * _smooth((x1 - x) / 1.6)
        y = np.maximum(y, q)
    return y


def HB(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    a = np.abs(z)
    s = _smooth((a - 2.3) / 4.0)
    y = s * (.34 * (vn(x, z, 1.7, 1) - .5) + .75 * (vn(x, z, 8.5, 2) - .42)) + 1.2 * _smooth((a - 26) / 40)
    y = y - 1.05 * _cut(x, z)
    d = _pool(x, z)
    y = np.where(d < 1.35, y * _smooth((d - 1.0) / .35) - .55 * _smooth((1.10 - d) / .30), y)
    dx = np.abs(x - BRIDGE)
    top = 1.12 * np.clip((15.5 - a) / 12.6, 0, 1)
    side = top - 1.15 * np.clip(3.9 - a, 0, 9)                     # the bank rounds off beside the stone piers
    top = np.where(a > 2.75, top, -9)
    y = np.where((dx < 1.9) & (a > 2.75), top + (a > 15.5) * y * .3, y)                      # the cart road on its bank
    sl = side - (dx - 1.9) * .62
    return np.where((dx >= 1.9) & (dx < 5), np.maximum(y * np.clip((dx - 1.9) / 3, 0, 1), sl), y)


def _rope(d):
    """(turn, length) of the ropes from the pulley to the leaf when it stands d degrees up"""
    q = math.radians(d)
    y, z = 1.16 + 1.90 * math.sin(q) + .06 * math.cos(q), 2.10 - 1.90 * math.cos(q) + .06 * math.sin(q)
    return math.degrees(math.atan2(2.41 - z, 3.58 - y)), math.hypot(2.41 - z, 3.58 - y)


def bridge_keys(moves, start=88, steps=10):
    """plan keys for both leaves with their ropes and weights: moves = [(seconds or cue, seconds it takes, degrees)], 88 = up, 0 = laid over the rail.
    nodes = bridge_keys([("L20:2", 2.4, 0)])   or   bridge_keys([], start=0) for a bridge that lies down all the time"""
    out = {n + k: [] for k in "NF" for n in ("bridge", "rope", "wrope", "weight")}

    def put(at, dur, d):
        a, l = _rope(d)
        w = 1.95 + 1.0 * (88 - d) / 88
        t = dict(at=at, ease="linear") if dur is None else dict(at=at, dur=round(dur, 4), ease="linear")
        for k, s in (("N", 1), ("F", -1)):
            out["bridge" + k].append(dict(t, rot=[round(d * s, 3), 0, 0]))
            out["rope" + k].append(dict(t, rot=[round(a * s, 3), 0, 0], scale=[1, round(l, 4), 1]))
            out["wrope" + k].append(dict(t, scale=[1, round(3.58 - w - .40, 4), 1]))
            out["weight" + k].append(dict(t, pos=[BRIDGE, round(w, 4), 2.69 * s]))
    put(-5, None, start)
    for at, dur, d in moves:
        for j in range(steps):
            f = j * dur / steps
            put(round(at + f, 4) if isinstance(at, (int, float)) else f"{at}+{f:.3f}", dur / steps, start + (d - start) * float(_smooth((j + 1) / steps)))
        start = d
    return out


def bridge(S, x=BRIDGE):
    """double drawbridge over the line. Nodes bridgeN and bridgeF: leaves hinged at z = +/-2.10, y 1.16; start position is UP (rot x +88 / -88),
    which lets trains pass; rot [0, 0, 0] lays them down so that they meet over the rail"""
    for s, name in ((1, "bridgeN"), (-1, "bridgeF")):
        A = _F(S, (x, 0, 0))
        A(box(4.3, 1.02, .80, .03), "inl_rubble", (0, 0, s * 2.58), ink=.020)
        A(box(4.5, .12, .92, .03), "inl_ashlar", (0, 1.02, s * 2.57), ink=.012)
        for q in (-1, 1):
            A(box(.42, 1.72, 2.3, .04), "inl_rubble", (q * 2.05, -.10, s * 4.0), ink=.018)       # wing walls
            A(box(.52, .10, 2.4, .03), "inl_ashlar", (q * 2.05, 1.62, s * 4.0), ink=.010)
            A(box(.20, 2.75, .20, .02), "inl_cream", (q * 1.72, 1.14, s * 2.72), ink=.014)       # portal
            A(tube([(q * 1.72, 2.1, s * 3.55), (q * 1.72, 3.55, s * 2.80)], .06, 7), "inl_cream", ink=.010)
            A(box(.12, 1.12, .12, .02), "inl_cream", (q * 1.72, .98, s * 3.58), ink=.010)
            A(cyl(.13, .07, seg=16).move((-.035, 0, 0), (0, 0, -90)), "iron", (q * 1.50, 3.62, s * 2.55), ink=.006)
        A(box(3.95, .22, .22, .02), "inl_cream", (0, 3.84, s * 2.72), ink=.014)
        A(tube([(-1.72, 3.62, s * 2.55), (1.72, 3.62, s * 2.55)], .045, 8), "iron", ink=.008)
        k = name[-1]
        (a, l), w = _rope(88), 1.95
        S.node("rope" + k, (x, 3.58, s * 2.41), (a * s, 0, 0), scale=(1, l, 1))                 # pulley to leaf, 1 m long, stretched by its scale
        S.node("wrope" + k, (x, 3.58, s * 2.69), (0, 0, 0), scale=(1, 3.58 - w - .40, 1))
        S.node("weight" + k, (x, w, s * 2.69))
        for q in (-1.50, 1.50):
            for n_ in ("rope", "wrope"):
                S.add(tube([(q, 0, 0), (q, -1, 0)], .014, 5), "iron", node=n_ + k)
            S.add(box(.17, .42, .15, .03), "iron", (q, 0, 0), node="weight" + k, ink=.008)
        S.node(name, (x, 1.16, s * 2.10), (88 * s, 0, 0))
        B = _F(S, (0, 0, 0), 0, name)
        for q in (-1.38, 0, 1.38):
            if q:
                B(box(.12, .10, 1.98, .015), "wood_dark", (q, -.105, -s * 1.02), ink=.008)
        for k in range(11):
            B(_own(box(3.10, .050, .172, .008), 40 + k + 11 * (s > 0)), "inl_board", (0, -.004, -s * (.11 + k * .185)), ink=.005)
        for q in (-1, 1):
            B(box(.10, .12, 2.02, .012), "inl_cream", (q * 1.50, .046, -s * 1.03), ink=.008)
            B(box(.07, .62, .07, .01), "inl_cream", (q * 1.50, .12, -s * .35), ink=.006)
            B(box(.07, .62, .07, .01), "inl_cream", (q * 1.50, .12, -s * 1.75), ink=.006)
            B(box(.06, .06, 1.62, .01), "inl_cream", (q * 1.50, .70, -s * 1.05), ink=.006)
            B(box(.16, .02, .50, .004), "iron", (q * 1.0, .050, -s * .20))


def _petal(c, d, w, h, uv=(.55, .8)):
    """one small pointed leaf or petal of 2 triangles: root at c, pointing along d"""
    c, d = np.asarray(c, float), np.asarray(d, float)
    d = d / np.linalg.norm(d)
    s = np.cross(d, [.13, .31, .94] if abs(d[2]) < .8 else [1, .2, 0])
    s = s / np.linalg.norm(s)
    n = d * .6 + np.array([0, .7, 0])
    return Mesh([c, c + d * h * .5 + s * w / 2, c + d * h * .5 - s * w / 2, c + d * h], [[0, 1, 2], [1, 3, 2]], np.tile(n / np.linalg.norm(n), (4, 1)), [[uv[0], uv[1] - .3], [uv[0], uv[1]], [uv[0], uv[1]], [uv[0], uv[1] + .15]])


def _heather(fine=True):
    """a low cushion: brown-green sprigs, each with a spire of little bells"""
    r = np.random.default_rng(5)
    a, b = [], []
    for k in range(13):
        q, u = k * 2.39996, math.sqrt((k + .5) / 13) * .20
        p = np.array([math.cos(q) * u, 0, math.sin(q) * u])
        h = r.uniform(.19, .29) * (1 - 1.1 * u)
        a.append(G._blade(p, q, h * .8, .034, .05, 2, k % 8, .3))
        e = np.array([math.cos(q) * .05, h, math.sin(q) * .05])
        for j in range(9 if fine else 4):
            if fine:
                t, w = .34 + .085 * j, q + j * 2.4
                b.append(_petal(p + e * t, (math.cos(w), .3 + .16 * j, math.sin(w)), .023 - .0012 * j, .043 - .002 * j))
            else:
                t, w = .44 + .18 * j, q + j * 2.4
                b.append(_petal(p + e * t, (math.cos(w), .5 + .35 * j, math.sin(w)), .040 - .005 * j, .062 - .004 * j))
    return G._stack(a), G._stack(b)


def _cotton():
    """bog cotton: a thin stalk with a loose white tuft that hangs a little to one side"""
    r = np.random.default_rng(6)
    st = tube([(0, 0, 0), (.01, .18, 0), (.03, .34, 0)], .005, 3, False)
    st.uv = np.full((len(st.v), 2), .5)
    c, out = np.array([.034, .335, 0]), []
    core = sphere(.026, 7, 5, 1.1)
    core.v = core.v + c
    for k in range(34):
        y = 1 - (k + .5) / 34 * 2
        g = math.sqrt(max(0, 1 - y * y))
        d = np.array([math.cos(k * 2.39996) * g, y - .35, math.sin(k * 2.39996) * g]) + r.normal(0, .10, 3)
        m = _petal(c + d * .010, d, .020, r.uniform(.038, .056))
        m.n = np.tile(d / np.linalg.norm(d) * .8 + [0, .5, 0], (4, 1))
        m.n = m.n / np.linalg.norm(m.n, axis=1, keepdims=True)
        out.append(m)
    return st, G._stack(out + [core])


def gorse(S, at, a=1.0, seed=1):
    """a gorse bush: spiny dark shoots all round, thick with small yellow flowers. a = half width"""
    r = np.random.default_rng(seed)
    at = np.asarray(at, float)
    C = np.vstack([[[0, .62, 0]], [[math.cos(q) * .50, r.uniform(.34, .56), math.sin(q) * .50] for q in np.arange(6) * 1.047 + r.uniform(0, 1)]]) * a
    R_ = np.r_[.52, r.uniform(.40, .50, 6)] * a
    S.scatter(sphere(1, 9, 6, .9), "inl_gcore", C + at, scale=R_ * .70)
    n = int(np.clip(430 * a ** 1.4, 170, 620))
    k = r.integers(0, 7, n)
    d = r.normal(0, 1, (n, 3)) + [0, .35, 0]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = C[k] + d * R_[k, None] * r.uniform(.66, .84, (n, 1))
    ok = (x[:, 1] > .03) & (np.min(np.linalg.norm(x[:, None] - C[None], axis=2) / R_[None], 1) > .60)
    x, d = x[ok], d[ok]
    up = d + [0, .45, 0] + r.normal(0, .22, d.shape)
    t = np.clip(.45 + .4 * d[:, 1], .15, .9)[:, None]
    S.scatter(G._clump(411, 6, .24, .040, .07, .55, 2), "inl_gorse", x + at, up=up, spin=r.uniform(0, 360, len(x)), scale=r.uniform(.8, 1.25, len(x)) * a ** .4, color=(np.array([1.25, 1.12, .55]) * t + np.array([.5, .62, .6]) * (1 - t)) * r.uniform(.85, 1.1, (len(x), 1)))
    f = G._stack([_petal((0, 0, 0), (math.cos(q), .9, math.sin(q)), .55, .62) for q in (0, 2.1, 4.2)] + [_petal((0, 0, 0), (.1, 1, .1), .5, .9)])
    q = np.repeat(np.flatnonzero(d[:, 1] > -.35), 3)
    u = up[q] / np.linalg.norm(up[q], axis=1, keepdims=True)
    S.scatter(f, "bloom_ffc21c", x[q] + at + u * r.uniform(.07, .20, (len(q), 1)) * a ** .4 + r.normal(0, .035, (len(q), 3)), up=u + r.normal(0, .35, u.shape), spin=r.uniform(0, 360, len(q)), scale=r.uniform(.055, .085, len(q)), color=_tone(r, len(q), .85, 1.12, .03))


def _footing(S, x, z, r):
    """little stooks of turf sods drying in fives"""
    P_, R_ = [], []
    for a, b in zip(x, z):
        y, t = float(HB(np.array([a]), np.array([b]))[0]), r.uniform(0, 360)
        for k in range(4):
            q = math.radians(t + k * 90)
            P_.append((a + math.cos(q) * .115, y + .125, b + math.sin(q) * .115))
            R_.append((0, -math.degrees(q), 112))
        P_.append((a, y + .315, b))
        R_.append((r.normal(0, 5), t, r.normal(0, 5)))
    _sods(_F(S, (0, 0, 0)), P_, R_, r, .95, 1.6)


def bog(S):
    O._base(S, ("railnoon",), [-75, 75, .16, 45, -34, 46])
    mats(S)
    g = lambda n, f, *a, **k: T.get(S.texdir, "inl_" + n, f, *a, **k)
    bl = S.mats["blade"]["tex"]
    S.mat("inl_moor", "#b4b684", g("moor8", T.blotch, "#6f8a35", "#465a26", "#93a743", 2048, 9, 722, 260, "#5e4c2c"), 9.0, .97, bump=.7)
    S.mat("inl_sedge", "#b4c94e", bl, 1.0, .85, wind=.06, root=True, leafy=True)
    S.mat("inl_rush", "#7fa848", bl, 1.0, .8, wind=.05, root=True, leafy=True)
    S.mat("inl_heath", "#6f7a40", bl, 1.0, .9, wind=.015, root=True, leafy=True)
    S.mat("inl_bell", "#dc86cc", bl, 1.0, .85, wind=.015, leafy=True)
    S.mat("inl_cotton", "#fffaf0", rough=.95, leafy=True, wind=.05)
    S.mat("inl_mead", "#5c5a40", g("bogdark", T.blotch, "#2f4d5e", "#1d3240", "#4a7084", 1024, 4, 724, 40, "#7fa6b4"), 9.0, .06, bump=.10, flow=(.002, .003))
    S.mat("inl_far1", "#a89c62", g("moor7", T.blotch, "#93853f", "#5d4a30", "#b9b05a", 2048, 9, 721, 60, "#7d6a45"), 60.0, 1)
    S.mat("inl_far2", "#b4c095", g("moor7", T.blotch, "#93853f", "#5d4a30", "#b9b05a", 2048, 9, 721, 60, "#7d6a45"), 120.0, 1)
    S.mat("inl_gorse", "#5f8a3c", bl, 1.0, .9, wind=.01, leafy=True)
    S.mat("inl_gcore", "#2c4322", rough=1)
    S.mat("bloom_ffc21c", "#ffc21c", rough=.65, wind=.01, leafy=True)
    S.mat("inl_far3", "#8b98bc", rough=1)
    S.mats["thatch"]["color"] = "#7fa23c"
    S.mats["inl_mead"]["color"] = "#ffffff"
    S.mats["blade"]["color"] = "#8fc43c"
    H = HB
    xs = np.r_[np.linspace(-200, -66, 20), np.arange(14.6, 25.5, .32), np.arange(-64, 64.1, .64), np.linspace(66, 200, 20)]
    zs = np.r_[np.linspace(-200, -44, 18), np.arange(-42, -26, 1.0), np.arange(-26, 26.1, .42), np.arange(27, 43, 1.0), np.linspace(44, 200, 18)]
    cut = lambda x, z: _cut(x, z) > .18
    _terr(S, lambda x, z: H(x, z) - .055, xs, zs, "inl_moor")   # a little low, so that no bare patch pokes through the matted layer
    # bare turf on the floors of the cuttings, above the moor ground, reaching a little under the grass at the rim
    for x0, x1, zf, zb in CUTS:
        lo, hi = min(zf, zb), max(zf, zb)
        _terr(S, lambda x, z: H(x, z) + .045, np.arange(x0 - .5, x1 + .6, .25), np.arange(lo, hi + .01, .25), "inl_peat", inside=lambda x, z: _cut(x, z) > .06)
        _bank(S, x0, x1, zf, np.sign(zf - zb))
    r0 = np.random.default_rng(77)
    t = np.linspace(.22, 6.06, 14)
    pad = Mesh(np.vstack([[[0, 0, 0]], np.stack([np.cos(t) * .8, np.full(14, .012), np.sin(t) * .8], 1), np.stack([np.cos(t), np.where(np.arange(14) % 2, .055, .035), np.sin(t)], 1)]),
               [[0, k, k + 1] for k in range(1, 14)] + [[k, k + 14, k + 15] for k in range(1, 14)] + [[k, k + 15, k + 1] for k in range(1, 14)], None,
               np.vstack([[[.5, .1]], np.stack([np.arange(14) % 8 / 8 + .06, np.full(14, .55)], 1), np.stack([np.arange(14) % 8 / 8 + .06, np.full(14, .95)], 1)]))
    pad = G._up(pad)
    S.mat("inl_pad", "#86b45a", bl, 1.0, .40, leafy=True)
    for px, pz, a, b in POOLS:
        q = np.linspace(0, 2 * math.pi, 49)
        k = 1.10 * (1 + .13 * np.sin(q * 3 + px) + .07 * np.sin(q * 7 + pz))
        V = np.array([np.stack([px + np.cos(q) * a * k * t, np.full(49, -.16), pz + np.sin(q) * b * k * t], 1) for t in (.001, .5, 1)])
        m = G._up(sheet(V))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "inl_mead", shadow=False)
        t, n = r0.uniform(0, 6.283, 46), 46                         # lily pads in drifts near the rim, a few white flowers
        t = np.where(np.arange(n) % 3 > 0, (px + t * .22) % 6.283, t)
        q = r0.uniform(.45, .92, n)
        sz = r0.uniform(.09, .20, n)
        P_ = np.stack([px + np.cos(t) * a * q, np.full(n, -.140), pz + np.sin(t) * b * q], 1)
        ok = [i for i in range(n) if all(np.hypot(*(P_[i] - P_[j])[[0, 2]]) > (sz[i] + sz[j]) * .92 for j in range(i))]
        P_, sz, t, n = P_[ok], sz[ok], t[ok], len(ok)
        S.scatter(pad, "inl_pad", P_, np.stack([0 * t, r0.uniform(0, 360, n), 0 * t], 1), sz, _tone(r0, n, .62, 1.18, .14), shadow=False)
        S.scatter(TR._flower(9, 3), "bloom_white", P_[::7] + [0, .02, 0], np.zeros((len(P_[::7]), 3)), .20, shadow=False)
    # plants
    road = lambda x, z: (np.abs(np.asarray(x) - BRIDGE) < 1.75)
    grow = lambda x, z: (np.abs(z) > 1.6) & ~cut(x, z) & (_pool(x, z) > 1.04) & ~road(x, z) & ~((np.abs(np.asarray(x) - BRIDGE) < 2.4) & (np.abs(z) < 3.2))
    mat_ = lambda x, z: (np.abs(z) > 1.6) & (_cut(x, z) < .30) & (_pool(x, z) > 1.04) & ~((np.abs(np.asarray(x) - BRIDGE) < 1.40) & (np.abs(z) > 2.9)) & ~((np.abs(np.asarray(x) - BRIDGE) < 1.75) & (np.abs(z) > 2.3) & (np.abs(z) < 3.0))
    wing = lambda x, z: (np.abs(np.abs(np.asarray(x) - BRIDGE) - 2.05) < .36) & (np.abs(z) > 2.6) & (np.abs(z) < 5.35)
    low = lambda x, z, f=grow: f(x, z) & ~wing(x, z)               # no blade grows out of the stone of the wing walls
    grow = lambda x, z: low(x, z) & (np.abs(z) > 2.0)              # nothing tall under the bays of the wagons
    G._under(S, mat_, H, (-62, 62, -9.5, 9.5), None)
    G.meadow(S, grow, H, box=(-62, 62, -9.5, 9.5), n=13000, h=.32, seed=8, mat="inl_sedge", straw=.05, under=False)
    G.meadow(S, lambda x, z: grow(x, z) & (np.abs(z) > 9.5), H, box=(-64, 64, -30, 34), n=7500, h=.42, seed=9, mat="inl_sedge", straw=.06, under=False)
    G._under(S, lambda x, z: mat_(x, z) & (np.abs(z) > 8.7), lambda x, z: H(x, z) - .008, (-64, 64, -30, 30), None, .60)
    r = np.random.default_rng(41)
    q = np.vstack([G.sprinkle(lambda x, z: (_cut(x, z) > .03) & (_cut(x, z) < .26), (x0 - .5, x1 + .5, min(a, b) - .2, max(a, b) + .2), int((x1 - x0) * 26), 60 + k, .5) for k, (x0, x1, a, b) in enumerate(CUTS)])
    clumps(S, q[:, 0], q[:, 1], H, .30, "inl_sedge", 21, nb=6)      # shaggy rims of the cuttings, of the road bank and of the piers
    rd = lambda x, z: (np.abs(np.abs(np.asarray(x) - BRIDGE) - 1.95) < .55) & (np.abs(z) > 5.2)
    q = np.vstack([G.sprinkle(rd, (17, 23, -16, 16), 620, 64, .3), np.array([(BRIDGE + a + r.normal(0, .06), s * (2.0 + r.normal(0, .05))) for s in (-1, 1) for a in np.arange(-2.3, 2.4, .13)]),
                   np.array([(BRIDGE + s * (2.42 + abs(r.normal(0, .10))), t * z) for s in (-1, 1) for t in (-1, 1) for z in np.arange(2.0, 5.3, .10)])])
    clumps(S, q[:, 0], q[:, 1], H, .26, "inl_sedge", 22, nb=6)
    q = G.sprinkle(lambda x, z: low(x, z) & (np.abs(z) < 2.05), (-62, 62, -2.05, 2.05), 1000, 66, .4)
    clumps(S, q[:, 0], q[:, 1], H, .15, "inl_sedge", 23)
    sp = lambda n, sd, bx=(-62, 62, -24, 28), c=.8, f=grow: G.sprinkle(f, bx, n, sd, c)
    (m0, m1), (_, m2) = _heather(), _heather(False)
    q = np.vstack([sp(850, 51, (-60, 60, -8, 8), .92), sp(850, 52, c=.9)])
    n = len(q)
    y, t, s = H(q[:, 0], q[:, 1]), r.uniform(0, 360, n), r.uniform(1.0, 2.1, n)
    c = _tone(r, n, .75, 1.25, .08)
    S.scatter(m0, "inl_heath", np.stack([q[:, 0], y, q[:, 1]], 1), np.stack([t * 0, t, t * 0], 1), s, c, shadow=False)
    nr = np.abs(q[:, 1]) < 7
    for m, k in ((m1, nr), (m2, ~nr)):                             # fine bells near the line, plain ones farther out
        S.scatter(m, "inl_bell", np.stack([q[:, 0], y, q[:, 1]], 1)[k], np.stack([t * 0, t, t * 0], 1)[k], s[k], c[k], shadow=False)
    wet = lambda x, z: grow(x, z) & (_pool(x, z) < 2.0)
    q = np.vstack([sp(420, 53, (-58, 58, -14, 20), .9, wet), sp(200, 54, (-60, 60, -9, 9), .95)])
    n = len(q)
    st, tf = _cotton()
    up, sc = G._tilt(r, n, .16), r.uniform(.8, 1.35, n)
    pt = np.stack([q[:, 0], H(q[:, 0], q[:, 1]), q[:, 1]], 1)
    S.scatter(st, "gw_stem", pt, up=up, spin=0, scale=sc, shadow=False)
    S.scatter(tf, "inl_cotton", pt, up=up, spin=0, scale=sc, shadow=False)
    rim = lambda x, z: (_pool(x, z) > .84) & (_pool(x, z) < 1.16)
    q = sp(900, 55, (-58, 58, -14, 20), .93, rim)
    clumps(S, q[:, 0], q[:, 1], lambda x, z: np.maximum(H(x, z), -.25), 1.05, "inl_rush", 5, ((1.2, 1.05, .6), (.8, 1.0, .85)), wide=.8)
    q = q[::4] + r.normal(0, .08, (len(q[::4]), 2))                # bulrush heads
    y = np.maximum(H(q[:, 0], q[:, 1]), -.25)
    ss = r.uniform(.85, 1.15, len(q))
    u = G._tilt(r, len(q), .08)
    S.scatter(tube([(0, 0, 0), (0, 1.45, 0)], .008, 4, False), "gw_stem", np.stack([q[:, 0], y, q[:, 1]], 1), up=u, scale=ss, shadow=False)
    S.scatter(lathe([(.001, 1.16), (.026, 1.18), (.028, 1.38), (.001, 1.41)], 7), "inl_brown", np.stack([q[:, 0], y, q[:, 1]], 1), up=u, scale=ss, shadow=False)
    q = sp(330, 56, (-60, 60, -16, 18), .9)
    clumps(S, q[:, 0], q[:, 1], H, .62, "inl_rush", 6, ((1.1, 1.1, .7), (.7, .95, .8)), nb=8)
    for k, (x, z, a) in enumerate(((-11.2, -5.4, .9), (-12.6, -6.2, 1.1), (2.6, 6.4, .8), (3.9, 7.2, 1.05), (13.4, 5.9, .9), (15.0, 7.4, 1.2), (12.0, -5.6, .85), (24.6, -6.8, 1.1), (26.0, -5.6, .8), (-26, 6.3, 1.0), (-28, 7.4, 1.2), (-46, -6.2, 1.0), (-34, 6.6, .8), (33, 5.8, .9), (47, -6.4, 1.1), (55, 6.6, 1.0), (-57, 7.2, 1.1),
                                       (-1.5, -13.5, 1.3), (18, 12.5, 1.1), (-14, 12, 1.2), (28, 16, 1.3), (-32, -18, 1.4), (5, 14.0, 1.0))):
        gorse(S, (x, float(H(x, z)) - .06, z), a, 100 + k)
    # the line and the road
    _ballast(S, -130, 130, n=2200, near=70)
    line(S, -130, 130, detail=(-20, 20))
    S.mats["clay"].update({k: S.mats["inl_lane"][k] for k in ("tex", "nrm", "gls") if k in S.mats["inl_lane"]})
    for s in (1, -1):
        G.dirt_road(S, [(BRIDGE, s * z) for z in (3.0, 8, 15, 24, 36, 60)], 3.1, lambda x, z: H(x, z) + .0, seed=3 + s)
    bridge(S)
    L.telegraph(S, [(x, 0, -4.3) for x in range(-128, 129, 16)], 6.2, 0, drop=.6)
    # men's work on the bog
    for x, z, yw, a, b, c in ((-9.5, -7.2, 4, 3.4, 1.3, 1.35), (-24, 7.6, -6, 3.0, 1.3, 1.3), (32.0, -6.9, 3, 3.6, 1.35, 1.4), (-38.5, -16.0, 5, 4, 1.5, 1.6), (-31, -15.6, -4, 3.4, 1.4, 1.5), (-49, 6.4, 8, 3.0, 1.2, 1.2), (12.6, 10.5, 14, 3.2, 1.3, 1.4), (44.5, 6.0, 0, 3, 1.3, 1.3), (-22, -15.8, 8, 3.2, 1.4, 1.4)):
        turf_stack(S, (x, float(H(x, z)) - .08, z), yw, a, b, c, int(x * 3) % 50)
    _footing(S, *np.array([(x + r.normal(0, .12), z + r.normal(0, .12)) for x in np.arange(-20, -14.5, .95) for z in (-6.6, -5.6, -4.6)]).T, r)
    _footing(S, *np.array([(x + r.normal(0, .12), z + r.normal(0, .12)) for x in np.arange(6.6, 11.5, .95) for z in (5.0, 6.0)]).T, r)
    _footing(S, *np.array([(x + r.normal(0, .12), z + r.normal(0, .12)) for x in np.arange(-36, -28, .95) for z in (-14.2, -13.4)]).T, r)
    cart(S, (-15.6, float(H(-15.6, -9.4)) + .02, -10.0), 24, "turf")
    drywall(S, [(23.0, 5.2), (23.6, 11), (24.2, 20)], .85, seed=11, H=H, size=(.42, .22))
    drywall(S, [(16.8, -4.6), (16.4, -11), (15.8, -21)], .85, seed=12, H=H, size=(.42, .22))
    drywall(S, [(-62, -21), (-44, -22.5), (-20, -21.5), (0, -22.5), (15.8, -21)], .85, seed=13, H=H, size=(.62, .30), moss=False)
    for k, (x, z, q) in enumerate( ((-3.4, 4.4, .42), (-2.7, 4.9, .25), (8.2, -4.3, .38), (16.9, 5.2, .5), (-17.6, 4.9, .34), (27.9, 4.2, .4), (-30.5, -5.0, .45), (37, 4.6, .36))):
        S.add(G._lump(300 + k, 10, 7, .085, .72).flat(), "inl_rock", (x, float(H(x, z)) + .02, z), (0, k * 77, 0), q, ink=.012)
        t = r.uniform(0, 6.283, 14)
        clumps(S, x + np.cos(t) * q * 1.02, z + np.sin(t) * q * 1.02, H, .30, "inl_rush", k)
    A = cottage(S, (-7, float(H(-7, -28)) + .1, -29.0), 12, 6.8, 4.2, 2.2, 7, False, "inl_doorred", "inl_blue")
    CHIMNEYS["bog"] = A.w((6.8 * .2, 5.6, 0))
    turf_stack(S, (-1.8, float(H(-1.8, -28)), -28.6), 8, 3, 1.4, 1.4, 9)
    cottage(S, (56, 1.0, -24), -20, 6.6, 4.2, 2.2, 8, False, "inl_green", "inl_cream")
    cottage(S, (-58, .8, 27), 150, 6.6, 4.2, 2.2, 9, False, "inl_green", "inl_cream")
    for at, h, sd in (((-11.6, .6, -28.5), 5.2, 3), ((29, .3, -19), 5.0, 4), ((60, .9, -27), 5.6, 5), ((-62, .6, 25), 5.4, 6), ((46, .4, 27), 4.8, 7)):
        TR.street_tree(S, (at[0], float(H(at[0], at[2])) - .05, at[2]), h=h, seed=sd, kind="maple")
    x, z = r.uniform(-120, 120, 700), r.choice([-1, 1], 700) * r.uniform(30, 86, 700)       # dots of gorse, heather and sedge far out
    keep = np.abs(x - BRIDGE) > 3
    x, z = x[keep], z[keep]
    y = H(x, z)
    k = r.integers(0, 3, len(x))
    cr = _crowns(26)[1][0]
    for j, (c, a) in enumerate((((.50, .56, .50), 1.0), ((1.35, .92, .30), .75), ((1.05, .50, 1.5), .8))):
        q = k == j
        S.scatter(cr, "leaf_bg", np.stack([x, y + .1, z], 1)[q], np.stack([x * 0, r.uniform(0, 360, len(x)), x * 0], 1)[q], np.stack([r.uniform(.7, 1.9, len(x)), r.uniform(.4, .9, len(x)), r.uniform(.7, 1.6, len(x))], 1)[q] * a, np.tile(c, (int(q.sum()), 1)) * r.uniform(.8, 1.15, (int(q.sum()), 1)), shadow=False)
    O.hills(S, "h1", "inl_fields", 14, 92, 170, 20, (-180, 180), trees=260, y=-1.0, crowns=_crowns(34))
    O.hills(S, "h2", "inl_hill2", 17, 165, 260, 58, (-180, 180), sharp=.62, y=-6)
    _mountains(S)
    for n_, p in dict(cowline=(-2, 0, 0), track=(0, 0, 2.2), middle=(0, 0, 0), bridge=(BRIDGE, 0, 0), road_near=(BRIDGE, 1.12, 3.6), road_far=(BRIDGE, 1.12, -3.6), pool=(-6.5, 0, 5.4), stack=(-9.5, 0, -5.4), west=(-50, 0, 0), east=(50, 0, 0)).items():
        S.spot(n_, p)


def _bank(S, x0, x1, zf, s):
    """the high face of a turf cutting: two steps as the spade leaves them, wet and dark below, a fringe of heather roots on top"""
    r = np.random.default_rng(int(abs(x0) * 7))
    X = np.arange(x0 + .4, x1 - .3, .25)
    wob = .16 * np.sin(X * .9) + .10 * np.sin(X * 2.3 + 1)
    t = lambda z: HB(X, np.full(len(X), z))
    lo, hi = t(zf - s * .55), t(zf + s * .35)
    e = _smooth((X - x0 - .3) / 1.6) * _smooth((x1 - .2 - X) / 1.6)
    prof = ((-1.02, 0, -.10), (-.98, .40, .0), (-.42, .43, 0), (-.36, .97, .0), (.05, 1.02, .03), (.60, 1.0, .0))
    rows = []
    for u, v, w in prof:
        y = lo + (hi - lo) * np.clip(v, 0, 1) + w + (.02 * np.sin(X * 7 + u * 9) if 0 < v < 1 else 0)
        z = zf + s * (u + wob * (v < 1.01) + .015 * np.sign(np.sin(X * 14)))
        rows.append(np.stack([X, np.where(e > .02, y, y - .3), z], 1))
    G_ = np.array(rows)
    m = sheet(G_)
    m.uv = np.stack([np.tile(X, len(prof)), np.repeat([0, .5, 1.0, 1.6, 2.1, 2.7], len(X))], 1)
    m = m.outward((float(X.mean()), -30, zf + s * 30))
    S.add(m, "inl_peat")
    L_ = []
    for k in range(0, len(X), 1):                                  # spade marks
        if r.random() < .85:
            L_ += [[G_[0, k] + [0, .02, -s * .012], G_[1, k] + [0, 0, -s * .012]], [G_[2, k] + [0, .02, -s * .012], G_[3, k] + [0, 0, -s * .012]]]
    S.line(L_, .011, mat="inl_dark")
    n = int((x1 - x0) * 26)
    x = r.uniform(x0 + .6, x1 - .6, n)
    z = zf + s * (.10 + .16 * np.sin(x * .9) + .10 * np.sin(x * 2.3 + 1) + r.uniform(-.06, .5, n))
    clumps(S, x, z, lambda a, b: HB(a, np.full(np.shape(a), zf + s * .4)) - .02, .34, "inl_sedge", 7)
    P_, R_ = [], []
    for x in np.arange(x0 + 1.6, x1 - 1.6, .36):                   # fresh sods laid out on the upper edge and the step
        if r.random() < .75:
            z = zf - s * .70 + s * (.16 * math.sin(x * .9) + .10 * math.sin(x * 2.3 + 1))
            k = int(np.argmin(np.abs(X - x)))
            P_.append((x, lo[k] + (hi[k] - lo[k]) * .43 + .05, z))
            R_.append((r.normal(0, 3), 90 + r.normal(0, 8), 0))
    _sods(_F(S, (0, 0, 0)), P_, R_, r, .5, .9)


def _mountains(S):
    """long blue mountains with folds in their sides"""
    r = np.random.default_rng(8)
    a = np.radians(np.linspace(-180, 180, 361))
    ph = r.uniform(0, 6.283, 8)
    ridge = .30 + .70 * np.clip(.5 + sum(np.sin(a * k + p) / k ** .8 for k, p in zip((2, 3, 5, 8, 13, 21), ph)) / 2.6, 0, 1.1)
    rows = []
    for t in np.linspace(0, 1, 22):
        R = 262 + 85 * t
        f = np.abs(np.sin(a * 26 + 3 * np.sin(a * 5) + t * 2)) * .10 * math.sin(math.pi * t)
        rows.append(np.stack([np.sin(a) * R, -6 + 86 * np.maximum(ridge * math.sin(math.pi / 2 * min(1, t * 1.1)) ** 1.15 - f, 0), -np.cos(a) * R], 1))
    m = sheet(np.array(rows)).outward((0, -9999, 0))
    S.add(m, "inl_far3", shadow=False)


