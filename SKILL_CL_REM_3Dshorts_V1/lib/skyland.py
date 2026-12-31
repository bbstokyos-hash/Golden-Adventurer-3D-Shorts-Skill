"""The sky over a green country on the coast: sculpted heaped clouds in layers, and a small, very detailed land far below.

  sky(S)         the main arrangement (day and morning light)
  sky_golden(S)  a second arrangement for repeats: other clouds, another piece of land (made for the sunset sun, also good by day)

The planes stay near (0, 0, 0) with the nose to +x. Moving parts: land, cl_near, cl_mid, cl_far, cl_low, cl_wall, cl_wisps, cl_front (see the notes).
"""
import math

import cv2
import numpy as np

import highsky as HV
import highclouds as SC
import looks
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, trs, tube
from snowkit import nets, vnoise

FAR = 830.0                                                      # the sky dome; the engine draws up to 900 m from the camera


# ---------------------------------------------------------------- sky dome
def t_dome(top, mid, low, haze, sun, glow, n=2048, seed=5):
    """a clean sky without any painted clouds: deep blue above, pale at the horizon, the haze colour below it, a soft sun"""
    H, W = n // 2, n
    el = np.linspace(90, -90, H, dtype=np.float32)
    f = np.clip(el / 62, 0, 1)[:, None, None] ** .66
    a, b, c, h = (T.rgb(q) for q in (top, mid, low, haze))
    x = np.where(f < .5, c + (b - c) * f * 2, b + (a - b) * (f - .5) * 2)
    x = np.repeat(x + (h - x) * _ss(7, -2.5, el)[:, None, None], W, 1).astype(np.float32)
    az = np.linspace(0, 360, W, endpoint=False, dtype=np.float32)
    E, A = np.radians(el)[:, None], np.radians(az)[None]
    s, e = math.radians(sun[0]), math.radians(sun[1])
    d = np.degrees(np.arccos(np.clip(np.sin(E) * math.sin(e) + np.cos(E) * math.cos(e) * np.cos(A - s), -1, 1)))[..., None]
    for w, q in ((46, .42), (17, .46), (4.2, .95), (2.0, 1.0)):
        x += (T.rgb(glow) - x) * np.exp(-(d / w) ** 2) * q * _ss(-3.5, 5, el)[:, None, None]
    return T.done(x + np.random.default_rng(seed).uniform(-.7, .7, x.shape))


def _dome(S, name):
    """the dome of one look, as looks.dome makes it, only without its painted clouds and further away"""
    if looks.WANT and name not in looks.WANT:
        return
    L = looks.LOOKS[name]
    q = L["sky"]
    f = T.get(S.texdir, "sky_sk_" + name, t_dome, q["top"], q["mid"], q["low"], L["haze"][0], L["sun"], q.get("glow", "#fff2c8"))
    S.mat("sky_" + name, "#ffffff", f, 1.0, kind="sky")
    E, A = np.meshgrid(np.linspace(-.6, math.pi / 2, 26), np.linspace(0, 2 * math.pi, 65), indexing="ij")
    V = np.stack([np.sin(A) * np.cos(E), np.sin(E), -np.cos(A) * np.cos(E)], 2) * FAR
    m = sheet(V)
    S.add(Mesh(m.v, m.i, m.n, np.stack([A / (2 * math.pi), E / math.pi + .5], 2).reshape(-1, 2)), "sky_" + name, shadow=False)


# ---------------------------------------------------------------- clouds
def t_cloud(lit="#ffffff", mid="#d9e3f8", dark="#b6c7ec", base="#afc1e8", n=256):
    """the colours of a cloud: across = how much light a point gets, up = how high it lies in the cloud"""
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(1, 0, n))
    s = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))[..., None]
    a, b, c, d = (T.rgb(q) for q in (lit, mid, dark, base))
    x = c + (b - c) * s(.15, .55, u)
    x = x + (a - x) * s(.45, .97, u)
    x = x + (d - x) * (1 - s(.0, .22, v)) * (1 - .55 * s(.5, 1, u))
    return T.done(x)


def _ball_field(q, lo, step, N, k):
    """soft union of balls q (x, y, z, r) on a grid: below 0 = inside"""
    f = np.zeros(N, np.float32)
    ax = [lo[i] + step * np.arange(N[i]) for i in range(3)]
    for x, y, z, r in q:
        m = r + 3.2 / k
        a = [max(0, int(math.floor((c - m - lo[i]) / step))) for i, c in enumerate((x, y, z))]
        b = [min(N[i], int(math.ceil((c + m - lo[i]) / step)) + 1) for i, c in enumerate((x, y, z))]
        if any(p >= t for p, t in zip(a, b)):
            continue
        X, Y, Z = (ax[i][a[i]:b[i]] for i in range(3))
        d = np.sqrt((X[:, None, None] - x) ** 2 + (Y[None, :, None] - y) ** 2 + (Z[None, None, :] - z) ** 2) - r
        f[a[0]:b[0], a[1]:b[1], a[2]:b[2]] += np.exp(np.clip(-k * d, -12, 40)).astype(np.float32)
    return -np.log(f + 1e-3) / k


def _fib(n, r):
    """n directions spread evenly over a ball, turned at random"""
    i = np.arange(n) + .5
    y, a = 1 - 2 * i / n, i * 2.39996 + r.uniform(0, 6.28)
    s = np.sqrt(1 - y * y)
    d = np.stack([np.cos(a) * s, y, np.sin(a) * s], 1) + r.normal(0, .12, (n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _lumps(r, big, rmin, nm=24, ns=13, low=-.30):
    """cauliflower: middle balls on the big ones, small balls on the middle ones; buried ones are left out"""
    big = np.array(big, float)

    def free(c, rad, others, deep):
        d = np.linalg.norm(others[:, :3] - c, axis=1) - others[:, 3]
        return d.min() > -deep * rad
    mid, small = [], []
    for b in big:
        for d in _fib(nm, r):
            if d[1] < low:
                continue
            q = b[3] * r.uniform(.28, .46)
            c = b[:3] + d * b[3] * r.uniform(.84, 1.0)
            if q > rmin and c[1] > -.1 * q and free(c, q, big[np.any(big != b, axis=1)], .8):
                mid.append((*c, q))
    mid = np.array(mid).reshape(-1, 4)
    allb = np.vstack([big, mid])
    for i, b in enumerate(mid):
        for d in _fib(ns, r):
            q = b[3] * r.uniform(.34, .52)
            c = b[:3] + d * b[3] * r.uniform(.84, 1.0)
            if q > rmin and d[1] > low and c[1] > 0 and free(c, q, np.delete(allb, len(big) + i, 0), .55):
                small.append((*c, q))
    return big, mid, np.array(small).reshape(-1, 4)


def _light(f, lo, step, m, sun, reach):
    """how much light every point of the skin gets, 0..1: open sky around it and the sun not hidden by the cloud itself"""
    from scipy.ndimage import map_coordinates
    g = np.clip(f, -1.0, 1.0)
    r = np.random.default_rng(4)

    def hid(D, far, n):
        o = np.zeros(len(m.v))
        p0 = m.v + m.n * step * .9
        for t in (np.arange(n) + .6) / n:
            p = ((p0 + D * (far * t ** 1.4)) - lo) / step
            o += np.clip(.5 - map_coordinates(g, p.T, order=1, mode="constant", cval=1.0) / step, 0, 1)
        return np.exp(-o * 9.0 / n)
    s = np.array(sun, float)
    L = np.zeros(len(m.v))
    for _ in range(6):                                            # a wide soft sun
        d = s + r.normal(0, .16, 3)
        L += hid(d / np.linalg.norm(d), reach, 12) / 6
    A, C = np.zeros(len(m.v)), np.zeros(len(m.v))
    for d in _fib(12, r):
        e = m.n * 1.05 + d
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        A += hid(e, reach * .30, 6) / 12                          # open sky, wide
        C += hid(e, 5 * step, 3) / 12                             # and close by: the creases
    return L, A, C


def _cloud(seed, W, H, D, step, rmin, sun, cols=5, peak=.5, wall=False, base=True, cut=None):
    """one heaped cloud, W long (x), H high, D deep (z), its flat base on y = 0. peak: where along x the tallest tower stands. Returns a mesh whose uv = (light, height)"""
    r = np.random.default_rng(seed)
    big = []
    for i in range(cols):
        t = (i + .5) / cols + r.uniform(-.25, .25) / cols
        e = max(.24, 1 - abs(t - peak) / max(peak, 1 - peak) * .92) ** .8 * r.uniform(.62, 1.0)
        h = H * e
        R = min(D * .42, W / cols * r.uniform(.72, .95), h * .62 + .06 * H)
        x, z = (t - .5) * W * .84, r.uniform(-.22, .22) * (D - 2 * R)
        y = R * .42
        while True:                                               # a tower: balls on top of each other, smaller upwards
            q = R * (1 - .26 * min(1, y / H)) * r.uniform(.84, 1.10)
            if y + q > h:
                y = max(q * .4, h - q)
            big.append((x + r.uniform(-.34, .34) * R, y, z + r.uniform(-.28, .28) * R, q))
            if y + q >= h - 1e-6:
                break
            y += q * r.uniform(.70, .95)
        for s in (-1, 1):                                         # shoulders in front and behind, low
            q = R * r.uniform(.46, .66)
            big.append((x + r.uniform(-.4, .4) * R, q * r.uniform(.35, .7), z + s * R * r.uniform(.62, .86), q))
    a, b, c = _lumps(r, big, rmin)
    q = np.vstack([a, b, c])
    lo = np.array([(q[:, i] - q[:, 3]).min() for i in range(3)]) - 2.5 * step
    hi = np.array([(q[:, i] + q[:, 3]).max() for i in range(3)]) + 2.5 * step
    lo[1] = -2.5 * step
    N = [int(math.ceil((hi[i] - lo[i]) / step)) + 1 for i in range(3)]
    kb, km, ks = 6 / np.median(a[:, 3]), 11 / np.median(b[:, 3] if len(b) else [rmin]), 11 / max(np.median(c[:, 3]) if len(c) else rmin, rmin)      # tight creases between the balls
    f = np.minimum(_ball_field(a, lo, step, N, kb), _ball_field(b, lo, step, N, km))
    if len(c):
        g = _ball_field(c, lo, step, N, ks)
        k = 2.4 / step                                            # small lumps sit on the body with a tight crease
        f = -np.log(np.exp(np.clip(-k * f, -30, 30)) + np.exp(np.clip(-k * g, -30, 30))) / k
    if base:                                                      # the flat underside, a little uneven, with a rounded rim
        X, Y, Z = np.meshgrid(*[lo[i] + step * np.arange(N[i]) for i in range(3)], indexing="ij")
        p = -(Y - .05 * H * (vnoise(X, Z, W * .16, seed + 5) - .35))
        k = 1.6 / max(step, .03 * H)
        f = np.log(np.exp(np.clip(k * f, -30, 30)) + np.exp(np.clip(k * p, -30, 30))) / k
    for i in range(3):
        for e in (0, -1):
            np.moveaxis(f, i, 0)[e] = np.maximum(np.moveaxis(f, i, 0)[e], .01 * step)
    m = nets(f, lo, [step] * 3)
    L, A, C = _light(f, lo, step, m, sun, .75 * H)
    s = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))
    face = np.clip(m.n @ np.array(sun, float) * .5 + m.n[:, 1] * .22 + .34, 0, 1)      # how squarely each spot looks at the sun and the sky
    light = (.35 + .65 * s(.25, .85, A)) * (.45 + .55 * s(.35, .92, C)) * (.46 + .54 * L) * (.52 + .48 * face)
    if wall:                                                      # seen from close in front: every bulge bright on top, dark below
        light = s(-.45, .80, m.n @ np.array([-.38, .86, .34])) * (.30 + .70 * s(.25, .92, C)) * (.62 + .38 * s(.2, .8, A))
    m.uv = np.stack([np.clip(light, .01, .99), np.clip(m.v[:, 1] / H, .01, .99)], 1)
    if cut is not None:                                           # faces that no camera ever sees are left out
        n = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        i = m.i[n @ np.array(cut, float) < .55]
        u, j = np.unique(i, return_inverse=True)
        m = Mesh(m.v[u], j.reshape(-1, 3), m.n[u], m.uv[u])
    return m


# ---------------------------------------------------------------- the land: lines, heights
SEA = -4.0                                                       # height of the sea in land space; the fields lie at about 0


class _Line:
    """a smooth line over the land (coast, river, road, railway): points one metre apart, their direction, the nearest point of any place"""

    def __init__(s, pts, wig=0.0, seed=0, step=1.0):
        from scipy.interpolate import CubicSpline
        from scipy.spatial import cKDTree
        q = np.asarray(pts, float)
        k = np.r_[0, np.cumsum(np.sqrt(np.hypot(*np.diff(q[:, :2], axis=0).T)))]
        u = np.linspace(0, k[-1], 4000)
        p = np.stack([CubicSpline(k, q[:, i])(u) for i in (0, 1)], 1)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        n = max(4, int(d[-1] / step))
        g = np.linspace(0, d[-1], n)
        s.p = np.stack([np.interp(g, d, p[:, i]) for i in (0, 1)], 1)
        s.more = [np.interp(np.interp(g, d, u), k, q[:, i]) for i in range(2, q.shape[1])]
        s.s = g
        if wig:
            s._way()
            w = (vnoise(g, g * 0, 34, seed) - .5) * 2 + (vnoise(g, g * 0, 11, seed + 1) - .5) * .9
            s.p = s.p + s.n * (w * wig)[:, None]
        s._way()
        s.tree = cKDTree(s.p)

    def _way(s):
        t = np.gradient(s.p, axis=0)
        s.t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        s.n = np.stack([-s.t[:, 1], s.t[:, 0]], 1)                # to the right of the way

    def near(s, x, z):
        """distance, index of the nearest point, side (+1 = right of the way)"""
        P = np.stack([np.ravel(x), np.ravel(z)], 1)
        d, i = s.tree.query(P)
        side = np.sign(np.sum((P - s.p[i]) * s.n[i], 1) + 1e-9)
        sh = np.shape(x)
        return d.reshape(sh), i.reshape(sh), side.reshape(sh)

    def at(s, d):
        """place and direction at a distance along the line"""
        return np.array([np.interp(d, s.s, s.p[:, i]) for i in (0, 1)]).T, np.array([np.interp(d, s.s, s.t[:, i]) for i in (0, 1)]).T


def _ss(a, b, x):
    """smooth step from 0 at a to 1 at b"""
    q = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


class _Land:
    """one piece of country: its lines, its height at any place, and where things may stand"""

    def __init__(s, L):
        s.L, s.seed = L, L["seed"]
        s.coast = _Line(L["coast"], 2.6, L["seed"] + 3)
        s.river = _Line(L["river"], .8, L["seed"] + 5)
        s.road = _Line(L["road"])
        s.rail = _Line(L["rail"])
        e = s.river.s[-1]
        s.level = SEA + .12 + 7.5 * (1 - s.river.s / e) ** 1.2
        s.wide = np.interp(s.river.s, [0, e * .6, e - 40, e - 12, e], [2.6, 4.6, 5.6, 9, 13]) * (.80 + .40 * vnoise(s.river.s, s.river.s * 0, 19, s.seed + 9))      # how wide the river is at every point of its line
        s.clear = [np.array(q, float) for q in L.get("clear", [])]        # discs (x, z, r) without fields' hedges and trees
        s.cut = s.few = None
        s.gx, s.gz, st = np.arange(-1100, 1301, 4.0), np.arange(-1000, 1001, 4.0), []      # distances on a grid: the height is asked for millions of times
        for x in np.array_split(s.gx, 24):
            X, Z = np.meshgrid(x, s.gz, indexing="ij")
            st.append(s._apart(X, Z))
        s.grid = [np.vstack([q[k] for q in st]).astype(np.float32) for k in (0, 1)]

    def _ask(s, k, x, z):
        """a value of the grid between its points"""
        x, z = np.clip((np.asarray(x, float) + 1100) / 4.0, 0, len(s.gx) - 1.001), np.clip((np.asarray(z, float) + 1000) / 4.0, 0, len(s.gz) - 1.001)
        i, j = x.astype(int), z.astype(int)
        u, v, g = x - i, z - j, s.grid[k]
        return (g[i, j] * (1 - u) + g[i + 1, j] * u) * (1 - v) + (g[i, j + 1] * (1 - u) + g[i + 1, j + 1] * u) * v

    def _apart(s, x, z):
        """how calm the ground is, and the room a wood has (metres, below 0 = none)"""
        road, rail, air = s.road.near(x, z)[0], s.rail.near(x, z)[0], s.air(x, z)
        d = np.minimum(road, rail)
        q, j, _ = s.river.near(x, z)
        w = np.min([d - 3.4, s.shore(x, z)[0] - 7, air - 4, q - s.wide[j] / 2 - 2.0], 0)
        d = np.minimum(d - 9, air)
        for q in [q[:3] for q in s.L["towns"]] + s.L["clear"]:
            q = np.hypot(x - q[0], z - q[1]) - q[2]
            d, w = np.minimum(d, q), np.minimum(w, q - 1.5)
        return _ss(0, 34, d), w

    def air(s, x, z):
        """metres to the uneven edge of the airfield, below 0 inside"""
        cx, cz, rx, rz, yaw = s.L["air"]
        a = math.radians(yaw)
        u, v = (x - cx) * math.cos(a) + (z - cz) * math.sin(a), -(x - cx) * math.sin(a) + (z - cz) * math.cos(a)
        return np.hypot(u, v) - _airedge(np.arctan2(v, u), rx, rz)

    def wood(s, x, z):
        """above 0 inside a wood: a few big connected shapes with ragged edges; they keep away from roads, water, houses"""
        x, z = np.asarray(x, float), np.asarray(z, float)
        v = lambda c, k: vnoise(x, z, c, s.seed + k)
        w = .60 * v(88, 60) + .27 * v(37, 61) + .09 * v(11, 62) + .04 * v(4, 63)
        for a, b, k in s.L["sow"]:
            if k == "wood":
                w = w + .42 * np.exp(-((x - a) ** 2 + (z - b) ** 2) / 210)
        d = s._ask(1, x, z)
        if s.cut is None:
            return np.where(d > 0, w, -9)
        w = np.minimum(w - s.cut, d * .035)
        if s.few is not None:
            i, j = np.round((x + 760) / 2).astype(int), np.round((z + 760) / 2).astype(int)
            w = np.where(s.few[np.clip(i, 0, s.few.shape[0] - 1), np.clip(j, 0, s.few.shape[1] - 1)], np.minimum(w, -.2), w)
        return w

    def trim(s):
        """how much of the country is wood"""
        p = np.stack(np.meshgrid(np.arange(-460, 620, 6.5), np.arange(-430, 230, 6.5)), 2).reshape(-1, 2)
        p = p[s.shore(p[:, 0], p[:, 1])[0] > 0]
        s.cut = float(np.quantile(s.wood(p[:, 0], p[:, 1]), .86))
        from scipy.ndimage import binary_dilation, label
        x, z = np.meshgrid(np.arange(-760, 1000, 2.0), np.arange(-760, 760, 2.0), indexing="ij")
        w = np.concatenate([s.wood(a, b) for a, b in zip(np.array_split(x, 12), np.array_split(z, 12))]) > 0
        lab, n = label(w)
        few = np.bincount(lab.ravel(), minlength=n + 1) < 55      # a lone lump of a few crowns is no wood
        few[0] = False
        s.few = binary_dilation(few[lab], iterations=2)

    def shore(s, x, z):
        """metres to the coast: above 0 on land"""
        d, i, side = s.coast.near(x, z)
        return -d * side, i

    def h(s, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        v = lambda c, k: vnoise(x, z, c, s.seed + k) - .5
        b = 5.0 * v(150, 1) + 1.8 * v(58, 2)
        for x0, z0, x1, z1, hh, w in s.L["downs"]:                # long chalk hills
            d = np.array([x1 - x0, z1 - z0], float)
            t = np.clip(((x - x0) * d[0] + (z - z0) * d[1]) / (d @ d), 0, 1)
            q = np.hypot(x - x0 - t * d[0], z - z0 - t * d[1])
            b = b + hh * np.exp(-(q / w) ** 2) * (.75 + .9 * v(90, 7))
        n = 2 * vnoise(x, z, 105, s.seed + 20) - 1                  # soft ridges and hollows
        n = np.clip(1.01 - np.sqrt(n * n + .03), 0, 1)
        b = b + s._ask(0, x, z) * (10 * (n ** 1.5 - .33) + 3.4 * v(44, 21))
        a, i = s.shore(x, z)
        k = 1 - _ss(4, 78, a)
        b = b * (1 - k) + (SEA + s.coast.more[0][i]) * k
        d, j, _ = s.river.near(x, z)
        lv = s.level[j] + .30
        d = np.maximum(d - s.wide[j] / 2 - .6, 0)                   # the bed of the river is flat
        q = b - lv
        b = lv + np.maximum(q, 0) * (1 - np.exp(-(d / 17) ** 2)) + np.minimum(q, 0) * (1 - np.exp(-(d / 90) ** 2))
        return np.maximum(b, SEA + .3)

    def up(s, x, z, e=.8):
        """upward direction of the ground"""
        g = np.stack([s.h(x - e, z) - s.h(x + e, z), np.full(np.shape(x), 2 * e), s.h(x, z - e) - s.h(x, z + e)], -1)
        return g / np.linalg.norm(g, axis=-1, keepdims=True)

    def far(s, x, z):
        """distance from the strip that is seen from close above (first dives)"""
        x0, x1, zz = s.L["strip"]
        return np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), z - zz)

    def free(s, x, z, road=1.1, rail=1.5, river=2.4, shore=1.2, clear=True, lanes=0.0):
        """True where something may stand"""
        q, j, _ = s.river.near(x, z)
        ok = (s.road.near(x, z)[0] > road) & (s.rail.near(x, z)[0] > rail) & (q > river - 1.6 + s.wide[j] / 2) & (s.shore(x, z)[0] > shore) & (s.air(x, z) > .8)
        if clear:
            for cx, cz, r in s.clear:
                ok &= np.hypot(x - cx, z - cz) > r
        if lanes and len(getattr(s, "lanepts", [])):
            ok &= s.lanetree.query(np.stack([x, z], 1))[0] > lanes
        return ok


def _airedge(a, rx, rz):
    """the outline of a grass airfield in every direction a: a crooked piece of pasture with rounded corners, never a clean oval"""
    p = np.array([(-1.0, -.42), (-.40, -.94), (.52, -.80), (1.02, -.34), (.88, .52), (.22, .98), (-.62, .74), (-1.04, .22)]) * [rx, rz]
    t = np.linspace(-np.pi, np.pi, 721)[:-1]
    d = np.stack([np.cos(t), np.sin(t)], 1)
    q, e = p, np.roll(p, -1, 0) - p
    c = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]      # where a ray from the middle meets each side
    c = np.where(np.abs(c) < 1e-9, 1e-9, c)
    u = (q[None, :, 0] * e[None, :, 1] - q[None, :, 1] * e[None, :, 0]) / c
    k = (q[None, :, 0] * d[:, None, 1] - q[None, :, 1] * d[:, None, 0]) / c
    r = np.where((u > 0) & (k >= -1e-6) & (k <= 1 + 1e-6), u, 9e9).min(1)
    from scipy.ndimage import gaussian_filter1d
    r = gaussian_filter1d(r, 9, mode="wrap")
    return np.interp(a, np.r_[t, np.pi], np.r_[r, r[0]])


def _warp(x, z, seed):
    """bends the straight cuts of the fields a little"""
    f = lambda c, k: vnoise(x, z, c, seed + k) - .5
    return x + 22 * f(210, 40) + 7 * f(64, 41), z + 22 * f(210, 42) + 7 * f(64, 43)


def _sweep(P, run, lat, y, uv=None, up=False):
    """a skin along many lines at once. P: n x 2 places in order, run: number of the line of each place, lat: n x k offsets to the right, y: n x k heights. uv: n x k x 2 or None (metres along, across)"""
    n, k = lat.shape
    same = run[1:] == run[:-1]
    d = np.diff(P, axis=0)
    t = np.zeros((n, 2))
    t[:-1][same] += d[same]
    t[1:][same] += d[same]
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    r = np.stack([-t[:, 1], t[:, 0]], 1)
    V = np.stack([P[:, :1] + r[:, :1] * lat, y, P[:, 1:] + r[:, 1:] * lat], 2)
    if uv is None:
        s = np.r_[0, np.cumsum(np.hypot(*d.T))]
        uv = np.stack([np.repeat(s[:, None], k, 1), lat], 2)
    i = np.nonzero(same)[0]
    T3 = []
    for c in range(k - 1):
        a, b, e, f = i * k + c, (i + 1) * k + c, (i + 1) * k + c + 1, i * k + c + 1
        T3 += [np.stack([a, f, e], 1), np.stack([a, e, b], 1)]
    m = Mesh(V.reshape(-1, 3), np.vstack(T3), np.tile([0., 1, 0], (n * k, 1)), np.reshape(uv, (-1, 2)))
    if not up:
        m.n = m.normals()
    return m


def _ribbon(W, line, w, dy, s0=None, s1=None, step=1.0, k=3, uv=None, y=None):
    """a flat band lying on the land along a line, w wide (number or array over the line); dy above the ground. uv: metres of one tile along; across runs 0..1"""
    s0, s1 = 0 if s0 is None else s0, line.s[-1] if s1 is None else s1
    g = np.linspace(s0, s1, max(2, int((s1 - s0) / step) + 1))
    P, _ = line.at(g)
    ww = np.interp(g, line.s, np.broadcast_to(np.asarray(w, float), len(line.s)))
    a = np.linspace(-.5, .5, k)
    lat = ww[:, None] * a[None]
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    X, Z = P[:, :1] - t[:, 1:] * lat, P[:, 1:] + t[:, :1] * lat
    H = (W.h(X, Z) if y is None else np.repeat(np.interp(g, line.s, y)[:, None], k, 1)) + dy
    U = None if uv is None else np.stack([np.repeat((g / uv)[:, None], k, 1), np.repeat(a[None] + .5, len(g), 0)], 2)
    m = _sweep(P, np.zeros(len(g), int), lat, H, U, up=True)
    m.n = W.up(m.v[:, 0], m.v[:, 2]) if y is None else m.n
    return m


def _patch(W, cx, cz, rx, rz, turn, dy, rings=5, seg=40, wob=.06, seed=0, y=None):
    """an oval piece of other ground lying on the land; uv in metres"""
    a = np.linspace(0, 2 * np.pi, seg + 1)
    R = np.linspace(0, 1, rings + 1)[1:]
    w = 1 + wob * (np.sin(a * 3 + seed) + .7 * np.sin(a * 5 + seed * 2))
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    u, v = np.cos(a) * rx * w, np.sin(a) * rz * w
    X = cx + np.concatenate([[0], np.outer(R, u * c - v * s).ravel()])
    Z = cz + np.concatenate([[0], np.outer(R, u * s + v * c).ravel()])
    n = seg + 1
    T3 = [[0, 1 + k + 1, 1 + k] for k in range(seg)]
    for i in range(rings - 1):
        for k in range(seg):
            p, q = 1 + i * n + k, 1 + (i + 1) * n + k
            T3 += [[p, p + 1, q + 1], [p, q + 1, q]]
    U = np.stack([(X - cx) * c + (Z - cz) * s, -(X - cx) * s + (Z - cz) * c], 1)
    H = W.h(X, Z) + dy if y is None else np.full(len(X), y)
    return Mesh(np.stack([X, H, Z], 1), T3, W.up(X, Z) if y is None else np.tile([0., 1, 0], (len(X), 1)), U)


# ---------------------------------------------------------------- the land: fields
def _parcels(r, box, size, skip):
    """cuts a big box again and again into crooked fields. Returns the fields (corner lists) and the cuts (a, b, size of the piece that was cut)"""
    x0, x1, z0, z1 = box
    todo, out, cuts = [np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float)], [], []
    while todo:
        p = todo.pop()
        x, y = p.T
        a = .5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        c = p.mean(0)
        if skip(c, math.sqrt(a)):
            continue
        if a < size(c) * r.uniform(.75, 1.7):
            out.append(p)
            continue
        q = p - c
        e = np.roll(p, -1, 0) - p
        d = e[np.linalg.norm(e, axis=1).argmax()]
        d = d / np.linalg.norm(d)
        t = r.normal(0, .16)
        nrm = np.array([d[0] * math.cos(t) - d[1] * math.sin(t), d[0] * math.sin(t) + d[1] * math.cos(t)])
        ext = np.ptp(q @ d)
        s = (p - c) @ nrm - ((q @ d).max() + (q @ d).min()) / 2 - r.uniform(-.12, .12) * ext
        A, B, X = [], [], []
        for i in range(len(p)):
            j = (i + 1) % len(p)
            (A if s[i] >= 0 else B).append(p[i])
            if (s[i] >= 0) != (s[j] >= 0):
                e = p[i] + (p[j] - p[i]) * (s[i] / (s[i] - s[j]))
                A.append(e), B.append(e), X.append(e)
        if len(A) < 3 or len(B) < 3 or len(X) != 2:
            out.append(p)
            continue
        cuts.append((X[0], X[1], a))
        todo += [np.array(A), np.array(B)]
    return out, cuts


def _tess(polys, longest):
    """triangles of many crooked fields, long edges cut in half until they are short enough (corner places k x 3 x 2, field number)"""
    V, F = [], []
    for k, p in enumerate(polys):
        for j in range(1, len(p) - 1):
            V.append([p[0], p[j], p[j + 1]])
            F.append(k)
    V, F = np.array(V), np.array(F)
    done = []
    for _ in range(14):
        L = np.stack([np.linalg.norm(V[:, (i + 1) % 3] - V[:, i], axis=1) for i in range(3)], 1)
        i = L.argmax(1)
        k = np.arange(len(V))
        a, b, c = V[k, i], V[k, (i + 1) % 3], V[k, (i + 2) % 3]
        m = (a + b) / 2
        cut = L.max(1) > longest(m)
        done.append((V[~cut], F[~cut]))
        if not cut.any():
            break
        V = np.concatenate([np.stack([a, m, c], 1)[cut], np.stack([m, b, c], 1)[cut]])
        F = np.concatenate([F[cut], F[cut]])
    else:
        done.append((V, F))
    return np.concatenate([a for a, _ in done]), np.concatenate([b for _, b in done])


def _clip(V, s, *more):
    """keeps the part of flat triangles (k x 3 x 2) where the value s (k x 3) is above 0"""
    inn = (s > 0).sum(1)
    out, add = [V[inn == 3]], [[q[inn == 3]] for q in more]
    for k in np.nonzero((inn == 1) | (inn == 2))[0]:
        p = []
        for i in range(3):
            j = (i + 1) % 3
            if s[k, i] > 0:
                p.append(V[k, i])
            if (s[k, i] > 0) != (s[k, j] > 0):
                p.append(V[k, i] + (V[k, j] - V[k, i]) * s[k, i] / (s[k, i] - s[k, j]))
        for j in range(1, len(p) - 1):
            out.append(np.array([[p[0], p[j], p[j + 1]]]))
            for q, o in zip(add, more):
                q.append(o[k:k + 1])
    return (np.concatenate(out), *[np.concatenate(q) for q in add])


# one crop: ground, dark, light, colour and number of its rows in 24 m, their strength, wheel tracks
FIELD = dict(wheat=("#d8c890", "#c2b078", "#ebdfb4", "#b09c64", 22, .30, 1), barley=("#ddd0a4", "#cabb88", "#efe6c6", "#b8a672", 20, .28, 1), stubble=("#e0d3b0", "#ccbc94", "#f0e7cc", "#b7a478", 15, .36, 0),
             hay=("#9ca571", "#87905e", "#b3b98c", "#c6bf95", 9, .52, 0), pasture=("#8c9969", "#77865a", "#a4ae82", "#6c7a55", 0, 0, 0), clover=("#78875f", "#657551", "#909d74", "#5b6a4a", 0, 0, 0),
             plough=("#87755c", "#73624c", "#9d8b70", "#5f5140", 24, .46, 0), roots=("#64804a", "#536d40", "#7f9a5e", "#7c6650", 26, .60, 0), potato=("#587448", "#48623c", "#6f8b58", "#75604a", 24, .66, 0),
             mustard=("#cbb852", "#b3a142", "#dccb72", "#8d9440", 18, .36, 0), down=("#9aa870", "#84945c", "#b4bf8c", "#8c9660", 0, 0, 0), wood=("#3a5634", "#2f492e", "#4c6a40", "#2f492e", 0, 0, 0))


def t_field(kind="wheat", n=1024, seed=1):
    """24 x 24 m of one crop seen from the air, in the quiet colours of August; its rows run along the picture"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    base, dark, light, rows, k, w, tracks = FIELD[kind]
    A, B, C = T.noise(n, 3, seed, 4), T.noise(n, 13, seed + 1, 4), T.noise(n, 90, seed + 2, 2)
    S = cv2.resize(T.noise(n, 40, seed + 3, 2), (n * 8, n), interpolation=cv2.INTER_LINEAR)[:, :n]        # worn along the rows
    mix = lambda x, h, m: x + (T.rgb(h) - x) * np.clip(m, 0, 1)[..., None]
    x = T.paint(base, dark, light, np.clip(.5 + 1.0 * (A - .5) + .9 * (B - .5) + .25 * (C - .5), 0, 1))
    if k:
        q = .5 + .5 * np.cos(2 * np.pi * (v * k + .10 * (B - .5)))
        x = mix(x, rows, _ss(.35, .95, q) * w * (.55 + .9 * S))
        lane = np.floor(v * k) % 5 == 2                           # one strip in five was cut or drilled at another time
        x = mix(x, light, lane * .16)
    else:                                                         # grazed: tussocks, trodden and lush places
        x = mix(x, dark, _ss(.56, .74, B) * .65)
        x = mix(x, light, _ss(.42, .28, B) * .55)
        r = np.random.default_rng(seed + 9)
        m = np.zeros((n, n), np.uint8)
        for a, b, q in zip(r.integers(12, n - 12, 150), r.integers(12, n - 12, 150), r.integers(4, 13, 150)):
            cv2.circle(m, (int(a), int(b)), int(q), int(r.integers(70, 200)), -1, cv2.LINE_AA)
        x = mix(x, rows, cv2.GaussianBlur(m, (0, 0), 2.2) / 255.0 * .8)
    if tracks:
        for at in (.30, .335, .80, .835):
            x = mix(x, "#8f8152", np.clip(1 - np.abs(v - at) / .006, 0, 1) * .7)
    if kind == "wheat":                                           # laid by wind and rain
        x = mix(x, "#dfd09c", _ss(.66, .78, A * .6 + B * .4) * .7)
    return T.done(x)


CROPS = dict(wheat=("#ffffff", "#ece6d2", "#fbf3dc"), barley=("#ffffff", "#eeeadb"), stubble=("#ffffff", "#ece7dc"), hay=("#ffffff", "#e2e8d2"), pasture=("#ffffff", "#dbe4d2", "#f6efd2"), clover=("#ffffff", "#e4ead8"), plough=("#ffffff", "#e6e2dc"),
             roots=("#ffffff",), potato=("#ffffff",), mustard=("#ffffff",), down=("#ffffff", "#eeeedd"), wood=("#ffffff",))
SOW = dict(clover=.13, pasture=.27, hay=.17, roots=.03, potato=.02, barley=.09, wheat=.16, stubble=.10, plough=.03)      # in the order of their colour: neighbours in this row often lie side by side


# ---------------------------------------------------------------- the land: small models (about 1 : 9, houses and trees a little too big so that they read)
def t_tree(n=256, seed=3):
    """a crown: dark below, sunny on top, dappled"""
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, n))
    A, B = T.noise(n, 9, seed, 3), T.noise(n, 26, seed + 1, 2)
    f = np.clip(v * .95 + .42 * (A - .5) + .34 * (B - .5), 0, 1)[..., None]
    a, b, c, d = (T.rgb(q) for q in ("#213a2b", "#3a5838", "#637c4a", "#929f62"))
    x = np.where(f < .4, a + (b - a) * f / .4, np.where(f < .75, b + (c - b) * (f - .4) / .35, c + (d - c) * (f - .75) / .25))
    return T.done(x)


CROWNS = 17                                                      # the pattern of crowns in a wood repeats after so many of them each way; the picture and the shape share it


def _crowns(x, z):
    """for places measured in crowns: distance to the middle of the nearest crown, to that of the second, and the nearest crown's own two chance numbers"""
    h1 = lambda i, j, k: ((np.sin((i % CROWNS) * 12.71 + (j % CROWNS) * 31.17 + k * 74.7 + 2.1) * 4375.85453) % 1.0)
    i, j = np.floor(x), np.floor(z)
    best, two, a, b = np.full(x.shape, 9e9), np.full(x.shape, 9e9), np.zeros(x.shape), np.zeros(x.shape)
    for p in (-1, 0, 1):
        for q in (-1, 0, 1):
            u, v = i + p, j + q
            c = h1(u, v, 3)
            d = np.hypot(u + .5 + .92 * (h1(u, v, 1) - .5) - x, v + .5 + .92 * (h1(u, v, 2) - .5) - z) - .26 * c
            k = d < best
            two = np.where(k, best, np.minimum(two, d))
            best, a, b = np.where(k, d, best), np.where(k, c, a), np.where(k, h1(u, v, 4), b)
    return best, two, a, b


def t_canopy(n=2048, seed=15):
    """a wood from above, 17 x 17 crowns: every tree its own green, made of clumps of leaves, dark gaps between the trees"""
    N = lambda c, k, o=2: T.noise(n, c, seed + k, o)
    g = (np.arange(n) + .5) / n * CROWNS
    wx, wz = .34 * (N(CROWNS * 2, 1) - .5) + .16 * (N(CROWNS * 6, 2) - .5), .34 * (N(CROWNS * 2, 3) - .5) + .16 * (N(CROWNS * 6, 4) - .5)
    q = [np.stack(_crowns(*(np.meshgrid(g, g[k:k + 256]) + np.stack([wx[k:k + 256], wz[k:k + 256]])))) for k in range(0, n, 256)]
    d, two, u, b = np.concatenate(q, 1).astype(np.float32)
    dome = np.sqrt(np.clip(1 - (np.maximum(d, 0) / .80) ** 2, 0, 1))
    gap = _ss(.0, .20, two - d)
    A, B = N(CROWNS * 5, 5, 1), N(CROWNS * 13, 6, 2)              # clumps, leaves
    f = .06 + (.10 + .90 * gap) * (.20 + .52 * dome) * (.78 + .40 * b) + (.35 + .65 * gap) * (.62 * (A - .5) + .42 * (B - .5))
    f = np.clip(f, 0, 1)[..., None]
    a, b, c, e = (T.rgb(h) for h in ("#0f1f19", "#25402d", "#40603a", "#7a8c54"))
    x = np.where(f < .28, a + (b - a) * f / .28, np.where(f < .62, b + (c - b) * (f - .28) / .34, c + (e - c) * (f - .62) / .38))
    q = np.stack([np.interp(u, [0, .3, .6, .85, 1], y) for y in ([.86, .94, 1.0, 1.06, 1.13], [.93, .97, 1.0, 1.04, 1.06], [1.12, 1.0, .95, .84, .76])], 2)
    return T.done(x * q)


def t_crownshade(n=256, seed=18, tint="#1b2a30", k=.50):
    """RGBA: the soft shadow of one tree, its foot at the left end (u = 0); the middle of its left half is even, so a hedge can use it too"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    x, y = u * 2 - 1, v * 2 - 1
    A, B = T.noise(n, 5, seed, 3), T.noise(n, 13, seed + 1, 2)
    w = np.interp(x, [-1, -.7, -.1, .5, 1], [.62, .86, .92, .74, .30])      # narrower towards the top of the crown
    d = np.sqrt((y / w) ** 2 + np.clip((np.abs(x) - .42) / .58, 0, 9) ** 2) + .24 * (A - .5) + .16 * (B - .5)
    a = _ss(1.0, .50, d) * np.interp(u, [0, .45, 1], [1, .96, .55]) * _ss(1.0, .93, np.maximum(np.abs(x), np.abs(y)))
    return np.dstack([np.broadcast_to(T.rgb(tint), (n, n, 3)).astype(np.uint8), (np.clip(a, 0, 1) * k * 255).astype(np.uint8)])


def t_verge(n=512, seed=16):
    """RGBA: the rough grass along a hedge, its edges ragged and soft"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    A, B = T.noise(n, 7, seed, 4), T.noise(n, 30, seed + 1, 3)
    e = np.abs(v - .5) * 2 + .55 * (A - .5) + .30 * (B - .5)
    x = T.paint("#58713f", "#465e36", "#7b8b54", B)
    return np.dstack([T.done(x), (_ss(.92, .45, e) * 205).astype(np.uint8)])


def t_air(n=1024, seed=17):
    """a grass airfield seen from the air, 1.1 of its size each way: mown at different times, worn where they land, filled bomb holes, a grey track round it with parking circles"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    x, y = (u - .5) * 2.2, (v - .5) * 2.2                          # -1.1..1.1 of the half sizes
    A, B, C = T.noise(n, 4, seed, 4), T.noise(n, 18, seed + 1, 3), T.noise(n, 90, seed + 2, 2)
    mix = lambda p, h, m: p + (T.rgb(h) - p) * np.clip(m, 0, 1)[..., None]
    p = T.paint("#7f9459", "#6a8049", "#99a86f", np.clip(.5 + .9 * (A - .5) + .5 * (B - .5) + .3 * (C - .5), 0, 1))
    w = np.floor((x * .94 + y * .34 + .05 * (A - .5)) * 6.5)
    p = mix(p, "#9dab73", ((w % 3) == 0) * .42)
    p = mix(p, "#657c47", ((w % 3) == 1) * .34)
    p = mix(p, "#5b7142", _ss(.60, .78, B) * .5)
    for a, b, wd, k in ((8, .04, .085, .62), (-31, -.10, .070, .48), (62, .12, .055, .34)):      # three ways to land, pale and worn
        q = -x * math.sin(math.radians(a)) + y * math.cos(math.radians(a)) - b + .05 * (A - .5)
        p = mix(p, "#b5aa7c", _ss(wd, wd * .35, np.abs(q)) * k * (.35 + 1.1 * B))
    r = np.random.default_rng(seed)
    for a, b, q in zip(r.uniform(-.6, .6, 7), r.uniform(-.5, .5, 7), r.uniform(.02, .038, 7)):      # filled bomb holes
        d = np.hypot(x - a, y - b) + .02 * (B - .5)
        p = mix(p, "#a48f70", _ss(q, q * .7, d) * .85)
    ed = _airedge(np.arctan2(y * .66, x), 1.0, .66)
    d = np.hypot(x, y * .66) - (ed - .072)
    p = mix(p, "#a9a79b", _ss(.017, .012, np.abs(d)) * .85)
    for a in (-2.5, -1.75, -.55, .55, 1.35, 2.45):
        q = _airedge(np.array(a), 1.0, .66) - .135
        d = np.hypot(x - q * math.cos(a), y * .66 - q * math.sin(a))
        p = mix(p, "#b0ada0", _ss(.056, .050, d))
        p = mix(p, "#8f8d84", _ss(.012, .004, np.abs(d - .034)) * .5)
    return T.done(p)


def t_veil(name="COUNTRY_A", sun=(0., 1., 0.), ver="", n=1536, shade=0.0):
    """RGBA over one whole piece of land (x -760..1000, z -760..760): cloud shadows, slopes that turn from the sun, damp hollows, dry crests, large changes of tone"""
    from scipy.ndimage import gaussian_filter as gf
    W = _Land(globals()[name])
    x, z = np.linspace(-760, 1000, n), np.linspace(-760, 760, n)
    X, Z = np.meshgrid(x, z)
    H = np.vstack([W.h(X[k:k + 128], Z[k:k + 128]) for k in range(0, n, 128)])
    on = np.vstack([_ss(2, 22, W.shore(X[k:k + 128], Z[k:k + 128])[0]) for k in range(0, n, 128)])
    gz, gx = np.gradient(gf(H, 2), z, x)
    q = math.hypot(sun[0], sun[2])
    s = -(gx * sun[0] + gz * sun[2]) / q                          # rise of the ground towards the sun
    hol = gf(H, 26) - gf(H, 4)                                    # above 0 in hollows
    A = .6 * vnoise(X, Z, 47, W.seed + 70) + .4 * vnoise(X, Z, 17, W.seed + 71)
    col, al = np.zeros((n, n, 3)), np.zeros((n, n))

    def lay(h, a):
        nonlocal col, al
        a = np.clip(a, 0, 1)
        o = a + al * (1 - a)
        col = (T.rgb(h) * a[..., None] + col * (al * (1 - a))[..., None]) / np.maximum(o, 1e-5)[..., None]
        al = o
    W.trim()
    open_ = 1 - np.vstack([_ss(-.05, .02, W.wood(X[k:k + 128], Z[k:k + 128])) for k in range(0, n, 128)])      # nothing but cloud shadow lies over a wood
    c = .56 * vnoise(X + shade, Z, 118, W.seed + 90) + .30 * vnoise(X + shade, Z, 47, W.seed + 91) + .14 * vnoise(X, Z, 17, W.seed + 92)
    c = _ss(np.quantile(c, .77), np.quantile(c, .82), c)
    if sun[1] < .3:                                               # the veil is not lit: under a low sun anything but near-black in it would glow like mist
        lay("#0b0a14", _ss(.45, .18, A) * .16 * on * open_)
        lay("#0b0a14", _ss(-.02, -.17, s) * .24 * on * open_)
        lay("#0b0a14", c * .26)
    else:
        lay("#d9cf9c", (_ss(.55, .85, A) * .16 + _ss(.4, 2.2, -hol) * .13) * on * open_)
        lay("#33492f", (_ss(.45, .18, A) * .22 + _ss(.3, 2.2, hol) * .24) * on * open_)
        lay("#f4e6b4", _ss(.03, .16, s) * .15 * on * open_)
        lay("#1e3150", _ss(-.02, -.17, s) * .34 * on * open_)
        lay("#14223c", c * .40)
    return np.dstack([T.done(col), (np.clip(al, 0, 1) * 255).astype(np.uint8)])


def t_path(kind="road", n=512, seed=4):
    """bands that run along u: main road, lane, railway, river"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    A, B = T.noise(n, 8, seed, 4), T.noise(n, 60, seed + 1, 2)
    e = np.abs(v - .5) * 2                                        # 0 in the middle, 1 at the edge
    mix = lambda x, h, m: x + (T.rgb(h) - x) * np.clip(m, 0, 1)[..., None]
    if kind == "road":
        x = T.paint("#b3aea6", "#9d9890", "#c9c4ba", .3 + .3 * A + .4 * (B - .5))
        x = mix(x, "#f4efe0", (e < .035) * ((u * 14) % 1 < .5) * .55)
        x = mix(x, "#d9d2bd", _ss(.80, .86, e))
        x = mix(x, "#6f8550", _ss(.92, .97, e + .06 * (A - .5)))
    elif kind == "lane":
        x = T.paint("#cdbd98", "#b7a47c", "#dfd3b4", .3 + .4 * A + .4 * (B - .5))
        x = mix(x, "#7f9258", _ss(.16, .06, e + .14 * (A - .5)) * .8)
        x = mix(x, "#71874e", _ss(.74, .86, e + .22 * (A - .5)))
    elif kind == "rail":
        x = T.paint("#a59c92", "#857c74", "#c4bcb0", .3 + .3 * A + .7 * (B - .5))
        x = mix(x, "#5b4030", ((u * 26) % 1 < .42) * (e < .52))
        x = mix(x, "#d9e2ea", (np.abs(e - .33) < .045) * 1.0)
        x = mix(x, "#71874e", _ss(.84, .95, e + .10 * (A - .5)))
    else:
        x = T.paint("#345767", "#284654", "#466c7a", .30 + .45 * A)      # dark water; the sky lies on it in long pale streaks
        w = cv2.resize(T.noise(n, 26, seed + 5, 3)[:, :n // 8], (n, n), interpolation=cv2.INTER_LINEAR)
        x = mix(x, "#9dbfca", _ss(.50, .85, w) * _ss(.85, .30, e) * .42)
        x = mix(x, "#223f3a", _ss(.62, .84, e + .16 * (A - .5)) * .75)      # the shade of the bank
        x = mix(x, "#b9ad88", _ss(.86, .95, e + .20 * (B - .5)) * (A > .56))      # gravel here and there
    return T.done(x)


def t_chalk(n=1024, seed=6):
    """a white chalk cliff, 22 m along: beds with thin lines of flint, upright cracks, ledges with their shade, broad hollows, stains from the turf, darker foot"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    y = 1 - v
    A, B = T.noise(n, 6, seed, 5), T.noise(n, 40, seed + 1, 3)
    st = cv2.resize(T.noise(n, 64, seed + 2, 2)[:32], (n, n), interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(T.noise(n, 7, seed + 3, 3)[:n // 3], (n, n), interpolation=cv2.INTER_LINEAR)      # broad upright hollows
    mix = lambda x, h, m: x + (T.rgb(h) - x) * np.clip(m, 0, 1)[..., None]
    x = T.paint("#e2ddcd", "#bdb8ac", "#fbf8ee", np.clip(.5 + .7 * (A - .5) + .3 * (B - .5) + .45 * (st - .5), 0, 1))
    x = mix(x, "#8f939c", _ss(.60, .24, up) * .46)
    w = y * 9 + .45 * A + .5 * up
    x = mix(x, "#77756f", (np.abs(w % 1 - .5) < .030) * (B > .45) * .34)
    b = np.floor(w)                                               # every bed its own tone, with a shaded ledge under some
    x = mix(x, "#a8a496", ((b % 3) == 1) * .28)
    x = mix(x, "#6f7078", _ss(.16, .02, w % 1) * ((b % 2) == 0) * _ss(.38, .56, A) * .62)
    r = np.random.default_rng(seed)
    m = np.zeros((n, n), np.uint8)
    for _ in range(15):                                           # cracks, wandering downwards
        a, t, L = r.integers(20, n - 20), int(r.integers(0, n * 3 // 4)), int(r.integers(n // 7, n // 2))
        q = np.arange(0, L, 22)
        q = np.stack([a + np.cumsum(r.normal(0, 4.5, len(q))), t + q], 1).astype(np.int32)
        cv2.polylines(m, [q], False, int(r.integers(120, 255)), int(r.integers(1, 5)), cv2.LINE_AA)
    x = mix(x, "#62646c", cv2.GaussianBlur(m, (0, 0), 1.4) / 255.0 * .62)
    x = mix(x, "#a3ab78", _ss(.82, 1.0, y + .30 * (st - .5)) * .80)
    x = mix(x, "#8b9484", _ss(.20, .0, y + .12 * (A - .5)) * .75)
    return T.done(x)


def t_sea(n=2048, seed=8):
    """open sea from above: deep blue, wind streaks, small wave lines and white horses; 110 m"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    A, B, C = T.noise(n, 4, seed, 5), T.noise(n, 60, seed + 1, 3), T.noise(n, 20, seed + 2, 3)
    x = T.paint("#1c73ab", "#125c93", "#2f8fc0", .25 + .5 * A * .8 + .35 * (B - .5))
    w = np.sin(2 * np.pi * (v * 46 + u * 9 + 1.6 * (C - .5)))
    x = x + (T.rgb("#58b2d6") - x) * (_ss(.72, 1.0, w) * _ss(.45, .75, B) * .55)[..., None]
    x = x + (T.rgb("#0f5288") - x) * (_ss(.60, 1.0, -w) * .30)[..., None]
    r = np.random.default_rng(seed)
    m = np.zeros((n, n), np.uint8)
    for _ in range(420):
        a, b, L = r.integers(20, n - 40), r.integers(12, n - 12), r.integers(5, 20)
        q = np.array([[a, b], [a + L // 2, b + r.integers(-3, 2)], [a + L, b + 1]], np.int32)
        cv2.polylines(m, [q], False, int(r.integers(120, 255)), int(r.integers(1, 4)), cv2.LINE_AA)
    x = x + (T.rgb("#f4fcff") - x) * (m / 255.0 * .85)[..., None]
    return T.done(x)


def t_shallow(n=512, seed=9):
    """RGBA band along a beach, v = 0 at the water's edge: turquoise that fades outwards, broken white surf lines"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    y = 1 - v
    A, B = T.noise(n, 5, seed, 4), T.noise(n, 34, seed + 1, 3)
    x = T.rgb("#4fc4c8") + (T.rgb("#2a94bc") - T.rgb("#4fc4c8")) * _ss(.1, .8, y)[..., None]
    a = (1 - _ss(.15, .98, y + .16 * (A - .5))) * .82
    for at, w, k in ((.045, .040, 1.0), (.17, .020, .95), (.29, .015, .85), (.42, .011, .7)):
        d = np.abs(y - at - .075 * (A - .5) * (1 + at * 2))
        f = _ss(w, w * .35, d) * _ss(.18, .42, B + .3 * k - .15) * k
        x = x + (255 - x) * f[..., None]
        a = np.maximum(a, f)
    return np.dstack([T.done(x), (np.clip(a, 0, 1) * 255).astype(np.uint8)])


def t_wake(n=256, seed=13):
    """RGBA: the white track of a ship, bow at the right end"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    A = T.noise(n, 22, seed, 3)
    e, back = np.abs(v - .5) * 2, 1 - u
    arm = _ss(.10, .02, np.abs(e - back * .86 - .06)) * (1 - back * .8)
    mid = _ss(.20, .05, e) * _ss(0, .1, back) * (1 - back * .75)
    a = np.clip((arm + mid) * (.45 + .8 * A), 0, 1) * _ss(0, .08, u)
    return np.dstack([np.full((n, n, 3), 250, np.uint8), (a * 255).astype(np.uint8)])


def _ico(k=1):
    """a ball of 20 (k 0), 80 (k 1) or 320 even triangles, radius 1"""
    g = (1 + 5 ** .5) / 2
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(k):
        q = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        e, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.ravel()
        m = v[e].mean(1)
        n, o = len(v), len(f)
        v = np.vstack([v, m / np.linalg.norm(m, axis=1, keepdims=True)])
        a, b, c = (inv[i * o:(i + 1) * o] + n for i in range(3))
        f = np.vstack([np.stack([f[:, 0], a, c], 1), np.stack([f[:, 1], b, a], 1), np.stack([f[:, 2], c, b], 1), np.stack([a, b, c], 1)])
    return v, f


def _crown(k=1, seed=1, rough=.16, tall=1.0, cut=False):
    """a tree seen from the air: a lumpy ball of leaves that nearly touches the ground, 1 m wide. uv = (dapple, height)"""
    r = np.random.default_rng(seed)
    v, f = _ico(k)
    p = v * (1 + r.uniform(-rough, rough, (len(v), 1)))
    p = p * [.5, .5 * tall, .5] + [0, .5 * tall * .92, 0]
    n = v * [1, 1 / tall, 1]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    if cut:                                                       # trees inside a wood: the hidden lower half is left out
        f = f[(v[f][:, :, 1] > -.45).all(1)]
    return Mesh(p, f if k else _ico(0)[1], n, np.stack([r.uniform(.05, .95, len(v)), np.clip(.5 + .47 * v[:, 1] + r.uniform(-.1, .1, len(v)), .03, .97)], 1))


def _oak(k, seed, parts=4):
    """a hedge tree with a crown of several unequal lumps, about 1 m wide and high"""
    r = np.random.default_rng(seed)
    m = [_crown(k, seed, .13, .95, True).move((0, .04, 0), scale=.84)]
    for i in range(parts - 1):
        a = i * 2.4 + r.uniform(-.4, .4)
        q = r.uniform(.42, .60)
        m.append(_crown(k, seed + 7 + i, .15, .95, True).move((math.cos(a) * .32, r.uniform(-.02, .30), math.sin(a) * .32), scale=q))
    return _join(m)


def _gable(w, h, d, rh, over=.09, thick=.07):
    """walls with gable ends, and the roof on them: w along x, d deep, walls h high, ridge rh above them"""
    p = [(-d / 2, 0), (d / 2, 0), (d / 2, h), (0, h + rh), (-d / 2, h)]
    walls = extrude(p, w).move(rot=(0, 90, 0))
    a, k = d / 2 + over, rh / (d / 2)
    q = [(-a, h - over * k), (0, h + rh), (a, h - over * k), (a, h - over * k + thick), (0, h + rh + thick * 1.2), (-a, h - over * k + thick)]
    return walls.flat(), extrude(q, w + 2 * over).move(rot=(0, 90, 0)).flat()


def _windows(w, h, d, n, rows=1, size=.17):
    """little dark panes standing a hair proud of the long walls"""
    s = []
    for z in (-1, 1):
        for i in range(n):
            for j in range(rows):
                s.append((((i + .5) / n - .5) * w * .86, h * (j + .52) / rows - size * .55, z * d / 2))
    a, b = size / 2, size * 1.15
    m = []
    for x, y, z in s:
        e = z + math.copysign(.036, z)
        m.append(Mesh([[x - a, y, e], [x + a, y, e], [x + a, y + b, e], [x - a, y + b, e]], [[0, 1, 2], [0, 2, 3]] if z > 0 else [[0, 2, 1], [0, 3, 2]]))
    return _join(m)


def _houses():
    """the kinds of buildings: name -> list of (material, mesh); the long side along x, the front towards +z"""
    H = {}
    a, b = _gable(1.7, .72, 1.15, .62)
    ch = box(.24, .62, .24, .02).move((.55, 1.05, 0)) + box(.30, .07, .30, 0).move((.55, 1.62, 0))
    H["house"] = [("wall", a), ("roof", b), ("brick", ch), ("pane", _windows(1.7, .72, 1.15, 3) + box(.2, .4, .07, 0).move((0, 0, .58)))]
    a, b = _gable(1.35, .60, 1.05, .74, .13, .16)
    H["cottage"] = [("wall", a), ("thatch", b), ("brick", box(.26, .7, .26, .02).move((-.45, .95, 0))), ("pane", _windows(1.35, .6, 1.05, 2, 1, .15))]
    a, b = _gable(3.5, 1.05, 1.2, .55)
    H["row"] = [("brick", a), ("slate", b), ("wall", many(box(.24, .55, .3, .02), [((x, 1.25, 0), (0, 0, 0), 1.0) for x in (-1.2, 0, 1.2)])), ("pane", _windows(3.5, 1.05, 1.2, 6, 2, .17))]
    a, b = _gable(3.1, .95, 1.6, .95, .12)
    H["barn"] = [("board", a), ("roof", b), ("pane", box(.75, .85, .07, 0).move((0, 0, .8)) + box(.75, .85, .07, 0).move((0, 0, -.8)))]
    a, b = _gable(2.3, 1.05, 1.3, .7)                              # hop kilns: a barn with two round towers, tiled cones and white cowls
    k = lathe([(.62, 0), (.60, 1.25)], 14)
    c = lathe([(.70, 1.20), (.40, 1.85), (.17, 2.42), (.15, 2.42)], 14)
    w = lathe([(.19, 2.36), (.20, 2.44), (.13, 2.80), (.02, 3.02)], 9) + box(.05, .05, .42, 0).move((0, 2.62, .2))
    at = [((-1.75, 0, .35), (0, 0, 0), 1.0), ((-1.75, 0, -.98), (0, 0, 0), 1.0), ((1.75, 0, .2), (0, 0, 0), 1.0)]
    H["oast"] = [("board", a), ("roof", b + many(c, at)), ("brick", many(k, at)), ("white", many(w, at)), ("pane", _windows(2.3, 1.05, 1.3, 3, 1))]
    a, b = _gable(3.3, 1.35, 1.5, .95)                             # the church
    tw = box(1.25, 3.1, 1.25, .03).move((-2.2, 0, 0))
    tw = tw + many(box(.24, .26, .24, 0), [((-2.2 + x, 3.08, z), (0, 0, 0), 1.0) for x in (-.5, 0, .5) for z in (-.5, 0, .5) if x or z])
    sp = lathe([(.62, 0), (.02, 1.5)], 4, False).move((-2.2, 3.1, 0), (0, 45, 0))
    a2, b2 = _gable(1.3, 1.0, 1.0, .7)
    H["church"] = [("stone", a + tw + a2.move((1.3, 0, 1.0), (0, 90, 0))), ("slate", b + sp + b2.move((1.3, 0, 1.0), (0, 90, 0))),
                   ("pane", _windows(3.3, 1.35, 1.5, 4, 1, .26) + many(box(.28, .5, .07, 0), [((-2.2, 1.9, z), (0, 0, 0), 1.0) for z in (-.62, .62)] + [((-2.2 + x, 1.9, 0), (0, 90, 0), 1.0) for x in (-.62, .62)])),
                   ("gold", cyl(.24, .06, seg=12).move((-2.2, 2.75, .62), (90, 0, 0)) + cyl(.24, .06, seg=12).move((-2.84, 2.75, 0), (0, 0, 90)) + box(.05, .5, .05, 0).move((-2.2, 4.55, 0)))]
    arc = [(math.cos(t) * 1.7, math.sin(t) * 1.25) for t in np.linspace(0, math.pi, 11)]      # a hangar with a round roof
    H["hangar"] = [("shed", extrude(arc, 3.0).flat()), ("pane", extrude([(x * .86, y * .84) for x, y in arc], 3.06).flat()), ("white", box(.10, 1.26, 3.12, 0))]
    return H


def _merge(items):
    """one list of (material, mesh) from placed buildings: items = (kind, (x, y, z), yaw, scale)"""
    H, out = _houses(), {}
    for k, at, yaw, s in items:
        for m, q in H[k]:
            out.setdefault(m, []).append(q.move(at, (0, yaw, 0), s))
    return {m: _join(q) for m, q in out.items()}


def _join(ms):
    """several meshes as one"""
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + q for m, q in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def _ship(kind="cargo"):
    """a ship from the air, its bow at +x, floating at y = 0: list of (material, mesh)"""
    L, B = (10.0, 1.7) if kind == "cargo" else (11.0, 1.15)
    x = np.array([-.5, -.485, -.44, -.30, 0, .24, .38, .46, .5]) * L
    w = np.array([.42, .66, .84, .98, 1.0, .92, .62, .28, .03]) * B / 2
    deck = np.array([.72, .72, .70, .62, .58, .64, .78, .92, 1.0]) * (1.25 if kind == "cargo" else .95)
    R = []
    for a, b, y in zip(x, w, deck):
        R.append([[a, -.35, -b * .8], [a, y, -b], [a, y, b], [a, -.35, b * .8]])
    R = np.array(R)
    hull = sheet(np.concatenate([R[:, 0:2], ], 1)[:, ::-1]) + sheet(R[:, 2:4][:, ::-1])
    hull = hull.outward((0, 0, 0))
    top = sheet(R[:, 1:3])
    top = Mesh(top.v, top.i if np.cross(top.v[top.i[0, 1]] - top.v[top.i[0, 0]], top.v[top.i[0, 2]] - top.v[top.i[0, 0]])[1] > 0 else top.i[:, ::-1])
    s0 = R[0]
    stern = Mesh(s0, [[0, 1, 2], [0, 2, 3]]).outward((1, 0, 0))
    side = [Mesh(q.v, q.i).outward((0, 0, z * -9)) for q, z in ((sheet(R[:, 0:2]), -1), (sheet(R[:, 2:4]), 1))]
    hull = side[0] + side[1] + stern
    if kind == "cargo":
        up = box(1.7, .75, 1.15, .04).move((-.3, .72, 0)) + box(1.1, .45, 1.0, .04).move((-.1, 1.45, 0)) + box(1.2, .55, 1.0, .04).move((-4.0, .85, 0))
        dark = many(box(1.15, .16, .95, .02), [((q, .74, 0), (0, 0, 0), 1.0) for q in (1.35, 2.75, -1.95, -3.0 + .1)])
        pole = many(cyl(.05, 2.1, .03, 6), [((q, .7, 0), (0, 0, 0), 1.0) for q in (2.05, -2.45)]) + many(cyl(.03, 1.3, .02, 5), [((q, 1.2, 0), (0, 0, s * 52), 1.0) for q in (2.05, -2.45) for s in (-1, 1)])
        fun = cyl(.27, 1.05, .25, 12).move((-.65, 1.4, 0))
    else:
        up = box(1.9, .55, .7, .04).move((1.4, .60, 0)) + box(1.0, .5, .6, .04).move((1.6, 1.1, 0)) + box(1.5, .4, .6, .04).move((-2.6, .58, 0))
        dark = many(box(.55, .28, .5, .04) + cyl(.05, .75, .04, 6).move((.2, .16, 0), (0, 0, -84)), [((3.3, .72, 0), (0, 0, 0), 1.0), ((2.55, .92, 0), (0, 0, 0), 1.0), ((-3.6, .62, 0), (0, 180, 0), 1.0), ((-4.3, .62, 0), (0, 180, 0), 1.0)])
        pole = cyl(.05, 2.3, .03, 6).move((1.2, 1.2, 0)) + box(.05, .05, .8, 0).move((1.2, 2.7, 0))
        fun = many(cyl(.24, .8, .22, 10), [((.15, .6, 0), (0, 0, 8), 1.0), ((-1.0, .6, 0), (0, 0, 8), 1.0)])
    return [("hull_" + kind, hull), ("deck", top), ("up_" + kind, up), ("dark", dark), ("pole", pole), ("fun_" + kind, fun)]


def _balloon():
    """a barrage balloon, nose at +x, 3.6 m long: a fat silver body with folds and three air-filled fins"""
    t = np.linspace(0, 1, 16)
    x = 1.8 - 3.6 * t
    r = .78 * np.sqrt(np.clip(1 - ((t - .40) / np.where(t < .40, .40, .62)) ** 2, .0004, 1))
    a = np.linspace(0, 2 * np.pi, 21)
    V = np.stack([np.repeat(x[:, None], 21, 1), r[:, None] * np.sin(a)[None] * (1 + .035 * np.cos(a * 10)[None]), r[:, None] * np.cos(a)[None] * (1 + .035 * np.cos(a * 10)[None])], 2)
    m = sheet(V)
    m = m if np.sum(np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]]) * (m.v[m.i].mean(1) - [0, 0, 0])) > 0 else Mesh(m.v, m.i[:, ::-1])
    fin = sphere(.5, 12, 8).move((0, 0, 0), (0, 0, 0), (1.25, .85, .34))
    return m + fin.move((-1.35, -.62, 0), (0, 0, 22)) + fin.move((-1.35, .34, .52), (-58, 0, 0)) + fin.move((-1.35, .34, -.52), (58, 0, 0))


def _lattice(h=12.0, w=1.7, top=.5, bays=7):
    """a steel mast of the coast watchers' radio towers: four legs, cross bracing, three platforms"""
    y = np.linspace(0, h, bays + 1)
    r = np.interp(y, [0, h], [w / 2, top / 2])
    c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    P = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        P.append([(a[0] * q, z, a[1] * q) for q, z in zip(r, y)])
        for i in range(bays):
            P.append([(a[0] * r[i], y[i], a[1] * r[i]), (b[0] * r[i + 1], y[i + 1], b[1] * r[i + 1])])
            P.append([(b[0] * r[i], y[i], b[1] * r[i]), (a[0] * r[i + 1], y[i + 1], a[1] * r[i + 1])])
    from kit import lines
    return lines(P, .045) + many(box(1.6, .07, .5, 0), [((0, h * q, 0), (0, 0, 0), 1.0) for q in (.36, .68, .985)])


# ---------------------------------------------------------------- the land: put together
def _land_mats(S, low=False):
    """all materials of the land and the sea"""
    t = lambda name, fn, *a, **k: T.get(S.texdir, "sk_" + name, fn, *a, **k)
    for k, (kind, tints) in enumerate(CROPS.items()):
        f = t("f_" + kind, t_field, kind, 1024, 20 + k)
        for j, c in enumerate(tints):
            S.mat(f"sk_f_{kind}{j}", c, f, 24.0, .95)
        S.mat("sk_g_" + kind, tints[0], f, 8.0, .95)               # the same crops in cottage gardens
    S.mat("sk_under", "#4c6238", rough=1)
    f = t("tree", t_tree)
    S.mat("sk_tree", "#ffffff", f, 1.0, .95)
    S.mat("sk_hedge", "#cfdcc4", f, 1.0, .95)
    S.mat("sk_canopy", "#dfe6da", t("canopy", t_canopy), 1.0, .95)
    S.mat("sk_canopy_side", "#a9b4ac", t("canopy", t_canopy), 1.0, .95)
    S.mat("sk_verge", "#ffffff", t("verge", t_verge), 1.0, 1, alpha=.99)
    S.mat("sk_air", "#ffffff", t("air", t_air), 1.0, .95)
    S.mat("sk_treeshade", "#ffffff", t("crownshade" + "_low" * low, t_crownshade, 256, 18, "#120f20" if low else "#1b2a30", .46 if low else .52), 1.0, 1, kind="flat", alpha=.99)
    S.mat("sk_square", "#fff6e4", t("p_square", T.slabs, "#cfc7b2", "#a89f8b", 512, 8), 1.6, .95)
    S.mat("sk_bank", "#a3ab94", t("f_pasture", t_field, "pasture", 1024, 20 + list(CROPS).index("pasture")), 8.0, .95)
    for k, u in (("road", 1), ("lane", 1), ("rail", 1), ("river", 1)):
        S.mat("sk_" + k, "#ffffff", t("p_" + k, t_path, k), 1.0, .22 if k == "river" else .92)
    S.mat("sk_chalk", "#e4e3e0", t("chalk", t_chalk), 1.0, .95)
    S.mat("sk_beach", "#ffffff", t("beach", T.blotch, "#e3cb98", "#c7aa74", "#f6e6bf", 1024, 7, 31, 500, "#b89a6a"), 6.0, .95)
    S.mat("sk_sea", "#ffffff", t("sea", t_sea), 110.0, .42)
    S.mat("sk_shallow", "#ffffff", t("shallow", t_shallow), 1.0, 1, kind="flat", alpha=.99)
    S.mat("sk_wake", "#ffffff", t("wake", t_wake), 1.0, 1, kind="flat", alpha=.99)
    tile = lambda n, a, b: t(n, T.shingles, a, 512, b)
    S.mat("sk_roof", "#ffffff", tile("roof", "#8f5545", 8), 1.1, .9)
    S.mat("sk_slate", "#ffffff", tile("slate", "#727b88", 8), 1.1, .7)
    S.mat("sk_thatch", "#ffffff", t("thatch", T.siding, "#a99264", 512, 12), 1.0, 1)
    S.mat("sk_board", "#ffffff", t("board", T.siding, "#4c3a30", 512, 10), 1.2, .95)
    S.mat("sk_brick", "#ffffff", t("brick", T.bricks, "#94553f", "#c9b596", 512, 14), 1.0, .95)
    S.mat("sk_stone", "#ffffff", t("stone", T.slabs, "#cfc7b2", "#968e7c", 512, 8), 1.6, .95)
    for k, c, r in (("wall", "#e6dcc6", .95), ("white", "#fbf8ee", .8), ("pane", "#2b3a4c", .3), ("gold", "#f0bc3c", .35), ("shed", "#59684c", .9), ("dark", "#3b3d45", .7), ("pole", "#c79a5a", .8),
                    ("deck", "#c79c66", .9), ("hull_cargo", "#27303e", .6), ("up_cargo", "#f3e7cc", .8), ("fun_cargo", "#c9432e", .6), ("hull_navy", "#8493a3", .6), ("up_navy", "#9dabb9", .7), ("fun_navy", "#7a8898", .6),
                    ("balloon", "#c9d2da", .38), ("steel", "#5b6470", .6), ("rick", "#b99c5a", 1), ("wool", "#f7f1e2", 1), ("loco", "#1f6b3f", .45), ("coach", "#8e2f2c", .5), ("cream", "#f4e3b8", .6), ("red", "#d23a2a", .6),
                    ("rock", "#f1ede0", .95), ("tan", "#6d5a42", .9), ("plane", "#56603f", .9)):
        S.mat("sk_" + k, c, rough=r)


def _turn(tx, tz):
    """the turn about y that points a thing's +x along (tx, tz)"""
    return math.degrees(math.atan2(-tz, tx))


def _country(S, L, sun=(-.3, .55, .78)):
    """builds one piece of land on the node `land`; sun = where the light comes from (for the long shadows)"""
    cast = -np.array([sun[0], sun[2]]) / max(sun[1], .28)          # how far a shadow reaches on flat ground for every metre of height
    W, r = _Land(L), np.random.default_rng(L["seed"])
    N = "land"
    _land_mats(S, sun[1] < .3)
    warp = lambda p: np.stack(_warp(p[..., 0], p[..., 1], W.seed), -1)

    # heights of the road and the railway, lifted where they cross the river
    from scipy.ndimage import gaussian_filter1d as soft, maximum_filter1d as peaks
    cross = {}
    for ln, lift, wd, sg in ((W.road, .85, 7.0, 4), (W.rail, 1.5, 13.0, 14)):
        ln.y = soft(W.h(ln.p[:, 0], ln.p[:, 1]), sg)
        d = W.river.near(ln.p[:, 0], ln.p[:, 1])[0]
        i = int(d.argmin())
        if d[i] < 3:
            lv = W.level[W.river.near(*ln.p[i])[1]] + .3
            ln.y = np.maximum(ln.y, lv + .1) + 0
            top = lv + lift
            ln.y += np.maximum(top - ln.y[i], 0) * np.exp(-((ln.s - ln.s[i]) / wd) ** 2)
            cross[ln] = (ln.s[i], lv)
        g = np.stack([-ln.t[:, 1], ln.t[:, 0]], 1)                # inside a village it lies above the green, never below it
        up = soft(peaks(np.max([W.h(*(ln.p + g * q).T) for q in (-1.6, 0, 1.6)], 0), 7), 2) + .13
        for x, z, R in [q[:3] for q in L["towns"]]:
            k = np.hypot(ln.p[:, 0] - x, ln.p[:, 1] - z) < R + 3
            ln.y[k] = np.maximum(ln.y[k], up[k])

    # ---- fields
    def size(c):
        f = float(W.far(*_warp(c[0], c[1], W.seed)))
        k = float(np.interp(vnoise(c[0], c[1], 72, W.seed + 30), [.25, .5, .75], [.42, 1.0, 2.5]))      # small old paddocks here, wide corn land there
        return (300 if f < 75 else 440 if f < 170 else 800 if f < 380 else 2600) * k

    def skip(c, a):
        return a < 400 and float(W.shore(*_warp(c[0], c[1], W.seed))[0]) < -a - 6
    polys, cuts = _parcels(r, (-960, 1160, -940, 940), size, skip)

    lines_ = (W.road, W.rail, W.river)

    def longest(m):
        q = warp(m)
        f = W.far(q[:, 0], q[:, 1])
        d = np.min([ln.near(q[:, 0], q[:, 1])[0] for ln in lines_] + [np.maximum(np.hypot(q[:, 0] - x, q[:, 1] - z) - R, 0) for x, z, R in W.clear] + [np.maximum(W.air(q[:, 0], q[:, 1]), 0)], 0)
        return np.where((d < 9) & (f < 420), 3.8, np.clip(5.2 + f * .030, 5.6, 32))
    C = np.array([p.mean(0) for p in polys])
    CW = warp(C)
    hc = W.h(CW[:, 0], CW[:, 1])
    kinds, w = list(SOW), np.array(list(SOW.values()))
    q = vnoise(CW[:, 0], CW[:, 1], 78, W.seed + 64) + r.normal(0, .17, len(polys))      # corn lies by corn, grass by grass
    q = (np.argsort(np.argsort(q)) + .5) / len(q)
    crop = np.array(kinds, object)[np.minimum(np.searchsorted(np.cumsum(w / w.sum()), q), len(kinds) - 1)]
    crop[(hc > 9) & (r.random(len(polys)) < .8)] = "down"
    crop[r.random(len(polys)) < .022] = "orchard"
    W.trim()
    for i in np.nonzero(W.far(CW[:, 0], CW[:, 1]) < 210)[0]:      # pale corn beside the dark woods, where the first dives look
        a = np.arange(8) * np.pi / 4
        q = math.sqrt(.5 * abs(np.sum(polys[i][:, 0] * np.roll(polys[i][:, 1], -1) - np.roll(polys[i][:, 0], -1) * polys[i][:, 1])))
        if crop[i] not in ("wheat", "barley", "stubble", "orchard") and r.random() < (.62 if (W.wood(CW[i, 0] + np.cos(a) * q * .8, CW[i, 1] + np.sin(a) * q * .8) > 0).any() else .10):
            crop[i] = ("wheat", "barley", "stubble")[r.integers(3)]
    for x, z, k in L["sow"]:                                      # fields with a wanted crop
        if k == "wood":                                           # W.wood() knows these
            continue
        crop[int(np.hypot(CW[:, 0] - x, CW[:, 1] - z).argmin())] = k
    V, F = _tess(polys, longest)
    ang = []
    for p in polys:                                               # the rows run along the longest side
        e = np.roll(p, -1, 0) - p
        ang.append(math.atan2(*e[np.linalg.norm(e, axis=1).argmax()][::-1]))
    ang, off = np.array(ang), r.uniform(0, 14, (len(polys), 2))
    c, s = np.cos(ang)[F][:, None], np.sin(ang)[F][:, None]
    U = np.stack([V[..., 0] * c + V[..., 1] * s + off[F][:, :1], -V[..., 0] * s + V[..., 1] * c + off[F][:, 1:]], -1)
    X = np.concatenate([warp(V), U], 2)
    X, F = _clip(X, W.shore(X[..., 0], X[..., 1])[0], F)
    c = W.wood(X[..., 0], X[..., 1]).min(1) < .10                 # nothing is needed deep below a wood
    X, F = X[c], F[c]
    tint = r.integers(0, 6, len(polys))
    for k in CROPS:
        for j in range(len(CROPS[k])):
            ok = np.isin(crop[F], [k] + (["orchard"] if k == "pasture" else [])) & (tint[F] % len(CROPS[k]) == j)
            if not ok.any():
                continue
            q = X[ok].reshape(-1, 4)
            key = np.round(q * 500).astype(np.int64) @ np.array([1, 1000003, 100000000003, 70000000019])      # equal corners become one point
            _, a, b = np.unique(key, return_index=True, return_inverse=True)
            q = q[a]
            i = b.ravel().reshape(-1, 3)[:, ::-1]
            m = Mesh(np.stack([q[:, 0], W.h(q[:, 0], q[:, 1]), q[:, 1]], 1), i, W.up(q[:, 0], q[:, 1]), q[:, 2:])
            f = np.cross(m.v[i[:, 1]] - m.v[i[:, 0]], m.v[i[:, 2]] - m.v[i[:, 0]])[:, 1]
            m.i = np.where(f[:, None] < 0, i[:, ::-1], i)
            S.add(m, f"sk_f_{k}{j}", node=N, shadow=False)
    g = np.arange(-960, 1161, 20.0)                               # dark green below the fields: closes hair cracks between them
    gx, gz = np.meshgrid(g, np.arange(-940, 941, 20.0), indexing="ij")
    P = np.stack([gx, gz], 2)
    a, b, c_, d = P[:-1, :-1].reshape(-1, 2), P[:-1, 1:].reshape(-1, 2), P[1:, 1:].reshape(-1, 2), P[1:, :-1].reshape(-1, 2)
    Q = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1)])
    Q = _clip(Q, W.shore(Q[..., 0], Q[..., 1])[0] - 5)[0].reshape(-1, 2)
    low = np.min([W.h(Q[:, 0] + i, Q[:, 1] + j) for i in (-20, -10, 0, 10, 20) for j in (-20, -10, 0, 10, 20)], 0)      # the lowest ground around, so that it never pokes through in a dip
    S.add(Mesh(np.stack([Q[:, 0], low - .7, Q[:, 1]], 1), np.arange(len(Q)).reshape(-1, 3), np.tile([0., 1, 0], (len(Q), 1)), Q), "sk_under", node=N, shadow=False)

    # ---- lanes, hedges and hedge trees along the cuts
    lanes, hed = [], []
    for a, b, A in cuts:
        f = float(W.far(*_warp(*((a + b) / 2), W.seed)))
        if f > 560:
            continue
        n = max(3, int(np.linalg.norm(b - a) / (1.1 if f < 80 else 2.4 if f < 230 else 7.0)) + 1)
        p = warp(a + (b - a) * np.linspace(0, 1, n)[:, None])
        if A > 2300 and f < 420 and r.random() < .72:
            lanes.append(p)
        elif r.random() < .93:
            hed.append((p, 0.0))
    W.lanepts = np.vstack(lanes)
    from scipy.spatial import cKDTree
    W.lanetree = cKDTree(W.lanepts)
    run = np.repeat(np.arange(len(lanes)), [len(p) for p in lanes])
    P = np.vstack(lanes)
    ok = W.free(P[:, 0], P[:, 1], .7, 1.0, 2.2, 1.0, False)
    ok &= W.wood(P[:, 0], P[:, 1]) < .02
    for x, z, R in L["bare"] + [q[:3] for q in L["towns"]]:
        ok &= np.hypot(P[:, 0] - x, P[:, 1] - z) > R
    run, P = run[ok] * 1000 + np.cumsum(~ok)[ok] % 1000, P[ok]     # a gap ends a lane
    lat = np.tile([-.45, 0, .45], (len(P), 1))
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    y = W.h(P[:, 0], P[:, 1])[:, None]
    m = _sweep(P, run, lat, np.repeat(y, 3, 1), np.stack([np.repeat(sl[:, None] / 7, 3, 1), np.tile([0, .5, 1], (len(P), 1))], 2), up=True)
    m.v[:, 1] = W.h(m.v[:, 0], m.v[:, 2]) + .13 + .0014 * W.far(m.v[:, 0], m.v[:, 2])
    S.add(m, "sk_lane", node=N, shadow=False)
    for p in lanes:                                               # a hedge on both sides of most lanes
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        for q in (-.82, .82):
            if r.random() < .8:
                hed.append((p + np.stack([-t[:, 1], t[:, 0]], 1) * q, 1.0))
    run = np.repeat(np.arange(len(hed)), [len(p) for p, _ in hed])
    P = np.vstack([p for p, _ in hed])
    ok = W.free(P[:, 0], P[:, 1], 1.3, 1.9, 3.0, 2.2, True)
    small = np.repeat([k for _, k in hed], [len(p) for p, _ in hed])
    ok &= (small > 0) | (W.lanetree.query(P)[0] > 1.0)
    ok &= (vnoise(P[:, 0], P[:, 1], 5, W.seed + 80) > .12) & (W.wood(P[:, 0], P[:, 1]) < .03)      # gates and gaps
    run, P, small = run[ok] * 1000 + np.cumsum(~ok)[ok] % 1000, P[ok], small[ok]
    i = np.r_[0, np.cumsum(run[1:] != run[:-1])]                  # metres to the nearer end of its piece; short loose pieces go
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    a, b = np.full(i[-1] + 1, 9e9), np.zeros(i[-1] + 1)
    np.minimum.at(a, i, d), np.maximum.at(b, i, d)
    ok = (b - a)[i] > 6
    tip = np.minimum(d - a[i], b[i] - d)[ok]
    run, P, small = run[ok], P[ok], small[ok]
    W.hedgetree = cKDTree(P)
    n = len(P)
    f = W.far(P[:, 0], P[:, 1])
    big = np.where(f < 230, 1.0, 1.45) * np.where(small > 0, .8, 1)
    v = lambda c, k: vnoise(P[:, 0], P[:, 1], c, W.seed + k)
    ww = (.24 + .30 * v(15, 81) + .22 * v(2.6, 82)) * big         # clipped low here, grown out there
    hh = (.24 + 1.05 * v(19, 83) ** 1.7 + .50 * v(2.2, 84) ** 1.5) * big
    q = .22 + .78 * _ss(0, 1.9, tip)                              # it runs out low and thin
    ww, hh = ww * q, hh * q
    g = W.h(P[:, 0], P[:, 1])
    k5 = np.array([-1, -.78, 0, .78, 1])
    lat = ww[:, None] * k5 * r.uniform(.85, 1.15, (n, 5))
    yy = g[:, None] + hh[:, None] * np.array([-.4, .72, 1.0, .72, -.4]) * r.uniform(.85, 1.15, (n, 5))
    uv = np.stack([np.repeat((np.arange(n) * .37 % 7)[:, None], 5, 1), np.tile([.08, .55, .88, .55, .08], (n, 1)) + r.uniform(-.09, .09, (n, 5))], 2)
    S.add(_sweep(P, run, lat, yy, uv), "sk_hedge", node=N, shadow=False)
    k = f < 235                                                   # rough grass at its foot
    m = _sweep(P[k], run[k], np.tile([-1.15, 1.15], (k.sum(), 1)) * r.uniform(.8, 1.25, (k.sum(), 2)), np.zeros((k.sum(), 2)), np.stack([np.repeat((np.r_[0, np.cumsum(np.hypot(*np.diff(P[k], axis=0).T))] / 9)[:, None], 2, 1), np.tile([0, 1.], (k.sum(), 1))], 2), up=True)
    m.v[:, 1] = W.h(m.v[:, 0], m.v[:, 2]) + .10 + .0012 * W.far(m.v[:, 0], m.v[:, 2])
    S.add(m, "sk_verge", node=N, shadow=False)
    i = np.nonzero((run[:-1] == run[1:]) & (f[:-1] < 260))[0]      # the long shadow of every hedge
    e = P + cast * (hh * 1.15)[:, None]
    a4 = np.stack([P[i], P[i + 1], e[i + 1], e[i]], 1).reshape(-1, 2)
    m = Mesh(np.stack([a4[:, 0], W.h(a4[:, 0], a4[:, 1]) + .20 + .0012 * W.far(a4[:, 0], a4[:, 1]), a4[:, 1]], 1), np.concatenate([np.arange(len(i))[:, None] * 4 + [0, 1, 2], np.arange(len(i))[:, None] * 4 + [0, 2, 3]]), np.tile([0., 1, 0], (len(a4), 1)), np.tile([[.32, .5], [.38, .5], [.38, .04], [.32, .04]], (len(i), 1)))
    q = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])[:, 1]
    m.i = np.where(q[:, None] < 0, m.i[:, ::-1], m.i)
    S.add(m, "sk_treeshade", node=N, shadow=False)
    q = _ss(.54, .68, v(23, 85))                                  # hedge trees stand in groups, with bare stretches between
    k = r.random(n) < (tip < .4) * .35 + np.where(f < 80, .05 + .42 * q, np.where(f < 230, .05 + .50 * q, .05 + .36 * q))
    trees = [(P[k] + r.normal(0, .12, (k.sum(), 2)), np.full(k.sum(), 0))]

    # ---- woods, orchards, stock, sheaves
    def inside(p, step, jit, margin):
        lo, hi = p.min(0), p.max(0)
        c, s = math.cos(.4), math.sin(.4)
        e = np.ptp(p, axis=0).max()
        a, b = np.meshgrid(np.arange(-e, e, step), np.arange(-e, e, step))
        q = np.stack([a.ravel(), b.ravel()], 1) + r.uniform(-jit, jit, (a.size, 2)) * step
        q = q @ np.array([[c, s], [-s, c]]) + (lo + hi) / 2
        return q[_in(p, q, margin)]
    for i, p in enumerate(polys):
        f = float(W.far(*CW[i]))
        if crop[i] == "orchard" and f < 420:
            q = inside(p, 1.7 if f < 120 else 2.6, .10, .9)
            trees.append((warp(q), np.full(len(q), 2)))
    q = _woods(S, W, cast, r, N)                                  # the woods, and single trees along their edges
    trees.append((q, np.full(len(q), 1)))
    Q, kind = np.vstack([a for a, _ in trees]), np.concatenate([b for _, b in trees])
    corn = [warp(polys[i]) for i in np.nonzero(np.isin(crop, ["wheat", "barley", "stubble", "plough", "roots", "potato", "mustard", "hay"]) & (np.min([np.hypot(CW[:, 0] - x, CW[:, 1] - z) - R for x, z, R, _ in L["groves"]], 0) < 45))[0]]
    for x, z, R, n in L["groves"]:                                # single trees round farms and greens, never out in the corn
        a, d = r.uniform(0, 6.28, n), R * np.sqrt(r.uniform(.3, 1, n))
        q = np.stack([x + np.cos(a) * d, z + np.sin(a) * d], 1)
        q = q[~np.any([_in(p, q, .9) for p in corn] + [np.zeros(n, bool)], 0)]
        Q, kind = np.vstack([Q, q]), np.r_[kind, np.full(len(q), 3)]
    e = np.arange(6, W.river.s[-1] - 26, 1.0)                     # willows along the river
    e = e[r.random(len(e)) < .10 + .55 * _ss(.45, .62, vnoise(e, e * 0, 21, W.seed + 86))]
    a, t = W.river.at(e)
    a = a + np.stack([-t[:, 1], t[:, 0]], 1) * (r.choice([-1, 1], len(e)) * (np.interp(e, W.river.s, W.wide) / 2 + r.uniform(.9, 2.6, len(e))))[:, None]
    Q, kind = np.vstack([Q, a]), np.r_[kind, np.full(len(a), 3)]
    ok = W.free(Q[:, 0], Q[:, 1], 1.6, 2.1, 2.3, 2.0, False, .85) & ((kind == 1) | (W.wood(Q[:, 0], Q[:, 1]) < 0))
    for (x, z, R) in W.clear:
        ok &= (kind == 3) | (np.hypot(Q[:, 0] - x, Q[:, 1] - z) > R)
    if len(L.get("bare", [])):
        for x, z, R in L["bare"]:
            ok &= np.hypot(Q[:, 0] - x, Q[:, 1] - z) > R
    Q, kind = Q[ok], kind[ok]
    f, n = W.far(Q[:, 0], Q[:, 1]), len(Q)
    s = np.where(kind == 2, r.uniform(.72, .95, n), r.uniform(.85, 1.0, n) + r.beta(1.6, 2.6, n) * 1.5) * np.where(f < 80, 1.0, np.where(f < 230, 1.25, 2.0))
    hue = r.uniform(0, 1, (n, 1))
    col = np.array([[.66, .82, .74]]) * (1 - hue) + np.array([[1.10, 1.04, .80]]) * hue
    col = np.where((kind == 2)[:, None], [[1.12, 1.14, .92]], col) * r.uniform(.84, 1.10, (n, 1))
    y = W.h(Q[:, 0], Q[:, 1])
    at = np.stack([Q[:, 0], y - .06, Q[:, 1]], 1)
    tall = np.where(r.random(n) < .12, r.uniform(1.3, 1.9, n), r.uniform(.85, 1.15, n))
    sc = np.stack([s, s * tall, s], 1)
    sel = np.where(f < 80, 0, np.where(f < 230, 2, 4)) + (np.arange(n) % 2)
    sel = np.where(kind == 2, np.where(f < 130, 6, 5), sel)
    for q, m in enumerate((_oak(1, 1, 2), _oak(1, 3, 2), _oak(0, 21, 3), _oak(0, 5, 2), _crown(0, 8, .12, 1.0, True), _crown(0, 6, .10, 1.0, True), _crown(1, 23, .14, 1.0, True))):
        k = sel == q
        S.scatter(m, "sk_tree", at[k], np.stack([k[k] * 0, r.uniform(0, 360, k.sum()), k[k] * 0], 1), sc[k], col[k], N, False)
    k = f < 230
    c = float(np.hypot(*cast))                                    # soft shadows: from under the crown to where its top falls
    lo, hi = -.40 * s[k], (.30 + .74 * min(c, 2.6)) * s[k]
    q = at[k][:, [0, 2]] + (cast / c)[None] * ((lo + hi) / 2)[:, None]
    disc = Mesh([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], [[0, 2, 1], [0, 3, 2]], np.tile([0., 1, 0], (4, 1)), [[.02, .02], [.98, .02], [.98, .98], [.02, .98]])
    g = W.up(q[:, 0], q[:, 1])                                    # it lies along the slope
    e = np.array([cast[0] / c, 0, cast[1] / c])
    e = e - g * (g @ e)[:, None]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    ref = np.cross(np.where(np.abs(g[:, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]]), g)      # the same start direction as S.scatter uses
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    spin = np.degrees(np.arctan2(np.sum(e * ref, 1), np.sum(e * np.cross(g, ref), 1)))
    S.scatter(disc, "sk_treeshade", np.stack([q[:, 0], W.h(q[:, 0], q[:, 1]) + .22 + .0012 * f[k], q[:, 1]], 1), scale=np.stack([(hi - lo) / 2, s[k] * 0 + 1, s[k] * .50], 1), node=N, shadow=False, up=g, spin=spin)

    sheep = []
    for i, p in enumerate(polys):
        f = float(W.far(*CW[i]))
        if f > 175:
            continue
        if crop[i] in ("pasture", "clover", "down") and r.random() < .40:
            q = inside(p, 1.0, .5, 1.4)
            if len(q):
                c = q[r.integers(len(q))]
                q = q[np.argsort(np.linalg.norm(q - c, axis=1) * r.uniform(.6, 1.6, len(q)))[:int(r.integers(5, 14))]]
                sheep.append(warp(q))

    def put(ps, mesh, mat, sc, dy=0.0, k=(1.2, 1.7, 2.6, 2.0)):
        q = np.vstack(ps)
        q = q[W.free(q[:, 0], q[:, 1], *k, True, .9) & (W.wood(q[:, 0], q[:, 1]) < 0)]
        a = np.stack([q[:, 0], W.h(q[:, 0], q[:, 1]) + dy, q[:, 1]], 1)
        S.scatter(mesh, mat, a, np.stack([a[:, 0] * 0, r.uniform(0, 360, len(a)), a[:, 0] * 0], 1), r.uniform(*sc, len(a)), r.uniform(.9, 1.08, (len(a), 1)) * np.ones((1, 3)), N, False)
        return a
    v, i3 = _ico(0)
    put(sheep, Mesh(v * [.17, .11, .11] + [0, .13, 0], i3, v), "sk_wool", (.9, 1.3))

    # ---- river, road, railway and their bridges
    e = W.river.s[-1]
    wide = W.wide
    lv = W.level + .30
    q = W.shore(W.river.p[:, 0], W.river.p[:, 1])[0]
    ec = W.river.s[np.nonzero(q > 0)[0][-1]]                      # here it leaves the land; from there it sinks with the beach, under the shallow water
    lv = np.where(W.river.s > ec, SEA + np.interp(W.river.s - ec, [0, 7, 14], [.42, .02, -.12]), lv)
    S.add(_ribbon(W, W.river, wide + 1.1, .06, s1=ec - .5, uv=9, y=lv, step=1.5), "sk_g_clover", node=N, shadow=False)
    S.add(_ribbon(W, W.river, wide, .14, uv=16, y=lv, step=1.5), "sk_river", node=N, shadow=False)
    for ln, w_, mat, lift in ((W.road, 1.12, "sk_road", .16), (W.rail, 1.15, "sk_rail", .46)):
        S.add(_ribbon(W, ln, w_, lift, uv=6.0, y=ln.y, step=1.3), mat, node=N, shadow=False)
        g = np.arange(0, ln.s[-1], 1.5)
        P, _ = ln.at(g)
        y = np.interp(g, ln.s, ln.y)[:, None] + lift
        hw = w_ / 2
        lat = np.tile([-hw - .9, -hw + .02, hw - .02, hw + .9], (len(g), 1))
        S.add(_sweep(P, g * 0, lat, y + [[-lift - .5, -.05, -.05, -lift - .5]]), "sk_bank" if mat == "sk_rail" else "sk_g_pasture", node=N, shadow=False)
    for ln, half, n_, w_, mat, lift in ((W.road, 5.5, 2, 2.1, "sk_stone", .16), (W.rail, 13.0, 6, 1.6, "sk_brick", .46)):
        if ln in cross:
            S.add(_bridge(ln, *cross[ln], half, n_, w_, lift), mat, node=N, shadow=False)

    _places(S, W, L, r, N)
    _shore(S, W, L, r, N)

    # ---- one painted veil over everything on the ground: cloud shadows, the shade of the hills, damp and dry places
    import hashlib
    import inspect
    name = "COUNTRY_B" if L is COUNTRY_B else "COUNTRY_A"
    ver = hashlib.md5((inspect.getsource(_Land) + repr(L)).encode()).hexdigest()[:10]
    S.mat("sk_cloudshade", "#ffffff", T.get(S.texdir, "sk_veil_" + name.lower(), t_veil, name, tuple(round(float(q), 3) for q in sun), ver, 1536, float(L.get("shade", 0))), 1.0, 1, kind="flat", alpha=.99)
    gx, gz = np.meshgrid(np.arange(-760, 1001, 16.0), np.arange(-760, 761, 16.0), indexing="ij")
    H = np.where(W.shore(gx, gz)[0] > 0, W.h(gx, gz), SEA)
    from scipy.ndimage import maximum_filter
    H = maximum_filter(H, 3) * .6 + H * .4 + np.interp(W.far(gx, gz), [80, 260], [5.0, 6.6])      # clear of the tops of the woods everywhere
    m = sheet(np.stack([gx, H, gz], 2))
    m.uv = np.stack([(m.v[:, 0] + 760) / 1760, 1 - (m.v[:, 2] + 760) / 1520], 1)
    if m.n[:, 1].mean() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    S.add(m, "sk_cloudshade", node=N, shadow=False)
    return W


def _woods(S, W, cast, r, N):
    """the woods as closed roofs of leaves: one skin of many round crowns with dark cracks between them, hanging down to the ground at the edge. Returns places for single trees along the edges"""
    tile, edge = 26.4, []
    ti, tj = np.meshgrid(np.arange(-34, 42), np.arange(-34, 34), indexing="ij")
    ti, tj = ti.ravel(), tj.ravel()
    f = W.far((ti + .5) * tile, (tj + .5) * tile)
    for lo, hi, n, g in ((-1, 80, 42, 2.4), (80, 235, 22, 3.1), (235, 520, 12, 4.8), (520, 860, 5, 9.0)):
        k, st = (f >= lo) & (f < hi), tile / n
        a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        I, J = (ti[k][:, None] * n + a.ravel()).ravel(), (tj[k][:, None] * n + b.ravel()).ravel()
        ok = np.concatenate([W.wood(p, q) > 0 for p, q in zip(np.array_split((I + .5) * st, 8), np.array_split((J + .5) * st, 8))])
        I, J = I[ok], J[ok]
        if not len(I):
            continue
        C = np.stack([np.stack([I + p, J + q], 1) for p, q in ((0, 0), (0, 1), (1, 1), (1, 0))], 1).reshape(-1, 2)
        V, inv = np.unique(C, axis=0, return_inverse=True)
        T4 = inv.reshape(-1, 4)
        E = np.concatenate([T4[:, [p, (p + 1) % 4]] for p in range(4)])      # an edge that only one cell has is the rim
        key = np.sort(E, 1) @ np.array([len(V), 1])
        _, first, cnt = np.unique(key, return_index=True, return_counts=True)
        E = E[first[cnt == 1]]
        P = V * st
        rim = np.unique(E)
        x, z = P[rim].T                                           # the rim slides onto the true edge of the wood
        w, e = W.wood(x, z), .5
        G = np.stack([W.wood(x + e, z) - W.wood(x - e, z), W.wood(x, z + e) - W.wood(x, z - e)], 1) / (2 * e)
        D = -G * (w / (np.sum(G * G, 1) + 1e-5))[:, None]
        D *= np.minimum(1, .62 * st / (np.linalg.norm(D, axis=1) + 1e-9))[:, None]
        P = P.astype(float)
        P[rim] += D
        out = np.zeros((len(P), 2))
        out[rim] = -G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
        x, z = P.T
        d, two, u, v = _crowns(x / g, z / g)
        gap = _ss(0, .34, two - d)                            # 0 where two crowns meet: a dark gap
        dome = np.sqrt(np.clip(1 - (np.maximum(d, 0) / .80) ** 2, 0, 1))
        big = g / 2.3
        y0 = W.h(x, z)
        inn = np.ones(len(P))
        inn[rim] = .42
        body = 1.25 + .8 * vnoise(x, z, 13, W.seed + 65) + .45 * (big - 1)
        y = y0 + inn * (body + dome * (.70 + .45 * gap) * 1.05 * big ** .7 + .75 * v * (.4 + .6 * gap))
        if hi < 400:                                              # clumps of leaves on every crown
            y = y + inn * dome * (vnoise(x, z, .62 * g, W.seed + 66) - .5) * .7 * big ** .7
        i3 = np.vstack([T4[:, [0, 1, 2]], T4[:, [0, 2, 3]]])
        uv = np.stack([x, -z], 1) / (CROWNS * g)
        m = Mesh(np.stack([x, y, z], 1), i3, None, uv)
        if m.n[:, 1].mean() < 0:
            m = Mesh(m.v, i3[:, ::-1], None, uv)
        S.add(m, "sk_canopy", node=N, shadow=False)
        a, b = P[E[:, 0]], P[E[:, 1]]                             # the outer face
        o = np.stack([(b - a)[:, 1], -(b - a)[:, 0]], 1)
        o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-9
        c = (a + b) / 2
        s = np.sign(W.wood(*(c - o * st * .5).T) - W.wood(*(c + o * st * .5).T))
        o = o * np.where(s == 0, 1, s)[:, None]
        n_ = len(rim)                                             # round crowns down to the ground: the rim, a middle row that bulges outwards, the foot tucked under it
        at_ = np.zeros(len(P), int)
        at_[rim] = np.arange(n_)
        rp, ro, ry, r0 = P[rim], out[rim], y[rim], y0[rim]
        dm = dome[rim] * (.25 + .75 * gap[rim])
        j = vnoise(rp[:, 0], rp[:, 1], 1.1, W.seed + 67)
        rows = [np.stack([rp[:, 0], ry, rp[:, 1]], 1)]
        p1 = rp + ro * ((.10 + .62 * dm + .30 * j) * min(big, 1.8))[:, None]
        rows.append(np.stack([p1[:, 0], r0 + (ry - r0) * (.50 + .16 * dm), p1[:, 1]], 1))
        p2 = rp + ro * ((.04 + .30 * dm) * min(big, 1.8))[:, None]
        rows.append(np.stack([p2[:, 0], np.minimum(r0, W.h(p2[:, 0], p2[:, 1])) - .25, p2[:, 1]], 1))
        q = np.concatenate(rows)
        e0, e1 = at_[E[:, 0]], at_[E[:, 1]]
        t3 = np.vstack([w_ for h_ in (0, n_) for w_ in (np.stack([e0 + h_, e1 + h_, e1 + h_ + n_], 1), np.stack([e0 + h_, e1 + h_ + n_, e0 + h_ + n_], 1))])
        fn = np.cross(q[t3[:, 1]] - q[t3[:, 0]], q[t3[:, 2]] - q[t3[:, 0]])
        t3 = np.where((np.sum(fn[:, [0, 2]] * np.tile(o, (4, 1)), 1) < 0)[:, None], t3[:, ::-1], t3)
        nn = np.concatenate([np.stack([ro[:, 0] * a_, ro[:, 0] * 0 + b_, ro[:, 1] * a_], 1) for a_, b_ in ((.62, .78), (.86, .5), (.95, -.35))])
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        fall = [0 * ry, np.hypot(ry - rows[1][:, 1], np.hypot(*(p1 - rp).T))]      # the picture runs on over the edge and down
        fall.append(fall[1] + np.hypot(rows[1][:, 1] - rows[2][:, 1], np.hypot(*(p2 - p1).T)))
        uu = np.concatenate([(rp + ro * w_[:, None]) * [1, -1] for w_ in fall]) / (CROWNS * g)
        S.add(Mesh(q, t3, nn, uu), "sk_canopy_side", node=N, shadow=False)
        L = len(E)
        if hi < 400:                                              # the long shadow of the wood
            k = np.nonzero(o @ cast > .05)[0]
            t = cast * 2.6
            q = np.stack([a[k], b[k], b[k] + t, a[k] + t], 1).reshape(-1, 2)
            i = np.arange(len(k))[:, None] * 4
            m = Mesh(np.stack([q[:, 0], W.h(q[:, 0], q[:, 1]) + .22 + .0012 * W.far(q[:, 0], q[:, 1]), q[:, 1]], 1), np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), np.tile([0., 1, 0], (len(q), 1)), np.tile([[.32, .5], [.38, .5], [.38, .04], [.32, .04]], (len(k), 1)))
            w = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])[:, 1]
            m.i = np.where(w[:, None] < 0, m.i[:, ::-1], m.i)
            S.add(m, "sk_treeshade", node=N, shadow=False)
        k = r.random(len(c)) < st * .12 / big
        edge.append(c[k] + o[k] * r.uniform(-.3, 1.0, (k.sum(), 1)) * big)
    return np.vstack(edge)


def _in(p, q, margin=0.0):
    """which places q lie inside the corner-rounded-off field p, at least margin from its edge"""
    e = np.roll(p, -1, 0) - p
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.sum((p.mean(0) - p) * n) < 0:
        n = -n
    return ((q[:, None] - p[None]) * n[None]).sum(2).min(1) > margin


def _bridge(ln, s, lv, half, n, w, lift):
    """a bridge along a line over the river at s: n round arches, its top follows the line"""
    g = np.linspace(s - half, s + half, 25)
    top = [(q - s, float(np.interp(q, ln.s, ln.y)) + lift - .03) for q in g]
    foot = lv - .7
    P = [(-half, foot)]
    span = half * 1.5 / n
    hi = np.interp(s, ln.s, ln.y) + lift - .25
    for k in range(n):
        c = (k + .5 - n / 2) * span
        q, rise = span * .40, max(.3, hi - lv - .25)
        P += [(c - q, foot)] + [(c - q * math.cos(a), lv - .05 + rise * math.sin(a)) for a in np.linspace(0, math.pi, 8)] + [(c + q, foot)]
    P += [(half, foot)] + top[::-1]
    m = extrude(P, w).flat()
    par = [(a, b + .30) for a, b in top] + [(a, b - .02) for a, b in top[::-1]]
    m = m + extrude(par, .13).move((0, 0, w / 2)).flat() + extrude(par, .13).move((0, 0, -w / 2)).flat()
    at, t = ln.at(s)
    return m.move((at[0], 0, at[1]), (0, _turn(*t), 0))


def _places(S, W, L, r, N):
    """villages, farms, airfield, mill, train, traffic, balloons, radio masts"""
    items, streets, gard, used = [], [], [], []
    put = lambda x, z, k, yaw, s=1.0, dy=-.04: items.append((k, (x, float(W.h(x, z)) + dy, z), yaw, s))
    for x, z, R, n, kinds in L["towns"]:
        if min(math.hypot(x - q[0], z - q[1]) for q in L["patches"]) > 5:      # a small square where the streets meet
            S.add(_patch(W, x, z, R * .12 + 1.15, R * .12 + .95, 20, .16, 3, 28, .07, x), "sk_square", node=N, shadow=False)
        S.add(_patch(W, x, z, R * .92, R * .85, 0, .10, 6, 44, .10, x), "sk_g_pasture", node=N, shadow=False)
        a0 = r.uniform(0, 3)
        cand = []
        for k in range(5):                                        # streets like a star from the green
            a = a0 + k * 2 * math.pi / 5 + r.uniform(-.2, .2)
            p = np.array([[x + math.cos(a + .25 * t) * R * t, z + math.sin(a + .25 * t) * R * t] for t in np.linspace(.12, 1.0, 9)])
            streets.append(p)
            for q in np.linspace(.25, .97, max(3, int(R / 2.1))):
                c = np.array([np.interp(q, np.linspace(.12, 1, 9), p[:, i]) for i in (0, 1)])
                t = np.array([math.cos(a + .25 * q), math.sin(a + .25 * q)])
                cand += [(c + np.array([-t[1], t[0]]) * e * 1.75, np.array([t[1], -t[0]]) * e) for e in (-1, 1)]
        g = np.arange(0, W.road.s[-1], 2.3)
        P, t = W.road.at(g)
        k = np.hypot(P[:, 0] - x, P[:, 1] - z) < R * 1.15
        for c, d in zip(P[k], t[k]):
            cand += [(c + np.array([-d[1], d[0]]) * e * 2.35, np.array([d[1], -d[0]]) * e) for e in (-1, 1)]
        r.shuffle(cand)
        m = 0
        for c, d in cand:
            if m >= n:
                break
            if any(np.hypot(*(c - u)) < q for u, q in used) or W.hedgetree.query(c)[0] < 1.9 or not W.free(c[:1], c[1:], 1.7, 2.2, 3.4, 2.0, False)[0]:
                continue
            k = r.choice(list(kinds), p=np.array(list(kinds.values())) / sum(kinds.values()))
            yaw = math.degrees(math.atan2(d[0], d[1]))
            put(c[0], c[1], k, yaw + r.normal(0, 4), r.uniform(.92, 1.1))
            used.append((c, 3.1 if k == "row" else 2.1))
            gard.append((c - d * 1.75, yaw))
            m += 1
    for k, x, z, yaw, s in L["builds"]:
        put(x, z, k, yaw, s)
    P = np.vstack(streets)
    run = np.repeat(np.arange(len(streets)), [len(p) for p in streets])
    q = _sweep(P, run, np.tile([-.5, 0, .5], (len(P), 1)) * np.where(np.arange(len(P)) % 9 == 8, .55, 1)[:, None], np.zeros((len(P), 3)), np.stack([np.repeat((np.arange(len(P)) * .3)[:, None], 3, 1), np.tile([.12, .5, .88], (len(P), 1))], 2), up=True)
    q.v[:, 1] = W.h(q.v[:, 0], q.v[:, 2]) + .15
    S.add(q, "sk_lane", node=N, shadow=False)
    for m, q in _merge(items).items():
        S.add(q, "sk_" + m, node=N, shadow=False)
    c = np.array([a for a, _ in gard])
    yaw = np.array([b for _, b in gard])
    pl = Mesh([[-.95, 0, -.8], [.95, 0, -.8], [.95, 0, .8], [-.95, 0, .8]], [[0, 2, 1], [0, 3, 2]], np.tile([0., 1, 0], (4, 1)), [[-.95, -.8], [.95, -.8], [.95, .8], [-.95, .8]])
    kind = r.integers(0, 4, len(c))
    for j, k in enumerate(("roots", "potato", "pasture", "clover")):
        s = kind == j
        S.scatter(pl, "sk_g_" + k, np.stack([c[s, 0], W.h(c[s, 0], c[s, 1]) + .17, c[s, 1]], 1), np.stack([yaw[s] * 0, yaw[s], yaw[s] * 0], 1), node=N, shadow=False)
    t = np.repeat(c, 2, 0) + r.uniform(-1.1, 1.1, (2 * len(c), 2))
    t = t[W.free(t[:, 0], t[:, 1], 1.4, 2, 2.6, 2, False)]
    S.scatter(_crown(1, 9, .15), "sk_tree", np.stack([t[:, 0], W.h(t[:, 0], t[:, 1]) - .04, t[:, 1]], 1), scale=r.uniform(.5, 1.0, len(t)), color=r.uniform(.85, 1.25, (len(t), 3)), node=N, shadow=False)

    for x, z, rx, rz, yaw, mat, dy in L["patches"]:               # greens, yards, ponds
        S.add(_patch(W, x, z, rx, rz, yaw, dy, 5, 40, .05, x), mat, node=N, shadow=False)
    # ricks: round and long haystacks
    a = np.array(L["ricks"], float)
    S.scatter(lathe([(.42, 0), (.55, .55), (.60, .62), (.30, 1.0), (.02, 1.22)], 12), "sk_rick", np.stack([a[:, 0], W.h(a[:, 0], a[:, 1]) - .03, a[:, 1]], 1), node=N, shadow=False)

    # the windmill
    x, z, yaw = L["mill"]
    y = float(W.h(x, z))
    S.add(lathe([(.82, 0), (.50, 2.3)], 8, False), "sk_white", (x, y - .1, z), node=N, shadow=False)
    S.add(lathe([(.60, 2.2), (.56, 2.45), (.34, 2.85), (.02, 2.98)], 12), "sk_dark", (x, y - .1, z), node=N, shadow=False)
    S.add(cyl(.10, .55, seg=8).move((0, 0, 0), (90, 0, 0)), "sk_dark", (x + .3 * math.sin(math.radians(yaw)), y + 2.45, z + .3 * math.cos(math.radians(yaw))), (0, yaw, 0), node=N, shadow=False)
    S.node("mill_sails", (x + .86 * math.sin(math.radians(yaw)), y + 2.45, z + .86 * math.cos(math.radians(yaw))), (0, yaw, 20), parent=N)
    b = box(.07, 1.95, .07, 0).move((0, 0, 0)) + box(.40, 1.45, .035, 0).move((.17, .42, 0)) + many(box(.44, .035, .06, 0), [((.17, q, .01), (0, 0, 0), 1.0) for q in np.linspace(.45, 1.85, 8)])
    S.add(many(b, [((0, 0, 0), (0, 0, k * 90), 1.0) for k in range(4)]), "sk_cream", node="mill_sails", shadow=False)

    # the train: a node whose +x runs along the straight piece of track
    i = int(np.abs(W.rail.p[:, 0] - L["train"]).argmin())         # given as the x where the engine stands
    at, t = W.rail.p[i], W.rail.t[i]
    y = float(W.rail.y[i]) + .50
    S.node("train", (float(at[0]), y, float(at[1])), (0, _turn(*t), 0), parent=N)
    A = lambda m, k: S.add(m, "sk_" + k, node="train", shadow=False)
    A(cyl(.24, 1.35, seg=12).move((-.55, .46, 0), (0, 0, -90)) + box(.55, .62, .56, .03).move((-.75, .15, 0)) + box(2.0, .12, .54, 0).move((-.1, .10, 0)) + box(.95, .50, .54, .03).move((-1.65, .14, 0)), "loco")
    A(cyl(.10, .30, .12, 10).move((.52, .64, 0)) + cyl(.09, .18, .05, 8).move((-.05, .66, 0)) + box(.62, .06, .62, 0).move((-.75, .77, 0)) + many(cyl(.17, .5, seg=10).move((0, 0, -.25), (90, 0, 0)), [((q, .13, 0), (0, 0, 0), 1.0) for q in (-.6, -.15, .3)]) + box(.7, .1, .4, 0).move((-1.65, .62, 0)), "dark")
    A(cyl(.245, .06, seg=12).move((.74, .46, 0), (0, 0, -90)) + box(.05, .1, .6, 0).move((.98, .10, 0)), "red")
    for k in range(5):
        q = -3.05 - k * 1.95
        A(box(1.8, .36, .56, .02).move((q, .12, 0)), "coach")
        A(box(1.8, .20, .55, .02).move((q, .48, 0)) + box(1.84, .09, .50, .04).move((q, .74, 0)), "cream")
        A(many(box(.17, .13, .60, 0), [((q - .72 + j * .24, .51, 0), (0, 0, 0), 1.0) for j in range(7)]) + box(1.5, .12, .4, 0).move((q, 0, 0)), "pane")

    # lorries and cars on the main road
    lor = box(1.0, .42, .46, .05).move((-.18, .16, 0))
    cab = box(.34, .32, .42, .04).move((.50, .14, 0)) + box(.22, .14, .38, .02).move((.72, .14, 0)) + many(cyl(.10, .48, seg=8).move((0, 0, -.24), (90, 0, 0)), [((q, .10, 0), (0, 0, 0), 1.0) for q in (-.45, .55)])
    e = np.array([W.road.s[np.abs(W.road.p[:, 0] - q).argmin()] for q in L["traffic"]])
    P, t = W.road.at(e)
    side = np.where(np.arange(len(e)) % 3 == 2, 1, -1)
    P = P + np.stack([-t[:, 1], t[:, 0]], 1) * side[:, None] * .36
    yaw = np.degrees(np.arctan2(-t[:, 1], t[:, 0])) + np.where(side > 0, 180, 0)
    a = np.stack([P[:, 0], np.interp(e, W.road.s, W.road.y) + .17, P[:, 1]], 1)
    rot = np.stack([yaw * 0, yaw, yaw * 0], 1)
    S.scatter(lor, "sk_shed", a, rot, node=N, shadow=False)
    S.scatter(cab, "sk_dark", a, rot, node=N, shadow=False)

    # the grass airfield: small aeroplanes, tents
    x, z, yaw = L["field"]
    ax, az, rx, rz, ya = L["air"]
    t = np.linspace(0, 2 * np.pi, 97)[:-1]
    R = np.linspace(0, 1, 13)[1:]
    q = _airedge(t, rx, rz)
    u, v = np.r_[0, np.outer(R, q * np.cos(t)).ravel()], np.r_[0, np.outer(R, q * np.sin(t)).ravel()]
    c, s = math.cos(math.radians(ya)), math.sin(math.radians(ya))
    X, Z = ax + u * c - v * s, az + u * s + v * c
    k = np.arange(96)
    i3 = [np.stack([k * 0, 1 + (k + 1) % 96, 1 + k], 1)]
    for j in range(11):
        a, b = 1 + j * 96, 1 + (j + 1) * 96
        i3 += [np.stack([a + k, a + (k + 1) % 96, b + (k + 1) % 96], 1), np.stack([a + k, b + (k + 1) % 96, b + k], 1)]
    S.add(Mesh(np.stack([X, W.h(X, Z) + .22, Z], 1), np.vstack(i3), W.up(X, Z), np.stack([.5 + u / rx / 2.2, .5 - v / rz / 2.2], 1)), "sk_air", node=N, shadow=False)
    body = lathe([(.02, 0), (.07, .10), (.075, .45), (.03, 1.0), (.01, 1.05)], 7).move((.52, .13, 0), (0, 0, 90))
    wing = np.array([(.30, 0), (.28, .35), (.17, .66), (.09, .72), (.02, .62), (-.03, .35), (-.03, 0)])
    wing = extrude([(a, b) for a, b in wing] + [(a, -b) for a, b in wing[::-1][1:-1]], .03).move((0, .11, 0), (90, 0, 0)).flat()
    tail = extrude([(.10, .22), (.02, .24), (-.04, .20), (-.04, -.20), (.02, -.24), (.10, -.22)], .025).move((-.45, .15, 0), (90, 0, 0)).flat() + box(.15, .20, .025, 0).move((-.46, .14, 0))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    p = np.array([(-9 + 2.6 * k + (k % 3) * .4, 5.0 + (k % 2) * 1.1) for k in range(7)] + [(9, -4), (12.5, -6.4), (17, 2)], float)
    P = np.stack([x + p[:, 0] * c - p[:, 1] * s, z + p[:, 0] * s + p[:, 1] * c], 1)
    q = np.stack([P[:, 0] * 0, 70 - yaw + r.normal(0, 11, len(P)), P[:, 0] * 0], 1)
    for m, k in ((body + tail, "tan"), (wing, "plane")):
        S.scatter(m, "sk_" + k, np.stack([P[:, 0], W.h(P[:, 0], P[:, 1]) + .25, P[:, 1]], 1), q, 1.5, node=N, shadow=False)

    # barrage balloons on their cables, radio masts on the cliff
    b = _balloon()
    P = np.array(L["balloons"], float).reshape(-1, 4)
    for x, z, up, yaw in P:
        y = max(float(W.h(x, z)), SEA) if W.shore(x, z)[0] > 0 else SEA
        S.add(b, "sk_balloon", (x, y + up, z), (0, yaw, 6), node=N, shadow=False)
        S.add(tube([(x, y, z), (x + .5, y + up * .5, z + .2), (x + .2, y + up - .7, z)], .035, 4, False), "sk_dark", node=N, shadow=False)
        S.add(box(1.1, .4, .5, .04), "sk_shed", (x, y + .1, z), node=N, shadow=False)
    if L["masts"]:
        S.add(many(_lattice(), [((x, float(W.h(x, z)) - .1, z), (0, 20, 0), 1.0) for x, z in L["masts"]]), "sk_steel", node=N, shadow=False)


def _shore(S, W, L, r, N):
    """cliffs, beaches, surf, sea, harbour, pier, ships"""
    c = W.coast
    f = W.far(c.p[:, 0], c.p[:, 1])
    keep, last = [], -99.0
    for i in range(len(c.s)):                                     # close points near the strip, wide steps far away
        if c.s[i] - last >= np.interp(f[i], [150, 260, 500], [1.0, 1.8, 5.0]):
            keep.append(i)
            last = c.s[i]
    P, H, s = c.p[keep], c.more[0][keep], c.s[keep]
    n = len(P)
    run, top = np.zeros(n, int), W.h(P[:, 0], P[:, 1])
    v = lambda cell, k: vnoise(s, s * 0, cell, W.seed + k) - .5
    low = _ss(3.5, 1.0, H)                                        # 1 where the coast is a flat beach
    j = np.linspace(0, 1, 9)
    foot = .5 + .20 * H
    but = (v(7, 90) * 2.6 + v(2.6, 91) * 1.1) * _ss(2, 8, H)      # buttresses and gullies
    lat = foot[:, None] * (j ** 1.5)[None] + but[:, None] * np.sin(np.pi * np.minimum(j * 1.15, 1))[None] + r.uniform(-.10, .10, (n, 9)) * _ss(1.5, 5, H)[:, None]
    lat[:, 0] = 0
    y = top[:, None] + .02 + (SEA + .45 - top[:, None]) * j[None]
    uv = np.stack([np.repeat(s[:, None] / 22, 9, 1), np.tile(1 - j, (n, 1))], 2)
    chalk = _sweep(P, run, lat, y, uv)
    lip = np.stack([np.full(n, -2.0), np.full(n, -.7), np.full(n, .10), np.full(n, .26)], 1)
    m = _sweep(P, run, lip, np.zeros((n, 4)))
    m.v[:, 1] = np.where(np.arange(4 * n) % 4 < 2, W.h(m.v[:, 0], m.v[:, 2]) + .12, np.repeat(top, 4) + np.tile([0, 0, .14, -.22], n))
    m.n = m.normals()

    def mouth(m, d):
        """leaves the river's mouth open"""
        q = m.v[m.i].mean(1)
        m.i = m.i[W.river.near(q[:, 0], q[:, 2])[0] > d]
        return m
    S.add(mouth(chalk, 3.6), "sk_chalk", node=N, shadow=False)
    S.add(mouth(m, 4.2), "sk_f_down0", node=N, shadow=False)
    bw = 1.6 + 6.0 * low + 1.2 * v(16, 92)
    fl = lat[:, -1]
    b = np.stack([fl - .3, fl + bw * .4, fl + bw, fl + bw + 1.5], 1)
    S.add(mouth(_sweep(P, run, b, np.full((n, 4), SEA) + np.array([[.52, .38, .02, -.35]])), 3.4), "sk_beach", node=N, shadow=False)
    w = np.interp(H, [1, 6], [15, 24])
    j = np.array([0, .12, .3, .55, 1.0])
    q = (fl + bw - .5)[:, None] + w[:, None] * j[None]
    S.add(_sweep(P, run, q, np.full((n, 5), SEA + .17), np.stack([np.repeat(s[:, None] / 30, 5, 1), np.tile(1 - j, (n, 1))], 2), up=True), "sk_shallow", node=N, shadow=False)
    k = r.random(n) < .55 * _ss(3, 7, H)                          # fallen chalk
    a = P[k] + np.stack([-c.t[keep][k][:, 1], c.t[keep][k][:, 0]], 1) * (fl[k] + r.uniform(.1, 2.6, k.sum()))[:, None]
    bv, bi = _ico(0)
    bv = bv * np.random.default_rng(3).uniform(.75, 1.2, (12, 1))
    S.scatter(Mesh(bv, bi).flat(), "sk_rock", np.stack([a[:, 0], np.full(len(a), SEA + .22), a[:, 1]], 1), r.uniform(0, 360, (len(a), 3)), r.uniform(.12, .5, len(a)), node=N, shadow=False)
    g = np.arange(-1000, 1201, 55.0)
    gx, gz = np.meshgrid(g, np.arange(-990, 991, 55.0), indexing="ij")
    m = sheet(np.stack([gx, np.full_like(gx, SEA), gz], 2))
    m = Mesh(m.v, m.i if m.n[:, 1].mean() > 0 else m.i[:, ::-1], np.tile([0., 1, 0], (len(m.v), 1)), np.stack([m.v[:, 0], m.v[:, 2]], 1))
    S.add(m, "sk_sea", node=N, shadow=False)

    # wooden walls across the flat beaches
    k = np.nonzero((low > .7) & (np.floor(s / 5) != np.floor(np.r_[-9, s[:-1]] / 5)) & (f[keep] < 330) & (W.river.near(P[:, 0], P[:, 1])[0] > 9))[0]
    t = c.t[keep]
    if len(k):
        a = P[k] + np.stack([-t[k][:, 1], t[k][:, 0]], 1) * (fl[k] + 4.5)[:, None]
        S.scatter(box(5.5, .32, .10, 0), "sk_board", np.stack([a[:, 0], np.full(len(k), SEA + .1), a[:, 1]], 1), np.stack([k * 0., np.degrees(np.arctan2(-t[k][:, 0], -t[k][:, 1])), k * 0.], 1), node=N, shadow=False)

    # harbour: two stone moles with a light, moored boats
    for pts, light in L["moles"]:
        q = _Line(pts)
        lat = np.tile([-.95, -.80, .80, .95], (len(q.p), 1))
        y = np.tile([SEA - .5, SEA + .95, SEA + .95, SEA - .5], (len(q.p), 1))
        S.add(_sweep(q.p, q.s * 0, lat, y), "sk_stone", node=N, shadow=False)
        lat = np.tile([.45, .45, .80, .80], (len(q.p), 1))
        S.add(_sweep(q.p, q.s * 0, lat, np.tile([SEA + .9, SEA + 1.35, SEA + 1.35, SEA + .9], (len(q.p), 1))), "sk_stone", node=N, shadow=False)
        x, z = q.p[-1]
        S.add(cyl(1.35, 1.6, 1.25, 16), "sk_stone", (x, SEA - .5, z), node=N, shadow=False)
        if light:
            _lighthouse(S, x, SEA + 1.05, z, .8, N)
    for x, z, k in L["lights"]:
        S.add(cyl(1.5, 1.4, 1.3, 14), "sk_rock", (x, SEA - .6, z), node=N, shadow=False)
        _lighthouse(S, x, SEA + .7, z, k, N)
    P = np.array(L["boats"], float)
    hull = _join([m for _, m in _ship("cargo")[:1]]).move(scale=(.14, .22, .24))
    yaw = r.uniform(0, 360, len(P))
    rot = np.stack([yaw * 0, yaw, yaw * 0], 1)
    at = np.stack([P[:, 0], np.full(len(P), SEA + .04), P[:, 1]], 1)
    S.scatter(hull, "sk_white", at, rot, color=np.array([[1, 1, 1], [.15, .35, .8], [.85, .2, .12], [.1, .45, .3]])[r.integers(0, 4, len(P))], node=N, shadow=False)
    S.scatter(box(.95, .05, .26, 0).move((0, .10, 0)) + box(.3, .22, .22, .02).move((-.25, .14, 0)) + cyl(.02, .9, .012, 5).move((.12, .1, 0)), "sk_deck", at, rot, node=N, shadow=False)

    # the pier: a long deck on legs with a white pavilion
    x, z, yaw, ln = L["pier"]
    legs = many(cyl(.06, 2.2, seg=5), [((a, -1.2, b), (0, 0, 0), 1.0) for a in np.arange(1, ln, 1.6) for b in (-.7, 0, .7)])
    deck = box(ln, .14, 1.9, 0).move((ln / 2, .95, 0)) + box(6.0, .14, 4.4, 0).move((ln - 1.5, .94, 0)) + many(cyl(.06, 2.2, seg=5), [((ln - 1.5 + a, -1.2, b), (0, 0, 0), 1.0) for a in (-2.6, 0, 2.6) for b in (-1.9, 1.9)])
    pav = box(3.6, .9, 2.6, .05).move((ln - 1.4, 1.08, 0)) + many(box(.05, .28, .05, 0), [((a, 1.05, b), (0, 0, 0), 1.0) for a in np.arange(.4, ln - 4.6, .8) for b in (-.9, .9)]) + many(box(ln - 4.6, .04, .04, 0), [((ln / 2 - 2.3, 1.30, b), (0, 0, 0), 1.0) for b in (-.9, .9)])
    dome = lathe([(1.0, 0), (.98, .35), (.70, .72), (.10, .95), (.05, 1.4), (.005, 1.5)], 14)
    dom = dome.move((ln - 1.4, 1.95, 0)) + many(dome, [((ln - 1.4 + a, 1.95, b), (0, 0, 0), .45) for a in (-1.5, 1.5) for b in (-1.0, 1.0)])
    for m, k in ((legs, "steel"), (deck, "deck"), (pav, "white"), (dom, "red"), (many(box(.3, .42, .06, 0), [((ln - 2.7 + a * .52, 1.30, b), (0, 0, 0), 1.0) for a in range(6) for b in (-1.3, 1.3)]), "pane")):
        S.add(m, "sk_" + k, (x, SEA, z), (0, yaw, 0), node=N, shadow=False)

    # ships with their wakes
    wk = Mesh([[-21, 0, -5], [4.6, 0, -5], [4.6, 0, 5], [-21, 0, 5]], [[0, 2, 1], [0, 3, 2]], np.tile([0., 1, 0], (4, 1)), [[.02, .02], [.98, .02], [.98, .98], [.02, .98]])
    for x, z, yaw, kind in L["ships"]:
        for m, q in _ship(kind):
            S.add(q, "sk_" + m, (x, SEA + .02, z), (0, yaw, 0), node=N, shadow=False)
        S.add(wk, "sk_wake", (x, SEA + .26, z), (0, yaw, 0), node=N, shadow=False)


def _lighthouse(S, x, y, z, k, N):
    """a red and white light tower, k = 1 is 4.6 m high"""
    a = lathe([(.62, 0), (.40, 3.3), (.58, 3.32), (.58, 3.45)], 16)
    S.add(a, "sk_white", (x, y, z), scale=k, node=N, shadow=False)
    S.add(lathe([(.565, .85), (.500, 1.70)], 16) + lathe([(.453, 2.45), (.405, 3.25)], 16) + lathe([(.44, 4.02), (.30, 4.3), (.05, 4.55), (.01, 4.8)], 12), "sk_red", (x, y, z), scale=k, node=N, shadow=False)
    S.add(cyl(.33, .6, seg=12), "sk_gold", (x, y + 3.45 * k, z), scale=k, node=N, shadow=False)


COUNTRY_A = dict(                                                     # the main piece of country; x, z in land space, the planes fly over it towards +x
    seed=11, strip=(20, 235, -18), shade=370,
    coast=[(-980, 330, 9), (-700, 305, 11), (-520, 318, 8), (-420, 332, 2), (-360, 325, 1.5), (-260, 290, 8), (-120, 238, 10), (-20, 208, 11), (70, 165, 10), (140, 118, 8), (190, 84, 5), (222, 52, 1.6), (246, 20, 1.2),
           (258, -6, 1.0), (266, -24, .9), (280, -36, 1.0), (300, -38, 2.5), (330, -26, 8), (368, -2, 12), (410, 24, 14), (455, 44, 15), (500, 48, 15), (540, 32, 14), (575, -8, 12), (622, -46, 10), (700, -82, 9), (800, -140, 10), (950, -200, 9), (1180, -285, 8)],
    river=[(-150, -560), (-120, -420), (-62, -300), (0, -205), (58, -135), (92, -84), (80, -50), (100, -22), (134, -3), (172, -16), (208, -10), (240, -24), (270, -22), (284, -18)],
    road=[(-970, 60), (-600, 20), (-300, 30), (-120, -10), (-40, 2), (20, -10), (60, -20), (91, -36), (125, -50), (165, -60), (205, -66), (240, -64), (285, -62), (340, -78), (430, -66), (560, -95), (800, -200), (1170, -350)],
    rail=[(-970, 190), (-600, 150), (-300, 95), (-120, 50), (-20, 26), (45, 14), (92, 3), (121, -12), (150, -27), (179, -42), (214, -52), (250, -80), (330, -112), (450, -128), (620, -170), (1170, -430)],
    downs=[(-520, -340, 120, -300, 15, 70), (210, -250, 900, -340, 16, 80), (-900, 180, -500, 150, 12, 60), (-1000, -520, -230, -590, 20, 62), (-160, -690, 420, -610, 24, 66), (420, -520, 1100, -600, 22, 70)],
    air=(-166, -91, 41, 28, 25), clear=[(62, -24, 14), (128, -32, 7.5), (30, 13, 6), (36, -52, 6), (182, -34, 6), (-170, -95, 32), (-235, -185, 15), (190, -135, 13), (238, -44, 17), (200, 32, 12), (-60, -70, 6), (-330, -60, 13)],
    bare=[(-170, -95, 30)],
    towns=[(62, -24, 15, 34, dict(house=6, cottage=4, row=1)), (-235, -185, 16, 34, dict(house=6, cottage=3, row=1)), (190, -135, 13, 22, dict(house=5, cottage=4)), (238, -44, 19, 60, dict(row=5, house=5)),
           (200, 32, 14, 32, dict(row=4, house=5)), (-330, -60, 14, 26, dict(house=5, cottage=4))],
    builds=[("church", 67, -36, 12, 1.15), ("barn", 126, -34, 30, 1.1), ("oast", 132.5, -36.5, 25, 1.15), ("house", 121.5, -29.5, 80, 1.1), ("barn", 28, 15, -20, 1.0), ("oast", 33.5, 11, 60, 1.05), ("house", 26, 9.5, 10, 1.0),
            ("barn", 34, -54, 75, 1.0), ("cottage", 38.5, -49, 10, 1.0), ("oast", 181, -36, 100, 1.1), ("barn", 185.5, -31, 10, 1.0), ("house", 178, -30, 0, 1.0), ("church", -228, -196, 40, 1.1), ("church", 196, -128, -20, 1.0), ("church", 228, -52, 0, 1.2),
            ("hangar", -188, -112, 25, 1.7), ("hangar", -178, -117.5, 25, 1.7), ("hangar", -168, -122.5, 25, 1.7), ("house", -156, -122, 25, 1.0), ("barn", -61, -72, 20, 1.0), ("oast", -56, -68, 110, 1.0), ("church", -325, -68, 60, 1.1)],
    patches=[(58, -21, 3.6, 2.6, 20, "sk_g_pasture", .13), (61.9, -25.1, 1.25, .8, 0, "sk_river", .17), (128, -33, 6.8, 5.2, 10, "sk_g_down", .10), (122.5, -37.0, 2.0, 1.5, 30, "sk_river", .17), (30, 12.5, 5.4, 4.2, 0, "sk_g_down", .10),
             (36, -51.5, 5.2, 4.2, 0, "sk_g_down", .10), (182, -33.5, 5.4, 4.2, 0, "sk_g_down", .10), (-60, -70, 5.4, 4.6, 0, "sk_g_down", .10), (48, -34, 5.2, 4.2, 15, "sk_g_hay", .12)],
    ricks=[(134.5, -30, 0), (136.2, -31.4, 0), (133.4, -28.2, 0), (24, 12.4, 0), (24.8, 14.5, 0), (31.5, -48.4, 0), (187.8, -34, 0), (188.6, -36, 0), (-64.5, -68, 0)],
    groves=[(128, -32, 9, 16), (30, 13, 8, 14), (36, -52, 8, 14), (182, -34, 8, 14), (62, -24, 17, 22), (-60, -70, 8, 14), (-170, -95, 58, 34), (238, -44, 20, 16), (48, -34, 7, 12)],
    sow=[(88, -8, "wheat"), (76, 14, "stubble"), (108, -36, "hay"), (106, 14, "mustard"), (150, -42, "plough"), (146, 6, "barley"), (112, -62, "wheat"), (45, -4, "clover"), (160, -10, "roots"), (196, -28, "stubble"), (52, -44, "orchard"), (142, -48, "orchard"),
         (76, -64, "wood"), (170, -80, "wood"), (120, 26, "wood"), (24, -28, "barley"), (90, -52, "potato")],
    mill=(20, -40, 35), train=160, traffic=[34, 41, 49, 74, 104, 112, 118, 121.5, 140, 158, 178, 181, 200, 214, 226], field=(-170, -95, 25),
    balloons=[(232, -30, 15, 25), (252, -56, 17, 15), (221, -58, 14, 30), (262, 2, 16, 20), (246, -14, 13, 10), (207, 24, 14, 35), (276, -48, 16, 5)],
    masts=[(372, -34), (381, -42), (390, -32), (399, -40)],
    moles=[([(253, 7), (262, 9), (274, 8), (284, 3), (290, -5)], True), ([(306, -37), (305, -28), (301, -20), (296, -15)], False)],
    lights=[(514, 62, 1.5)], boats=[(268, -12), (271, -7), (275, -14), (279, -6), (273, -19), (282, -14), (287, -20), (266, -2), (293, -26), (302, 8), (318, 22), (262, 40), (240, 78), (300, 46), (278, 66)], pier=(221, 51, -41, 36),
    ships=[(322, 62, -14, "cargo"), (352, 98, -12, "cargo"), (306, 118, -10, "cargo"), (392, 88, -14, "navy"), (286, 88, -16, "navy"), (420, 138, -10, "cargo"), (190, 168, -12, "cargo"), (228, 205, -10, "cargo"), (150, 214, -14, "navy"), (560, 110, -8, "cargo")],
)

COUNTRY_B = dict(                                                    # the second piece: a wide river country, its harbour further out, the coast in long bays
    seed=29, strip=(20, 330, -20), shade=520,
    coast=[(-980, 205, 9), (-700, 232, 10), (-480, 182, 12), (-300, 208, 9), (-160, 152, 8), (-60, 166, 6), (40, 122, 9), (120, 137, 10), (200, 98, 7), (262, 116, 9), (326, 82, 6), (368, 34, 1.6), (386, -8, 1.0), (398, -34, .9), (416, -58, 1.2),
           (446, -72, 5), (500, -70, 11), (556, -34, 15), (606, -40, 14), (668, -112, 11), (800, -180, 9), (960, -152, 11), (1180, -212, 8)],
    river=[(-90, -560), (-40, -400), (30, -290), (12, -190), (58, -112), (42, -58), (70, -10), (120, 9), (175, -12), (230, -36), (290, -18), (345, -40), (400, -36), (417, -30)],
    road=[(-970, 120), (-500, 90), (-200, 70), (-60, 48), (20, 38), (80, 32), (122, 22), (150, -6), (188, -42), (250, -64), (330, -72), (420, -104), (600, -130), (1170, -310)],
    rail=[(-970, -200), (-500, -160), (-200, -112), (-60, -80), (0, -75), (52, -73), (104, -71), (160, -82), (250, -104), (380, -132), (600, -196), (1170, -390)],
    downs=[(-620, -300, -120, -260, 16, 70), (160, -240, 760, -330, 18, 85), (-900, 90, -420, 60, 10, 55), (-1000, -480, -200, -600, 21, 62), (-60, -680, 460, -590, 24, 66), (460, -520, 1100, -600, 22, 70)],
    air=(-205, -168, 39, 27, 20), clear=[(96, -32, 14), (356, -72, 17), (-150, -40, 13), (205, -8, 7), (24, -26, 7), (150, 30, 6), (260, -88, 6), (-210, -170, 30), (180, -160, 14), (330, 56, 11), (10, 12, 6)],
    bare=[(-210, -170, 28)],
    towns=[(96, -32, 15, 36, dict(house=6, cottage=5, row=1)), (356, -72, 18, 56, dict(row=5, house=5)), (-150, -40, 14, 28, dict(house=5, cottage=4)), (180, -160, 14, 26, dict(house=5, cottage=4)), (330, 56, 12, 24, dict(row=3, house=5))],
    builds=[("church", 90, -44, -15, 1.15), ("barn", 203, -10, 20, 1.1), ("oast", 209, -6, 70, 1.15), ("house", 199.5, -5, 10, 1.1), ("oast", 22, -28, 20, 1.1), ("barn", 27, -23, 100, 1.0), ("house", 19, -22.5, 0, 1.0), ("barn", 149, 32, 60, 1.0), ("cottage", 153, 27.5, 10, 1.0),
            ("oast", 260, -90, 30, 1.1), ("barn", 264, -85, 80, 1.0), ("barn", 9, 13, 15, 1.0), ("house", 13, 9, 80, 1.0), ("church", -156, -50, 30, 1.1), ("church", 186, -150, 10, 1.0), ("church", 346, -84, 0, 1.2), ("hangar", -226, -186, 20, 1.7), ("hangar", -216, -190, 20, 1.7), ("hangar", -206, -194, 20, 1.7)],
    patches=[(94, -29, 3.4, 2.6, 10, "sk_g_pasture", .13), (96.2, -32.2, 1.5, 1.0, 0, "sk_river", .17), (205, -7.5, 6.4, 4.8, 10, "sk_g_down", .10), (24, -25.5, 6.2, 4.8, 20, "sk_g_down", .10), (29, -29, 2.0, 1.4, 30, "sk_river", .17), (150, 30, 5.2, 4.2, 0, "sk_g_down", .10),
             (261, -87.5, 5.2, 4.2, 0, "sk_g_down", .10), (10, 12, 5, 4, 0, "sk_g_down", .10)],
    ricks=[(209, -11.5, 0), (210.8, -10, 0), (28, -19, 0), (18, -19.5, 0), (145, 29, 0), (265, -90, 0), (6, 9, 0)],
    groves=[(205, -8, 9, 16), (24, -26, 9, 16), (150, 30, 8, 14), (261, -88, 8, 14), (96, -32, 17, 24), (10, 12, 8, 14), (-210, -170, 56, 32), (356, -72, 19, 16)],
    sow=[(60, -28, "wheat"), (120, -10, "barley"), (110, -56, "stubble"), (140, -40, "wheat"), (160, -26, "mustard"), (72, 14, "hay"), (100, 24, "plough"), (56, -44, "clover"), (180, 10, "stubble"), (230, -12, "wheat"), (170, -62, "orchard"), (40, 6, "orchard"), (134, -76, "wood"), (76, -92, "wood"), (200, 26, "wood"), (228, -60, "roots")],
    mill=(128, -62, 30), train=112, traffic=[34, 44, 60, 72, 96, 108, 134, 152, 170, 186, 196, 215, 236, 262, 300], field=(-210, -170, 20),
    balloons=[(350, -56, 15, 25), (372, -84, 17, 15), (338, -88, 14, 30), (380, -50, 16, 20), (392, -4, 13, 10)],
    masts=[(486, -88), (496, -96), (505, -86), (514, -94)],
    moles=[([(380, 6), (392, 9), (404, 5), (412, -8)], True), ([(424, -64), (424, -50), (419, -38), (414, -28)], False)],
    lights=[(566, -16, 1.5)], boats=[(394, -20), (398, -10), (402, -16), (406, -28), (400, -2), (409, -20), (398, -26), (430, 4), (420, 30), (396, 50), (440, -40)], pier=(352, 58, -40, 36),
    ships=[(440, 40, -14, "cargo"), (470, 76, -12, "cargo"), (424, 92, -10, "cargo"), (510, 60, -14, "navy"), (404, 64, -16, "navy"), (540, 110, -10, "cargo"), (300, 160, -12, "cargo"), (340, 196, -10, "cargo"), (250, 190, -14, "navy")],
)


# ---------------------------------------------------------------- the clouds: put together
# ---------------------------------------------------------------- the places
def _place(S, country, seed, look, domes, lay):
    """one whole arrangement: domes, land and clouds"""
    S.room = [-120, 120, -45, 80, -70, 75]
    for k in domes:
        HV.dome(S, k)
    S.node("land", (0, -95, 0))
    if country:
        _country(S, country, looks.sun_dir(looks.LOOKS[look]))
    SC.build(S, seed, look, lay)
    S.spot("middle", (0, 0, 0))


def sky(S):
    """over the coast, sun low over the pilot's right shoulder: day and early morning"""
    _place(S, COUNTRY_A, 3, "highday", ("highday", "highmorn"), 103)


def sky_golden(S):
    """over a wide river country and a harbour in a long bay, made for the low evening sun"""
    _place(S, COUNTRY_B, 107, "highgold", ("highgold",), 219)


def _planes(S):
    """only for my own test pictures: two aeroplanes of the right size"""
    try:
        import warbirds as warbirds
        warbirds.fighter(S)
        warbirds.raider(S, at=(16, 2, -3))
    except Exception as e:
        print("stand-in planes:", type(e).__name__, e)
        S.mat("sk_t1", "#5d6b3c", rough=.6)
        S.mat("sk_t2", "#8c98a4", rough=.6)
        b = lathe([(.02, 0), (.30, .5), (.55, 2.0), (.50, 4.0), (.20, 7.6), (.02, 8.0)], 16).move((4, 0, 0), (0, 0, 90))
        w = box(1.9, .16, 10, .05).move((.6, -.25, 0)) + box(.9, .10, 3.4, .03).move((-3.4, .15, 0)) + box(1.0, 1.2, .10, .03).move((-3.4, .1, 0)) + box(1.4, .4, .5, .1).move((-.2, .45, 0))
        S.add(b + w, "sk_t1")
        S.add(b + w, "sk_t2", (16, 2, -3))


def _test(S):
    """private: sky with planes"""
    sky(S)
    _planes(S)


def _test_golden(S):
    """private: the second sky with planes"""
    sky_golden(S)
    _planes(S)
