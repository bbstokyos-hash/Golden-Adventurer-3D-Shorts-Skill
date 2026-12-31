"""Snow building blocks shared by the snow places: a sculpted snow ground, wind ridges, drifts, tracks, broken crust, far
mountains, clouds, winter trees, lofted shapes, painted surfaces and a set of materials. Everything is made by code.

In your own places.py:  import snowkit as K  and, first thing in your place,  K.mats(S).
Metres, y is up. `at` is a point (x, y, z), `pts` a list of points, S the place that is being built.

the snow ground (the heights take numbers or numpy arrays)
    dunes(x, z, seed=1, wind=WIND, swell=.55, dune=.5, ridge=.3, level=())
                            -> height of open wind-blown snow: a long swell (about half a metre), dunes 20 m long, sharp wind-cut
                            ridges 5 and 2.5 m long, thin eroded layers. swell, dune, ridge = how high each is (0 = none).
                            level = places kept flat for people, wheels and things: (x, z, radius) or (x0, x1, z0, z1)
    lee(x, z, things, wind=WIND)
                            -> snow piled up behind things and scoured away before them: things = (x, z, radius, height of the drift)
    track(x, z, line, gauge=.5, wide=.1, deep=.016, rim=.006)
                            -> a pressed track along a bent line: two runners or wheels `gauge` apart (0 = one line),
                            each `wide` wide and `deep` deep, with a pushed-up rim. Add it to the height (it is negative)
    sastrugi(s, t, Ls, Lt, seed, wrap=None, lmin=.55, lmax=1.3, gap=.3)
                            -> 0..1, wind-cut ridges on a lattice: s = metres along the wind, t = across (see along),
                            Ls x Lt = one cell; every ridge has a steep nose to the wind and thins to a tail
    along(x, z, wind=WIND)  -> (metres along the wind, metres across it)
    bent(line, n=8)         -> a line of (x, z) corners made smooth, n points per piece
    dist(x, z, line)        -> metres from each point to a bent line
    snowfield(S, f, near, cell=.2, far=300.0, mat="snow", mat_far=None, wind=WIND, grow=1.17)
                            the ground itself as one sheet: squares of `cell` metres inside near = (x0, x1, z0, z1), growing
                            wider out to `far` metres round it. f(x, z) = its height, for example dunes. `mat` lies inside
                            `near`, `mat_far` (default the same) outside. Set S.land to the same f, so people stand on it
things on the snow
    slabs(S, spots, seed=1, f=None, top="snow", cut="snow_cut")
                            broken slabs of wind crust in small heaps: spots = (x, z, how many, size in m); f = the ground height
    plate(r, n=6, th=.075, rad=.3) -> (top, broken edge): one such slab as two meshes; r = a numpy random generator
    drift_lumps(S, pts, seed=1, r0=(.12, .5), mat="snow_soft")   soft mounds, each r0 metres in radius
    lump(r, squash=.55, seg=10, rings=6) -> one rounded mound (a squashed ball of radius r)
    reeds(S, pts, seed=1, h=.5)   dry grass and twigs poking through the snow, h metres high
far away
    peaks(S, seed, r0, r1, h, snow, rock, y=-3.0, n=1000, rows=42, arc=(-180, 180), cut=.60, cell=120.0, bare=.46, cx=0.0, cz=0.0)
                            a mountain range in a ring from r0 to r1 metres round (cx, cz), h metres high; snow, rock = material names
    clouds(S, seed, rows=((360, 9, 11, 58), (400, 19, 9, 74)), col="#fffaf0", name="wk_cloud")
                            heaped clouds in rings; a row = (metres away, degrees above the horizon, how many, metres wide)
winter trees
    fir(S, at, h=7.0, seed=1, snow=True, tiers=None, mat="fir", node=None)    a spruce h metres high with snow on every tier
    fir_far(S, pts, seed=1, h=(6, 11), mat="fir_far", snow="snow_far")        thousands of cheap far spruces
    birch(S, at, h=6.0, seed=1)                                               a bare white birch
shapes (they return a Mesh)
    loft(rings, close=True, caps=True)      a skin through rings of points
    sring(x, w, y0, y1, p=3.4, n=28, zc=0.0) -> one rounded-box ring for loft
    foil_ring(le, chord, thick, n=22, camber=.25) -> an airfoil outline (n x 2)
    helix(r, turns, pitch, w)               a wound ribbon
    nets(f, lo, step)                       the skin of a field of numbers (melted shapes: clouds, drifts)
    join(meshes)                            many meshes as one
    vnoise(x, z, cell, seed) -> smooth noise 0..1
painted surfaces (each returns a picture for tex.get)
    tex_snow, tex_ice, tex_dural, tex_plate, tex_lam, tex_board, tex_log, tex_bark, tex_fur, tex_knit, tex_grille
materials: mats(S) makes
    snow (lying snow with ripples and sparkle, 8 m a tile), snow_trod (with boot prints), snow_track (with ski lines),
    snow_soft (caps and lumps), snow_drift, snow_ice, snow_far, snow_blue, snow_cut (the blue inside of broken snow), ice, icicle,
    dural, dural_blue, dural_red, dural_w, dural_w_blue, dural_w_red, plate, plate_blue, plate_red (sheet metal),
    steel, steel_lt, iron, soot, brass_p, copper, tyre_p, leather_p, leather_dk, glass_p, pit,
    oak_lam, oak_board, oak_end, mahog, ski_wood, pine_w, pine_s, log, log_end, bark_p (wood),
    fir, fir_dk, fir_far, birch_p, twig_p, reed, fur_m, hide, antler, glue, glue_dk, canvas, rope_p,
    red_p, blue_p, cream_p, black_p, pencil, ember, warm_win, stone_p, water_d
    Lying snow is grey-white on purpose (SNOW_C), so a low sun has room to light it; recolour a material in a shot with "paint".
"""
import math

import cv2
import numpy as np

import tex as T
from kit import Mesh, box, cyl, lathe, many, sheet, sphere, tube

WIND = (-math.cos(math.radians(15)), math.sin(math.radians(15)))  # the wind blows this way (x, z)


# ---------------------------------------------------------------- shapes
def loft(rings, close=True, caps=True):
    """surface through rings of points (each n x 3, same n); close = the ring joins itself"""
    R = [np.asarray(r, float) for r in rings]
    if close:
        R = [np.vstack([r, r[:1]]) for r in R]
    m = sheet(np.array(R))
    n = len(R[0])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array([r.mean(0) for r in R]), axis=0), axis=1))]
    G = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[len(R) // 2], axis=0), axis=1))]
    m.uv = np.stack([np.repeat(G[None, :], len(R), 0), np.repeat(L[:, None], n, 1)], 2).reshape(-1, 2)      # u round the ring, v along the body
    if caps:
        for r in (R[0], R[-1]):
            c = r[:-1].mean(0) if close else r.mean(0)
            V = np.vstack([c, r])
            m = m + Mesh(V, [[0, 1 + k, 2 + k] for k in range(len(r) - 1)]) + Mesh(V, [[0, 2 + k, 1 + k] for k in range(len(r) - 1)])
    return m


def sring(x, w, y0, y1, p=3.4, n=28, zc=0.0):
    """rounded-box ring standing across the x axis: half width w, from y0 to y1"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / p)
    return np.stack([np.full(n, x), (y0 + y1) / 2 + (y1 - y0) / 2 * f(s), zc + w * f(c)], 1)


def foil_ring(le, chord, thick, n=22, camber=.25):
    """airfoil ring in the x (chord, leading edge at le, pointing back to -x) and y plane; returns n x 2"""
    s = (1 - np.cos(np.linspace(0, np.pi, n // 2 + 1))) / 2                    # bunched at both edges
    top = thick * (1.48 * np.sqrt(s) * (1 - s) ** .9 + .02)
    up = np.stack([le - chord * s, top * (1 + camber)], 1)
    lo = np.stack([le - chord * s[::-1], -top[::-1] * (1 - camber)], 1)
    return np.vstack([up, lo[1:-1]])


def helix(r, turns, pitch, w, seg=10, n=26):
    """a wood curl: a flat ribbon wound round the x axis"""
    a = np.linspace(0, turns * 2 * np.pi, n)
    c = np.stack([a / (2 * np.pi) * pitch, np.cos(a) * r, np.sin(a) * r], 1)
    V = np.array([c - [w / 2, 0, 0], c + [w / 2, 0, 0]])
    return sheet(V) + sheet(V, flip=True)


def _hash(i, j, k=0):
    h = (np.asarray(i, np.int64) * 374761393 + np.asarray(j, np.int64) * 668265263 + k * 144665) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, z, cell, seed):
    """smooth noise 0..1 over the ground, one bump about every `cell` metres"""
    x, z = np.asarray(x, float) / cell, np.asarray(z, float) / cell
    i, j = np.floor(x), np.floor(z)
    u, v = x - i, z - j
    u, v = u * u * u * (u * (u * 6 - 15) + 10), v * v * v * (v * (v * 6 - 15) + 10)
    a, b, c, d = (_hash(i + p, j + q, seed) for p, q in ((0, 0), (1, 0), (0, 1), (1, 1)))
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


def nets(f, lo, step):
    """the skin where the field f (a grid; below 0 = inside) crosses 0: one point per crossed cell, smooth normals from the field"""
    from scipy.ndimage import map_coordinates
    nx, ny, nz = f.shape
    acc, cnt = np.zeros((nx - 1, ny - 1, nz - 1, 3)), np.zeros((nx - 1, ny - 1, nz - 1))
    E = []
    for ax in range(3):
        a = np.moveaxis(f, ax, 0)
        cr = (a[:-1] < 0) != (a[1:] < 0)
        I = np.argwhere(cr)
        t = a[:-1][cr] / (a[:-1][cr] - a[1:][cr])
        ins = a[:-1][cr] < 0
        o = [q for q in range(3) if q != ax]
        idx = np.empty_like(I)
        idx[:, ax], idx[:, o[0]], idx[:, o[1]] = I[:, 0], I[:, 1], I[:, 2]
        p = idx.astype(float)
        p[:, ax] += t
        for da in (0, 1):
            for db in (0, 1):
                c = idx.copy()
                c[:, o[0]] -= da
                c[:, o[1]] -= db
                ok = np.all((c >= 0) & (c < np.array(cnt.shape)), 1)
                np.add.at(acc, tuple(c[ok].T), p[ok])
                np.add.at(cnt, tuple(c[ok].T), 1)
        E.append((idx, o, ins, ax))
    has = cnt > 0
    num = -np.ones(cnt.shape, np.int64)
    num[has] = np.arange(has.sum())
    v = acc[has] / cnt[has][:, None]
    tri = []
    for idx, o, ins, ax in E:
        def cell(da, db):
            c = idx.copy()
            c[:, o[0]] -= da
            c[:, o[1]] -= db
            ok = np.all((c >= 0) & (c < np.array(cnt.shape)), 1)
            q = -np.ones(len(c), np.int64)
            q[ok] = num[tuple(c[ok].T)]
            return q
        q = np.stack([cell(0, 0), cell(1, 0), cell(1, 1), cell(0, 1)], 1)
        k = np.all(q >= 0, 1)
        q, up = q[k], ins[k]
        if ax == 1:
            up = ~up
        q[~up] = q[~up][:, ::-1]
        tri += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    g = np.stack([map_coordinates(q, v.T, order=1) for q in np.gradient(f)], 1) / np.array(step)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    V = v * np.array(step) + np.array(lo)
    T3 = np.vstack(tri)
    fn = np.cross(V[T3[:, 1]] - V[T3[:, 0]], V[T3[:, 2]] - V[T3[:, 0]])
    bad = np.sum(fn * g[T3].mean(1), 1) < 0
    T3[bad] = T3[bad][:, ::-1]
    return Mesh(V, T3, g, np.zeros((len(V), 2)))


def _cloud(r, w, h):
    """one heaped cloud with one soft skin: big puffs melted into each other on a flat base, smaller ones on their upper sides; w wide, h high, its base at y 0"""
    q = []
    n = 6
    for i in range(n):
        x = (i / (n - 1) - .5) * w * .74 + r.uniform(-.05, .05) * w
        e = max(.22, 1 - (2.1 * x / w) ** 2) ** .7 * r.uniform(.66, 1.0)
        k = h * e * .56
        y, z = h * e * .40, r.uniform(-.10, .10) * w
        q.append((x, y, z, k))
        for _ in range(8):
            a, b = r.uniform(0, 6.28), r.uniform(.10, 1.35)
            s = k * r.uniform(.30, .50)
            q.append((x + k * 1.0 * math.cos(b) * math.cos(a), y + k * .96 * math.sin(b), z + k * .8 * math.cos(b) * math.sin(a), s))
    q = np.array(q)
    lo, hi = np.min(q[:, :3] - q[:, 3:] * 1.25, 0), np.max(q[:, :3] + q[:, 3:] * 1.25, 0)
    lo[1] = -h * .12
    N = np.array([68, 30, 30])
    step = (hi - lo) / (N - 1)
    X = np.stack(np.meshgrid(*[lo[k] + step[k] * np.arange(N[k]) for k in range(3)], indexing="ij"), -1)
    kk = 22.0 / h
    d = np.linalg.norm(X[..., None, :] - q[:, :3], axis=-1) - q[:, 3]
    f = -np.log(np.sum(np.exp(-kk * d), -1)) / kk
    base = -(X[..., 1] - h * .02)
    f = np.log(np.exp(kk * 1.5 * f) + np.exp(kk * 1.5 * base)) / (kk * 1.5)
    f[0], f[-1], f[:, 0], f[:, -1], f[:, :, 0], f[:, :, -1] = (np.maximum(e, .01 * h) for e in (f[0], f[-1], f[:, 0], f[:, -1], f[:, :, 0], f[:, :, -1]))
    return nets(f, lo, step)


def peaks(S, seed, r0, r1, h, snow, rock, y=-3.0, n=1000, rows=42, arc=(-180, 180), cut=.60, cell=120.0, bare=.46, cx=0.0, cz=0.0):
    """a far mountain range round the place with real ridges and gullies: snow on the easy slopes, rock breaking through where it is steep"""
    a = np.radians(np.linspace(*arc, n))
    t = np.linspace(0, 1, rows)[:, None]
    R = r0 + (r1 - r0) * t
    X, Z = cx + np.sin(a) * R, cz - np.cos(a) * R
    wx, wz = 26 * (vnoise(X, Z, 60, seed + 90) - .5), 26 * (vnoise(X, Z, 60, seed + 91) - .5)
    rg, amp, tot, prev = 0, 1.0, 0, 1.0
    for k, c in enumerate((cell, cell * .5, cell * .26, cell * .13, cell * .065, cell * .034)):
        q = (1 - np.abs(2 * vnoise(X + wx, Z + wz, c, seed + k) - 1)) ** 2
        rg = rg + amp * q * prev
        tot += amp
        prev = np.clip(q * 1.5, .25, 1)
        amp *= .52
    rg = rg / tot
    big = vnoise(np.sin(a) * r0 * 1.1, np.cos(a) * r0 * 1.1, cell * .9, seed + 50)
    env = np.minimum(1, t / .62) ** 1.25 * np.where(t > .62, 1 - .55 * ((t - .62) / .38) ** 2, 1)
    H = h * env * (.34 + .80 * big) * (.34 + 1.05 * rg)
    m = sheet(np.stack([X, y + H, Z], 2)).outward((cx, -9999, cz))
    P = m.v[m.i]
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    c = P.mean(1)
    hy = (c[:, 1] - y) / h
    w = vnoise(c[:, 0], c[:, 2] + c[:, 1] * .8, 9, seed + 60)
    st = (np.abs(f[:, 1]) < cut + .16 * (w - .5)) & (vnoise(c[:, 0], c[:, 2], 34, seed + 61) > 1 - bare - .25 * (hy < .5)) & (hy > .06)
    for name, k in ((rock, st), (snow, ~st)):
        if k.any():
            S.add(Mesh(m.v, m.i[k], m.n, m.uv), name, shadow=False)


def clouds(S, seed, rows=((360, 9, 11, 58), (400, 19, 9, 74)), col="#fffaf0", name="wk_cloud"):
    """a ring of clouds round the place. rows = (metres away, degrees above the horizon, how many, metres wide)"""
    S.mat(name, col, rough=1.0)
    r = np.random.default_rng(seed)
    for R, el, n, w in rows:
        for k in range(n):
            a = math.radians((k + r.uniform(-.30, .30)) / n * 360)
            ww = w * r.uniform(.55, 1.25)
            y = R * math.tan(math.radians(el + r.uniform(-3, 4)))
            S.add(_cloud(r, ww, ww * r.uniform(.22, .34)), name, (R * math.sin(a), y, -R * math.cos(a)), (0, -math.degrees(a), 0), shadow=False)


def lump(r, squash=.55, seg=10, rings=6):
    """one rounded mound of snow: a ball of radius r squashed to `squash` of its height"""
    return sphere(r, seg, rings, squash)


# ---------------------------------------------------------------- the snow ground
def ss(t):
    """a soft step from 0 (t below 0) to 1 (t above 1)"""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _cell(i, j, k=0):
    """a steady random number 0..1 for every lattice cell"""
    with np.errstate(over="ignore"):                              # the numbers are meant to wrap round
        n = (np.asarray(i, np.int64) * 73856093) ^ (np.asarray(j, np.int64) * 19349663) ^ (int(k) * 83492791)
        n = (n ^ (n >> 13)) * 1274126177
        n = n ^ (n >> 16)
    return (n & 0xFFFFFF).astype(np.float64) / 16777216.0


def along(x, z, wind=WIND):
    """metres along the wind and across it"""
    return x * wind[0] + z * wind[1], -x * wind[1] + z * wind[0]


def sastrugi(s, t, Ls, Lt, seed, wrap=None, lmin=.55, lmax=1.3, gap=.3):
    """wind-cut ridges (sastrugi), 0..1: every cell of a lattice lying along the wind holds one ridge with a steep nose
    towards the wind, a flat top with sharp shoulders, a steep shadow side and a gentler sunny side, thinning to a tail"""
    out = np.zeros(np.shape(s))
    cj = np.floor(t / Lt).astype(np.int64)
    for dj in (-1, 0, 1):
        j = cj + dj
        jw = j % wrap[1] if wrap else j
        off = _cell(jw, jw * 0 + 7, seed) * Ls                      # every lane is shifted along the wind
        ci = np.floor((s - off) / Ls).astype(np.int64)
        for di in (-1, 0):
            i = ci + di
            iw = i % wrap[0] if wrap else i
            r1, r2, r3, r4, r5 = (_cell(iw, jw, seed + q) for q in (1, 2, 3, 4, 5))
            ds = s - (off + (i + .12 + .5 * r1) * Ls)               # metres behind the nose
            ln = Ls * (lmin + (lmax - lmin) * r3)
            u = ds / ln
            dt = t - (j + .28 + .44 * r2) * Lt - (r4 - .5) * .22 * ds
            wd = Lt * (.30 + .26 * r4) * (.22 + .78 * np.sqrt(np.clip(u / .30, 0, 1))) * (1 - .6 * np.clip(u, 0, 1) ** 1.6)
            q = dt / np.maximum(wd, 1e-3)
            flank = np.where(q < 0, np.clip((1 + q) * 3.6, 0, 1), np.clip((1 - q) * 1.25, 0, 1))
            along_ = ss(u / .055) * np.clip(1 - u, 0, 1) ** .7
            top = 1 - .16 * (.5 + .5 * np.sin(ds * (5.0 + 4 * r5) / Lt + 6.28 * r1)) * ss((u - .1) / .2)   # scoops cut into the top
            amp = np.where(_cell(iw, jw, seed + 6) < gap, 0.0, .35 + .65 * r5)                      # some cells stay empty, so no pattern shows
            out = np.maximum(out, amp * along_ * flank * top * (u > 0))
    return out


def dist(x, z, line):
    """metres from every point to a bent line of (x, z) corners"""
    d = np.full(np.shape(x), 1e9)
    for (ax, az), (bx, bz) in zip(line[:-1], line[1:]):
        ex, ez = bx - ax, bz - az
        t = np.clip(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez + 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * ex, z - az - t * ez))
    return d


def bent(line, n=8):
    """a line of (x, z) corners made smooth: n points for every piece"""
    p = np.array(line, float)
    out = []
    for a, b in zip(p[:-1], p[1:]):
        out += [a + (b - a) * u for u in np.linspace(0, 1, n, endpoint=False)]
    q = np.array(out + [p[-1]])
    for _ in range(3):
        q[1:-1] = (q[:-2] + q[1:-1] * 2 + q[2:]) / 4
    return q


def _flat(x, z, level):
    """metres outside the nearest level patch (a big number when there is none)"""
    d = np.full(np.shape(x), 1e9)
    for q in level:
        if len(q) == 3:
            d = np.minimum(d, np.maximum(np.hypot(x - q[0], z - q[1]) - q[2], 0))
        else:
            d = np.minimum(d, np.hypot(np.maximum(np.maximum(q[0] - x, x - q[1]), 0), np.maximum(np.maximum(q[2] - z, z - q[3]), 0)))
    return d


def dunes(x, z, seed=1, wind=WIND, swell=.55, dune=.5, ridge=.3, level=()):
    """height of open wind-blown snow at x, z (numbers or arrays): a long swell, dunes lying along the wind, two sizes of sharp
    wind-cut ridges, thin eroded layers. swell, dune, ridge = how high each is in metres (0 leaves it out).
    level = places that stay flat (within 2 cm) for people, wheels and things: (x, z, radius) or (x0, x1, z0, z1); the ridges
    grow slowly away from them. For the ground of a place write, at the top level of places.py,
    def height(x, z): return K.dunes(x, z, 3, level=[(0, 0, 6)])   and set S.land = height"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    s, t = along(x, z, wind)
    d = _flat(x, z, level)
    free, open_ = ss(d / 1.5), ss((d - 6) / 40)
    y = swell * open_ * (vnoise(x, z, 46, seed + 11) - .5) + .36 * swell * ss((d - 2) / 22) * free * (vnoise(x, z, 13, seed + 12) - .5)
    if dune:
        y = y + dune * open_ * free * sastrugi(s, t, 21.0, 6.5, seed + 31)
    if ridge:
        a = ridge * (.28 + .72 * ss((d - 1.5) / 16)) * free
        y = y + a * sastrugi(s, t, 5.2, 1.56, seed + 41) + .55 * a * sastrugi(s, t, 2.6, .78, seed + 43)
    k = (vnoise(x, z, 2.3, seed + 51) * .7 + vnoise(x, z, .8, seed + 52) * .3) * 7      # thin layers the wind has eaten into, with crisp little steps
    y = y + (.010 + .085 * free) * ((np.floor(k) + ss((k - np.floor(k) - .70) / .30)) / 7 - .5)
    y = y + (.006 + .012 * free) * (vnoise(x, z, .33, seed + 53) - .5) * 2
    return float(y[0]) if one else y


def lee(x, z, things, wind=WIND):
    """snow piled up in the lee of things and scoured away on their windward side: things = (x, z, radius of the footprint,
    height of the drift). Add it to the height of the ground. The drift begins at the lee edge of the footprint and runs out
    about four radii behind it; under the middle of the thing the ground stays as it was, so the thing still stands right"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    y = np.zeros(np.shape(x))
    for ox, oz, r, h in things:
        ds, dt = along(x - ox, z - oz, wind)
        tail = h * np.exp(-(dt / (.62 * r)) ** 2) * np.clip(1 - (ds - r) / (3.6 * r), 0, 1) ** 1.3 * ss((ds - .55 * r) / (.75 * r))
        y += tail - .05 * np.exp(-(((ds + 1.25 * r) / (.5 * r)) ** 2 + (dt / (1.1 * r)) ** 2))
    return float(y[0]) if one else y


def track(x, z, line, gauge=.5, wide=.1, deep=.016, rim=.006):
    """a track pressed into the snow along a bent line of (x, z) points: two runners or wheels `gauge` metres apart (0 = one
    line), each `wide` wide and `deep` deep, snow pushed up `rim` high beside them. Add it to the height of the ground.
    A sledge: the defaults. A cart: gauge=1.2, wide=.12, deep=.05, rim=.02. A heavy wheel: gauge=3.8, wide=1.0, deep=.25, rim=.15"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    dd, w = np.abs(dist(x, z, line) - gauge / 2), wide / 2
    y = -deep * ss((w - dd) / (w * .6)) + rim * np.exp(-((dd - w * 1.7) / (w * .6)) ** 2)
    return float(y[0]) if one else y


def snowfield(S, f, near, cell=.2, far=300.0, mat="snow", mat_far=None, wind=WIND, grow=1.17):
    """the snow ground of a place as one sheet without gaps: squares of `cell` metres inside near = (x0, x1, z0, z1), where
    people act, growing wider step by step out to `far` metres round it. f(x, z) = the height (dunes, or your own function; it
    must take arrays). `mat` lies inside `near`, `mat_far` (default: the same) outside; the picture lies along the wind.
    About 2 * area of near / (cell * cell) triangles: 40 x 24 m at .2 m are 48,000, and some 20,000 more for the far part."""
    def axis(a, b):
        q = list(np.arange(a, b + cell / 2, cell))
        lo, hi, st = q[0], q[-1], cell
        while hi < b + far:
            st = min(st * grow, far / 8)
            lo, hi = lo - st, hi + st
            q += [lo, hi]
        return np.array(sorted(q))
    xs, zs = axis(near[0], near[1]), axis(near[2], near[3])
    X, Z = np.meshgrid(xs, zs)
    H = np.asarray(f(X, Z), float)
    gz, gx = np.gradient(H, zs, xs)
    N = np.stack([-gx, np.ones_like(gx), -gz], 2)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    idx = np.arange(X.size).reshape(X.shape)
    Q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], 2)
    qx, qz = (X[:-1, :-1] + X[1:, 1:]) / 2, (Z[:-1, :-1] + Z[1:, 1:]) / 2
    inn = (qx > near[0]) & (qx < near[1]) & (qz > near[2]) & (qz < near[3])
    V, N = np.stack([X, H, Z], 2).reshape(-1, 3), N.reshape(-1, 3)
    for q, name in ((Q[inn], mat), (Q[~inn], mat_far or mat)):
        if len(q):
            tri = np.vstack([q[:, [2, 1, 0]], q[:, [3, 2, 0]]])
            used, inv = np.unique(tri, return_inverse=True)
            v = V[used]
            S.add(Mesh(v, inv.reshape(-1, 3), N[used], np.stack(along(v[:, 0], v[:, 2], wind), 1)), name)


def plate(r, n=6, th=.075, rad=.3):
    """a broken slab of wind crust, `rad` metres in radius and `th` thick, with n corners: (its top, the edge where it broke).
    r = a numpy random generator"""
    a = np.sort(r.uniform(0, 2 * np.pi, n))
    p = np.stack([np.cos(a) * rad * r.uniform(.6, 1.2, n), np.sin(a) * rad * r.uniform(.6, 1.2, n)], 1)
    top = np.c_[p[:, 0], np.full(n, th), p[:, 1]]
    bot = np.c_[p[:, 0] * .92, np.zeros(n), p[:, 1] * .92]
    T_ = Mesh(np.vstack([[[0, th, 0]], top]), [[0, 1 + (k + 1) % n, 1 + k] for k in range(n)])
    side = Mesh(np.vstack([top, bot]), [[k, (k + 1) % n, n + k] for k in range(n)] + [[(k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)])
    return T_.outward((0, -1, 0)), side.outward((0, th / 2, 0))


def slabs(S, spots, seed=1, f=None, top="snow", cut="snow_cut"):
    """broken slabs of wind crust lying in small heaps, tilted: spots = (x, z, how many, size in m). f(x, z) = the height of
    the ground there (flat at 0 without it). They fill an empty foreground; keep them off the places where people stand"""
    r, T_, C_ = np.random.default_rng(seed), [], []
    for cx, cz, n, big in spots:
        for i in range(n):
            a, d = r.uniform(0, 6.28), big * 1.9 * r.uniform(.1, 1) ** .7
            t_, s_ = plate(r, int(r.integers(4, 7)), r.uniform(.06, .12), big * r.uniform(.35, 1.0))
            xx, zz = cx + math.cos(a) * d, cz + math.sin(a) * d * .7
            at, rot = (xx, (float(f(xx, zz)) if f else 0.0) - .02 + .05 * (i % 3), zz), (r.uniform(-32, 32), r.uniform(0, 360), r.uniform(-32, 32))
            T_.append(t_.move(at, rot))
            C_.append(s_.move(at, rot))
    if T_:
        S.add(_join(T_), top)
        S.add(_join(C_), cut)


# ---------------------------------------------------------------- painted surfaces
def _streak(n, seed, k=10, cells=40):
    g = T.noise(n, cells, seed, 3, w=max(8, n // k))
    return cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC)


def tex_dural(n=1024, ridges=16, seed=5, seams=2):
    """ribbed aircraft metal: ridges run up the picture, a lapped joint with rivets every half tile"""
    x = np.arange(n)
    w = (.5 + .5 * np.cos(2 * np.pi * ridges * x / n)) ** 1.25
    g = np.repeat((172 + 66 * w)[None, :], n, 0).astype(np.float32)
    g *= .90 + .16 * T.noise(n, 5, seed, 4) + .05 * _streak(n, seed + 3).T
    im = np.dstack([g * .965, g * .99, g * 1.04])
    r = np.random.default_rng(seed)
    for k in range(seams):
        y = int(k * n / seams) + 6
        cv2.line(im, (0, y), (n, y), (70, 76, 90), 7)
        cv2.line(im, (0, y + 7), (n, y + 7), (250, 252, 255), 3)
        for j in range(ridges):
            c = (int((j + .0) * n / ridges), y + 22)
            cv2.circle(im, (c[0], c[1] + 3), 7, (78, 84, 98), -1, cv2.LINE_AA)
            cv2.circle(im, c, 5, (252, 253, 255), -1, cv2.LINE_AA)
    for _ in range(26):                                           # faint oil and weather streaks running down
        p = r.integers(0, n, 2)
        cv2.line(im, (int(p[0]), int(p[1])), (int(p[0] + r.integers(-6, 6)), int(p[1] + r.integers(40, 200))), (120, 124, 132), int(r.integers(2, 5)), cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .8))


def tex_plate(n=1024, seed=6, base="#c9d1dc"):
    """smooth sheet metal for cowls: panel joints, rivet rows, a few scratches"""
    b = T.rgb(base)
    im = np.ones((n, n, 3), np.float32) * b * (.90 + .16 * T.noise(n, 4, seed, 4))[..., None]
    dk, lt = tuple(float(v) * .45 for v in b), tuple(min(255., float(v) * 1.2 + 20) for v in b)
    for k in range(2):
        y = k * n // 2 + 8
        cv2.line(im, (0, y), (n, y), dk, 6)
        cv2.line(im, (0, y + 6), (n, y + 6), lt, 2)
        x = k * n // 2 + n // 4
        cv2.line(im, (x, 0), (x, n), dk, 5)
        cv2.line(im, (x + 5, 0), (x + 5, n), lt, 2)
        for q in range(0, n, 48):
            for c in ((q + 20, y + 26), (x + 26, q + 20)):
                cv2.circle(im, (c[0], c[1] + 2), 6, dk, -1, cv2.LINE_AA)
                cv2.circle(im, c, 4, lt, -1, cv2.LINE_AA)
    r = np.random.default_rng(seed)
    for _ in range(40):
        p, a, L = r.uniform(0, n, 2), r.uniform(0, 6.28), r.uniform(20, 120)
        cv2.line(im, (int(p[0]), int(p[1])), (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), lt, 1, cv2.LINE_AA)
    return T.done(im)


def tex_lam(n=1024, bands=6, seed=11, tones=("#d9a868", "#c48f52", "#e2b87a", "#b9824a", "#d2a062", "#c89858"), glue="#5a3418", grain=.20):
    """glued boards seen on a carved face: bands of oak running along the picture, a dark glue line between each"""
    r = np.random.default_rng(seed)
    im = np.zeros((n, n, 3), np.float32)
    h = n // bands
    st = _streak(n, seed, 14, 60)
    fine = _streak(n, seed + 5, 40, 160)
    wob = (np.sin(np.arange(n) / n * 2 * np.pi * 2 + r.uniform(0, 6)) * 5 + np.sin(np.arange(n) / n * 2 * np.pi * 5 + 1) * 2).astype(int)
    for k in range(bands):
        c = T.rgb(tones[k % len(tones)]) * r.uniform(.95, 1.05)
        im[k * h:(k + 1) * h if k < bands - 1 else n] = c
    im *= (1 - grain + grain * 2 * (st * .65 + fine * .35))[..., None]
    for k in range(bands):                                        # the glue line wanders a little, as a hand-planed joint does
        for xx in range(n):
            y = (k * h + wob[xx]) % n
            im[y - 2:y + 2, xx] = T.rgb(glue)
            im[(y + 2) % n:(y + 4) % n, xx] *= 1.10
    for _ in range(int(bands * 3)):                               # small dark rays and knots
        p = r.integers(0, n, 2)
        cv2.ellipse(im, (int(p[0]), int(p[1])), (int(r.integers(14, 40)), 2), 0, 0, 360, tuple(float(v) for v in T.rgb(glue) * 1.5), -1, cv2.LINE_AA)
    return T.done(im)


def tex_board(n=1024, seed=13, base="#cfa060", dark="#8a5a2c"):
    """one sawn oak board: long grain, saw marks across, a knot or two"""
    r = np.random.default_rng(seed)
    st = _streak(n, seed, 16, 50) * .6 + _streak(n, seed + 2, 48, 180) * .4
    im = T.paint(base, dark, "#ecc88c", np.clip(st * 1.1 - .05, 0, 1))
    for k in range(0, n, 37):
        cv2.line(im, (k + int(r.integers(-4, 4)), 0), (k + int(r.integers(-10, 10)), n), tuple(float(v) for v in T.rgb(dark) * 1.25), 1, cv2.LINE_AA)
    for _ in range(3):
        p = r.integers(60, n - 60, 2)
        for q in range(5, 0, -1):
            cv2.ellipse(im, (int(p[0]), int(p[1])), (q * 9, q * 4), 0, 0, 360, tuple(float(v) for v in T.rgb(dark) * (1.3 - q * .12)), 2, cv2.LINE_AA)
    return T.done(im)


def tex_snow(n=2048, seed=71, prints=0, tracks=0, clods=0):
    """lying snow: soft blue hollows, wind ripples and sparkles; prints = pairs of boot prints, tracks = long ski lines"""
    r = np.random.default_rng(seed)
    bs = 71
    f = T.noise(n, 3, bs, 4) * .55 + T.noise(n, 11, bs + 1, 3) * .30 + T.noise(n, 40, bs + 2, 2) * .15
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rip = .5 + .5 * np.sin((yy * 1.0 + 38 * np.sin(xx / n * 2 * np.pi * 3) + 90 * T.noise(n, 5, bs + 4, 2)) / n * 2 * np.pi * 34)
    f = np.clip(f * .82 + rip * .10 + .06, 0, 1)
    im = T.paint("#f4f7fd", "#d3def2", "#ffffff", f).astype(np.float32)
    hole, rim = (174, 190, 226), (255, 255, 255)
    for _ in range(tracks):
        y = int(r.integers(0, n))
        for o in (0, 46):
            pts = np.array([[x, (y + o + 22 * math.sin(x / n * 2 * math.pi)) % n] for x in range(0, n + 1, 16)], np.int32)
            cv2.polylines(im, [pts], False, (176, 192, 228), 15, cv2.LINE_AA)
            cv2.polylines(im, [pts + [0, 9]], False, rim, 3, cv2.LINE_AA)
    for _ in range(prints):
        p, a = r.uniform(.1 * n, .9 * n, 2), r.uniform(0, 6.28)
        for k in range(int(r.integers(5, 12))):
            a += r.normal(0, .10)
            p = p + [math.cos(a) * 176, math.sin(a) * 176]
            sd = 1 if k % 2 else -1
            c = (p[0] + math.cos(a + 1.57) * 30 * sd, p[1] + math.sin(a + 1.57) * 30 * sd)
            if not (70 < c[0] < n - 70 and 70 < c[1] < n - 70):
                break
            c = (int(c[0]), int(c[1]))
            d_ = math.degrees(a + sd * .12)
            cv2.ellipse(im, (c[0] + 3, c[1] + 5), (40, 18), d_, 0, 360, rim, -1, cv2.LINE_AA)      # the pushed-up edge catches light
            cv2.ellipse(im, c, (35, 14), d_, 0, 360, hole, -1, cv2.LINE_AA)
            cv2.ellipse(im, (int(c[0] - math.cos(a) * 22), int(c[1] - math.sin(a) * 22)), (13, 12), d_, 0, 360, (150, 170, 214), -1, cv2.LINE_AA)
            cv2.ellipse(im, (int(c[0] + math.cos(a) * 14), int(c[1] + math.sin(a) * 14)), (17, 10), d_, 0, 360, (162, 180, 220), -1, cv2.LINE_AA)
            for _j in range(3):                                   # crumbs kicked forward
                q = (int(c[0] + math.cos(a) * r.uniform(50, 80) + r.normal(0, 12)), int(c[1] + math.sin(a) * r.uniform(50, 80) + r.normal(0, 12)))
                cv2.circle(im, (q[0] + 2, q[1] + 3), 6, (182, 198, 232), -1, cv2.LINE_AA)
                cv2.circle(im, q, 5, rim, -1, cv2.LINE_AA)
    for _ in range(clods):
        c = tuple(int(q) for q in r.integers(8, n - 8, 2))
        s = int(r.integers(3, 9))
        cv2.circle(im, (c[0] + 2, c[1] + 3), s, (176, 192, 228), -1, cv2.LINE_AA)
        cv2.circle(im, c, s, rim, -1, cv2.LINE_AA)
    im = cv2.GaussianBlur(im, (0, 0), 1.6)
    for _ in range(5200):                                         # sparkles
        c = tuple(int(q) for q in r.integers(2, n - 2, 2))
        cv2.circle(im, c, int(r.integers(1, 3)), (255, 255, 255), -1)
    return T.done(im)


def tex_ice(n=2048, seed=75):
    """river ice swept by wind: milky blue, white cracks, drifts of snow lying on it"""
    r = np.random.default_rng(seed)
    f = T.noise(n, 4, seed, 4)
    im = T.paint("#9fcbe6", "#5f9fd0", "#d8eef8", f).astype(np.float32)
    for _ in range(46):
        p = r.uniform(0, n, 2)
        a = r.uniform(0, 6.28)
        pts = [p.copy()]
        for _ in range(int(r.integers(6, 16))):
            a += r.normal(0, .45)
            p = p + [math.cos(a) * 60, math.sin(a) * 60]
            pts.append(p.copy())
        cv2.polylines(im, [np.array(pts, np.int32)], False, (236, 247, 255), int(r.integers(1, 4)), cv2.LINE_AA)
    s = np.clip((T.noise(n, 6, seed + 3, 4) - .52) * 7, 0, 1)[..., None]
    im = im * (1 - s) + np.array([244, 248, 255], np.float32) * s
    return T.done(im)


def tex_log(n=1024, rows=6, seed=21, base="#8a5c36"):
    """peeled logs lying on each other: each one round, darker in the joint, with long cracks"""
    r = np.random.default_rng(seed)
    h = n // rows
    y = (np.arange(n) % h) / h
    rnd = np.sin(y * np.pi) ** .55
    st = _streak(n, seed, 18, 50)
    im = np.ones((n, n, 3), np.float32) * T.rgb(base)
    im *= (.42 + .70 * rnd)[:, None, None] * (.82 + .36 * st)[..., None]
    for k in range(rows):
        im[k * h:(k + 1) * h] *= r.uniform(.88, 1.10)
        for _ in range(5):
            x, yy = int(r.integers(0, n)), k * h + int(r.integers(h // 4, 3 * h // 4))
            cv2.line(im, (x, yy), (x + int(r.integers(60, 240)), yy + int(r.integers(-5, 5))), (46, 28, 16), 2, cv2.LINE_AA)
    return T.done(im)


def tex_bark(n=512, seed=23):
    """dark furrowed bark, the furrows running up the picture"""
    st = _streak(n, seed, 12, 30).T
    return T.done(T.paint("#5a4030", "#2c1f18", "#8a6a50", np.clip(st * 1.2 - .1, 0, 1)))


def tex_fur(n=512, seed=31, base="#7a5232"):
    """short rough fur in the colour `base`"""
    f = T.noise(n, 60, seed, 2) * .6 + _streak(n, seed, 6, 90).T * .4
    return T.done(T.paint(base, "#3a2416", "#b98a58", np.clip(f, 0, 1)))


def tex_knit(n=512, a="#c8352b", seed=33):
    """knitted wool in the colour `a`: rows of slanted stitches"""
    im = np.ones((n, n, 3), np.float32) * T.rgb(a)
    for y in range(0, n, 16):
        for x in range(0, n, 12):
            cv2.line(im, (x, y), (x + 6, y + 12), tuple(float(v) for v in T.rgb(a) * .72), 3, cv2.LINE_AA)
            cv2.line(im, (x + 6, y + 12), (x + 12, y), tuple(float(v) for v in np.minimum(T.rgb(a) * 1.18, 255)), 2, cv2.LINE_AA)
    return T.done(im)


def tex_grille(n=512, seed=35):
    """radiator core: fine brass honeycomb behind a frame"""
    im = np.ones((n, n, 3), np.float32) * (58, 44, 30)
    for y in range(0, n, 14):
        for x in range(0, n, 14):
            cv2.circle(im, (x + (7 if (y // 14) % 2 else 0), y), 4, (24, 18, 16), -1, cv2.LINE_AA)
    for y in range(0, n, 14):
        cv2.line(im, (0, y + 7), (n, y + 7), (190, 150, 80), 1, cv2.LINE_AA)
    return T.done(im)


# ---------------------------------------------------------------- materials
SNOW_C = "#d3d1ce"                                               # lying snow: not white, so the sun has room to light it


def mats(S):
    """the materials of the snow kit (the list is at the top of this file); the pictures are painted once and kept"""
    g = lambda name, fn, *a, **k: T.get(S.texdir, "sk_" + name, fn, *a, **k)
    S.mat("snow", SNOW_C, g("snow", tex_snow), 8.0, .62, bump=.9)
    S.mat("snow_trod", SNOW_C, g("trod", tex_snow, 2048, 72, 11, 0, 90), 8.0, .62, bump=.9)
    S.mat("snow_track", SNOW_C, g("track", tex_snow, 2048, 73, 3, 0, 50), 8.0, .62, bump=.9)
    S.mat("snow_soft", "#dcdad6", rough=.7)                       # lumps, caps on roofs and trees
    S.mat("snow_drift", "#c6c7cc", rough=.72)                    # mounds and clods on the ground: the same grey-white the lying snow shows
    S.mat("snow_ice", "#f2f5fb", rough=.8)                        # snow lying on the river ice: cold white, so warm sun does not turn it to sand
    S.mat("snow_far", "#d6d6d8", rough=.9)
    S.mat("snow_blue", "#cfdcf4", rough=.9)
    S.mat("snow_cut", "#a9cbea", rough=.35, emit=.10)             # snow broken open: the blue inside of a slab, a pit or a crack
    S.mat("ice", "#c9def2", g("ice", tex_ice), 14.0, .16, bump=.35)
    S.mat("icicle", "#d8ecfb", rough=.12, emit=.22, alpha=.86)
    S.mat("dural", "#e6ebf2", g("dural", tex_dural), 1.9, .34, metal=.55, bump=.95)
    S.mat("dural_blue", "#3f6fc0", g("dural", tex_dural), 1.9, .36, metal=.3, bump=.95)
    S.mat("dural_red", "#d2492f", g("dural", tex_dural), 1.9, .36, metal=.3, bump=.95)
    S.mat("dural_w", "#e6ebf2", g("duralw", tex_dural, 1024, 8, 5, 2), 2.0, .38, metal=.5, bump=.5)        # wings: wider ribs, they are seen at a flat angle
    S.mat("dural_w_blue", "#3f6fc0", g("duralw", tex_dural, 1024, 8, 5, 2), 2.0, .40, metal=.3, bump=.5)
    S.mat("dural_w_red", "#d2492f", g("duralw", tex_dural, 1024, 8, 5, 2), 2.0, .40, metal=.3, bump=.5)
    S.mat("pine_s", "#d3ad74", rough=.75)                                                                  # small sawn timber: plain, no board lines
    S.mat("plate", "#ffffff", g("plate", tex_plate), 1.1, .30, metal=.55, bump=.7)
    S.mat("plate_blue", "#3f6fc0", g("plate", tex_plate, 1024, 6, "#dfe4ea"), 1.1, .30, metal=.3, bump=.7)
    S.mat("plate_red", "#d2492f", g("plate", tex_plate, 1024, 6, "#dfe4ea"), 1.1, .30, metal=.3, bump=.7)
    S.mat("steel", "#5a6270", rough=.32, metal=.6)
    S.mat("steel_lt", "#aab3c2", rough=.25, metal=.7)
    S.mat("iron", "#2e3038", rough=.5, metal=.4)
    S.mat("soot", "#1d1b22", rough=.9)
    S.mat("brass_p", "#e0aa44", rough=.26, metal=.6)
    S.mat("copper", "#c8703a", rough=.3, metal=.6)
    S.mat("tyre_p", "#2b2832", rough=.8)
    S.mat("leather_p", "#6b4226", rough=.55)
    S.mat("leather_dk", "#3c2618", rough=.6)
    S.mat("glass_p", "#8fc4e8", rough=.08, metal=.2, emit=.15, alpha=.62)
    S.mat("pit", "#1c1a24", rough=.95)
    S.mat("oak_lam", "#ffffff", g("lam", tex_lam), 1.0, .46, bump=.35)
    S.mat("oak_board", "#ffffff", g("board", tex_board), 1.6, .62, bump=.45)
    S.mat("oak_end", "#b98a52", rough=.8)
    S.mat("mahog", "#ffffff", g("mahog", tex_lam, 1024, 7, 12, ("#7a3f22", "#8a4a28", "#6e381e", "#84452a"), "#2e1408", .16), 1.0, .22, bump=.25)
    S.mat("ski_wood", "#ffffff", g("ski", tex_board, 1024, 14, "#b98448", "#6a4020"), 1.4, .5, bump=.45)
    S.mat("pine_w", "#ffffff", g("pinew", tex_board, 1024, 15, "#d8b47c", "#9a7040"), 1.8, .7, bump=.5)
    S.mat("log", "#ffffff", g("log", tex_log), 2.1, .85, bump=.8)
    S.mat("log_end", "#c49a64", rough=.85)
    S.mat("bark_p", "#ffffff", g("bark", tex_bark), 1.2, .95, bump=.7)
    S.mat("fir", "#2f6a4a", rough=.9)
    S.mat("fir_dk", "#214f3c", rough=.95)
    S.mat("fir_far", "#4a7a72", rough=1)
    S.mat("birch_p", "#efece2", rough=.8)
    S.mat("twig_p", "#6a4a36", rough=.95)
    S.mat("reed", "#c9a868", rough=.9)
    S.mat("fur_m", "#ffffff", g("fur", tex_fur), .5, .95, bump=.8)
    S.mat("hide", "#b08a5a", rough=.9)
    S.mat("antler", "#e4d4b0", rough=.6)
    S.mat("glue", "#c98a2e", rough=.18, emit=.18)
    S.mat("glue_dk", "#8a5418", rough=.25)
    S.mat("canvas", "#c9b68a", rough=.95)
    S.mat("rope_p", "#c9a36a", rough=.9)
    S.mat("red_p", "#c8352b", rough=.55)
    S.mat("blue_p", "#2f55a0", rough=.5)
    S.mat("cream_p", "#f4ecd8", rough=.6)
    S.mat("black_p", "#1f1d26", rough=.5)
    S.mat("pencil", "#3a3440", kind="flat")
    S.mat("ember", "#ffb03a", kind="flat", emit=1.8)
    S.mat("warm_win", "#ffd98a", kind="flat", emit=1.5)
    S.mat("stone_p", "#8d8a94", rough=.9)
    S.mat("water_d", "#1d476c", rough=.12, metal=.2)


# ---------------------------------------------------------------- nature
def fir(S, at, h=7.0, seed=1, snow=True, tiers=None, mat="fir", node=None):
    """spruce with drooping tiers, each carrying a cap of snow"""
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    tiers = tiers or max(4, int(h * .9))
    S.add(tube([(0, 0, 0), (r.normal(0, .02) * h, h * .5, r.normal(0, .02) * h), (0, h * .96, 0)], [h * .030, h * .02, h * .006], 7), "bark_p", at, node=node)
    G, W = [], []
    for k in range(tiers):
        u = k / (tiers - 1)
        y = h * (.14 + .80 * u ** .92)
        R = h * (.235 * (1 - u) ** .9 + .022) * r.uniform(.9, 1.1)
        th = h * .26 * (1 - .55 * u)
        seg = 11
        a = np.linspace(0, 2 * np.pi, seg + 1)
        wob = 1 + .16 * np.sin(a * 3 + r.uniform(0, 6)) + .08 * np.sin(a * 5 + r.uniform(0, 6))
        wob[-1] = wob[0]
        rings = []
        for rr, yy in ((R, -th * .10), (R * .72, th * .16), (R * .36, th * .52), (.012, th)):
            rings.append(np.stack([np.cos(a) * rr * wob, np.full(seg + 1, yy) - (.10 * th * (rr / R) * np.abs(np.sin(a * 5.5))), np.sin(a) * rr * wob], 1))
        yaw = r.uniform(0, 360)
        G.append(sheet(np.array(rings), flip=True).move((0, y, 0), (r.normal(0, 3), yaw, r.normal(0, 3))))
        if snow:
            rs = []
            for rr, yy in ((R * .80, th * .13), (R * .60, th * .30), (R * .33, th * .58), (.01, th * 1.04)):
                rs.append(np.stack([np.cos(a) * rr * wob * r.uniform(.94, 1.0), np.full(seg + 1, yy + th * .05), np.sin(a) * rr * wob], 1))
            W.append(sheet(np.array(rs), flip=True).move((0, y, 0), (r.normal(0, 3), yaw, r.normal(0, 3))))
    S.add(_join(G), mat, at, node=node)
    if W:
        S.add(_join(W), "snow_soft", at, node=node)


def _join(ms):
    """many meshes as one"""
    m = ms[0]
    for q in ms[1:]:
        m = m + q
    return m


join = _join


def fir_far(S, pts, seed=1, h=(6, 11), mat="fir_far", snow="snow_far"):
    """a belt of far spruces: two cones each, cheap enough for thousands"""
    r = np.random.default_rng(seed)
    cone = lathe([(1, .0), (.62, .30), (.80, .30), (.42, .58), (.56, .58), (.012, 1)], 7)
    cap = lathe([(.74, .345), (.44, .575), (.44, .58), (.50, .625), (.30, .76), (.012, 1.02)], 7) + lathe([(.93, .05), (.66, .285), (.60, .285)], 7)
    sp = [(p, (0, r.uniform(0, 360), 0), (lambda q: (q * r.uniform(.22, .30), q, q * r.uniform(.22, .30)))(r.uniform(*h))) for p in pts]
    S.add(many(cone, sp), mat, shadow=False)
    S.add(many(cap, sp), snow, shadow=False)


def birch(S, at, h=6.0, seed=1):
    """bare winter birch: white stem, dark twigs"""
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    top = np.array([r.normal(0, .25), h, r.normal(0, .25)])
    bend = np.array([r.normal(0, .10), 0, r.normal(0, .10)]) * h * .25
    us = np.linspace(0, 1, 9)
    S.add(tube([top * u + bend * math.sin(u * math.pi) for u in us], [h * (.024 - .020 * u) for u in us], 8), "birch_p", at)
    P = []
    for k in range(int(h * 3)):
        u = r.uniform(.35, .98)
        b = top * u + bend * math.sin(u * math.pi)
        a, L = r.uniform(0, 6.28), h * r.uniform(.10, .26) * (1.15 - u)
        e = b + [math.cos(a) * L, L * r.uniform(.5, 1.0), math.sin(a) * L]
        P.append((b, e))
    S.add(_join([tube([b, (b + e) / 2 + [0, .04, 0], e], [.018, .010, .004], 4, caps=False) for b, e in P]), "twig_p", at)
    S.add(many(box(.05, .014, .02, .004), [(top * u + bend * math.sin(u * math.pi) + [0, 0, h * (.024 - .020 * u) * .96], (0, r.uniform(-30, 30), 0), 1.0) for u in r.uniform(.05, .75, 9)]), "twig_p", at, shadow=False)


def drift_lumps(S, pts, seed=1, r0=(.12, .5), mat="snow_soft"):
    """soft mounds of snow lying on the ground"""
    r = np.random.default_rng(seed)
    S.add(many(lump(1, .42, 12, 7), [(np.array(p, float) - [0, .02, 0], (0, r.uniform(0, 360), 0), (lambda q: (q * r.uniform(.8, 1.5), q * r.uniform(.7, 1.1), q * r.uniform(.8, 1.3)))(r.uniform(*r0))) for p in pts]), mat)


def reeds(S, pts, seed=1, h=.5):
    """dry grass and twigs poking through the snow"""
    r = np.random.default_rng(seed)
    T_ = []
    for p in pts:
        p = np.array(p, float)
        for _ in range(int(r.integers(5, 11))):
            a, L = r.uniform(0, 6.28), h * r.uniform(.5, 1.2)
            e = p + [math.cos(a) * L * .45, L, math.sin(a) * L * .45]
            T_.append(tube([p, (p + e) / 2 + [math.cos(a) * .03, .02, math.sin(a) * .03], e], [.010, .007, .002], 3, caps=False))
    if T_:
        S.add(_join(T_[::2]), "reed", shadow=False)
        S.add(_join(T_[1::2]), "twig_p", shadow=False)
