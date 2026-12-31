"""Water and rock: open sea, rivers and brooks, lakes, a waterfall, a beach, boulders, cliffs, an arch, a sea stack, a fountain, ice on the water.

Units are metres, y is up. H is a height function f(x, z) -> y that works on numpy arrays (None = flat ground at 0). A path is a list of (x, z) points.
Water is built in layers that never touch: the bed, a plain dark sheet a few cm under the surface (it hides what stands in the water), the painted surface
whose picture fades out towards the bank, then foam on top. Every material and picture starts with aq_.
"""
import math

import cv2
import numpy as np

import groundwork as G
import tex as T
from kit import Mesh, box, cyl, lathe, many, sheet, sphere, trs, tube

TONES = {                                                         # deep, middle, light, foam, colour of shallow water
    "blue": ("#0a4a80", "#1a7fb4", "#5cc6dc", "#f6fffd", "#6fd3cf"),
    "turquoise": ("#0b6a8e", "#1aa6b8", "#8be6dc", "#fbfffc", "#9deedd"),
    "slate": ("#22384a", "#48697c", "#93b2ba", "#eef4f4", "#88a29c"),
    "night": ("#0a1a3a", "#1a3866", "#4c74a6", "#c3d6f0", "#33588a"),
    "green": ("#1d4f4a", "#3f8a78", "#9fd0ac", "#f7fff6", "#9cc5a0"),
    "brown": ("#4a3a24", "#80673e", "#c0a56c", "#fbf5e6", "#b39a64"),
}


_KEEP = {}                                                        # finished shapes and nets, by their settings


# ---------------------------------------------------------------- helpers
def _ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _wrap(q, x, y):
    """picture q read at the pixel places x, y, running on over its edges"""
    n, w = q.shape[:2]
    return cv2.remap(np.pad(q, ((0, 1), (0, 1)), mode="wrap"), (x % w).astype(np.float32), (y % n).astype(np.float32), cv2.INTER_LINEAR)


def _swell(n, seed, lo, hi, p=1.6, turn=0.0, tight=1.0, chop=1.0, w=None):
    """a tile of water: thousands of small waves (lo..hi of them across the tile) that run mostly along `turn` (radians) and are drawn together
    at their crests by chop. Returns heights (spread about 1) and how torn the crests are (0 calm .. 1 breaking)"""
    w = w or n
    r = np.random.default_rng(seed)
    kx, ky = np.meshgrid(np.fft.fftfreq(w) * n, np.fft.fftfreq(n) * n)          # waves per n pixels
    k = np.hypot(kx, ky)
    k[0, 0] = 1
    a = np.where((k >= lo) & (k <= hi), k ** -p, 0) * np.exp(-(k / hi * 1.4) ** 2)
    a = a * (.06 + np.abs(np.cos(np.arctan2(ky, kx) - turn)) ** (2 * tight))
    F = a * (r.normal(size=k.shape) + 1j * r.normal(size=k.shape))
    f = lambda q: np.fft.ifft2(q).real
    h = f(F)
    F, h = F / h.std(), h / h.std()
    c = chop * n / (2 * math.pi) / 7.0
    dx, dy = f(1j * kx / k * F), f(1j * ky / k * F)
    g = 2 * math.pi / n
    jx, jy, jc = f(-kx * kx / k * F) * g, f(-ky * ky / k * F) * g, f(-kx * ky / k * F) * g
    s = c / max(1e-9, np.sqrt((jx ** 2 + jy ** 2).mean())) * .013
    J = (1 + s * jx) * (1 + s * jy) - (s * jc) ** 2
    yy, xx = np.mgrid[0:n, 0:w].astype(np.float32)
    X, Y = xx, yy
    dx, dy = (dx * s).astype(np.float32), (dy * s).astype(np.float32)
    for _ in range(5):
        X, Y = xx - _wrap(dx, X, Y), yy - _wrap(dy, X, Y)
    return _wrap(h.astype(np.float32), X, Y), np.clip(.9 - _wrap(J.astype(np.float32), X, Y), 0, 1)


def _nmap(h, k):
    """relief picture of heights h; k = how steep it is on average (.2 calm, .5 rough)"""
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    k = k / max(1e-9, float(np.sqrt((dx ** 2 + dy ** 2).mean())))
    dx, dy = np.clip(dx * k, -1.6, 1.6), np.clip(dy * k, -1.6, 1.6)
    N = np.dstack([-dx, dy, np.ones_like(h)])
    return T.done((N / np.linalg.norm(N, axis=2, keepdims=True) * .5 + .5) * 255)


def _grey(q):
    return T.done(np.repeat(np.clip(q, 0, 1)[..., None] * 255, 3, 2))


def _over(x, col, a):
    """paints a colour over picture x where a is 1"""
    return x + (T.rgb(col) - x) * np.clip(a, 0, 1)[..., None]


def _cells(n, k, seed, warp=.10, w=None, a=None):
    """net of bubbles: distance to the nearest border between k x k cells (a = another number of them across), 0 on the border, about 1 in the middle of a cell; wraps round"""
    key = ("cells", n, k, seed, warp, w, a)
    if key in _KEEP:
        return _KEEP[key]
    w = w or n
    f = 2 if n >= 1024 and k < 60 else 1
    N, W = n // f, w // f
    r = np.random.default_rng(seed)
    a = a or max(3, int(round(k * W / N)))
    px, py = r.uniform(.12, .88, (k, a)).astype(np.float32), r.uniform(.12, .88, (k, a)).astype(np.float32)
    y, x = np.mgrid[0:N, 0:W].astype(np.float32)
    x = (x + .5) / W * a + (T.noise(N, 7, seed + 1, 3, W) - .5) * warp * a
    y = (y + .5) / N * k + (T.noise(N, 7, seed + 2, 3, W) - .5) * warp * k
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i, y - j
    d1, d2 = np.full((N, W), 9e9, np.float32), np.full((N, W), 9e9, np.float32)
    for q in (-1, 0, 1):
        for p in (-1, 0, 1):
            jj, ii = (j + q) % k, (i + p) % a
            d = (p + px[jj, ii] - fx) ** 2 + (q + py[jj, ii] - fy) ** 2
            d2 = np.minimum(d2, np.maximum(d1, d))
            d1 = np.minimum(d1, d)
    e = np.sqrt(d2) - np.sqrt(d1)
    if f > 1:                                                     # painted at half size and drawn up, the edges stay seamless
        e = cv2.resize(np.pad(e, 2, mode="wrap"), None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)[2 * f:-2 * f, 2 * f:-2 * f]
    if len(_KEEP) < 400:
        _KEEP[key] = e
    return e


# ---------------------------------------------------------------- painted water
def tex_sea(part="c", deep="#0a4a80", mid="#1a7fb4", light="#5cc6dc", foam="#f6fffd", n=2048, seed=7, froth=1.0):
    """open water: real wave shapes with dark troughs, light shining through the crests, thin bright rims and flecks of foam. part: c colour, n relief, g gloss"""
    m = n if part == "c" else n // 2
    big, tb = _swell(m, seed, 3, 24, 1.5, .5, 1.0, 1.0)
    fine, tf = _swell(m, seed + 1, 16, 150, 1.5, .8, .6, 1.0)
    h = big + .30 * fine
    if part == "n":
        return _nmap(big + .16 * fine, .30)
    white = np.clip((tb * 1.3 + tf * .5 - .62 + .5 * (T.noise(m, 5, seed + 4, 3) - .5)) * 3.2, 0, 1) * froth
    if part == "g":
        return _grey(.55 + .45 * white)
    t = np.clip(.40 + .20 * h + .10 * (T.noise(m, 4, seed + 5, 3) - .5), 0, 1)
    x = T.paint(mid, deep, light, t).astype(np.float32)
    rim = np.clip((tf - .25) * 2.0, 0, 1) * np.clip(big * .5 + .45, 0, 1)
    x = _over(x, light, rim * .60)
    lace = np.clip(1.25 - _cells(m, 42, seed + 9) / .30, 0, 1)
    return T.done(_over(x, foam, white * (.35 + .65 * lace) * .80))


def tex_foamfade(n=1024, seed=17, foam="#f6fffd"):
    """foam torn into lace, RGBA: nothing at the foot of the picture, solid white at its top"""
    v = 1 - np.linspace(0, 1, n)[:, None]
    e = np.minimum(_cells(n, 12, seed, .16), _cells(n, 27, seed + 3, .12) * .75 + .10)
    d = np.clip(v * 1.16 - .10 + .42 * (T.noise(n, 5, seed + 5, 4) - .5) * np.clip(1.4 - v, 0, 1) * np.clip(v * 4, 0, 1), 0, 1.1)
    a = np.clip((d ** 1.5 * 1.25 - e) / .10 + .5, 0, 1) * _ss(v / .22)
    x = T.rgb(foam) * (.90 + .10 * np.clip(e * 1.4, 0, 1))[..., None]
    return np.dstack([T.done(x), T.done(a * 255)])


def tex_tint(deep="#0a4a80", light="#5cc6dc", n=256):
    """RGBA band read by the height of a wave: dark in the trough, clear in the middle, light in the crest"""
    v = 1 - np.linspace(0, 1, n)[:, None] * np.ones((1, 16))
    a = np.where(v < .5, .62 * _ss((.46 - v) / .40), .52 * _ss((v - .54) / .40))
    x = np.where((v < .5)[..., None], T.rgb(deep) * .62, T.rgb(light))
    return np.dstack([T.done(x), T.done(a * 255)])


# ---------------------------------------------------------------- materials
def _three(S, name, color, fn, args, uv, rough, bump, **k):
    """a surface with its own relief and gloss pictures"""
    g = lambda q: T.get(S.texdir, f"{name}_{q}", fn, q, *args)
    S.mat(name, color, g("c"), uv, rough, **k)
    S.mats[name].update(nrm=g("n"), gls=g("g"), bump=bump)


def _sea_mats(S, tone, wind):
    """the open water of one tone: surface, tint by height, foam"""
    d, m, l, f, _ = TONES[tone]
    if "aq_sea_" + tone not in S.mats:
        _three(S, "aq_sea_" + tone, "#ffffff", tex_sea, (d, m, l, f), 13.0, .17, 1.5, flow=(.006, .010), wind=wind)
        S.mat("aq_tint_" + tone, "#ffffff", T.get(S.texdir, "aq_tint_" + tone, tex_tint, d, l), 1.0, .5, alpha=.99, wind=wind)
        S.mat("aq_crest_" + tone, "#ffffff", T.get(S.texdir, "aq_crest_" + tone, tex_foamfade, 1024, 17, f), 1.0, .75, alpha=.99, emit=.10, wind=wind)
    return "aq_sea_" + tone, "aq_tint_" + tone, "aq_crest_" + tone


# ---------------------------------------------------------------- 1: the open sea
def _trains(seed):
    """the crossing swells of one sea: length, share of the height, direction, phase, bend"""
    r = np.random.default_rng(seed * 31 + 5)
    L = np.array([23.0, 17.0, 12.5, 9.2, 7.0, 5.4])
    A = np.array([.34, .24, .18, .11, .08, .05])
    return L * r.uniform(.92, 1.08, 6), A, .62 + np.array([0, .50, -.42, .85, -.80, .25]) + r.uniform(-.12, .12, 6), r.uniform(0, 6.28, 6), r.uniform(0, 6.28, 6)


def _sea_h(x, z, swell, seed, near):
    """height over the still level (about -1..1 times swell), the same without the fading, and how far the sea is still alive (1 near .. 0 flat)"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    h = 0.0
    for L, a, d, p, q in zip(*_trains(seed)):
        c, s = math.cos(d), math.sin(d)
        u, v = x * c + z * s, z * c - x * s
        w = np.sin(u * 2 * math.pi / L + p + .9 * np.sin(v * 2 * math.pi / (L * 3.1) + q) + .5 * np.sin(v * 2 * math.pi / (L * 1.7) - q))
        h = h + a * (((1 + w) / 2) ** 1.7 * 2 - .86) * (.55 + .9 * G.vn(x + 40 * p, z - 30 * q, L * 1.6, seed))
    r = np.hypot(x, z)
    k = 1 - _ss((r - near * .55) / (near * .75))
    return h * (.10 + .90 * k) * swell * (1 - _ss((r - near * 1.5) / (near * 2.0))), h, k


def ocean_y(x, z, swell=.5, seed=1, near=60, y=0.0):
    """height of the still picture of ocean() at any place, for setting boats down; give the same swell, seed, near and y as to ocean"""
    return y + _sea_h(x, z, swell, seed, near)[0]


def _graded(near, step, far, grow=1.22):
    """grid lines: every `step` metres out to near, then wider and wider out to far"""
    a = list(np.arange(0, near + step / 2, step))
    d = step
    while a[-1] < far:
        d *= grow
        a.append(a[-1] + d)
    a = np.array(a)
    return np.r_[-a[:0:-1], a]


def _pick(m, k):
    """the part of a surface whose triangles k are wanted, without the unused points"""
    i = m.i[k]
    us, iv = np.unique(i, return_inverse=True)
    return Mesh(m.v[us], iv.reshape(-1, 3), m.n[us], m.uv[us])


def ocean(S, y=0.0, size=700, swell=.5, tone="blue", seed=1, near=60, foam=1.0, calm=None):
    """open sea round (0, 0): crossing swells about 2 x swell metres from trough to crest within `near` metres, running out flat to the horizon; it sways by itself.
    tone: blue, turquoise, slate, night. foam: how many whitecaps (0 none). calm = f(x, z) -> 1 open sea .. 0 flat .. -1 under land, for a coast (shore_calm). Returns height = the function that gives the surface: streams.ocean_y(x, z, **args)"""
    wind = round(.10 + .30 * swell, 3)
    sea, tint, crest = _sea_mats(S, tone, wind)
    g = _graded(near * 1.05, max(.40, near / 110), max(size * .65, near * 3))
    X, Z = np.meshgrid(g, g)
    h, raw, k = _sea_h(X, Z, swell, seed, near)
    if calm is not None:
        q = calm(X, Z)
        k = k * np.clip(q, 0, 1)
        h = h * np.clip(q, 0, 1) - .035 * (1 - np.clip(q, 0, 1)) - 1.2 * np.clip(-q, 0, 1)
    m = G._up(sheet(np.stack([X, y + h, Z], 2)))
    x, z = m.v[:, 0], m.v[:, 2]
    a, b = .83 * x - .56 * z, .56 * x + .83 * z
    m.uv = np.stack([a + 2.6 * np.sin(b * .067 + 1) + 1.6 * np.sin(a * .11 + b * .05), b + 2.8 * np.sin(a * .059 + 2) + 1.5 * np.sin(b * .12 - a * .04)], 1)
    S.add(m, sea, shadow=False)
    raw, k = raw.ravel(), k.ravel()
    live = (k[m.i].max(1) > .03)
    t = Mesh(m.v + [0, .012, 0], m.i, m.n, np.stack([x * 0 + .5, np.clip(.5 + .62 * raw * k * min(1, swell / .3), .02, .98)], 1))
    S.add(_pick(t, live), tint, shadow=False)
    if foam > 0:                                                  # whitecaps: solid along the crest, torn to lace down the back of the wave
        d = _trains(seed)[2][0]
        c, s = math.cos(d), math.sin(d)
        w = np.maximum.reduce([_sea_h(x + c * q, z + s * q, 1.0, seed, 1e6)[1] * f for q, f in ((0, 1.0), (.7, .93), (1.5, .82), (2.4, .70))])
        cap = _ss((G.vn(x, z, 11.0, seed + 3) * .6 + G.vn(x, z, 4.5, seed + 4) * .4 - (.60 - .20 * foam)) / .20)
        v = np.clip((w - .33) / .46, 0, 1) * cap * _ss(k * 1.6)
        f = Mesh(m.v + [0, .026, 0], m.i, m.n, np.stack([(z * c - x * s) / 3.2 + .15 * np.sin(x * .7), np.clip(v, .004, .985)], 1))
        S.add(_pick(f, v[m.i].max(1) > .06), crest, shadow=False)
    return dict(height="streams.ocean_y", args=dict(swell=swell, seed=seed, near=near, y=y), y=y, swell=swell)


# ---------------------------------------------------------------- shapes for rock
def _ico(sub):
    """points spread evenly over a ball of radius 1, and its triangles"""
    k = ("ico", sub)
    if k not in _KEEP:
        g = (1 + 5 ** .5) / 2
        v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
        t = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        for _ in range(sub):
            e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
            u, iv = np.unique(e, axis=0, return_inverse=True)
            a, b, c = (iv.ravel() + len(v)).reshape(3, -1)
            v = np.vstack([v, v[u].mean(1)])
            t = np.vstack([np.stack([t[:, 0], a, c], 1), np.stack([t[:, 1], b, a], 1), np.stack([t[:, 2], c, b], 1), np.stack([a, b, c], 1)])
        _KEEP[k] = v / np.linalg.norm(v, axis=1, keepdims=True), t
    return _KEEP[k]


def _n3(p, cell, seed):
    """smooth noise 0..1 in space, one bump about every `cell` metres"""
    g = np.random.default_rng(seed + 4111).random((32, 32, 32))
    q = np.asarray(p, float) / cell + 11.3
    i = np.floor(q).astype(int)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[..., 0] if a else 1 - f[..., 0]) * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2])
                out = out + w * g[(i[..., 0] + a) % 32, (i[..., 1] + b) % 32, (i[..., 2] + c) % 32]
    return out


def _crisp(m, angle=38.0):
    """rock shading: soft within a face, a clean edge wherever two faces meet at more than `angle` degrees"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    f = np.cross(b - a, c - a)
    L = np.linalg.norm(f, axis=1)
    keep = L > 1e-12
    i, f, L = m.i[keep], f[keep], L[keep]
    u = f / L[:, None]
    _, w = np.unique(np.round(m.v, 5), axis=0, return_inverse=True)
    w = w.ravel()[i].ravel()                                      # corners that share a place
    t = np.repeat(np.arange(len(i)), 3)
    o = np.argsort(w, kind="stable")
    N = f[t].copy()
    cs = math.cos(math.radians(angle))
    for k in range(1, 14):
        p, q = o[:-k], o[k:]
        s = w[p] == w[q]
        if not s.any():
            break
        p, q = p[s], q[s]
        g = np.einsum("ij,ij->i", u[t[p]], u[t[q]]) > cs
        np.add.at(N, p[g], f[t[q[g]]])
        np.add.at(N, q[g], f[t[p[g]]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return Mesh(m.v[i.ravel()], np.arange(i.size).reshape(-1, 3), N, m.uv[i.ravel()])


def _boxed(m, top=1.0, uv=None):
    """lays the picture on from the side each triangle faces most (no smear where the side changes); top < 1 stretches it on level faces, so that layers stay layers"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    ax = np.argmax(np.abs(np.cross(b - a, c - a)), 1)
    key = m.i * 3 + ax[:, None]
    us, iv = np.unique(key, return_inverse=True)
    v, k = m.v[us // 3], us % 3
    x, y, z = v.T
    q = np.stack([np.where(k == 0, z + 3.7, x), np.where(k == 1, z * top + y * (1 - top), y)], 1)
    return Mesh(v, iv.reshape(-1, 3), m.n[us // 3], q)


def _cut(m, d):
    """splits a surface exactly along d = 0 (d = one number per point): (part where d > 0, part where d < 0); either may be None"""
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t = m.i
    k = (d[t] > 0).sum(1)
    mix = t[(k == 1) | (k == 2)]
    out = {1: [t[k == 3]], -1: [t[k == 0]]}
    V, N, U = m.v, m.n, m.uv
    if len(mix):
        pm = d[mix] > 0
        one = pm.sum(1) == 1
        odd = np.where(one, np.argmax(pm, 1), np.argmin(pm, 1))
        r = np.stack([mix[np.arange(len(mix)), (odd + j) % 3] for j in range(3)], 1)
        E = np.vstack([r[:, [0, 1]], r[:, [0, 2]]])
        s = (d[E[:, 0]] / (d[E[:, 0]] - d[E[:, 1]]))[:, None]
        mid = lambda q: q[E[:, 0]] * (1 - s) + q[E[:, 1]] * s
        n0, n = len(V), len(mix)
        V, N, U = np.vstack([V, mid(V)]), np.vstack([N, mid(N)]), np.vstack([U, mid(U)])
        e1, e2 = n0 + np.arange(n), n0 + n + np.arange(n)
        sg = np.where(one, 1, -1)
        tip = np.stack([r[:, 0], e1, e2], 1)
        rest = np.vstack([np.stack([e1, r[:, 1], r[:, 2]], 1), np.stack([e1, r[:, 2], e2], 1)])
        for w in (1, -1):
            out[w] += [tip[sg == w], rest[np.r_[sg, sg] == -w]]
    M = Mesh(V, np.zeros((0, 3), int), N, U)
    res = []
    for w in (1, -1):
        i = np.vstack(out[w])
        res.append(_pick(Mesh(M.v, i, M.n, M.uv), np.ones(len(i), bool)) if len(i) else None)
    return res


def _planes(r, n, lo, hi):
    """directions spread round a ball, each with the distance of its broken face"""
    k = np.arange(n) + .5
    ph, y = k * 2.39996, 1 - 2 * k / n
    q = np.stack([np.cos(ph) * np.sqrt(1 - y * y), y, np.sin(ph) * np.sqrt(1 - y * y)], 1) + r.normal(0, .26, (n, 3))
    return q / np.linalg.norm(q, axis=1, keepdims=True), r.uniform(lo, hi, n)


def _rock(kind, seed, sub=4):
    """one loose rock about 1 m in half width, its middle at the origin: broken faces with worn edges and cracks; every seed is different"""
    key = ("rock", kind, seed, sub)
    if key in _KEEP:
        return _KEEP[key]
    r = np.random.default_rng(seed * 977 + 13)
    d, t = _ico(sub)
    n, lo, p = dict(granite=(16, .74, 20), pebble=(22, .86, 7)).get(kind, (15, .74, 20))
    q, c = _planes(r, n, lo, 1.02)
    if kind != "pebble" and sub > 2:
        c = np.where(q[:, 1] < -.25, 1.35, c)                     # a big rock is widest where it stands
    R = (np.maximum(d @ q.T, 1e-3) / c)
    R = 1 / (R ** p).sum(1) ** (1 / p)
    v = d * R[:, None]
    if kind == "limestone" and sub > 2:                            # no egg: below its middle a big rock goes straight down into the ground
        w = np.hypot(d[:, 0], d[:, 2])
        e = d[:, [0, 2]] / (w[:, None] + 1e-9)
        f = 1 / ((np.maximum(e @ q[:, [0, 2]].T, 1e-3) / c) ** p).sum(1) ** (1 / p)
        b = .7 * _ss(-d[:, 1] / .3)
        g = e * (f * np.minimum(1, (w / .62) ** 1.5) * 1.02)[:, None]
        v[:, [0, 2]] = v[:, [0, 2]] * (1 - b)[:, None] + g * b[:, None]
    k = {"pebble": .3}.get(kind, 1.0)
    v = v * (1 + (.16 * (_n3(v, .62, seed) - .5) + .05 * (_n3(v, .19, seed + 1) - .5) + .020 * (_n3(v, .085, seed + 2) - .5)) * k)[:, None]
    if kind != "pebble" and sub > 2:
        for j in range(2):                                        # cracks that run right round, a little crooked, opened by frost
            a = r.normal(size=3) * [1, .5, 1]
            a /= np.linalg.norm(a)
            e = v @ a - r.uniform(-.45, .45) + .20 * (_n3(v, .5, seed + 7 + j) - .5)
            v = v - d * (.055 * np.exp(-(e / .060) ** 2) + .030 * _ss(e / .10 + .5) * r.choice([-1, 1]))[:, None]
    if kind == "limestone" and sub > 2:                           # rain has cut flutes down its sides and rounded hollows
        a = np.arctan2(v[:, 2], v[:, 0])
        side = np.clip(1.2 - np.abs(d[:, 1]) * 1.3, 0, 1)
        fl = np.abs(np.sin(a * 6.5 + 2.2 * _n3(v, .6, seed + 21))) ** .6
        v = v - d * ((1 - fl) * .060 * side + .16 * np.clip(_n3(v, .30, seed + 22) - .66, 0, 1) * 2)[:, None]
    v = v * np.array([r.uniform(1.0, 1.18), r.uniform(.70, .86), r.uniform(.82, 1.0)])
    if kind != "pebble" and sub > 2:
        v = v / (np.ptp(v[:, [0, 2]], 0).max() * .48)
    m = _boxed(_crisp(Mesh(v, t), {"pebble": 80.0}.get(kind, 24.0)))
    _KEEP[key] = m
    return m


def _layers(r, s, at, out, Y, off, joint, step=.20, groove=.05, rough=.05, closed=False, seed=1, shift=.05, fine=(0, .045, .30, .62, .92, 1), cell=1.0):
    """rows of points for layered rock: s = metres along the wall, at(y) = the wall's line at height y (n x 2), out = its outward direction (n x 2), Y = the borders of the
    layers, off = how far each layer stands out, joint = usual length of a block; between two layers and at the ends of a block runs a worn groove"""
    n, rows = len(s), []
    L = s[-1]
    for j in range(len(Y) - 1):
        cut = np.cumsum(r.uniform(.45, 1.6, int(L / joint * 1.6) + 4) * joint) - joint * r.uniform(0, 1)
        i = np.searchsorted(cut, s) % max(1, len(cut) - 1)
        b = r.normal(0, shift, len(cut) + 1)
        if closed:
            i = np.where(s > L - joint * .2, i[0], i)
        d = np.abs(s[:, None] - cut[None, :]).min(1)
        o = off[j] + b[i] - groove * 1.1 * np.exp(-(d / (step * .55)) ** 2)
        h = Y[j + 1] - Y[j]
        for f in fine:
            g = -groove * 1.5 if f in (0, 1) else -.12 * groove if f in (.045, .92) else .22 * groove
            y = Y[j] + h * f
            q = at(y) + out * (o + g)[:, None]
            rows.append(np.stack([q[:, 0], np.full(n, y), q[:, 1]], 1))
    V = np.array(rows)
    k = (_n3(V, 1.1 * cell, seed) - .5) * 1.2 + (_n3(V, .37 * cell, seed + 1) - .5) * .7 + (_n3(V, .15 * cell, seed + 2) - .5) * .35
    V[..., 0] += k * rough * out[:, 0]
    V[..., 2] += k * rough * out[:, 1]
    V[..., 1] += (_n3(V, 2.3 * cell, seed + 3) - .5) * rough * 1.6
    if closed:
        V[:, -1] = V[:, 0]
    return V


def _layered(kind, seed):
    """a loose block of sandstone or limestone, 1 m in half width: beds of different hardness, broken corners; foot at y = -.45"""
    key = ("lay", kind, seed)
    if key in _KEEP:
        return _KEEP[key]
    r = np.random.default_rng(seed * 653 + 29)
    sand = kind == "sandstone"
    q, c = _planes(r, 16, .76, 1.0)
    keep = q[:, 1] > -.30
    q, c = q[keep], c[keep]
    top = r.uniform(.52, .70) if sand else r.uniform(.62, .84)
    Y = [-.45]
    while Y[-1] < top:
        Y.append(Y[-1] + (r.uniform(.07, .20) if sand else r.uniform(.20, .38)))
    Y = np.array(Y) * (top + .45) / (Y[-1] + .45) - .45 * (1 - (top + .45) / (Y[-1] + .45))
    a = np.linspace(0, 2 * math.pi, 81)
    u = np.stack([np.cos(a), -np.sin(a)], 1)

    def ring(y):
        k = np.maximum(u @ q[:, [0, 2]].T, 1e-3) / np.maximum(c - q[:, 1] * y, .04)
        return u * (1 / (k ** 14).sum(1) ** (1 / 14))[:, None] * [1.12, .92]
    off = r.uniform(-.055, .055, len(Y)) if sand else r.uniform(-.025, .03, len(Y))
    V = _layers(r, a, ring, u, Y, off, .95 if sand else 1.3, .085, .042 if sand else .034, .06, True, seed, .022)
    mid = V[-1].mean(0)
    cap = [V[-1] + (mid - V[-1]) * f + [0, .05 * f * (1.3 - f) + .035 * math.sin(f * 9 + seed), 0] for f in (.05, .22, .45, .70, .88, 1)]
    m = sheet(np.vstack([V, np.array(cap)])).outward((0, 0, 0))
    m = _boxed(_crisp(m, 34), .15 if sand else 1.0)
    m = Mesh(m.v + np.stack([m.v[:, 0] * 0, m.v[:, 0] * .07 * r.choice([-1, 1]), m.v[:, 0] * 0], 1), m.i, m.n, m.uv)
    _KEEP[key] = m
    return m


def _columns(seed, R=1.0):
    """a clump of basalt columns about 1 m in half width: six-sided, jointed, broken off at different heights; foot at y = -.35"""
    key = ("col", seed)
    if key in _KEEP:
        return _KEEP[key]
    r = np.random.default_rng(seed * 577 + 3)
    out, a = [], .158
    lean = r.uniform(-9, 9, 2)
    for i in range(-7, 8):
        for j in range(-7, 8):
            x, z = a * 1.5 * i, a * math.sqrt(3) * (j + i / 2)
            e = math.hypot(x / 1.05, z / .85) + r.uniform(-.10, .10)
            if e > 1:
                continue
            h = .35 + max(.06, 1.15 * (1 - max(e, 0) ** 1.8) + r.normal(0, .15))
            y, pr = 0.0, [(a * .97, 0.0)]
            while y < h - .16:                                    # the cross joints that cut every column into drums
                y = min(h - .10, y + r.uniform(.16, .36))
                q = a * r.uniform(.955, 1.0)
                pr += [(q, y - .012), (a * .91, y), (a * r.uniform(.955, .985), y + .012)]
            pr += [(a * .97, h - .03), (a * .86, h), (.001, h + r.uniform(-.02, .02))]
            m = lathe(pr, 6, smooth=False)
            m.v[:, 1] += m.v[:, 0] * r.normal(0, .10) * (m.v[:, 1] > h - .05) + m.v[:, 2] * r.normal(0, .10) * (m.v[:, 1] > h - .05)
            out.append(Mesh(m.v, m.i).move((x, -.35, z)))
    m = G._stack(out)
    w = np.maximum(m.v[:, 1:2] + .35, 0)
    m = Mesh(m.v + w * np.array([[math.tan(math.radians(lean[0])), 0, math.tan(math.radians(lean[1]))]]), m.i)
    _KEEP[key] = _boxed(m)
    return _KEEP[key]


# ---------------------------------------------------------------- painted rock
def tex_rock(part="c", kind="granite", base="#9b9a98", dark="#5d5c63", light="#cbc7bd", n=1024, seed=31):
    """rock face, 2 m of it: broken planes in slightly different tones, cracks, grain; layers for sandstone, crystals for granite, rain streaks for limestone.
    part: c colour, n relief, g gloss"""
    r = np.random.default_rng(seed)
    f, g, s = T.noise(n, 5, seed, 5), T.noise(n, 44, seed + 1, 3), T.noise(n, 170, seed + 2, 2)
    e = _cells(n, 7, seed + 3, .16)
    e2 = _cells(n, 15, seed + 4, .10)
    crack = np.clip(1 - e / .035, 0, 1) * np.clip((T.noise(n, 6, seed + 6, 3) - .45) * 5, 0, 1)
    hair = np.clip(1 - e2 / .05, 0, 1) * np.clip((T.noise(n, 8, seed + 7, 3) - .55) * 5, 0, 1)
    if kind == "sandstone":
        b = np.sort(r.uniform(0, 1, 19))
        y = (np.linspace(0, 1, n, endpoint=False)[:, None] + (T.noise(n, 3, seed + 8, 3) - .5) * .05 + (g - .5) * .006) % 1
        k = np.searchsorted(b, y) % 19
        lo, hi = np.r_[b[-1] - 1, b[:-1]][k], b[k]
        q = np.minimum(np.abs(y - lo), np.abs(hi - y))
        band, seam = r.uniform(.12, .92, 19)[k], np.clip(1 - q / .0045, 0, 1)
        thin = .5 + .5 * np.sin(y * 2 * math.pi * 46 + 6 * f)
        v = .60 * band + .20 * f + .12 * thin + .10 * g
        h = .9 * band + .16 * thin + .35 * g + .12 * s - 1.3 * seam - .9 * crack
        crack = np.maximum(crack * .7, seam * .75)
    else:
        v = .50 * f + .26 * g + .22 * s + (.05 if kind == "granite" else .02)
        h = .9 * f + .55 * g + .28 * s - 1.5 * crack - .7 * hair + .5 * np.clip(e, 0, .25)
    if kind == "basalt":
        pit = np.clip((T.noise(n, 90, seed + 9, 1) - .80) * 6, 0, 1)
        h, v = h - .8 * pit, v - .25 * pit
    if part == "n":
        return _nmap(cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.0), .34)
    if part == "g":
        return _grey(.92 - .25 * np.clip(v, 0, 1))
    x = T.paint(base, dark, light, np.clip(v, 0, 1)).astype(np.float32)
    if kind == "granite":
        for th, c, cl in ((.83, "#3c3a42", 210), (.86, "#efe9de", 190), (.88, "#c79a88", 170)):
            x = _over(x, c, np.clip((T.noise(n, cl, seed + cl, 1) - th) * 9, 0, 1) * .62)
    if kind == "limestone":                                       # grey rain streaks and little hollows
        st = cv2.resize(T.noise(n, 60, seed + 12, 2)[:n // 14], (n, n), interpolation=cv2.INTER_CUBIC)
        x = _over(x, dark, np.clip((st - .52) * 2.4, 0, 1) * np.clip(f * 1.6 - .3, 0, 1) * .55)
    x = _over(x, "#26242a", np.clip(crack * .74 + hair * .42, 0, 1))
    x = _over(x, light, np.clip(np.roll(crack, 3, 0) - crack, 0, 1) * .45)
    li = np.clip((T.noise(n, 13, seed + 14, 5) - .74) * 9, 0, 1) * np.clip(s * 2 - .5, 0, 1)
    return T.done(_over(x, "#c9b24a" if kind == "basalt" else "#a9b07a", li * (.55 if kind != "sandstone" else .15)))


def tex_moss(part="c", n=512, seed=41, base="#66853a", dark="#33491f", light="#a5b95a"):
    """cushions of moss"""
    e = np.clip(_cells(n, 13, seed, .10) / .8, 0, 1)
    s = T.noise(n, 120, seed + 1, 2)
    h = np.sqrt(e) + .35 * s
    if part == "n":
        return _nmap(cv2.GaussianBlur(h.astype(np.float32), (0, 0), .8), .42)
    if part == "g":
        return _grey(.95 - .1 * s)
    return T.done(T.paint(base, dark, light, np.clip(.62 * np.sqrt(e) + .42 * s + .3 * (T.noise(n, 4, seed + 2, 3) - .5) - .12, 0, 1)))


ROCKS = {                                                         # kind: middle, dark, light
    "granite": ("#a3a19c", "#66656b", "#d3cfc4"),
    "sandstone": ("#cf9c63", "#a0683f", "#edca92"),
    "basalt": ("#6d6e78", "#42424c", "#9799a4"),
    "limestone": ("#cfc7b2", "#968f80", "#efe9d8"),
}


def _rock_mat(S, kind):
    """dry and wet rock of one kind"""
    if kind not in ROCKS:
        raise ValueError("rock kinds: " + ", ".join(ROCKS))
    if "aq_" + kind not in S.mats:
        a = (kind, *ROCKS[kind], 1024, 31 + list(ROCKS).index(kind))
        for n, c, ro in (("aq_" + kind, "#ffffff", .88), ("aq_" + kind + "_wet", "#8b9096", .30)):
            S.mat(n, c, T.get(S.texdir, f"aq_{kind}_c", tex_rock, "c", *a), 2.0, ro)
            S.mats[n].update(nrm=T.get(S.texdir, f"aq_{kind}_n", tex_rock, "n", *a), gls=T.get(S.texdir, f"aq_{kind}_g", tex_rock, "g", *a), bump=1.5)
    return "aq_" + kind


def _green_mats(S):
    if "aq_moss" not in S.mats:
        _three(S, "aq_moss", "#ffffff", tex_moss, (), .55, .95, 1.6)
        S.mat("aq_mossball", "#6f8c3a", rough=.95)


# ---------------------------------------------------------------- 7: boulders and pebbles
def _set_rock(S, m, kind, at, moss=0.0, seed=1, node=None, wet=None, skin=True):
    """puts a finished rock down (m in world size, foot at 0): moss on what faces up, a dark wet foot up to the height wet"""
    mat = _rock_mat(S, kind)
    at = np.asarray(at, float)
    parts = [(m, mat)]
    if wet is not None:
        a, b = _cut(m, m.v[:, 1] - wet - .05 * np.sin(m.v[:, 0] * 7 + seed) - .04 * np.sin(m.v[:, 2] * 9 + seed * 2))
        parts = [(a, mat), (b, mat + "_wet")]
    if moss > 0 and parts[0][0] is not None:
        _green_mats(S)
        q = parts[0][0]
        s = max(.12, float(np.ptp(m.v[:, 0])) * .16)
        g = q.n[:, 1] - .10 + .85 * (_n3(q.v, s, seed + 50) - .5) + .5 * (_n3(q.v, s * .3, seed + 51) - .5) - 1.05 * (1 - moss)
        a, b = _cut(q, g)
        parts[0] = (b, mat)
        if a is not None:
            parts.append((Mesh(a.v + a.n * .006, a.i, a.n, a.uv), "aq_moss"))
            r = np.random.default_rng(seed + 3)                   # little cushions break up the edge
            A = np.cross(a.v[a.i[:, 1]] - a.v[a.i[:, 0]], a.v[a.i[:, 2]] - a.v[a.i[:, 0]])
            ar = np.linalg.norm(A, axis=1) / 2
            n = int(min(900, ar.sum() * 110)) if skin else 0
            if n:
                k = r.choice(len(a.i), n, p=ar / ar.sum())
                w = r.dirichlet((1, 1, 1), n)
                p = np.einsum("ij,ijk->ik", w, a.v[a.i[k]])
                sc = r.uniform(.010, .030, n)
                S.scatter(sphere(1, 8, 4, .42), "aq_mossball", p + (at if node is None else 0), up=A[k], scale=np.stack([sc, sc * r.uniform(.5, .9, n), sc], 1), color=np.stack([r.uniform(.55, 1.15, n)] * 3, 1) * [1, 1, .8], node=node)
    for q, n in parts:
        if q is not None:
            S.add(q, n, at if node is None else (0, 0, 0), node=node)


def _boulder_mesh(kind, r, seed, sub=None):
    """a boulder of half width r in world size, sunk into the ground at y = 0"""
    g = np.random.default_rng(seed * 71 + 9)
    if kind == "basalt":
        m = _columns(seed).move((0, 0, 0), (0, float(g.uniform(0, 360)), 0), r)
        return m
    if kind == "sandstone" and r >= .28:
        m = _layered(kind, seed).move((0, 0, 0), (0, float(g.uniform(0, 360)), 0), r).move((0, 0, 0), (float(g.normal(0, 3.5)), 0, float(g.normal(0, 3.5))))
        return Mesh(m.v + [0, .06 * r, 0], m.i, m.n, m.uv)
    m = _rock(kind, seed, sub or (4 if r < .5 else 5))
    m = m.move((0, 0, 0), (float(g.normal(0, 6)), float(g.uniform(0, 360)), float(g.normal(0, 6))), r)
    lo = m.v[:, 1].min()
    return Mesh(m.v - [0, lo + .52 * r * g.uniform(.85, 1.15), 0], m.i, m.n, m.uv)


def boulder(S, at=(0, 0, 0), r=1.0, seed=1, kind="granite", moss=0.0, node=None, yaw=0, wet=None, chips=True):
    """one rock of half width r, a quarter of it in the ground. kind: granite, sandstone (layers), basalt (columns), limestone. moss 0..1 grows on what faces up.
    wet: height up to which it is dark and wet. chips: a few broken pieces at its foot. Returns top (highest point) and width, height, depth"""
    m = _boulder_mesh(kind, r, seed)
    if yaw:
        m = m.move((0, 0, 0), (0, yaw, 0))
    if node:
        S.node(node, at)
    _set_rock(S, m, kind, at, moss, seed, node, wet)
    if chips:
        g = np.random.default_rng(seed + 40)
        n = int(6 + 5 * r)
        a, q = g.uniform(0, 6.28, n), g.uniform(1.0, 1.55, n) * r
        s = np.clip(g.uniform(.03, .13, n) * r ** .7, .02, .3)
        P = np.stack([np.cos(a) * q, s * .30, np.sin(a) * q], 1) + (0 if node else np.asarray(at, float))
        S.scatter(_rock(kind if kind != "basalt" else "granite", 90 + seed % 5, 2), _rock_mat(S, kind), P, rot=np.stack([g.uniform(-25, 25, n), g.uniform(0, 360, n), g.uniform(-25, 25, n)], 1), scale=s, node=node)
    j = int(np.argmax(m.v[:, 1]))
    e = np.ptp(m.v, 0)
    return dict(top=tuple(np.round(m.v[j], 2).tolist()), width=round(float(e[0]), 2), height=round(float(m.v[j, 1]), 2), depth=round(float(e[2]), 2))


def boulders(S, spots, kind="granite", seed=1, moss=0.0, H=None, wet=None, chips=True):
    """many rocks: spots = list of (place, r) with place (x, z) or (x, y, z); H = the ground they stand on. Every one is different. Returns the list of measures"""
    out = []
    for k, (p, r) in enumerate(spots):
        out.append(boulder(S, tuple(G._place(p, H)), r, seed * 13 + k, kind, moss, None, 0, wet, chips))
    return out


def _pebble_set(S, X, Z, y, r, size, kind="river", wet=False, node=None):
    """lays one pebble at every point (X, y, Z)"""
    n = len(X)
    s = size[0] * (size[1] / size[0]) ** (r.random(n) ** 1.9)
    if kind == "river":
        if "aq_pebble" not in S.mats:
            S.mat("aq_pebble", "#b8b0a2", rough=.62)
            S.mat("aq_pebble_wet", "#7f7b74", rough=.22)
        mat, ms = "aq_pebble_wet" if wet else "aq_pebble", [_rock("pebble", 3 + j, 2) for j in range(4)]
        tone = np.array([[1.0, .98, .94], [.72, .73, .78], [1.12, .92, .76], [1.22, 1.20, 1.14], [.86, .72, .62], [.66, .74, .70]])[r.integers(0, 6, n)] * r.uniform(.78, 1.14, (n, 1))
        flat = r.uniform(.45, .80, n)
    else:
        mat, ms = _rock_mat(S, kind) + ("_wet" if wet else ""), [_rock(kind if kind != "basalt" else "granite", 95 + j, 2) for j in range(4)]
        tone, flat = np.repeat(r.uniform(.72, 1.14, (n, 1)), 3, 1), r.uniform(.55, 1.0, n)
    j = r.integers(0, 4, n)
    few = [_rock("pebble" if kind == "river" else kind if kind != "basalt" else "granite", 3 + k, 1) for k in range(4)]
    j = j + 4 * (s < size[0] + (.45 if kind == "river" else .72) * (size[1] - size[0]))
    for q, m in enumerate(ms + few):
        i = j == q
        S.scatter(m, mat, np.stack([X, y + s * flat * .30, Z], 1)[i], rot=np.stack([r.normal(0, 9, n), r.uniform(0, 360, n), r.normal(0, 9, n)], 1)[i], scale=np.stack([s * r.uniform(.85, 1.3, n), s * flat, s], 1)[i], color=tone[i], node=node)


def pebbles(S, inside, box, n=2000, H=None, seed=1, size=(.03, .12), kind="river", node=None, wet=False):
    """loose stones on every point where inside(x, z) is True, box = (x0, x1, z0, z1): rounded river pebbles (kind "river") or broken scree of a rock kind.
    size = smallest and biggest half width; small ones are far more common"""
    r = np.random.default_rng(seed)
    X = r.uniform(box[0], box[1], n * 6)
    Z = r.uniform(box[2], box[3], n * 6)
    k = np.broadcast_to(np.asarray(inside(X, Z), bool), X.shape) & (r.random(n * 6) < .25 + 1.1 * G.vn(X, Z, .9, seed))
    X, Z = X[k][:n], Z[k][:n]
    n = len(X)
    if not n:
        return 0
    _pebble_set(S, X, Z, (H or G._flat)(X, Z), r, size, kind, wet, node)
    return n


# ---------------------------------------------------------------- painted water that lies along a bank
def tex_run(part="c", deep="#1d4f4a", mid="#3f8a78", light="#9fd0ac", foam="#f7fff6", shallow="#9cc5a0", n=2048, seed=61, froth=1.0):
    """a river seen from above, RGBA: across the picture = across the river, up the picture = down the stream. Dark in the middle, pale and clear towards both banks,
    long streaks and torn foam lines that run with the water"""
    w = n // 2
    key = ("run", n, seed)
    if key not in _KEEP:
        long_, _ = _swell(n, seed, 3, 60, 1.5, 0.0, 4.0, .5, w)
        cross, tc = _swell(n, seed + 1, 14, 120, 1.4, 1.35, .8, 1.0, w)
        _KEEP[key] = long_, cross, tc
    long_, cross, tc = _KEEP[key]
    x = np.linspace(-1, 1, w)[None, :]
    wob = (T.noise(n, 5, seed + 2, 4, w) - .5)
    e = 1 - np.abs(x) + .13 * wob * np.clip(1.3 - np.abs(x), 0, 1)
    if part == "n":
        return _nmap(cv2.resize((.55 * long_ + .55 * cross).astype(np.float32), (w // 2, n // 2), interpolation=cv2.INTER_AREA), .24)
    lace = _cells(n, 9, seed + 5, .10, w, 13)
    fine = _cells(n, 26, seed + 6, .08, w, 30)
    st = np.clip((long_ * .30 + .5) - .62, 0, 1) * 2.4
    fl = np.clip((T.noise(n, 4, seed + 8, 3, w) - .64) * 3.4, 0, 1) * np.clip(1.25 - lace / .10, 0, 1) + np.clip((T.noise(n, 7, seed + 9, 3, w) - .72) * 5, 0, 1) * np.clip(1.2 - fine / .16, 0, 1)
    fl = np.clip(fl, 0, 1) * froth * _ss((e - .05) / .12)
    if part == "g":
        return cv2.resize(_grey(.60 + .40 * fl), (w // 2, n // 2), interpolation=cv2.INTER_AREA)
    d = _ss((e - .06) / .62)
    q = np.clip(.36 + .16 * long_ + .10 * cross, 0, 1)
    c = T.paint(mid, deep, light, q * (1 - .50 * d) + .02)
    c = c + (T.rgb(shallow) - c) * ((1 - d) ** 1.4 * .85)[..., None]
    c = _over(c, light, np.clip(st * .55 + np.clip(tc - .3, 0, 1) * .55, 0, 1) * (.35 + .65 * d))
    c = _over(c, foam, fl * .90)
    rim = np.exp(-((e - .035) / .012) ** 2) * np.clip(T.noise(n, 22, seed + 11, 3, w) * 1.7 - .25, 0, 1)
    c = _over(c, foam, rim * .8)
    a = np.maximum(_ss((e - .012) / .05) * .24 + .74 * _ss((e - .07) / .34), np.maximum(rim * .75, fl * .85))
    return np.dstack([T.done(c), T.done(np.clip(a, 0, 1) * 255)])


def tex_lake(part="c", deep="#0a4a80", mid="#1a7fb4", light="#5cc6dc", foam="#f6fffd", n=2048, seed=71):
    """still water: low round ripples, broad smooth patches where the wind does not reach"""
    m = n if part == "c" else n // 2
    a, _ = _swell(m, seed, 4, 46, 1.7, .4, .6, .5)
    b, tb = _swell(m, seed + 1, 20, 130, 1.3, 1.0, .5, .8)
    wind = .35 + .65 * _ss((T.noise(m, 4, seed + 2, 3) - .32) / .3)
    if part == "n":
        return _nmap((a + .22 * b) * wind, .15)
    if part == "g":
        return _grey(.50 + .28 * wind)
    t = np.clip(.40 + (.12 * a + .07 * b) * wind + .22 * (T.noise(m, 3, seed + 3, 3) - .5) + .05 * wind, 0, 1)
    x = _over(T.paint(mid, deep, light, t), light, np.clip((tb - .30) * 1.7, 0, 1) * wind * .40)
    return T.done(_over(x, foam, np.clip((a * .5 + b * .3 - 1.25) * 1.6, 0, 1) * wind * .35))


def tex_rim(part="c", mid="#1a7fb4", light="#5cc6dc", foam="#f6fffd", shallow="#6fd3cf", n=1024, seed=81):
    """water getting deeper from a bank, RGBA: along the picture = along the bank, foot of the picture = the water's edge. Clear at the edge with a net of light on the ground,
    closed in the middle, gone again at the top where the open water lies under it"""
    w = n * 2
    a, _ = _swell(n, seed, 4, 60, 1.6, .9, .5, .6, w)
    if part == "n":
        return _nmap(cv2.resize(a.astype(np.float32), (w // 2, n // 2), interpolation=cv2.INTER_AREA), .15)
    if part == "g":
        return np.full((64, 128, 3), 150, np.uint8)
    y = 1 - np.linspace(0, 1, n)[:, None]
    v = y + .10 * (T.noise(n, 3, seed + 1, 4, w) - .5) * np.clip(1.2 - y, 0, 1)
    net = np.clip(1 - np.minimum(_cells(n, 8, seed + 2, .12, w) / .15, _cells(n, 14, seed + 3, .10, w) / .13 + .25), 0, 1) ** 1.3 * (1 - _ss(v / .50)) * _ss((v - .02) / .06)
    x = T.rgb(shallow) + (T.rgb(mid) - T.rgb(shallow)) * _ss((v - .05) / .55)[..., None]
    x = x * (1 + .07 * np.clip(a, -2, 2))[..., None]
    x = _over(x, light, np.clip(a * .5 - .55, 0, 1) * .7)
    x = _over(x, "#ffffff", net * .75)
    rim = np.exp(-((v - .026) / .010) ** 2) * np.clip(T.noise(n, 12, seed + 4, 3, w) * 1.8 - .2, 0, 1)
    x = _over(x, foam, rim * .9)
    al = _ss((v - .012) / .05) * .26 + .74 * _ss((v - .09) / .36)
    al = np.maximum(np.maximum(al, net * .50), rim * .85) * (1 - _ss((y - .62) / .36))
    return np.dstack([T.done(x), T.done(np.clip(al, 0, 1) * 255)])


def tex_foamline(n=1024, seed=91, foam="#fbfffd"):
    """the last of a wave on the sand, RGBA: along the picture = along the beach, its foot = the front edge. A scalloped white front, lace behind it that thins out"""
    y = 1 - np.linspace(0, 1, n)[:, None]
    u = np.linspace(0, 2 * math.pi, n, endpoint=False)[None, :]
    front = .13 + .045 * np.sin(u * 3 + 1) + .030 * np.abs(np.sin(u * 5.5 * 2)) + .05 * (T.noise(n, 7, seed, 3)[:1] - .5)
    v = (y - front) / (1 - front)
    e = np.minimum(_cells(n, 9, seed + 1, .14), _cells(n, 22, seed + 2, .10) * .8 + .08)
    d = np.clip(1.02 - v * 1.12 + .55 * (T.noise(n, 5, seed + 3, 4) - .5), 0, 1.05)
    a = np.clip((d ** 1.7 * .85 - e) / .09 + .5, 0, 1) * _ss((1 - v) / .25)
    a = np.maximum(a, np.clip(1 - np.abs(v - .025) / .030, 0, 1)) * (v > -.004)
    x = T.rgb(foam) * (.88 + .12 * np.clip(e * 1.5, 0, 1))[..., None]
    return np.dstack([T.done(x), T.done(cv2.GaussianBlur(a.astype(np.float32), (0, 0), .8) * 255)])


def tex_damp(n=512, seed=95, col="#3a2c20", k=.52):
    """wet ground, RGBA: a dark stain that ends in a ragged edge towards the top of the picture"""
    y = 1 - np.linspace(0, 1, n)[:, None]
    e = 1 - y + .30 * (T.noise(n, 5, seed, 4) - .5) - .12
    a = _ss(e / .20) * k * (.82 + .18 * T.noise(n, 30, seed + 1, 3)) * _ss(y / .04)
    return np.dstack([np.broadcast_to(T.rgb(col), (n, n, 3)).astype(np.uint8), T.done(a * 255)])


def tex_bank(n=1024, seed=97, base="#7a5a3c", dark="#4a3424", light="#a07c54"):
    """a bank cut open by the water, foot of the picture = the water's edge: wet soil, stones stuck in it, hair roots hanging from the dark top layer"""
    r = np.random.default_rng(seed)
    y = 1 - np.linspace(0, 1, n)[:, None]
    f = T.noise(n, 7, seed, 5)
    x = T.paint(base, dark, light, np.clip(f * .7 + .3 * T.noise(n, 60, seed + 1, 3), 0, 1)) * (1 - .45 * _ss((.30 - y) / .3) - .42 * _ss((y - .72) / .16))[..., None]
    x = T.done(x * (1 + .10 * np.sin(y * 60 + 6 * f))[..., None])
    for _ in range(150):
        c, a = (int(r.integers(0, n)), int(n * r.uniform(.25, .98))), r.uniform(5, 24) * r.uniform(.5, 1)
        q = T.rgb(["#9a9184", "#7d7468", "#b3a48c"][int(r.integers(3))]) * r.uniform(.7, 1.1)
        rot = float(r.uniform(-20, 20))
        for dy, k, z in ((3, .40, 1.12), (0, 1, 1), (-2, 1.22, .6)):
            for dx in (-n, 0, n):
                cv2.ellipse(x, (c[0] + dx, int(c[1] + dy)), (int(a * z), int(a * .68 * z)), rot, 0, 360, [int(min(255, v)) for v in q * k], -1, cv2.LINE_AA)
    for _ in range(260):
        p = np.array([r.uniform(0, n), n * r.uniform(.10, .30)])
        P = [p.copy()]
        for _ in range(int(r.integers(5, 16))):
            p = p + [r.normal(0, 7), r.uniform(8, 22)]
            P.append(p.copy())
        P = np.array(P)
        for dx in (-n, 0, n):
            cv2.polylines(x, [np.int32(P + [dx, 0])], False, T.hx("#b08a5c", r.uniform(.5, 1.1)), int(r.integers(1, 4)), cv2.LINE_AA)
    return x


def tex_sand(part="c", n=1024, seed=99, base="#dcc08a", dark="#b99a66", light="#f1dfb2"):
    """beach sand with low wind ripples, grains and bits of shell"""
    a, _ = _swell(n, seed, 8, 30, 1.2, 1.4, 3.0, .5)
    s = T.noise(n, 240, seed + 1, 2)
    if part == "n":
        return _nmap(cv2.GaussianBlur((a + 1.1 * s).astype(np.float32), (0, 0), .9), .16)
    if part == "g":
        return _grey(.92 - .1 * s)
    r = np.random.default_rng(seed)
    x = T.done(T.paint(base, dark, light, np.clip(.42 + .05 * a + .26 * (s - .5) + .34 * (T.noise(n, 5, seed + 2, 4) - .5), 0, 1)))
    for _ in range(900):
        c = tuple(int(v) for v in r.integers(0, n, 2))
        cv2.circle(x, c, int(r.integers(1, 3)), T.hx(["#8a6f4a", "#fff8e8", "#c98f6a", "#5f5548"][int(r.integers(4))]), -1, cv2.LINE_AA)
    return x


def tex_verge(kind="grass", n=1024, seed=101, base="#7fae48", dark="#4f8434", light="#bcd66a"):
    """the ground beside a bank, RGBA: full at the foot of the picture, running out in tufts or blown grains at its top"""
    x = T.grass(base, dark, light, n, seed) if kind == "grass" else T.snow(n, seed) if kind == "snow" else T.blotch(base, dark, light, n, 6, seed, 200, light)
    y = 1 - np.linspace(0, 1, n)[:, None]
    e = 1.05 - y + .42 * (T.noise(n, 9, seed + 1, 4) - .5) + .30 * (T.noise(n, 60, seed + 2, 2) - .5)
    return np.dstack([x, T.done(np.clip((e - .30) / (.10 if kind == "grass" else .25), 0, 1) * 255)])


def tex_blade(n=256):
    """eight blades of grass side by side, dark at the root, light at the tip"""
    v = 1 - np.linspace(0, 1, n)[:, None]
    u = np.linspace(0, 8, n, endpoint=False)[None, :]
    k = (.50 + .58 * v ** .8) * (1 - .16 * np.exp(-((u % 1 - .5) / .07) ** 2)) * (.88 + .12 * np.cos(np.floor(u) * 2.4))
    c = np.array([1.0, 1.0, .82]) * (1 - .18 * v[..., None]) + np.array([.18, .10, -.10]) * v[..., None]
    return T.done(k[..., None] * c * 236)


# ---------------------------------------------------------------- banks: materials
LANDS = {"grass": ("#7fae48", "#4f8434", "#bcd66a"), "sand": ("#dcc08a", "#b99a66", "#f1dfb2"), "soil": ("#8a6a48", "#5c442e", "#ab8a62"), "snow": ("#e6ebf4", "#b9c7de", "#ffffff")}


def _need(S, *names):
    """makes the shared materials that are asked for"""
    g = lambda name, fn, *a, **k: T.get(S.texdir, "aq_" + name, fn, *a, **k)
    for n in names:
        if "aq_" + n in S.mats:
            continue
        if n == "bed":                                            # stones under water and on wet edges
            S.mat("aq_bed", "#e9e4da", g("bed", T.stones, ("#8f8a7e", "#6f6a62", "#a59a84", "#64686e", "#94795f"), 1024, 20, 96, "#2c2a2a"), 2.4, .42, bump=.9)
        elif n == "gravel":
            S.mat("aq_gravel", "#ffffff", g("gravel", T.stones, ("#b5ab9a", "#968c7e", "#cbbfa8", "#8d8f92", "#b08f74"), 1024, 34, 97, "#5f564a"), 2.2, .86, bump=.8)
        elif n == "bank":
            S.mat("aq_bank", "#ffffff", g("bank", tex_bank), 1.0, .9, bump=.9)
        elif n == "mud":
            S.mat("aq_mud", "#ffffff", g("mud", T.blotch, "#6a523a", "#4a3726", "#86694a", 1024, 6, 98, 120, "#9a8464"), 2.6, .42, bump=.8)
        elif n == "sand":
            _three(S, "aq_sand", "#ffffff", tex_sand, (), 3.0, .93, 1.3)
        elif n == "sandwet":
            _need(S, "sand")
            S.mat("aq_sandwet", "#a88c66", S.mats["aq_sand"]["tex"], 3.0, .30)
            S.mats["aq_sandwet"].update({k: S.mats["aq_sand"][k] for k in ("nrm", "gls")}, bump=.8)
        elif n == "damp":
            S.mat("aq_damp", "#ffffff", g("damp", tex_damp), 1.0, .30, alpha=.99)
        elif n == "blade":
            S.mat("aq_blade", "#c2ee6a", g("blade", tex_blade), 1.0, .8, wind=.04, root=True, leafy=True)
            S.mat("aq_reed", "#b9c46a", g("blade", tex_blade), 1.0, .8, wind=.05, root=True, leafy=True)
            S.mat("aq_cattail", "#6a4326", rough=.95)
        elif n == "root":
            S.mat("aq_root", "#7a5a3e", rough=.9)
        elif n == "foam":
            S.mat("aq_foam", "#ffffff", g("foam", tex_foamfade), 1.0, .75, alpha=.99, emit=.10, wind=.015)
            S.mat("aq_foam_surf", "#ffffff", g("foam", tex_foamfade), 1.0, .75, alpha=.99, emit=.12, wind=.16)
            S.mat("aq_foamline", "#ffffff", g("foamline", tex_foamline), 1.0, .75, alpha=.99, emit=.10, wind=.16, flow=(.004, 0))
        elif n.startswith("land_"):
            k = n[5:]
            b, d, l = LANDS[k]
            S.mat("aq_land_" + k, "#ffffff", g("land_" + k, *((T.grass, b, d, l, 1024, 62) if k == "grass" else (T.snow, 1024, 71) if k == "snow" else (T.blotch, b, d, l, 1024, 6, 31, 260, d))), 2.6, .93, bump=.5)
            S.mat("aq_verge_" + k, "#ffffff", g("verge_" + k, tex_verge, k, 1024, 101, b, d, l), 1.0, .93, alpha=.99)
        else:
            raise KeyError(n)


def _body(S, tone):
    """the plain dark sheet under the painted surface: it hides what stands in the water"""
    if "aq_body_" + tone not in S.mats:
        S.mat("aq_body_" + tone, TONES[tone][0], rough=.4)
    return "aq_body_" + tone


def _run_mat(S, tone, flow):
    n = f"aq_run_{tone}_{int(round(abs(flow) * 1000))}"
    if n not in S.mats:
        d, m, l, f, sh = TONES[tone]
        g = lambda q: T.get(S.texdir, f"aq_run_{tone}_{q}", tex_run, q, d, m, l, f, sh)
        S.mat(n, "#ffffff", g("c"), 1.0, .15, alpha=.99, flow=(0, -flow))
        S.mats[n].update(nrm=g("n"), gls=g("g"), bump=1.5)
    return n


def _lake_mats(S, tone):
    d, m, l, f, sh = TONES[tone]
    if "aq_lake_" + tone not in S.mats:
        _three(S, "aq_lake_" + tone, "#ffffff", tex_lake, (d, m, l, f), 11.0, .13, 1.4, flow=(.004, .006))
        _three(S, "aq_rim_" + tone, "#ffffff", tex_rim, (m, l, f, sh), 1.0, .15, 1.2, alpha=.99, flow=(.004, 0))
    return "aq_lake_" + tone, "aq_rim_" + tone


# ---------------------------------------------------------------- banks: shapes
def _band(p, r, Q, Y, U, V):
    """a strip that follows a line: p n x 2 points, r n x 2 sideways, Q sideways metres (n x c), Y heights, U V picture"""
    X = p[:, None, :] + r[:, None, :] * Q[..., None]
    m = G._up(sheet(np.stack([X[..., 0], np.broadcast_to(Y, Q.shape), X[..., 1]], 2)))
    m.uv = np.stack([np.broadcast_to(U, Q.shape), np.broadcast_to(V, Q.shape)], 2).reshape(-1, 2)
    return m


def _near(x, z, p):
    """distance of points to a line of points, the number of the nearest one, and the side (+1 = the side of r)"""
    from scipy.spatial import cKDTree
    x, z = np.asarray(x, float), np.asarray(z, float)
    x, z = np.broadcast_arrays(x, z)
    d, i = cKDTree(p).query(np.stack([x.ravel(), z.ravel()], 1))
    t = np.gradient(p, axis=0)[i]
    q = np.stack([x.ravel(), z.ravel()], 1) - p[i]
    side = np.where(-t[:, 1] * q[:, 0] + t[:, 0] * q[:, 1] >= 0, 1, -1)
    return d.reshape(x.shape), i.reshape(x.shape), side.reshape(x.shape)


def _tufts(S, P, h=.20, seed=1, lean=None, mat="aq_blade", node=None, color=(1, 1, 1), w=1.0):
    """tufts of grass at points P (n x 3); lean n x 2 = where they hang over to"""
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if not n:
        return
    _need(S, "blade")
    r = np.random.default_rng(seed)
    up = G._tilt(r, n, .20)
    if lean is not None:
        up[:, [0, 2]] += lean
    s = h / .22 * r.uniform(.6, 1.25, n)
    c = np.array(color) * r.uniform(.70, 1.12, (n, 1)) * np.stack([r.uniform(.85, 1.2, n), np.ones(n), r.uniform(.7, 1.0, n)], 1)
    j = r.integers(0, 4, n)
    for k in range(4):
        q = j == k
        S.scatter(G._clump(300 + k, 6, .22, .022, .05, .55, 2), mat, P[q] - [0, .01, 0], up=up[q], spin=r.uniform(0, 360, int(q.sum())), scale=np.stack([s ** .6 * w, s, s ** .6 * w], 1)[q], color=c[q], node=node, shadow=False)


def _reeds(S, P, seed=1, h=1.5):
    """reeds and cattails standing in shallow water at points P"""
    P = np.asarray(P, float).reshape(-1, 3)
    if not len(P):
        return
    _need(S, "blade")
    r = np.random.default_rng(seed)
    n = len(P)
    j = r.integers(0, 3, n)
    s = r.uniform(.65, 1.15, n) * h
    for k in range(3):
        q = j == k
        S.scatter(G._clump(400 + k, 6, 1.0, .030, .09, .22, 3), "aq_reed", P[q] - [0, .12, 0], up=G._tilt(r, n, .06)[q], spin=r.uniform(0, 360, int(q.sum())), scale=np.stack([s ** .5, s, s ** .5], 1)[q], color=np.stack([r.uniform(.6, 1.05, n), r.uniform(.75, 1.05, n), r.uniform(.6, .9, n)], 1)[q])
    q = r.random(n) < .40
    a = P[q] + np.stack([r.normal(0, .06, n), np.zeros(n), r.normal(0, .06, n)], 1)[q]
    m = int(q.sum())
    up, hh = G._tilt(r, m, .05), s[q] * r.uniform(.85, 1.15, m)
    S.scatter(tube([(0, -.1, 0), (0, .55, 0), (0, 1, 0)], [.006, .005, .003], 5, caps=False), "aq_reed", a, up=up, scale=np.stack([np.ones(m), hh, np.ones(m)], 1), color=(.7, .75, .5))
    u = up / np.linalg.norm(up, axis=1, keepdims=True)
    S.scatter(lathe([(.001, 0), (.013, .012), (.015, .07), (.013, .14), (.001, .155)], 8), "aq_cattail", a + u * (hh * .84)[:, None], up=up)


def _collar(S, m, at, y, flow=None, tail=0.0, wide=.12, mat="aq_foam", node=None, seed=1, lift=.012):
    """foam round something standing in water: m its mesh in world size, at its place, y the water's height there. flow = (x, z) direction of the stream and tail = how far the
    foam trails behind"""
    v = m.v
    ab = v[:, 1] + at[1] - y
    k = np.abs(ab) < max(.05, .10 * float(np.ptp(v[:, 1])))
    if k.sum() < 8:
        return
    q = v[k][:, [0, 2]]
    c = (q.min(0) + q.max(0)) / 2
    n = 40
    a = np.linspace(-math.pi, math.pi, n + 1)
    b = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    d = np.hypot(*(q - c).T)
    R = np.array([d[np.abs((b - z + math.pi) % (2 * math.pi) - math.pi) < .16].max(initial=0) for z in a[:-1]])
    if (R > 0).sum() < 6:
        return
    R = np.interp(a[:-1], a[:-1][R > 0], R[R > 0], period=2 * math.pi)
    R = (R + np.roll(R, 1) + np.roll(R, -1)) / 3
    r = np.random.default_rng(seed + 5)
    o = wide * (.7 + .6 * r.random(n))
    o = (o + np.roll(o, 1)) / 2
    if flow is not None:
        f = math.atan2(flow[1], flow[0])
        z = np.abs((a[:-1] - f + math.pi) % (2 * math.pi) - math.pi)
        o = o * (1 + .5 * (z > 2.2)) + tail * (np.exp(-(z / .30) ** 2) + .35 * np.exp(-((z - .62) / .16) ** 2))
    R, o = np.r_[R, R[:1]], np.r_[o, o[:1]]
    u = np.stack([np.cos(a), np.sin(a)], 1)
    rows = np.array([c + u * (R - .06 * R.max() + (o + .06 * R.max()) * g)[:, None] for g in (0, .25, .55, 1)])
    g = G._up(sheet(np.stack([rows[..., 0], np.full(rows.shape[:2], y - at[1] + lift), rows[..., 1]], 2)))
    arc = np.r_[0, np.cumsum(R[1:] * 2 * math.pi / n)]
    k = max(1, round(arc[-1] / 1.3))
    g.uv = np.stack([np.tile(arc / arc[-1] * k, 4), np.repeat([.80, .55, .32, .02], n + 1)], 1)
    S.add(g, mat, at if node is None else (0, 0, 0), node=node, shadow=False)


# ---------------------------------------------------------------- 2: a river
RIM = .42                                                         # how far the water of a river lies under the land


def _half(s, w):
    """half width of a river at s metres along it; it is never quite even"""
    return w / 2 * (1 + .07 * np.sin(s / w * 1.7) + .05 * np.sin(s / w * 3.1 + 1))


def _bs(w):
    """banks of a narrow stream are narrower too"""
    return float(np.clip(.36 + .128 * w, .45, 1.0))


def _level(p, r, hw, H, rim=RIM):
    """height of the water along a river in uneven land: under the lower bank, never running uphill"""
    y = np.min([H(p[:, 0] + r[:, 0] * q, p[:, 1] + r[:, 1] * q) for q in (-hw - .9, -hw * .5, 0 * hw, hw * .5, hw + .9)], 0)
    k = max(3, len(y) // 40 * 2 + 1)
    y = np.minimum.accumulate(np.convolve(np.pad(y, k // 2, mode="edge"), np.ones(k) / k, "valid"))
    return y - rim


def river_cut(path, w=6.0, depth=.7, H=None, rim=RIM):
    """how much a place must lower its own land for river(): returns g(x, z) -> metres. Use it like this, with the same path, w and depth for both:
        cut = streams.river_cut(PATH, 6.0, .7, land)          # land(x, z) = the height before the cut (leave it out for level land at 0)
        def ground(x, z): return land(x, z) - cut(x, z)       # build the ground sheet from this one, points about 1 m apart are fine
        streams.river(S, PATH, 6.0, H=land)                   # the river gets the land BEFORE the cut and lays its own bed and banks into the gap
    For a brook use stream_cut the same way with stream().
    The gap is wider and deeper than the river's own bed, so the coarse ground never shows through; the banks reach .9 m over its edge"""
    H = H or G._flat
    p, t, r, s, _ = G._path(path, .3)
    hw = _half(s, w)
    lev, bs = _level(p, r, hw, H, rim), _bs(w)

    def g(x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        d, i, _ = _near(x, z, p)
        e = (d - hw[i]) / bs
        h = H(x, z)
        k = 1 - np.clip((e - .30) / .75, 0, 1)
        return np.where(e < 1.05, np.maximum(h - (lev[i] - depth - .40), 0) * k, 0.0)
    return g


def _stone_spots(r, s, bend, hw, w, every, lo=.15):
    """where stones lie in a stream: metres along, share of the half width (-1..1), size"""
    out = []
    n = int(s[-1] / every)
    for _ in range(n):
        k = int(r.integers(2, len(s) - 2))
        a = r.choice([-1, 1]) * (1 - abs(r.normal(0, .34)))
        q = np.clip(r.gamma(2.2, .12), lo * .8, .62) * (w / 6) ** .55
        if all(math.hypot(s[k] - o[1], (a - o[2]) * hw[k]) > (q + o[3]) * 1.25 for o in out):
            out.append((k, s[k], a, q))
    return out


def _channel(S, path, w, H, depth, flow, tone, banks, stones, seed, land, raised, rock, grass, step=.25, rim=RIM, stairs=False, still=None):
    """the work behind river and stream"""
    r = np.random.default_rng(seed * 17 + 3)
    raised = (H is None) if raised is None else raised
    p, t, rt, s, bend = G._path(path, step)
    n = len(s)
    hw = _half(s, w)
    bs = _bs(w)
    lev = np.full(n, still or .17) if raised else _level(p, rt, hw, H or G._flat, rim)
    drops = []
    if stairs:
        lev, drops = _stairs(s, lev + (s[-1] - s) * .030 - .05 if raised else lev, seed)
    dep = min(depth, .145) if raised else depth
    bk = int(3 / step)
    bend = np.convolve(np.pad(bend, bk, mode="edge"), np.ones(2 * bk + 1) / (2 * bk + 1), "valid")
    _need(S, "bed", "gravel", "bank", "foam", "land_" + land)
    top = (lambda x, z, l: l + .20 * (.4 + .6 * bs)) if raised else (lambda x, z, l: (H or G._flat)(x, z))
    A = np.array([0, .25, .45, .60, .72, .82, .90, .96, 1.0])
    B0 = np.array([.10, .22, .32, .42, .52, .68, 1.0, 1.35] + ([1.9, 2.5] if raised else []))
    B = B0 * bs
    bar = {}
    for sd in (-1, 1):
        inner = _ss((bend * sd * w / 2 - .10) / .35) * np.clip(s / 2, 0, 1)
        bar[sd] = inner
        qa = hw[:, None] * A[None]
        ya = lev[:, None] - dep * _ss((1 - A[None]) / .62)
        k = inner[:, None] * np.exp(-((A[None] - .84) / .20) ** 2)
        ya = ya * (1 - k) + (lev[:, None] + .06 + .05 * np.sin(s * .9)[:, None]) * k
        jig = (.34 * (G.vn(s, s * 0 + sd * 5, 1.7, seed) - .5) + .20 * (G.vn(s, s * 0 + sd * 9, .55, seed) - .5)) * bs
        out = np.interp(B0, [.12, .42, 9], [0, 1, 1])
        qb = hw[:, None] + B[None] + jig[:, None] * out[None]
        X = p[:, None, :] + rt[:, None, :] * (sd * qb)[..., None]
        T_ = np.stack([top(X[:, j, 0], X[:, j, 1], lev) for j in range(len(B))], 1)
        if raised:
            sl = np.interp(B0, [.68, 1.0, 1.35, 1.9, 2.5], [1, .90, .62, .22, 0])
            T_ = T_ * sl[None] - .03 * (B0[None] >= 2.5)
        else:
            T_ = T_ + np.interp(B0, [.5, .68, 1.0, 1.35], [0, .035, .035, -.05])[None]
        lo = lev[:, None]
        yb = np.where(B0[None] < .3, lo + B[None] * .22, lo + .05 + (T_ - lo - .05) * np.interp(B0, [.22, .32, .42, .52, .68], [0, .32, .80, .98, 1.0])[None])
        rough = lambda q, y, a: y + a * (G.vn(p[:, 0][:, None] + rt[:, 0][:, None] * sd * q, p[:, 1][:, None] + rt[:, 1][:, None] * sd * q, .8, seed + 2) - .5)
        ya, yb = rough(qa, ya, .05 if not raised else .02), rough(qb, yb, .04)
        if raised:
            yb = np.where(B0[None] >= 2.4, -.03, np.maximum(yb, .012))
            ya = np.maximum(ya, .014)
        Q, Y = np.hstack([qa, qb[:, :2]]), np.hstack([ya, yb[:, :2]])
        m = _band(p, rt, sd * Q, Y, s[:, None], sd * Q)
        a_, b_ = _cut(m, m.v[:, 1] - np.repeat(lev, Q.shape[1]) - .035 - .03 * np.sin(m.v[:, 0] * 5) * np.sin(m.v[:, 2] * 4))
        S.add(b_, "aq_bed", shadow=False)
        if a_ is not None:
            S.add(a_, "aq_gravel", shadow=False)
        if banks:
            c0, c1 = 1, 6                                         # the cut earth
            S.add(_band(p, rt, sd * qb[:, c0:c1], yb[:, c0:c1], s[:, None] / 2.6, np.array([[.02, .34, .66, .90, 1.0]])), "aq_bank")
            k1 = len(B) - 2
            S.add(_band(p, rt, sd * qb[:, 5:k1 + 1], yb[:, 5:k1 + 1], s[:, None], sd * qb[:, 5:k1 + 1]), "aq_land_" + land, shadow=False)
            S.add(_band(p, rt, sd * qb[:, k1:], yb[:, k1:], s[:, None] / 1.6, np.array([[.02, .98]])), "aq_verge_" + land, shadow=False)
            if land == "grass" and grass > 0:
                m_ = int(s[-1] * (30 + 40 * bs) * grass)
                i, f = r.integers(0, n, m_), r.uniform(0, 1, m_) ** 1.9
                b = (.44 + f * (1.6 if raised else 1.0)) * bs
                q = hw[i] + b + jig[i]
                yy = np.array([np.interp(b_, B, yb[k_]) for b_, k_ in zip(b, i)])
                P = np.stack([p[i, 0] + rt[i, 0] * sd * q, yy, p[i, 1] + rt[i, 1] * sd * q], 1)
                P[:, [0, 2]] += r.uniform(-.12, .12, (m_, 2))
                _tufts(S, P, .19 * (.5 + .5 * bs), seed + sd, lean=-rt[i] * sd * (.95 * np.exp(-f * 14))[:, None])
            R_ = []                                               # roots that hang out of the bank
            for _ in range(int(s[-1] * .8)):
                i = int(r.integers(1, n - 1))
                if inner[i] > .5:
                    continue
                q0, y1 = hw[i] + .50 * bs + jig[i], float(yb[i, 4])
                e = r.uniform(.10, .30) * bs
                L = [(q0, y1 - .02, 0), (q0 - e * .8, y1 - .03, r.normal(0, .06)), (q0 - e * 1.1, y1 - .08 - e * .3, r.normal(0, .10)), (q0 - e * 1.0, max(lev[i] - .02, y1 - .16 - e), r.normal(0, .14))]
                R_.append(tube([(p[i, 0] + rt[i, 0] * sd * a + t[i, 0] * c, y, p[i, 1] + rt[i, 1] * sd * a + t[i, 1] * c) for a, y, c in L], np.array([.016, .013, .009, .003]) * r.uniform(.6, 1.5), 5, caps=False))
            if R_:
                _need(S, "root")
                S.add(G._stack(R_), "aq_root")
    # the water: a dark sheet that hides feet and hulls, the painted surface over it
    k = np.array([-.48, 0, .48])
    S.add(_band(p, rt, hw[:, None] * k[None], lev[:, None] - .035, s[:, None], k[None]), _body(S, tone), shadow=False)
    u = np.linspace(-1, 1, 17)
    Q = hw[:, None] * 1.035 * u[None]
    X = p[:, None, :] + rt[:, None, :] * Q[..., None]
    rip = (.016 * np.sin(s * 3.1)[:, None] * np.sin(u * 4 + s[:, None] * .7) + .05 * (G.vn(X[..., 0], X[..., 1], .9, seed + 4) - .5)) * (1 - u[None] ** 4) * (.6 if raised else 1)
    S.add(_band(p, rt, Q, lev[:, None] + rip, (u[None] + 1) / 2, s[:, None] / (2 * w)), _run_mat(S, tone, flow), shadow=False)
    for j, (i, dh) in enumerate(drops):
        _drop(S, p, t, rt, s, hw, lev, i, dh, rock, seed * 9 + j)
    # stones, with the foam that trails behind them
    if stones > 0:
        for j, (i, _, a, q) in enumerate(_stone_spots(r, s, bend, hw, w, 1.25 / stones / (6 / w) ** .3)):
            if any(abs(s[i] - s[k_]) < .5 for k_, _ in drops):
                continue
            x, z = p[i] + rt[i] * a * hw[i]
            m = _boulder_mesh(rock, q, seed * 50 + j, 4)
            y = lev[i] - .10 - .12 * q
            at = (x, y, z)
            _set_rock(S, m, rock, at, .35 if j % 3 == 0 else 0, j, None, lev[i] - y + .05, skin=False)
            if abs(a) < .93:
                _collar(S, m, at, lev[i], t[i], (1.0 + 2.2 * flow) * q * 1.7, .07 + .10 * q, seed=j)
        for sd in (-1, 1):                                        # pebbles on the bars and along the edges
            f = lambda x, z: _edge(x, z, p, hw, sd)
            box_ = (p[:, 0].min() - w, p[:, 0].max() + w, p[:, 1].min() - w, p[:, 1].max() + w)

            def at_y(x, z, sd=sd):
                d, i, _ = _near(x, z, p)
                a = d / hw[i]
                k = bar[sd][i] * np.exp(-((a - .84) / .20) ** 2)
                y = np.where(a < 1, lev[i] - dep * _ss((1 - a) / .62), lev[i] + (d - hw[i]) * .22)
                return np.where(a < 1, np.maximum(y, .014 if raised else -99) * (1 - k) + (lev[i] + .06 + .05 * np.sin(s[i] * .9)) * k, y) + .004
            area = (box_[1] - box_[0]) * (box_[3] - box_[2])
            want = lambda x, z: (lambda d, i, q: (q == sd) & (d < hw[i] + .24 * bs) & (d > hw[i] * (.93 - .28 * bar[sd][i])))(*_near(x, z, p))
            _sprinkle(S, want, box_, s[-1] * (.20 + .06 * w), area, 60 * stones / bs, at_y, seed + sd, (.018 * bs ** .5, .085 * bs))
    q = lambda x, z: lev[_near(x, z, p)[1]]
    k = np.unique(np.linspace(0, n - 1, max(2, int(s[-1] / 2))).astype(int))
    return dict(level=q, drops=[(round(float(p[i, 0]), 2), round(float(lev[i]), 3), round(float(p[i, 1]), 2)) for i, _ in drops], line=[(round(float(p[i, 0]), 2), round(float(lev[i]), 3), round(float(p[i, 1]), 2)) for i in k], width=w, length=round(float(s[-1]), 2))


def river(S, path, w=6.0, H=None, depth=.7, flow=.25, tone="green", banks=True, stones=1.0, seed=1, land="grass", raised=None, rock="granite", grass=1.0):
    """a river along (x, z) points, listed down the stream; let both ends run out of the picture and keep bends wider than w. w = width of the water, flow = tiles per second.
    tone: green, blue, brown, turquoise, slate, night. H = the land before the cut (see river_cut); without H it lies on flat ground at 0 between low banks (raised).
    raised=False: flat ground that the place has cut itself. banks: earth banks with roots and a lip of land ("grass", "sand", "soil", "snow"). stones: how many (0 none).
    Returns level(x, z) = height of the water, and line = [(x, y, z)...] down the middle"""
    return _channel(S, path, w, H, depth, flow, tone, banks, stones, seed, land, raised, rock, grass)


def _stairs(s, lev, seed):
    """turns an even slope into pools with small falls between them: heights, and where each fall is and how deep"""
    r = np.random.default_rng(seed + 60)
    cut, a = [], r.uniform(1.6, 2.6)
    while a < s[-1] - 1.0:
        cut.append(a)
        a += r.uniform(2.2, 3.8)
    y, D = np.array(lev, float), []
    e = np.r_[0, cut, s[-1] + 1]
    pool = [float(np.min(lev[(s >= a - 1e-6) & (s <= b + 1e-6)])) for a, b in zip(e[:-1], e[1:])]
    y[:] = pool[0]
    for c, a, b in zip(cut, pool[:-1], pool[1:]):
        y -= (a - b) * _ss((s - c) / .20)
        if a - b > .025:
            D.append((int(np.argmin(np.abs(s - c))), a - b))
    return y, D


def _drop(S, p, t, rt, s, hw, lev, i, dh, rock, seed):
    """one small fall: a sill of stones, the water sliding over it, white water below"""
    r = np.random.default_rng(seed)
    n = max(4, int(hw[i] * 2 / .26))
    for k in range(n):
        a = -1.08 + 2.16 * (k + .5) / n + r.normal(0, .03)
        q = r.uniform(.10, .17) * (1 + .8 * max(0, abs(a) - .6))
        j = max(0, i - 1)
        x, z = p[j] + rt[j] * a * hw[i] + t[j] * r.normal(-.02, .04)
        m = _boulder_mesh(rock, q, seed * 7 + k, 3)
        up = r.uniform(.03, .10) if k % 3 == seed % 3 else r.uniform(-.05, .012)
        _set_rock(S, m, rock, (x, lev[max(0, i - 2)] - float(m.v[:, 1].max()) + up + .06 * max(0, abs(a) - .5), z), 0, k, None, 9.0, skin=False)
    _fall_mats(S)
    j = np.nonzero((s > s[i] - .10) & (s < s[i] + .30))[0]
    u = np.linspace(-.94, .94, 9)
    v = (s[j] - s[j[0]]) / .8
    S.add(_band(p[j], rt[j], hw[j][:, None] * u[None], lev[j][:, None] + .016, u[None] * hw[i] / 1.2 + seed * .37, -v[:, None]), "aq_fall", shadow=False)
    j = np.nonzero((s > s[i] + .12) & (s < s[i] + .12 + min(1.0, .40 + 2.4 * dh)))[0]
    if len(j) > 2:
        v = 1 - (s[j] - s[j[0]]) / (s[j[-1]] - s[j[0]])
        S.add(_band(p[j], rt[j], hw[j][:, None] * u[None], lev[j][:, None] + .022, u[None] * hw[i] / 1.1, .03 + .90 * v[:, None] * (1 - .25 * np.abs(u[None]))), "aq_foam", shadow=False)


STREAM_RIM = .24


def stream_cut(path, w=1.4, H=None):
    """how much a place must lower its own land for stream(): g(x, z) -> metres, used like river_cut with the same path, w and H"""
    return river_cut(path, w, .30, H, STREAM_RIM)


def stream(S, path, w=1.4, H=None, seed=1, tone="turquoise", flow=.35, steps=True, stones=1.0, land="grass", raised=None, rock="granite", grass=1.0):
    """a small brook, its points listed down the stream: pools with little falls between them, stepping stones across it halfway (steps), pebbles, low banks.
    H = the land before the cut (see stream_cut); without H it lies on flat ground, a little higher upstream. Returns level(x, z), line, drops and steps = tops of the stepping stones"""
    out = _channel(S, path, w, H, .30, flow, tone, True, stones, seed, land, raised, rock, grass, .10, STREAM_RIM, True)
    out["steps"] = []
    if steps:
        p, t, rt, s, _ = G._path(path, .10)
        i = int(np.argmin(np.abs(s - s[-1] * .5)))
        d = [np.hypot(p[i, 0] - q[0], p[i, 1] - q[2]) for q in out["drops"]]
        if d and min(d) < .9:                                     # not on top of a fall
            i = min(len(s) - 2, i + int(1.2 / .10))
        hw = _half(s, w)[i]
        n = max(2, int(round(2 * hw / .52)))
        r = np.random.default_rng(seed + 77)
        for k in range(n + 2):
            a = -hw - .30 + (2 * hw + .60) * k / (n + 1)
            x, z = p[i] + rt[i] * a + t[i] * r.normal(0, .06)
            q = r.uniform(.21, .26)
            m = _flatstone(seed * 3 + k).move((0, 0, 0), (0, float(r.uniform(0, 360)), 0), q)
            y = float(out["level"](np.array([x]), np.array([z]))[0]) + (.09 if 0 < k <= n else .13)
            _set_rock(S, m, rock, (x, y, z), 0, k, None, -.05 if 0 < k <= n else None, skin=False)
            if 0 < k <= n:
                _collar(S, m, (x, y, z), y - .09, t[i], .30, .05, seed=k)
            out["steps"].append((round(float(x), 2), round(y, 3), round(float(z), 2)))
    return out


def _flatstone(seed):
    """a slab one can step on: 1 m in half width, its level top at y = 0"""
    m = _rock("granite", 60 + seed % 8, 3)
    v = m.v * [1.0, 1.0, .86]
    y = v[:, 1] - .10
    y = np.where(y > -.12, -.12 + .12 * np.tanh((y + .12) / .12) * .95 + .04 * v[:, 0], y)
    return _boxed(_crisp(Mesh(v * [1, 0, 1] + y[:, None] * [0, 1, 0], m.i), 40))


def river_meadow(S, path, w=6.0, depth=.7, box_=(-30, 30, -30, 30), base=0.0, land="grass", step=.5, **k):
    """a ready piece of land with a river sunk into it: a sheet over box_ = (x0, x1, z0, z1), gently rolling, `base` metres high, cut open for the river; k = settings of river().
    Returns the measures of river() and land(x, z) = the height people stand on"""
    _need(S, "land_" + land)
    f = lambda x, z: base + .18 * np.sin(np.asarray(x, float) * .21 + 1) * np.sin(np.asarray(z, float) * .17) + .06 * np.sin(np.asarray(x, float) * .6 + np.asarray(z, float) * .4)
    cut = river_cut(path, w, depth, f)
    X, Z = np.meshgrid(np.linspace(box_[0], box_[1], int((box_[1] - box_[0]) / step) + 1), np.linspace(box_[2], box_[3], int((box_[3] - box_[2]) / step) + 1))
    g = lambda x, z: f(x, z) - cut(x, z)
    m = G._up(sheet(np.stack([X, g(X, Z), Z], 2)))
    m.uv = m.v[:, [0, 2]] @ np.array([[.83, .56], [-.56, .83]])
    S.add(m, "aq_land_" + land, shadow=False)
    out = river(S, path, w, f, depth, land=land, **k)
    out["land"] = g
    return out


def _edge(x, z, p, hw, sd):
    d, i, q = _near(x, z, p)
    return (d - hw[i]) * (q == sd)


def _sprinkle(S, inside, box_, wanted, area, per, H, seed, size, kind="river", wet=False):
    """pebbles inside a narrow shape: about `per` of them on every square metre of it (wanted = its area)"""
    n = int(wanted * per)
    r = np.random.default_rng(seed + 900)
    X, Z = np.zeros(0), np.zeros(0)
    for _ in range(12):
        m = int(min(400000, n * area / max(wanted, .1) * .6)) + 100
        x, z = r.uniform(box_[0], box_[1], m), r.uniform(box_[2], box_[3], m)
        k = np.asarray(inside(x, z), bool)
        X, Z = np.r_[X, x[k]], np.r_[Z, z[k]]
        if len(X) >= n:
            break
    X, Z = X[:n], Z[:n]
    if len(X):
        _pebble_set(S, X, Z, H(X, Z), r, size, kind, wet)


# ---------------------------------------------------------------- 3: a lake, 10: a pond
def _outline(at, rx, rz, seed):
    """an uneven oval: returns f(angle) = its size (about 1), and e(x, z) = metres inside its edge (below 0 = outside)"""
    r = np.random.default_rng(seed * 41 + 7)
    ph, am = r.uniform(0, 6.28, 5), np.array([.10, .075, .05, .030, .016]) * r.uniform(.7, 1.2, 5)
    f = lambda a: 1 + sum(m * np.sin(k * a + q) for k, m, q in zip((2, 3, 5, 8, 13), am, ph))

    def e(x, z):
        dx, dz = np.asarray(x, float) - at[0], np.asarray(z, float) - at[-1]
        rho = np.hypot(dx / rx, dz / rz) + 1e-9
        return (f(np.arctan2(dz / rz, dx / rx)) - rho) * np.maximum(np.hypot(dx, dz), 1e-6) / rho
    return f, e


LAKE_RIM = .30


def _lake_level(at, rx, rz, seed, H):
    f, _ = _outline(at, rx, rz, seed)
    a = np.linspace(0, 2 * math.pi, 120)
    return float(min(H(at[0] + np.cos(a) * (rx * f(a) + q), at[-1] + np.sin(a) * (rz * f(a) + q)).min() for q in (.3, 1.8))) - LAKE_RIM


def lake_cut(at=(0, 0, 0), rx=30, rz=20, H=None, depth=1.2, seed=1):
    """how much a place must lower its own land for lake() or pond(): g(x, z) -> metres. ground(x, z) = land(x, z) - g(x, z); give lake() the same at, rx, rz, seed and H=land"""
    H = H or G._flat
    k = _lake_scale(rx, rz)
    lev, (_, e) = _lake_level(at, rx, rz, seed, H), _outline(at, rx, rz, seed)

    def g(x, z):
        q, h = e(x, z), H(x, z)
        return np.maximum(h - (lev - depth - .4), 0) * np.clip((q / k + 1.5) / 1.1, 0, 1)
    return g


def _lake_scale(rx, rz):
    return float(np.clip(min(rx, rz) / 9.0, .30, 1.0))


def lake(S, at=(0, 0, 0), rx=30, rz=20, H=None, tone="blue", seed=1, shore="pebble", land="grass", depth=1.2, stones=1.0, raised=None, gap=None, still=None):
    """calm water with an uneven outline, rx and rz = half its width and length: pale shallow rim over a visible bed, ripples, a wet band on the shore.
    shore: pebble, sand, reed (muddy, with reeds and cattails), mud. land = what grows round it (grass, sand, soil, snow). H = the land before the cut (see lake_cut);
    without H it lies on flat ground at 0 between low banks. gap = (angle, half width) in degrees leaves the bank open for a stream that runs out there (0 = towards +x, 90 = towards +z); still = height of the water over the ground
    (flat ground only). Returns level = height of the water, inside(x, z) = metres inside the edge"""
    at = tuple(float(q) for q in (at if len(at) == 3 else (at[0], 0.0, at[1])))
    r = np.random.default_rng(seed * 19 + 11)
    raised = (H is None) if raised is None else raised
    k, (f, e) = _lake_scale(rx, rz), _outline(at, rx, rz, seed)
    lev = at[1] + (still or .13) if raised else _lake_level(at, rx, rz, seed, H or G._flat)
    dep = .11 if raised else depth
    n = max(48, int(math.pi * (rx + rz) / (.40 * max(k, .5))))
    a = np.linspace(0, 2 * math.pi, n + 1)
    d = np.stack([np.cos(a) * rx, np.sin(a) * rz], 1)
    p = np.array([at[0], at[2]]) + d * f(a)[:, None]
    L = np.linalg.norm(d, axis=1, keepdims=True)
    out = d / L                                                   # radial; e counts metres along it
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    P = lambda q: p[:, None, :] + out[:, None, :] * np.broadcast_to(q, (n + 1, np.shape(q)[-1]))[..., None]
    turns = lambda metres: s / s[-1] * max(1, round(s[-1] / metres))

    def ring(q, y, u, v):
        X = P(q)
        m = G._up(sheet(np.stack([X[..., 0], np.broadcast_to(y, X.shape[:2]), X[..., 1]], 2)))
        m.uv = np.stack([np.broadcast_to(u, X.shape[:2]), np.broadcast_to(v, X.shape[:2])], 2).reshape(-1, 2)
        return m
    wide = {"sand": 1.7, "pebble": 1.0}.get(shore, .55)           # how wide the bare shore is
    top = .15 if raised else LAKE_RIM
    B = np.array([0, .16, .36, .62, .85, 1.0]) * wide * k
    jig = (.5 * (G.vn(p[:, 0], p[:, 1], 2.6, seed) - .5) + .24 * (G.vn(p[:, 0], p[:, 1], .8, seed + 1) - .5))[:, None] * k
    qb = B[None] + jig * np.linspace(0, 1, 6)[None] ** 2
    hgt = lambda q: (H or G._flat)(P(q)[..., 0], P(q)[..., 1])
    lo = np.array([-.012, .035, .075, .115, .135, .15])[None] / .15 * top * (.75 if shore == "sand" else 1)
    yb = lev + (lo if raised else lo * (hgt(qb) + .03 - lev) / top)
    E = np.array([0, .25, .6, 1.1, 1.8, 2.8, 4.0, 5.6]) * k
    ye = lev - .012 - dep * _ss(E / (4.6 * k))[None] + np.zeros((n + 1, 1))
    nz = lambda q, y, m: y + m * (G.vn(P(q)[..., 0], P(q)[..., 1], .7, seed + 2) - .5)
    ye, yb = nz(-E[None], ye, .015 if raised else .05), nz(qb, yb, .02)
    if raised:
        ye = np.maximum(ye, at[1] + .012)
    shut = np.ones((n + 1, 1))
    if gap:
        o = np.abs((np.degrees(np.arctan2(p[:, 1] - at[2], p[:, 0] - at[0])) - gap[0] + 180) % 360 - 180)[:, None]
        shut = _ss((o - gap[1]) / (.35 * gap[1] + 4))
        yb = np.minimum(yb, at[1] - .04 + (yb - at[1] + .04) * shut)
    bed, dry = {"sand": ("sandwet", "sand"), "pebble": ("bed", "gravel")}.get(shore, ("mud", "mud"))
    _need(S, bed, dry, "damp", "land_" + land)
    X = P(-E[None])
    m = ring(-E[None], ye, 0, 0)
    m.uv = m.v[:, [0, 2]].copy()
    S.add(m, "aq_" + bed, shadow=False)
    m = ring(qb, yb, 0, 0)
    m.uv = m.v[:, [0, 2]].copy()
    S.add(m, "aq_" + dry, shadow=False)
    # from the shore up to the land round it, fading out over it
    D = (np.array([0, .10, .35, .8, 1.3, 2.0]) if raised else np.array([0, .10, .30, .55, .9])) * max(k, .5)
    qd = qb[:, -1:] + D[None]
    if raised:
        yd = yb[:, -1:] + np.array([[0, .055, .06, .03, -.05, -.20]]) + (at[1] - yb[:, -1:]) * np.array([[0, 0, .10, .45, .80, 1.0]])
        yd[:, -1] = at[1] - .03
        yd = at[1] - .05 + (yd - at[1] + .05) * shut
    else:
        yd = np.hstack([yb[:, -1:], hgt(qd[:, 1:]) + np.array([[.05, .045, .03, -.05]])])
    S.add(ring(qd[:, :-1], yd[:, :-1], turns(2.6) [:, None] * 2.6, D[None, :-1]), "aq_land_" + land, shadow=False)
    # water: dark sheet, open surface, pale rim over it
    c = np.linspace(0, 1, max(6, int(max(rx, rz) / 1.5)))
    Q = E[4] * .82 + (np.linalg.norm(p - [at[0], at[2]], axis=1)[:, None] - E[4] * .82) * c[None] ** 1.0
    m = ring(-Q * .9999, lev, 0, 0)
    x, z = m.v[:, 0], m.v[:, 2]
    h = .030 * k * (G.vn(x, z, 2.4, seed + 5) - .5) * np.repeat(c[None] > .02, n + 1, 0).ravel()
    m = G._up(Mesh(m.v + np.stack([h * 0, h, h * 0], 1), m.i, None, np.stack([.9 * x - .43 * z + 1.2 * np.sin(z * .19), .43 * x + .9 * z + 1.2 * np.sin(x * .17)], 1)))
    water, rim = _lake_mats(S, tone)
    S.add(Mesh(m.v - [0, .03, 0], m.i, m.n, m.uv), _body(S, tone), shadow=False)
    S.add(m, water, shadow=False)
    v = np.linspace(0, 1, 14)
    S.add(ring(-(v[None] * 4.6 * k - .10 * k), lev + .016 + .010 * np.sin(turns(3.0) * 6.283)[:, None] * v[None], turns(8.0 * k)[:, None], v[None]), rim, shadow=False)
    v = np.array([0, .25, .5, .75, 1.0])
    qv = -.10 * k + v * wide * k * .85
    yv = np.array([np.interp(qv, np.r_[-E[1], qb[i]], np.r_[ye[i, 1], yb[i]]) for i in range(n + 1)])
    S.add(ring(np.broadcast_to(qv, (n + 1, 5)), yv + .011, turns(2.5)[:, None], np.clip(v, .01, .98)[None]), "aq_damp", shadow=False)
    S.add(ring(qd[:, -2:], yd[:, -2:], turns(1.6)[:, None], np.array([[.02, .98]])), "aq_verge_" + land, shadow=False)
    if land == "grass":
        m_ = int(s[-1] * 48 * max(k, .5))
        i, g = r.integers(0, n, m_), r.uniform(0, 1, m_) ** 1.7
        i, g = i[shut[i, 0] > .8], g[shut[i, 0] > .8]
        m_ = len(i)
        q = g * D[-1] * .92
        X = p[i] + out[i] * (qb[i, -1] + q)[:, None] + r.uniform(-.1, .1, (m_, 2))
        y = np.array([np.interp(b, D, yd[j]) for b, j in zip(q, i)])
        _tufts(S, np.stack([X[:, 0], y, X[:, 1]], 1), .19 * (.6 + .4 * k), seed, lean=-out[i] * (.7 * np.exp(-g * 14))[:, None])

    def ground(x, z):
        q = e(x, z)
        return np.where(q > 0, np.maximum(lev - .012 - dep * _ss(q / (4.6 * k)), at[1] + .012 if raised else -99), lev + np.interp(-q, B, lo[0] if raised else lo[0]))
    box_ = (p[:, 0].min() - 2, p[:, 0].max() + 2, p[:, 1].min() - 2, p[:, 1].max() + 2)
    area = (box_[1] - box_[0]) * (box_[3] - box_[2])
    if shore == "pebble" or shore == "mud":
        _sprinkle(S, lambda x, z: (lambda q: (q > -wide * k * .9) & (q < .75 * k))(e(x, z)), box_, s[-1] * (wide + .7) * k, area, (52 if shore == "pebble" else 9) / max(k, .5), ground, seed, (.018 * k ** .5, .085 * k ** .6))
    if shore == "reed":                                           # beds of reeds with gaps between them
        m_ = int(s[-1] * 13)
        i = r.integers(0, n, m_)
        i = i[(G.vn(s[i], s[i] * 0, 7.0, seed + 8) > .47) & (shut[i, 0] > .8)]
        q = r.uniform(-1.5, .25, len(i)) * max(k, .6)
        X = p[i] + out[i] * q[:, None] + r.normal(0, .08, (len(i), 2))
        _reeds(S, np.stack([X[:, 0], lev + 0 * q, X[:, 1]], 1), seed)
    _need(S, "foam")
    m_ = int(round(s[-1] / 7.0 * stones / max(k, .45)))
    for j in range(m_):
        i = int(r.integers(0, n))
        if shut[i, 0] < .9:
            continue
        g = float(np.clip(r.gamma(2.4, .14), .17, .75)) * k ** .45
        x, z = p[i] - out[i] * r.uniform(-.4, 1.0) * k
        y = float(ground(np.array([x]), np.array([z]))[0])
        y = max(y - .08 * g, lev - .20 * g)
        m = _boulder_mesh("granite", g, seed * 30 + j, 4)
        _set_rock(S, m, "granite", (x, y, z), .45 if j % 2 else .15, j, None, lev - y + .035, skin=False)
        _collar(S, m, (x, y, z), lev, None, 0, .035, seed=j, lift=.024)
    return dict(level=round(lev, 3), inside=e, ground=ground, rx=rx, rz=rz)


def pond(S, at=(0, 0, 0), r=4.0, H=None, seed=1, tone="green", land="grass", stones=1.0, raised=None):
    """a small still pond with a muddy rim, a few mossy stones and pebbles; r = half width. H = the land before the cut (use lake_cut(at, r, r * .82, H, .7, seed)). Returns level, inside(x, z)"""
    return lake(S, at, r, r * .82, H, tone, seed, "mud", land, .7, stones, raised)


# ---------------------------------------------------------------- falling water: picture
def tex_fall(n=1024, seed=111, body="#4fa3bd", light="#bfeaf0", foam="#fafffe"):
    """a sheet of falling water, RGBA: long white threads down the picture, clear gaps between them, thinner to both sides"""
    w = n
    th = lambda k, a, sd: cv2.resize(T.noise(n, k, sd, 3)[:max(4, n // a)], (w, n), interpolation=cv2.INTER_CUBIC)
    y, x = np.mgrid[0:n, 0:w].astype(np.float32)
    wave = 14 * np.sin(y / n * 2 * math.pi * 2 + x * .012) + 7 * np.sin(y / n * 2 * math.pi * 5 + x * .03)
    a = np.clip(.52 * th(26, 8, seed) + .48 * th(70, 8, seed + 1), 0, 1)
    a = .5 * (a + np.roll(a, n // 2, 0)[::-1])                    # the tile closes on itself up and down
    a = _wrap(a.astype(np.float32), x + wave, y)
    b = T.noise(n, 13, seed + 3, 4)
    t = np.clip((a - .36) / .34 + .42 * (b - .5), 0, 1)
    c = T.paint(light, body, foam, t)
    return np.dstack([T.done(c), T.done(np.clip(.34 + .75 * t, 0, 1) * 255)])


def _fall_mats(S):
    if "aq_fall" not in S.mats:
        S.mat("aq_fall", "#ffffff", T.get(S.texdir, "aq_fall", tex_fall), 1.0, .30, alpha=.99, emit=.06, flow=(0, 1.3))


# ---------------------------------------------------------------- 6: a beach
def shore_calm(path, side=1, w=9.0):
    """for ocean(calm=...): lays the sea flat along a beach made by shore() with the same path, side and w, and lets it sink under the land"""
    p, _, _, _, _ = G._path(path, .5)

    def c(x, z):
        d, _, q = _near(x, z, p)
        e = d * q * side
        return np.where(e < 0, np.clip(e / 3.0, -1, 0), _ss((e - w * .75) / (w * 1.8)))
    return c


def _shell(seed):
    """a fan shell 1 m wide, lying on its rim: ribbed, a small ear at the hinge"""
    k = ("shell", seed)
    if k not in _KEEP:
        a = np.linspace(-1.25, 1.25, 23)
        q = np.linspace(.04, 1, 8)
        R = np.outer(q, .50 + .045 * np.cos(a * 11.3) * 1.0) * (1 - .10 * np.abs(a)[None])
        y = .20 * np.sin(np.minimum(q, 1) * math.pi * .93)[:, None] * (1 - .30 * a[None] ** 2) * (1 + .16 * np.cos(a * 11.3)[None] * q[:, None]) + .01
        V = np.stack([R * np.sin(a)[None], y, .42 - R * np.cos(a)[None] * 1.02], 2)
        V[-1, :, 1] = 0
        _KEEP[k] = G._up(sheet(V)) + box(.24, .05, .08, .015).move((0, .01, .43))
    return _KEEP[k]


def _whelk():
    """a small pointed sea snail shell, 1 m long, lying on its side"""
    if "whelk" not in _KEEP:
        pr, y, r_ = [(.001, 0)], .03, .16
        for j in range(6):
            pr += [(r_ * .98, y), (r_ * 1.10, y + r_ * .42), (r_ * .90, y + r_ * .86)]
            y += r_ * .90
            r_ *= .74
        pr += [(.001, y + .05)]
        _KEEP["whelk"] = lathe(pr, 14).move((-.3, .15, 0), (0, 0, -90))
    return _KEEP["whelk"]


def _weed(r, n):
    """ribbons of sea weed washed up in a heap about .6 m wide: flat, ruffled, lying over each other"""
    out = []
    for j in range(n):
        a, L, w = r.uniform(0, 6.28), r.uniform(.25, .60), r.uniform(.012, .026)
        q = np.array([r.normal(0, .10), r.normal(0, .06)])
        P, D = [], []
        for k in range(11):
            P.append(q)
            D.append([math.cos(a), math.sin(a)])
            q = q + np.array(D[-1]) * L / 10
            a += r.normal(0, .42)
        P, D = np.array(P), np.array(D)
        u = np.linspace(0, 1, 11)
        wd = w * np.clip(np.minimum(u * 6 + .25, (1 - u) * 5 + .12), 0, 1) * (1 + .25 * np.sin(u * 31 + j))
        y = .010 + .022 * (j / n) + .016 * np.abs(np.sin(u * 7 + j * 1.7))
        rows = [np.stack([P[:, 0] - D[:, 1] * wd * e, y + .010 * abs(e) * np.sin(u * 24 + j + 2 * e), P[:, 1] + D[:, 0] * wd * e], 1) for e in (-1, 0, 1)]
        out.append(G._up(sheet(np.array(rows))))
    return G._stack(out)


def shore(S, path, side=1, w=9.0, H=None, tone="turquoise", seed=1, y=0.0, beach=14.0, slope=.055, breaker=.26, finds=1.0):
    """where the sea meets a sand beach along a line of (x, z) points = the water's edge; side=1: the sea is on the right-hand side when walking along the line, -1 on the left.
    Seaward w metres of clear shallow water getting deeper, a low breaking wave (breaker = its height, 0 none), lace-like foam lines that creep up and down the wet sand by themselves;
    landward `beach` metres of sand rising by `slope`, the tide line with shells and weed (finds), grass on the low dunes. y = height of the sea; H = the land beyond the beach.
    Put the open sea to it with ocean(S, y, calm=streams.shore_calm(path, side, w)). Returns sand(x, z) = height of the beach"""
    r = np.random.default_rng(seed * 23 + 5)
    p, t, rt, s, _ = G._path(path, .30)
    n, sea = len(s), rt * side
    _need(S, "sand", "sandwet", "damp", "foam", "land_sand")
    d, m, l, f, sh = TONES[tone]
    name = "aq_surf_" + tone
    if name not in S.mats:
        g = lambda q: T.get(S.texdir, f"aq_rim_{tone}_{q}", tex_rim, q, m, l, f, sh)
        S.mat(name, "#ffffff", g("c"), 1.0, .15, alpha=.99, wind=.16, flow=(.004, 0))
        S.mats[name].update(nrm=g("n"), gls=g("g"), bump=1.2)
    cusp = .5 * (G.vn(s, s * 0, 6.0, seed) - .5) + .25 * np.sin(s * .9 + seed)

    def high(q, i=None):                                          # height of the sand; q = metres landward (below 0 = in the sea)
        dune = .55 * _ss((q - beach * .55) / (beach * .40))
        return y + np.where(q > 0, q * slope + dune, q * .085)
    B = np.r_[-w - 4, np.linspace(-w, 0, 8)[:-1], np.linspace(0, beach, 22)]
    X = lambda q: p[:, None, :] - sea[:, None, :] * np.broadcast_to(q, (n, np.shape(q)[-1]))[..., None]
    xy = X(B[None])
    Y = high(B)[None] + .05 * (G.vn(xy[..., 0], xy[..., 1], 1.7, seed) - .5) * _ss((np.abs(B) - .2) / 2)[None] + .30 * (G.vn(xy[..., 0], xy[..., 1], 5.5, seed + 1) - .5) * _ss((B - beach * .5) / (beach * .3))[None]
    if H is not None:
        k = _ss((B - beach * .45) / (beach * .5))[None]
        Y = Y * (1 - k) + (H(xy[..., 0], xy[..., 1]) + .03) * k

    def band(q, h, u, v):
        x = X(q)
        g = G._up(sheet(np.stack([x[..., 0], np.broadcast_to(h, x.shape[:2]), x[..., 1]], 2)))
        g.uv = np.stack([np.broadcast_to(u, x.shape[:2]), np.broadcast_to(v, x.shape[:2])], 2).reshape(-1, 2)
        return g
    g = band(B[None], Y, 0, 0)
    g.uv = g.v[:, [0, 2]].copy()
    a_, b_ = _cut(g, np.repeat(-B[None], n, 0).ravel() + .4)
    S.add(a_, "aq_sandwet", shadow=False)
    S.add(b_, "aq_sand", shadow=False)
    at_ = lambda q: high(q)
    v = np.linspace(0, 1, 6)
    S.add(band((1.9 + cusp)[:, None] * v[None] - .5 * (1 - v[None]), at_((1.9 + cusp)[:, None] * v[None] - .5 * (1 - v[None])) + .014 + .02 * v[None] * (1 - v[None]), s[:, None] / 3.0, np.clip(v, .02, .98)[None]), "aq_damp", shadow=False)
    # the shallow water with a low wave running in
    v = np.linspace(0, 1, 40)
    q = -(v * (w + 1.3) - 1.3)
    eb = w * .56 + .9 * (G.vn(s, s * 0 + 7, 9.0, seed + 3) - .5) * 2
    hb = breaker * np.clip(G.vn(s, s * 0 + 3, 7.0, seed + 4) * 2.5 - .70, 0, 1.15)
    ridge = lambda q: hb[:, None] * np.where(-q > eb[:, None], np.exp(-((-q - eb[:, None]) / 1.25) ** 2), np.exp(-((-q - eb[:, None]) / .42) ** 2))
    lap = .012 * np.sin(s * 1.7)[:, None] * np.sin(q * 2.2)[None]
    S.add(band(q[None], y + .012 + ridge(q[None]) + lap, s[:, None] / 7.0, v[None]), name, shadow=False)
    if breaker > 0:                                               # white water tumbling down its front
        u = np.linspace(0, 1, 9)
        q = -(eb[:, None] + .30 - u[None] * 1.5)
        k = np.clip(hb / breaker, 0, 1)[:, None]
        S.add(band(q, y + .034 + ridge(q), s[:, None] / 2.3, np.clip(.02 + .92 * (1 - u[None]) ** .8 * _ss(k * 1.5) * np.clip(u[None] * 6 + .3, 0, 1), .01, .98)), "aq_foam_surf", shadow=False)
    for j, (e0, wd) in enumerate(((-.30, 1.15), (w * .20, .95), (w * .37, .75))):
        o = e0 + cusp * .8 + .8 * (G.vn(s, s * 0 + 11 * j, 5.0, seed + 6 + j) - .5)
        u = np.linspace(0, 1, 5)
        wj = wd * (.30 + 1.45 * G.vn(s, s * 0 + 31 + 9 * j, 3.4, seed + 9))[:, None]
        q = -(o[:, None] + u[None] * wj)
        S.add(band(q, y + .030 + .003 * j + ridge(q), s[:, None] / 1.9 + j * .37, np.clip(u, .01, .99)[None]), "aq_foamline", shadow=False)
    # the tide line
    if finds > 0:
        if "aq_shell" not in S.mats:
            S.mat("aq_shell", "#f3dfc8", rough=.45)
            S.mat("aq_weed", "#5a5a26", rough=.30, leafy=True)
        line = 2.5 + cusp * 1.5
        nn = int(s[-1] * 2.2 * finds)
        for me, k in ((_shell(1), .55), (_whelk(), .25)):
            m_ = int(nn * k)
            i, q = r.integers(1, n - 1, m_), r.normal(0, .55, m_)
            q = line[i] + q
            P = np.stack([p[i, 0] - sea[i, 0] * q, high(q) + .006, p[i, 1] - sea[i, 1] * q], 1)
            c = np.array([[1, 1, 1], [1.05, .80, .70], [.98, .90, .72], [.78, .70, .74]])[r.integers(0, 4, m_)]
            S.scatter(me, "aq_shell", P, rot=np.stack([r.normal(0, 8, m_), r.uniform(0, 360, m_), r.normal(0, 8, m_)], 1), scale=r.uniform(.045, .105, m_), color=c)
        W_ = [_weed(np.random.default_rng(seed + 70 + k), 16) for k in range(3)]
        m_ = int(s[-1] * .75 * finds)
        i = r.integers(1, n - 1, m_)
        q = line[i] + r.normal(0, .28, m_)
        P = np.stack([p[i, 0] - sea[i, 0] * q, high(q) + .002, p[i, 1] - sea[i, 1] * q], 1)
        for k in range(3):
            z = np.arange(m_) % 3 == k
            S.scatter(W_[k], "aq_weed", P[z], rot=np.stack([np.zeros(m_), r.uniform(0, 360, m_), np.zeros(m_)], 1)[z], scale=r.uniform(.7, 1.5, m_)[z], color=np.repeat(r.uniform(.7, 1.5, (m_, 1)), 3, 1)[z] * [1.1, 1, .9])
        m_ = int(s[-1] * 7 * finds)
        i = r.integers(1, n - 1, m_)
        q = line[i] + r.normal(0, .7, m_)
        _pebble_set(S, p[i, 0] - sea[i, 0] * q, p[i, 1] - sea[i, 1] * q, high(q), r, (.010, .045))
    m_ = int(s[-1] * 9)                                           # marram grass on the low dunes
    i, q = r.integers(1, n - 1, m_), beach * (1 - .40 * r.random(m_) ** 1.5)
    x, z = p[i, 0] - sea[i, 0] * q, p[i, 1] - sea[i, 1] * q
    k = G.vn(x, z, 2.6, seed + 9) > .50
    j = np.clip(np.searchsorted(B, q), 1, len(B) - 1)
    h = Y[i, j - 1] + (Y[i, j] - Y[i, j - 1]) * (q - B[j - 1]) / (B[j] - B[j - 1])
    _tufts(S, np.stack([x, h - .02, z], 1)[k], .55, seed, color=(.95, .92, .72), w=.8)

    def sand(x, z):
        d_, _, q_ = _near(x, z, p)
        return high(-d_ * q_ * side)
    return dict(sand=sand, level=y, line=[(round(float(a), 2), y, round(float(b), 2)) for a, b in p[::7]])


# ---------------------------------------------------------------- 8: cliffs
def _scree_mat(S, kind):
    n = "aq_scree_" + kind
    if n not in S.mats:
        b, d, l = ROCKS[kind]
        S.mat(n, "#ffffff", T.get(S.texdir, n, T.stones, (b, d, l, b), 1024, 22, 131, d), 3.0, .92, bump=.9)
    return n


def _ringline(front, deep, step):
    """closed line round a wall: along the front, round the end, back behind it, round the other end. front n x 2 with the outside on its right-hand side.
    Returns points, outward, metres, the middle line and True where it belongs to the front"""
    d = np.gradient(front, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.stack([-d[:, 1], d[:, 0]], 1)
    R = deep / 2
    mid = front - o * R
    a = np.linspace(0, math.pi, 9)[1:-1, None]
    e1 = mid[-1] + (o[-1] * np.cos(a) + d[-1] * np.sin(a)) * R
    e0 = mid[0] + (-o[0] * np.cos(a) - d[0] * np.sin(a)) * R
    q = np.vstack([front, e1, (front - o * deep)[::-1], e0, front[:1]])
    f = np.r_[np.ones(len(front)), np.zeros(len(q) - len(front) - 1), 1.0]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = int(s[-1] / step)
    k = np.linspace(0, s[-1], n + 1)
    P = np.stack([np.interp(k, s, q[:, j]) for j in (0, 1)], 1)
    t = np.roll(P[:-1], -1, 0) - np.roll(P[:-1], 1, 0)
    t = np.vstack([t, t[:1]])
    for _ in range(4):
        t[:-1] = (np.roll(t[:-1], 1, 0) + 2 * t[:-1] + np.roll(t[:-1], -1, 0)) / 4
        t[-1] = t[0]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return P, np.stack([-t[:, 1], t[:, 0]], 1), k, mid, np.interp(k, s, f) > .5


def _cliff(r, P, out, s, mid, h, kind, seed, lean=.15, base=None, tall=None, damp=None, extra=None, sunk=.8, face=None, room=99.0, bold=1.0):
    """a free-standing wall of rock over a closed line: beds of hard and soft rock, ledges, overhangs, ribs and cracks from top to bottom, and its top.
    base = height of its foot per point, tall(x, z) = share of the height there, damp(x, z) = 0..1 how rough, extra(x, z, y) = metres added outwards,
    face = 1 per point where the wall steps back in ledges, 0 where it stays upright (the back), room = the most it may step back in all, bold = how far beds and ribs stand out.
    Returns the wall, the grid of points, the inner line of the top"""
    q = (h / 14) ** .5
    size = {"sandstone": (.7, 1.7), "limestone": (1.1, 2.6), "granite": (1.6, 3.4)}.get(kind, (1.0, 2.2))
    Y, off, soft = [-sunk], [], False
    while Y[-1] < h - .25 * q:
        t = (r.uniform(.22, .55) if soft else size[0] * .55 + (size[1] * 1.45 - size[0] * .55) * r.random() ** 1.6) * q
        if h - Y[-1] - t < .5 * q:
            t = h - Y[-1]
        Y.append(Y[-1] + t)
        off.append(-r.uniform(.12, .42) * q if soft else r.uniform(-.05, .30) * q)
        soft = not soft and r.random() < {"sandstone": .75, "limestone": .45}.get(kind, .15)
    Y, off = np.array(Y), np.array(off)
    m = len(off)
    back = np.zeros(m)                                            # two or three places where the wall steps back: broad ledges
    for j in sorted(r.choice(np.arange(1, max(2, m - 1)), min(max(1, m - 2), 3 if h > 8 else 2), replace=False)) if m > 2 else []:
        back[j:] += r.uniform(.35, 1.0) * q
    back *= min(1, .6 * room / max(back[-1], .01))
    ky = np.concatenate([[Y[j] - .001, Y[j] + .03 * (Y[j + 1] - Y[j])] for j in range(m)])
    kb = np.concatenate([[back[max(0, j - 1)], back[j]] for j in range(m)])
    slope = min(lean, .4 * room / h)
    face = np.ones(len(P)) if face is None else face
    off[-1] += .40 * q                                            # the cap hangs over
    off = off * bold
    A = min(1.7, .10 * h) * bold * (1.35 if kind == "granite" else 1)
    c = np.cumsum(r.uniform(3.2, 8.5, 80) * q)
    c = c[c < s[-1] - 1.5]
    y0, y1, wob = r.uniform(-.2, .5, len(c)) * h, r.uniform(.6, 1.15, len(c)) * h, r.uniform(0, 6, len(c))
    dm = np.ones(len(s)) if damp is None else damp(P[:, 0], P[:, 1])

    def at(y):
        V = np.stack([P[:, 0], np.full(len(P), y * .30), P[:, 1]], 1)
        b = A * ((_n3(V, 5.5 * q, seed + 5) - .5) * 1.9 + (_n3(V, 2.4 * q, seed + 6) - .5) * .8)
        e = s[:, None] - c[None] - .45 * np.sin(y * .8 + wob)[None] * q
        w = _ss((y - y0) / 1.5) * _ss((y1 - y) / 1.5)
        b = b - (np.exp(-(e / (.34 * q)) ** 2) * w[None]).max(1, initial=0) * .75 * q * bold ** .5
        b = (b - (np.interp(y, ky, kb) + slope * max(0, y)) * face) * dm
        if extra is not None:
            b = b + extra(P[:, 0], P[:, 1], y)
        return P + out * b[:, None]
    V = _layers(r, s, at, out, Y, off, {"granite": 1.9}.get(kind, 2.6) * q, s[1], .13 * q * bold ** .5, .26 * q * bold ** .3, True, seed, .10 * q * bold, (0, .035, .16, .36, .58, .80, .955, 1), 2.0 * q)
    lift = np.ones(len(P)) if tall is None else tall(P[:, 0], P[:, 1])
    f = np.where(V[..., 1] > 0, 1 + (lift[None] - 1) * np.clip(V[..., 1] / h, 0, 1), 1)
    V[..., 1] = V[..., 1] * f + (0 if base is None else base[None])
    from scipy.spatial import cKDTree
    pin = np.array(mid)[cKDTree(mid).query(V[-1][:, [0, 2]])[1]]
    yp = h * (1 if tall is None else tall(pin[:, 0], pin[:, 1])) + .05 * q + (0 if base is None else float(np.mean(base)))
    pin = np.stack([pin[:, 0], np.broadcast_to(yp, len(pin)), pin[:, 1]], 1)
    cap = [V[-1] + (pin - V[-1]) * g + np.stack([0 * s, .30 * q * g * (1 - g) + .22 * q * (_n3(V[-1] + (pin - V[-1]) * g, 1.3, seed + 8) - .5) * (g < .99), 0 * s], 1) for g in (.05, .16, .34, .56, .78, 1)]
    for g in cap:
        g[-1] = g[0]
    m = _shell_of(np.vstack([V, np.array(cap)]))
    return m, V, np.array(cap), pin


def _shell_of(V):
    """skin through the rows of points of a wall and its top, turned to the outside"""
    m = sheet(V)
    a, b, d = (m.v[m.i[:, k]] for k in range(3))
    f = np.cross(b - a, d - a)
    if f[:, 1].sum() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    return m


def _lay_top(S, V, cap, pin, land, seed, grass=1.0, clear=None):
    """turf, sand or snow on top of a rock: a rag-edged sheet over the rows of its cap, with grass; clear(x, z) True = leave bare"""
    _need(S, "land_" + land)
    r = np.random.default_rng(seed + 31)
    n = cap.shape[1]
    e = .20 + .16 * np.interp(np.arange(n), np.linspace(0, n - 1, max(4, n // 5)), r.random(max(4, n // 5)))
    e[-1] = e[0]
    rows = []
    for g, up in ((0, -.10), (.07, .035), (.22, .05), (.5, .06), (1, .06)):
        f = (e + (1 - e) * g)[:, None]
        k = np.array([.05, .16, .34, .56, .78, 1])
        j = np.clip(np.searchsorted(k, f[:, 0]) - 1, 0, 4)
        w = np.clip((f[:, 0] - k[j]) / (k[j + 1] - k[j]), 0, 1)[:, None]
        i = np.arange(n)
        rows.append(cap[j, i] * (1 - w) + cap[j + 1, i] * w + [0, up, 0])
    m = G._up(sheet(np.array(rows)))
    m.uv = m.v[:, [0, 2]].copy()
    if clear is not None:
        c = m.v[m.i].mean(1)
        m = _pick(m, ~clear(c[:, 0], c[:, 2]))
    S.add(m, "aq_land_" + land, shadow=False)
    if land == "grass" and grass > 0:
        P = _on(r, m, int(min(2600, 26 * _area(m) * grass)), .6)
        if clear is not None:
            P = P[~clear(P[:, 0], P[:, 2])]
        _tufts(S, P, .22, seed + 3)


def _area(m):
    return float(np.linalg.norm(np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]]), axis=1).sum() / 2)


def _on(r, m, n, flat=.75, lo=-1e9, hi=1e9):
    """n places spread over the level parts of a surface (flat = least upward tilt) between the heights lo and hi"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    f = np.cross(b - a, c - a)
    L = np.linalg.norm(f, axis=1)
    y = m.v[m.i][:, :, 1].mean(1)
    w = L * ((f[:, 1] / (L + 1e-12)) > flat) * (y > lo) * (y < hi)
    if w.sum() <= 0 or n < 1:
        return np.zeros((0, 3))
    k = r.choice(len(w), n, p=w / w.sum())
    return np.einsum("ij,ijk->ik", r.dirichlet((1, 1, 1), n), m.v[m.i[k]])


def _columns_wall(r, P, out, s, front, h, base, tall, q):
    """basalt: rows of six-sided columns standing along the front, the first rows broken off at different heights"""
    a, ms, foot = .36 * q, [], []
    ds = a * math.sqrt(3)
    L = s[-1]
    for row in range(4):
        x = np.arange(ds * (.5 if row % 2 else 1), L, ds)
        i = np.clip(np.searchsorted(s, x), 0, len(s) - 1)
        for k, j in enumerate(i):
            if not front[j]:
                continue
            u = G.vn(x[k:k + 1] / q, np.array([row * 3.0]), 2.6, 41)[0]
            H_ = h * tall[j] * [(.02 + .62 * u ** 1.6), (.30 + .62 * u), (.72 + .30 * u), 1.0][row] * r.uniform(.93, 1.05)
            H_ = min(H_, h * tall[j] + (.02 if row == 3 else -.1))
            y, pr = 0.0, [(a * .98, 0.0)]
            while y < H_ - .9 * q:
                y = min(H_ - .35 * q, y + r.uniform(.55, 1.6) * q)
                pr += [(a * r.uniform(.965, 1.0), y - .03 * q), (a * .93, y), (a * r.uniform(.965, .995), y + .03 * q)]
            pr += [(a * .98, H_ - .06 * q), (a * .88, H_), (.001, H_ + r.uniform(-.03, .03))]
            c = P[j] + out[j] * (a * 1.5 * (1.6 - row))
            m = lathe(pr, 6, smooth=False).move((c[0], base[j] - .5, c[1]), (0, math.degrees(math.atan2(-out[j, 1], out[j, 0])) + 30, 0))
            ms.append(m)
    m = G._stack(ms)
    lean = np.sin(m.v[:, 0:1] * .11 + 1) * .035
    return _boxed(Mesh(m.v + np.maximum(m.v[:, 1:2], 0) * np.hstack([lean, lean * 0, lean * 0]), m.i))


def _talus(S, r, kind, foot, out, up, reach, seed, blocks=1.0, pebs=1.0, moss=0.0):
    """broken rock at the foot of a wall: a slope of scree, blocks of every size, small stuff. foot n x 3 along the wall, up = height of the slope there, reach = its width"""
    n = len(foot)
    u = np.array([-.35, 0, .12, .28, .46, .66, .85, 1.0])
    e = reach[:, None] * u[None]
    X = foot[:, None, :] + np.stack([out[:, 0:1] * e, 0 * e, out[:, 1:2] * e], 2)
    pr = lambda g: np.clip(1 - g, 0, 1.0) ** 1.35
    X[..., 1] += up[:, None] * pr(u)[None] - .05 + (G.vn(X[..., 0], X[..., 2], .9, seed) - .5) * .22 * np.sqrt(np.clip(up[:, None], 0, 1)) * (u < .9)[None]
    m = G._up(sheet(X))
    m.uv = np.stack([m.v[:, 0] * .8 + m.v[:, 1] * .4, m.v[:, 2] * .8 + m.v[:, 1] * .7], 1)
    S.add(m, _scree_mat(S, kind))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))]
    done = []
    for k in range(int(s[-1] * .55 * blocks)):
        i = int(r.integers(0, n))
        g = float(np.clip(r.gamma(2.0, .26) * (.35 + .65 * min(1.3, up[i])), .16, 1.5))
        a = r.uniform(.15, 1.25) if g > .5 else r.uniform(.0, 1.35)
        x, z = foot[i, 0] + out[i, 0] * reach[i] * a, foot[i, 2] + out[i, 1] * reach[i] * a
        if any(math.hypot(x - b[0], z - b[1]) < (g + b[2]) * .95 for b in done):
            continue
        done.append((x, z, g))
        y = foot[i, 1] + up[i] * float(pr(np.array(a))) - .06
        _set_rock(S, _boulder_mesh("granite" if kind == "basalt" else kind, g, seed * 11 + k % 14, 4), kind, (x, y, z), moss, k, None, None, skin=False)
    m_ = int(s[-1] * 34 * pebs)
    i, a = r.integers(0, n, m_), r.uniform(0, 1, m_) ** .75 * 1.25
    x, z = foot[i, 0] + out[i, 0] * reach[i] * a + r.normal(0, .1, m_), foot[i, 2] + out[i, 1] * reach[i] * a + r.normal(0, .1, m_)
    _pebble_set(S, x, z, foot[i, 1] + up[i] * pr(a) - .02, r, (.04, .24), kind)


def rock_face(S, path, h=14, kind="sandstone", seed=1, H=None, lean=.15, talus=True, side=1, deep=6.0, land="grass", moss=0.0, plants=1.0):
    """a cliff along (x, z) points; it faces the right-hand side when walking along the line (side=-1: the left). It is a free-standing block `deep` metres thick, closed all round:
    beds of rock, ledges, cracks, overhangs, talus = fallen blocks and scree at its foot, land on top ("grass", "sand", "soil", "snow", None), tufts on the ledges.
    kind: sandstone, limestone, granite, basalt (columns). lean = how far it slopes back per metre. H = height of the ground it stands on.
    Returns height, foot (points in front of it) and edge (points on top near the rim, where people can stand)"""
    r = np.random.default_rng(seed * 101 + 7)
    p, t, rt, s0, _ = G._path(path, .5)
    if side < 0:
        p = p[::-1]
    _rock_mat(S, kind)
    q = (h / 14) ** .5
    step = float(np.clip((s0[-1] * 2 + 2 * deep) / 420, .24, .55))
    P, out, s, mid, front = _ringline(p, deep, step)
    base = (H or G._flat)(P[:, 0], P[:, 1]) + 0 * s
    tall = lambda x, z: .86 + .26 * G.vn(x, z, 8.0, seed + 12) - .10 * np.exp(-np.minimum(np.hypot(x - p[0, 0], z - p[0, 1]), np.hypot(x - p[-1, 0], z - p[-1, 1])) / 4)
    if kind == "basalt":
        inn = P - out * np.where(front, 1.9 * q, 0)[:, None]
        for _ in range(6):
            inn[:-1] = (np.roll(inn[:-1], 1, 0) + 2 * inn[:-1] + np.roll(inn[:-1], -1, 0)) / 4
            inn[-1] = inn[0]
        m, V, cap, pin = _cliff(r, inn, out, s, mid, h, "limestone", seed, 0, base, tall, lambda x, z: 0 * x + .25, room=.5, bold=.5)
        S.add(_boxed(_crisp(m, 34)), "aq_basalt")
        c = _columns_wall(r, P, out, s, front, h, base, tall(P[:, 0], P[:, 1]), q)
        S.add(c, "aq_basalt")
        m = c
    else:
        w = front.astype(float)
        for _ in range(8):
            w[:-1] = (np.roll(w[:-1], 1) + 2 * w[:-1] + np.roll(w[:-1], -1)) / 4
            w[-1] = w[0]
        m, V, cap, pin = _cliff(r, P, out, s, mid, h, kind, seed, lean, base, tall, face=w, room=deep * .42)
        m = _boxed(_crisp(m, 34), .15 if kind == "sandstone" else 1.0)
        _set_rock(S, m, kind, (0, 0, 0), moss, seed, None, None, skin=False)
    if land:
        _lay_top(S, V, cap, pin, land, seed)
    i = np.nonzero(front)[0]
    i = i[np.argsort(s[i])]
    if len(i) and i[0] == 0 and i[-1] == len(s) - 1:
        i = i[:-1]
    f = np.stack([P[i, 0], base[i], P[i, 1]], 1)
    if talus:
        w = np.sin(np.linspace(0, math.pi, len(i))) ** .35
        up = h * (.05 + .13 * G.vn(s[i], s[i] * 0, 6.0, seed + 15)) * w
        _talus(S, r, kind, f, out[i], up, .5 + up * 1.8, seed, moss=moss)
    if plants > 0:
        L = _on(r, m, int(s[-1] * 5 * plants), .80, float(base.min()) + 1.0, float(base.max()) + h * .93)
        L = L[G.vn(L[:, 0] + L[:, 1], L[:, 2] + L[:, 1], 1.6, seed + 20) > .48]
        _tufts(S, L, .26, seed + 9, color=(1, .95, .72) if kind == "sandstone" else (.9, 1, .9), w=1.2)
    k = max(1, int(2 / step))
    e = np.stack([cap[2][i, 0], cap[2][i, 1] + .06, cap[2][i, 2]], 1)[::k]
    return dict(height=round(float(V[-1][:, 1].max()), 2), foot=[tuple(np.round(a + np.r_[o[0], 0, o[1]] * 3, 2).tolist()) for a, o in zip(f[::k], out[i][::k])], edge=[tuple(np.round(a, 2).tolist()) for a in e])


# ---------------------------------------------------------------- 9: a stack in the sea, an arch
def _sea_foam_mat(S):
    """lace foam that sways with the open sea of ocean(swell=.5)"""
    if "aq_foam_sea" not in S.mats:
        _need(S, "foam")
        S.mat("aq_foam_sea", "#ffffff", S.mats["aq_foam"]["tex"], 1.0, .75, alpha=.99, emit=.10, wind=.25)
    return "aq_foam_sea"


def _outline_of(m, y, lo=.25, hi=.25, n=96):
    """how far a mesh reaches from its middle at the height y, for n + 1 directions: middle, angles, metres"""
    v = m.v[(m.v[:, 1] > y - lo) & (m.v[:, 1] < y + hi)][:, [0, 2]]
    c = (v.min(0) + v.max(0)) / 2
    a = np.linspace(0, 2 * math.pi, n + 1)
    b, d = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]) % (2 * math.pi), np.hypot(*(v - c).T)
    k = (b / (2 * math.pi) * n).astype(int) % n
    R = np.zeros(n)
    np.maximum.at(R, k, d)
    ok = R > 0
    R = np.interp(a[:-1], a[:-1][ok], R[ok], period=2 * math.pi)
    return c, a, np.r_[R, R[0]]


def _apron(S, c, a, R, rows, H, mat, lift, turns, seed=1, jag=0.0, node=None):
    """rings lying on the water round something: rows = [(metres outside its edge, v of the picture), ...], H(x, z) = height of the water"""
    n = len(a) - 1
    r = np.random.default_rng(seed)
    k = np.interp(np.arange(n), np.linspace(0, n, 25), np.r_[(q := r.uniform(-1, 1, 24)), q[0]]) + .5 * r.uniform(-1, 1, n)
    k = np.r_[k, k[0]]
    u = np.stack([np.cos(a), np.sin(a)], 1)
    X, V = [], []
    for j, (o, v) in enumerate(rows):
        e = R + o * (1 + jag * k * (j > 0))
        x, z = c[0] + u[:, 0] * e, c[1] + u[:, 1] * e
        X.append(np.stack([x, H(x, z) + lift, z], 1))
        V.append(np.full(n + 1, v))
    m = G._up(sheet(np.array(X)))
    m.uv = np.stack([np.tile(np.linspace(0, turns, n + 1), len(rows)), np.concatenate(V)], 1)
    S.add(m, mat, node=node, shadow=False)


def _still(H, y):
    return H if H is not None else (lambda x, z: 0 * np.asarray(x, float) + y)


def sea_stack(S, at=(0, 0, 0), r=4, h=18, seed=1, kind="sandstone", H=None, land="grass", rocks=5):
    """a pillar of rock standing in the sea, at = its middle at the water's height: layered, cracked, eaten away at the waterline, dark and wet at the foot, foam round it,
    land on top, rocks beside it. r = half its width at the foot. H(x, z) = height of the swell, for example lambda x, z: streams.ocean_y(x, z, **sea["args"]). Returns height"""
    g = np.random.default_rng(seed * 61 + 5)
    at = np.array([at[0], at[1] if len(at) == 3 else 0.0, at[-1]], float)
    H = _still(H, at[1])
    mat = _sea_foam_mat(S)
    n = int(2 * math.pi * r / .22)
    a = np.linspace(0, 2 * math.pi, n + 1)
    u = np.stack([np.cos(a), np.sin(a)], 1)
    ph = g.uniform(0, 6.28, 4)
    P = u * (r * (1 + .13 * np.sin(2 * a + ph[0]) + .08 * np.sin(3 * a + ph[1]) + .05 * np.sin(5 * a + ph[2])))[:, None]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    notch = lambda x, z, y: -.11 * r * math.exp(-((y - .9) / 1.0) ** 2) - .20 * r * _ss((y - h * .30) / (h * .6)) + .05 * r * math.sin(y / h * 7 + ph[3]) * (y > 2) + .30 * r * np.clip(_n3(np.stack([x, 0 * x + y * .12, z], 1), .9 * r, seed + 60) - .45, -.3, .4)
    m, V, cap, pin = _cliff(g, P, u, s, np.zeros((1, 2)) + g.normal(0, .05 * r, 2), h, kind, seed, .02, 0 * s, lambda x, z: 1 + .03 * x / r + .02 * np.sin(z), None, notch, 2.4, face=0 * s, bold=.42)
    m = _boxed(_crisp(m, 34), .15 if kind == "sandstone" else 1.0)
    _set_rock(S, m, kind, at, 0, seed, None, 1.35, skin=False)
    V, cap, pin = V + at, cap + at, pin + at
    if land:
        _lay_top(S, V, cap, pin, land, seed, 1.2)
        L = _on(g, m, int(40 * r), .8, 3.0, h * .95)
        _tufts(S, L + at, .24, seed + 9, w=1.2)
    spots = [(m, at)]
    for j in range(rocks):                                        # broken pieces round its foot
        q, b = g.uniform(.18, .40) * r, g.uniform(0, 6.28)
        d = r * g.uniform(1.15, 1.75)
        o = np.array([at[0] + math.cos(b) * d, 0, at[2] + math.sin(b) * d])
        o[1] = float(H(o[0], o[2])) - .38 * q
        b = _boulder_mesh("granite" if kind == "basalt" else kind, q, seed * 9 + j)
        _set_rock(S, b, kind, o, 0, j, None, .38 * q + .30, skin=False)
        spots.append((b, o))
    for j, (b, o) in enumerate(spots):
        y = float(H(o[0], o[2])) - o[1]
        c, a, R = _outline_of(b, y)
        k = min(1.0, .45 + .16 * R.max())
        _apron(S, c + o[[0, 2]], a, R, [(-.30 * k, .95), (.06 * k, .82), (.36 * k, .52), (.95 * k, .02)], H, mat, .035, max(2, round(R.mean() * 2.6)), seed + j, .35)
        if j == 0:
            _apron(S, c + o[[0, 2]], a, R, [(1.1, .02), (1.4, .30), (1.7, .36), (2.2, .02)], H, mat, .030, round(R.mean() * 2.2), seed + 50, .40)
    return dict(height=round(float(V[-1][:, 1].max()), 2), radius=r)


def rock_arch(S, at=(0, 0, 0), yaw=0, w=9, h=7, kind="sandstone", seed=1, moss=0.0, talus=True):
    """a natural arch of rock over a way through; w, h = outside width and height, the opening is about .55 w wide and .6 h high at the default size and runs along z.
    kind: sandstone, limestone, granite. talus: fallen blocks at its feet. Returns opening (width, height)"""
    import snowkit
    r = np.random.default_rng(seed * 43 + 1)
    kind = "granite" if kind == "basalt" else kind
    key = ("arch", w, h, kind, seed)
    k = (w * h / 63) ** .5
    if key not in _KEEP:
        st = .135 * k
        X, Y, Z = np.arange(-w * .62, w * .62, st), np.arange(-1.0, h + 1.0, st), np.arange(-2.3 * k, 2.3 * k, st)
        x, y, z = np.meshgrid(X, Y, Z, indexing="ij")
        a = np.linspace(0, math.pi, 240)
        legs, crown = 1.55 * k, .98 * k                           # half thickness at the feet and at the top
        c = np.stack([-(w / 2 - legs * .92) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .80, (h - crown * 1.02) * np.abs(np.sin(a)) ** .80], 1)
        c[:, 0] += .30 * k * np.sin(a) * r.choice([-1, 1])        # never quite even
        R = legs + (crown - legs) * _ss(np.sin(a) * 1.15) + .16 * k * np.sin(a * 5 + r.uniform(0, 6))
        c, R = np.vstack([[c[0] - [0, 1.5]], c, [c[-1] - [0, 1.5]]]), np.r_[R[0] * 1.15, R, R[-1] * 1.15]
        from scipy.spatial import cKDTree
        q = np.stack([x.ravel(), y.ravel()], 1)
        d, i = cKDTree(c).query(q)
        d, R_ = d.reshape(x.shape), R[i].reshape(x.shape)
        p = np.stack([x, y, z], 3)
        b = np.cumsum(r.uniform(.35, 1.15, 60) * k) - 1.4         # beds
        yy = y + .10 * k * np.sin(x * .8 + 1) + .22 * k * (_n3(p, 2.0 * k, seed + 1) - .5) + .05 * x
        j = np.searchsorted(b, yy)
        o = r.uniform(-.16, .17, 62)[j] * k * (1 if kind != "granite" else .3)
        g = np.minimum(np.abs(yy - np.r_[b, 99][np.minimum(j, 60)]), np.abs(yy - np.r_[-99, b][np.minimum(j, 60)]))
        o = o - .13 * k * np.exp(-(g / (.07 * k)) ** 2) * (1 if kind != "granite" else .25)
        o = o + k * (.75 * (_n3(p, 1.7 * k, seed + 2) - .5) + .30 * (_n3(p, .62 * k, seed + 3) - .5) + .12 * (_n3(p, .30 * k, seed + 4) - .5))
        e = x * .8 + z * .5 + .5 * np.sin(y * .9)
        for q0 in r.uniform(-w * .4, w * .4, 3):
            o = o - .22 * k * np.exp(-((e - q0) / (.12 * k)) ** 2)
        P_ = 3.0
        f = (np.abs(d) ** P_ + np.abs(z / .98) ** P_) ** (1 / P_) - R_ - o
        m = snowkit.nets(f, (X[0], Y[0], Z[0]), (st, st, st))
        m = m if isinstance(m, Mesh) else Mesh(*m)
        _KEEP[key] = _boxed(_crisp(Mesh(m.v, m.i), 30), .15 if kind == "sandstone" else 1.0)
        op = [float(c[np.argmin(np.abs(c[:, 0])), 1] - crown - .25 * k)]
        _KEEP[key + ("open",)] = (round(w - 4 * legs * .96, 2), round(op[0], 2))
    m = _KEEP[key].move((0, 0, 0), (0, yaw, 0))
    at = np.array([at[0], at[1] if len(at) == 3 else 0.0, at[-1]], float)
    _set_rock(S, m, kind, at, moss, seed, None, None)
    ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    if talus:
        X_ = []
        for sd in (-1, 1):
            cx = sd * (w / 2 - 1.45 * k)
            for j in range(9):
                b, q = r.uniform(0, 6.28), float(np.clip(r.gamma(2, .16), .14, .62)) * k
                d = 1.75 * k + r.uniform(0, 1.0) * k
                x, z = cx + math.cos(b) * d, math.sin(b) * d
                if abs(x) < w / 2 - 3.0 * k + q or any(math.hypot(x - o[0], z - o[1]) < (q + o[2]) for o in X_):
                    continue                                      # the way through stays free
                X_.append((x, z, q))
                _set_rock(S, _boulder_mesh(kind, q, seed * 7 + j + 20 * (sd > 0), 4), kind, at + [x * ca + z * sa, 0, z * ca - x * sa], moss, j, skin=False)
            n = 170
            b, d = r.uniform(0, 6.28, n), (1.3 + r.gamma(2, .42, n)) * k
            x, z = cx + np.cos(b) * d, np.sin(b) * d
            _pebble_set(S, at[0] + x * ca + z * sa, at[2] + z * ca - x * sa, at[1] + 0 * x, r, (.03, .16), kind)
    o = _KEEP[key + ("open",)]
    return dict(opening=o, width=w, height=round(float(m.v[:, 1].max()), 2))


# ---------------------------------------------------------------- 4: a waterfall
def tex_mist(n=512, seed=141):
    """spray hanging in the air, for a glow sheet: soft lumps that fade out to all sides (black = nothing)"""
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    f = T.noise(n, 4, seed, 4) * .7 + T.noise(n, 13, seed + 1, 3) * .3
    a = np.clip(1 - np.hypot(x, y * 1.05), 0, 1) ** 1.1 * np.clip((f - .30) * 2.2, 0, 1)
    return T.done(np.repeat(np.clip(a, 0, 1)[..., None], 3, 2) * np.array([232, 246, 255]))


def _spray_mats(S):
    if "aq_mist" not in S.mats:
        S.mat("aq_mist", "#dff2fb", T.get(S.texdir, "aq_mist", tex_mist), 1.0, kind="glow", alpha=.42)
        S.mat("aq_spray", "#f4fbff", rough=.9, emit=.16)
        S.mat("aq_churn", "#ffffff", T.get(S.texdir, "aq_churn", tex_churn), 1.6, .8, emit=.10, bump=1.0)


def tex_churn(n=512, seed=143, foam="#fbfffe", gap="#8fcbdc"):
    """boiling white water: froth with a few blue-green holes"""
    e = np.minimum(_cells(n, 9, seed, .16), _cells(n, 19, seed + 1, .12) + .10)
    f = T.noise(n, 6, seed + 2, 4)
    v = np.clip((e - .42) * 2.0 + (f - .5) * 1.8 - .15, 0, 1)
    x = _over(np.broadcast_to(T.rgb(foam), (n, n, 3)).copy(), gap, v * .8)
    return T.done(x * (.92 + .10 * T.noise(n, 60, seed + 3, 2))[..., None])


def _fall_sheet(x0, x1, path, seed, ripple=.10, ravel=.10, nx=22, tile=1.5):
    """one sheet of falling water between x0 and x1 along path = m x 2 points (y, z), its front to +z; the sides are ragged, the picture runs down"""
    p = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, 1, nx)
    w = x1 - x0
    a = x0 + ravel * w * (.5 * np.sin(s * 1.3 + seed) + .5 * np.sin(s * 2.9 + seed * 2)) * _ss(s / 1.5)
    b = x1 - ravel * w * (.5 * np.sin(s * 1.1 + seed * 3) + .5 * np.sin(s * 3.3 + seed)) * _ss(s / 1.5)
    x = a[:, None] + (b - a)[:, None] * u[None]
    k = ripple * (.35 + .65 * _ss(s / 2.0))[:, None]
    z = p[:, 1:2] + k * (np.sin(x * 5.1 / max(.6, w ** .5) + seed) + .6 * np.sin(x * 11 + seed * 2 + s[:, None] * .5)) - .30 * (2 * u[None] - 1) ** 4 * _ss(s / 1.0)[:, None] * min(1, w / 2)
    m = sheet(np.stack([x, np.broadcast_to(p[:, :1], x.shape), z], 2))
    m.uv = np.stack([x / tile + seed * .37, np.broadcast_to(-s[:, None] / (tile * 2.1), x.shape)], 2).reshape(-1, 2)
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv) if f[:, 2].sum() < 0 else m


def _froth(r, line, half, high, seed):
    """a low bank of boiling foam along a line of points (x, y, z)"""
    L = np.asarray(line, float)
    a = np.linspace(0, math.pi, 13)
    d = np.gradient(L, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.stack([-d[:, 2], d[:, 1] * 0, d[:, 0]], 1)
    end = np.sin(np.linspace(.06, math.pi - .06, len(L))) ** .5
    V = L[:, None] + o[:, None] * (np.cos(a)[None] * half * end[:, None])[..., None] + np.array([0, 1, 0]) * (np.sin(a)[None] * high * end[:, None])[..., None]
    k = 1 + 1.5 * (_n3(V, .42, seed) - .5) + 1.0 * (_n3(V, .17, seed + 1) - .5)
    V = L[:, None] + (V - L[:, None]) * k[..., None]
    return G._up(sheet(V))


def waterfall(S, at=(0, 0, 0), yaw=0, h=8.0, w=3.0, seed=1, kind="granite", moss=.55, land="grass", pool=True, outflow=9.0, tone="turquoise", mist=True):
    """a fall over a block of rock that faces +z: overlapping sheets of falling water that part on a ledge, froth, drops and mist at its foot, wet dark rock beside it, moss and grass on the ledges.
    h = height of the lip, w = width of the water. pool: a plunge pool with a foam ring on flat ground and a stream that runs off to the front for `outflow` metres (0 = none).
    Standing points fall_top and fall_pool. Returns lip, pool (middle, half widths) and level"""
    r = np.random.default_rng(seed * 89 + 3)
    S0 = _Turned(S, at, yaw)
    _rock_mat(S, kind)
    _fall_mats(S)
    _spray_mats(S)
    _need(S, "foam")
    q = (h / 14) ** .5
    W, deep = w * 2.7 + 5.5, 4.2 + .1 * h
    x = np.linspace(-W / 2, W / 2, int(W / .4))
    out_ = 1.5 * _ss((np.abs(x) - w * .52) / 1.5) - .5 * _ss((np.abs(x) - W * .30) / (W * .2))
    P, out, s, mid, front = _ringline(np.stack([x, out_], 1)[::-1], deep, .24)
    if out[front][:, 1].mean() < 0:                               # the front must look to +z
        P, out, s, mid, front = _ringline(np.stack([x, out_], 1), deep, .24)
    way = lambda a: 1 - _ss((np.abs(a) - w * .50 + .10 * np.sin(np.asarray(a) * 3)) / .55)
    wide = r.uniform(.10, .18, 2)
    tall = lambda a, b: (1 - .30 / h) * way(a) + (1 - way(a)) * (1.02 + np.where(a > 0, wide[0], wide[1]) + .16 * (G.vn(a, b, 2.6, seed) - .4))
    damp = lambda a, b: .30 + .70 * (1 - way(a) * (b > -1))
    bulge = lambda a, b, y: .28 * np.exp(-((y - h * .46) / (.10 * h)) ** 2) * way(a) * (b > -1) - .10 * way(a) * (b > -1) * _ss(y / h)
    m, V, cap, pin = _cliff(r, P, out, s, mid, h, kind, seed, .06, 0 * s, tall, damp, bulge, room=.8, face=front * 1.0)
    m = _boxed(_crisp(m, 34), .15 if kind == "sandstone" else 1.0)
    edge = w * .5 + .75 + .35 * np.sin(m.v[:, 1] * 1.7) + .25 * np.sin(m.v[:, 1] * 4.1 + 1) + .9 * np.clip(1 - m.v[:, 1] / (h * .35), 0, 1)
    dry, wet = _cut(m, np.maximum(np.abs(m.v[:, 0]) - edge, -.8 - m.v[:, 2]))
    if wet is not None:
        S0.add(wet, "aq_" + kind + "_wet")
    if dry is not None:
        _set_rock(S0, dry, kind, (0, 0, 0), moss, seed, None, None, skin=True)
    if land:
        _lay_top(S0, V, cap, pin, land, seed, 1.0, lambda a, b: np.abs(a) < w * .5 + .25)
    L = _on(r, dry, int(26 * W), .72, .8, h * 1.1)
    L = L[G.vn(L[:, 0] + L[:, 1], L[:, 2] + L[:, 1] * 2, 1.1, seed + 20) > .42]
    _tufts(S0, L, .30, seed + 9, w=1.3, color=(.85, 1, .9))
    # the water: over the top, over the lip, down
    z0 = float(V[-1][(np.abs(V[-1][:, 0]) < w * .3) & (V[-1][:, 2] > -1), 2].max(initial=.2)) + .05
    lev = .17 if pool else .05
    v0 = .85 + .06 * h
    T1 = math.sqrt(2 * (h - lev) / 9.8)
    t = np.linspace(0, 1, 26) ** .8 * T1
    fall = lambda dz, dv, top: np.vstack([[[top + .02, -deep * .93], [top + .015, -deep * .5], [top, z0 - .55 + dz], [top - .01, z0 - .20 + dz]], np.stack([top - .02 - 4.9 * t ** 2, z0 + dz + (v0 + dv) * t], 1)])
    top = h - .06
    X = lambda a: a * w / 2
    S0.add(_fall_sheet(X(-1.0), X(1.0), fall(0, 0, top), seed, .05, .03), "aq_fall", shadow=False)
    S0.add(_fall_sheet(X(-.90), X(.35), fall(.09, .10, top + .03), seed + 1, .07, .08), "aq_fall", shadow=False)
    S0.add(_fall_sheet(X(-.10), X(.94), fall(.13, .18, top + .02), seed + 2, .08, .09), "aq_fall", shadow=False)
    half = fall(.22, .10, top)
    half = half[half[:, 0] < h * .52] + [0, .05]
    S0.add(_fall_sheet(X(-.62), X(.30), half, seed + 3, .11, .12), "aq_fall", shadow=False)
    tm = math.sqrt(2 * h * .53 / 9.8)
    zm = z0 + v0 * tm
    for k, (a, g) in enumerate(((-.42, .34), (.30, .42), (.72, .30))):    # stones that part the water on the ledge
        g *= min(1.2, q * 1.35)
        _set_rock(S0, _boulder_mesh(kind, g, seed * 5 + k), kind, (X(a), h * .47 - .1 * k, zm - g * .35), 0, k, None, 9.0, skin=False)
        n = 60
        e, d = r.uniform(0, 2 * math.pi, n), g * r.uniform(.6, 1.35, n)
        S0.scatter(_rock("pebble", 3, 1), "aq_spray", np.stack([X(a) + np.cos(e) * d, h * .47 - .1 * k + g * r.uniform(.05, .75, n), zm + .1 + np.abs(np.sin(e)) * d * .8], 1), scale=r.uniform(.012, .05, n), shadow=False)
    z1 = z0 + v0 * T1 + .12
    S0.spot("fall_top", (w * .5 + 1.6, float(tall(np.array(w * .5 + 1.6), 0.0)) * h + .1, -1.2), 0)
    line = np.stack([np.linspace(-w * .56, w * .56, 26), np.full(26, lev - .03), z1 + .10 * np.sin(np.linspace(0, 9, 26))], 1)
    f = _froth(r, line, .55 + .03 * h, .26 + .022 * h, seed + 5)
    S0.add(f, "aq_churn", shadow=False)
    n = int(260 * w ** .5)
    a, d = r.uniform(-w * .6, w * .6, n), np.abs(r.normal(0, .42, n))
    S0.scatter(_rock("pebble", 4, 1), "aq_spray", np.stack([a, lev + .10 + r.gamma(1.6, .17, n) * (1.2 - d * .5).clip(.2), z1 + r.choice([-1, 1], n) * d], 1), scale=.012 + .045 * r.random(n) ** 2.5, shadow=False)
    if mist:
        for k, (b, c, g) in enumerate(((-.12, .34, 1.0), (.22, .62, .85), (0, 1.05, 1.25))):
            u, v = np.linspace(-1, 1, 9), np.linspace(-1, 1, 7)
            U, Q = np.meshgrid(u, v)
            m_ = sheet(np.stack([b * w + U * (w * .62 + .9) * g, lev + .35 + (Q + .72) * h * .20 * g, z1 + c + .35 * (1 - U ** 2)], 2))
            m_.uv = np.stack([(U + 1) / 2, (Q + 1) / 2], 2).reshape(-1, 2)
            S0.add(m_, "aq_mist", shadow=False)
    out = dict(lip=(0, round(top, 2), round(z0, 2)), level=lev, foot=round(z1, 2))
    if pool:
        rx, rz = w * .78 + 1.5, w * .45 + 1.7
        zc = z1 + rz * .52
        lake(S0, (0, 0, zc), rx, rz, None, tone, seed, "pebble", land or "grass", stones=1.5, gap=(90, 13 + 60 / rx) if outflow else None, still=lev)
        wo = max(1.3, w * .55)
        R = lambda g: np.stack([np.cos(np.linspace(0, 2 * math.pi, 61)) * g[0], 0 * np.linspace(0, 1, 61), np.sin(np.linspace(0, 2 * math.pi, 61)) * g[1]], 1)
        for a0, b0, rows, tn in ((w * .52, .48, ((0, .97), (.28, .84), (.62, .55), (1.05, .30), (1.6, .02)), 9), (w * .52, .48, ((1.55, .02), (1.75, .36), (1.95, .38), (2.25, .02)), 7)):
            G_ = []
            for g, v in rows:
                e = R((a0 + g, b0 + g))
                k = 1 + .10 * np.sin(np.linspace(0, 2 * math.pi, 61) * 5 + seed) * (g > .1)
                G_.append(np.stack([e[:, 0] * k, np.full(61, lev + (.040 if tn == 9 else .034)), z1 + e[:, 2] * k], 1))
            keep = np.array(G_)
            keep[..., 2] = np.maximum(keep[..., 2], z1 - .8)
            g_ = G._up(sheet(keep))
            g_.uv = np.stack([np.tile(np.linspace(0, tn, 61), len(rows)), np.repeat([v for _, v in rows], 61)], 1)
            S0.add(g_, "aq_foam", shadow=False)
        if outflow:
            z2 = zc + rz * float(_outline((0, 0, zc), rx, rz, seed)[0](math.pi / 2)) - .55
            bend = r.choice([-1, 1]) * outflow
            _channel(S0, [(0, z2), (.02 * bend, z2 + outflow * .3), (.16 * bend, z2 + outflow * .62), (.20 * bend, z2 + outflow)], wo, None, .3, .45, tone, True, 1.3, seed, land or "grass", True, "granite", 1.0, .12, STREAM_RIM, False, lev)
        for k in range(5):                                        # big blocks at the foot, both sides
            g = r.uniform(.35, .85)
            sd = -1 if k % 2 else 1
            _set_rock(S0, _boulder_mesh(kind, g, seed * 3 + k), kind, (sd * (w * .55 + r.uniform(.7, 2.0)), -.03, z1 - r.uniform(-.2, 1.0)), moss * .8, k, None, .28, skin=False)
        out["pool"] = dict(at=(0, lev, round(zc, 2)), rx=round(rx, 2), rz=round(rz, 2))
    S0.spot("fall_pool", (w * .5 + 1.9 if not pool else rx * .86 + 1.4, 0, z1 + 2.2), 180)
    return out


class _Turned:
    """a scene seen from a place that is moved and turned: what is added in local metres lands at `at`, turned by yaw"""

    def __init__(s, S, at=(0, 0, 0), yaw=0):
        s.S, s.o, s.yaw = S, np.array([at[0], at[1] if len(at) == 3 else 0.0, at[-1]], float), yaw
        s.mats, s.texdir = S.mats, S.texdir
        a = math.radians(yaw)
        s.M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

    def mat(s, *a, **k):
        return s.S.mat(*a, **k)

    def go(s, p):
        return np.asarray(p, float) @ s.M.T + s.o

    def add(s, mesh, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, node=None, **k):
        m = mesh.move(at, rot, scale)
        s.S.add(Mesh(m.v @ s.M.T, m.i, m.n @ s.M.T, m.uv), mat, s.o, node=node, **k)

    def scatter(s, mesh, mat, at, rot=None, scale=1.0, color=None, node=None, shadow=True, up=None, spin=None):
        if up is not None:
            up = np.asarray(up, float).reshape(-1, 3) @ s.M.T
        elif rot is not None:
            rot = np.array(np.broadcast_to(np.asarray(rot, float), (len(np.asarray(at).reshape(-1, 3)), 3)))
            rot[:, 1] += s.yaw
        s.S.scatter(mesh, mat, s.go(np.asarray(at, float).reshape(-1, 3)), rot=rot, scale=scale, color=color, node=node, shadow=shadow, up=up, spin=spin)

    def spot(s, name, at, yaw=0):
        s.S.spot(name, s.go(at), yaw + s.yaw)


# ---------------------------------------------------------------- materials, all at once
def mats(S, *names):
    """makes the materials of this pack; safe to call twice. Every function here makes what it needs by itself, so a place seldom needs this call.
    names: bed gravel bank mud sand sandwet damp blade root foam land_grass land_sand land_soil land_snow, a rock kind, or a water tone; none = everything (paints about 60 pictures)"""
    names = names or ("bed", "gravel", "bank", "mud", "sandwet", "damp", "blade", "root", "foam", "land_grass", "land_sand", "land_soil", "land_snow", *ROCKS, *TONES)
    for n in names:
        if n in ROCKS:
            _rock_mat(S, n)
        elif n in TONES:
            _sea_mats(S, n, .25)
            _lake_mats(S, n)
            _run_mat(S, n, .25)
            _body(S, n)
        else:
            _need(S, n)
    _green_mats(S)
    _fall_mats(S)
