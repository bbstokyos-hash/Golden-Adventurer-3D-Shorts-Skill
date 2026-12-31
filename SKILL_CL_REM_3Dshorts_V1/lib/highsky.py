"""One sky for a whole film: light from the side, heaped clouds with a sunny flank and a blue-violet flank, vapour trails and far formations.

Looks (light of a shot):   highday (clear summer day), highmorn (cool early light), highgold (evening), field (day on the ground), fieldgrey (a dull day with a low sun)
  dome(S, look)            a clean painted sky without any painted clouds, 830 m away
  volume(S, look, key, ..) one soft heaped cloud as a small 3D picture in a box (stage.js steps through it); put(S, ...) stands copies of it in the sky
  cloud(...)               the older cloud as a mesh with painted light; still works, no place uses it now
  mats(S, look, tag)       the colours of mesh clouds and of the trails
  battle(S, sun)           vapour trails high in the blue and the formations that draw them
Materials start with hv_ (stage.js: VOLF for the soft clouds, VAPOUR for the trails, CLOUD for the old meshes). Soft clouds always lie behind planes, people and buildings.
"""
import math

import numpy as np

import looks
import tex as T
from kit import Mesh, box, lathe, sheet, trs
from snowkit import nets, vnoise

FAR = 830.0


def ss(a, b, x):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


# ---------------------------------------------------------------- the dome
def t_dome(top, mid, low, haze, sun, glow, n=2048, seed=5, band=None):
    """deep blue above, pale at the horizon, a glow round the sun, thin combed ice clouds very high up"""
    H, W = n // 2, n
    el = np.linspace(90, -90, H, dtype=np.float32)
    f = np.clip(el / 58, 0, 1)[:, None, None] ** .62
    a, b, c, h = (T.rgb(q) for q in (top, mid, low, haze))
    x = np.where(f < .5, c + (b - c) * f * 2, b + (a - b) * (f - .5) * 2)
    if band:                                                      # a warm, pale belt just over the horizon
        x = x + (T.rgb(band[0]) - x) * (band[1] * np.exp(-(np.maximum(el, 0) / 7.5) ** 2))[:, None, None]
    x = np.repeat(x + (h - x) * ss(4.5, -2.5, el)[:, None, None], W, 1).astype(np.float32)
    az = np.linspace(0, 360, W, endpoint=False, dtype=np.float32)
    E, A = np.radians(el)[:, None], np.radians(az)[None]
    s, e = math.radians(sun[0]), math.radians(sun[1])
    d = np.degrees(np.arccos(np.clip(np.sin(E) * math.sin(e) + np.cos(E) * math.cos(e) * np.cos(A - s), -1, 1)))[..., None]
    X, Z = np.sin(A) * np.cos(E), -np.cos(A) * np.cos(E)          # the ice clouds lie on a flat ceiling, so they run together towards the horizon
    t = np.maximum(np.sin(E), .06) * np.ones_like(A)
    px, pz = X / t, Z / t
    px, pz = px * .92 + pz * .39, pz * .92 - px * .39
    B = vnoise(px * .55 + 40, pz * .55 + 40, 1.0, seed)
    S1 = vnoise(px * .9 + 60, pz * 7 + 30, 1.0, seed + 1)
    S2 = vnoise(px * 2.2 + 20, pz * 19 + 10, 1.0, seed + 2)
    k = ss(.42, .80, B) * ss(.30, .85, S1 * .62 + S2 * .38) * ss(9, 26, el)[:, None]
    x += (np.minimum(c * .45 + 255 * .55, 255) - x) * (k * .66)[..., None]
    for w, q in ((46, .34), (17, .42), (4.2, .95), (2.0, 1.0)):
        x += (T.rgb(glow) - x) * np.exp(-(d / w) ** 2) * q * ss(-3.5, 5, el)[:, None, None]
    return T.done(x + np.random.default_rng(seed).uniform(-.7, .7, x.shape))


def dome(S, name, R=FAR):
    """the sky of one look, only made when a shot of the film uses it"""
    if looks.WANT and name not in looks.WANT:
        return
    L = looks.LOOKS[name]
    q = L["sky"]
    f = T.get(S.texdir, "sky_hv_" + name, t_dome, q["top"], q["mid"], q["low"], L["haze"][0], L["sun"], q.get("glow", "#fff2c8"), band=q.get("band"))
    S.mat("sky_" + name, "#ffffff", f, 1.0, kind="sky")
    E, A = np.meshgrid(np.linspace(-.6, math.pi / 2, 26), np.linspace(0, 2 * math.pi, 65), indexing="ij")
    m = sheet(np.stack([np.sin(A) * np.cos(E), np.sin(E), -np.cos(A) * np.cos(E)], 2) * R)
    S.add(Mesh(m.v, m.i, m.n, np.stack([A / (2 * math.pi), E / math.pi + .5], 2).reshape(-1, 2)), "sky_" + name, shadow=False)


# ---------------------------------------------------------------- clouds
TINTS = dict(                                                     # from the deepest shade to the full sun, then the underside
    highday=("#6f8ad6", "#93abe8", "#c3cdf0", "#ffe9d2", "#fffaf0", "#7f97d8"),
    highmorn=("#7e86cc", "#a7a8e2", "#dcc3dc", "#ffdcb4", "#fff3de", "#9a98d2"),
    highgold=("#6a4f9e", "#94619f", "#d97b80", "#ffb070", "#ffe2a6", "#7d559e"),
    pier=("#7399de", "#9bb6ee", "#c9d6f2", "#ffeeda", "#fffbf2", "#86a2e0"),
    indoor=("#8f97d6", "#b3b6e6", "#dfd3e2", "#ffe8c8", "#fff8ea", "#a5a8da"),
    fieldgold=("#6f55a2", "#9a66a2", "#dd8482", "#ffb674", "#ffe4aa", "#835ba2"),
    field=("#7c96da", "#a2b6ea", "#cdd5f0", "#ffecd6", "#fffaf0", "#92a6de"),
    fieldmorn=("#8890cc", "#b0b0e0", "#e2cad8", "#ffe0bc", "#fff4e0", "#a6a4d2"),
    fieldgrey=("#7288ae", "#94a7c6", "#bcc8d8", "#e6e6e0", "#fbf6ea", "#8094b4"))


def t_cloud(c0, c1, c2, c3, c4, under, n=256):
    """across: how much light a point gets, up: how high it lies in the cloud. Soft steps, like a brush would lay them"""
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(1, 0, n))
    a, b, c, d, e, g = (T.rgb(q) for q in (c0, c1, c2, c3, c4, under))
    x = a + (b - a) * ss(.06, .30, u)[..., None]
    x = x + (c - x) * ss(.24, .46, u)[..., None]
    x = x + (d - x) * ss(.44, .74, u)[..., None]
    x = x + (e - x) * ss(.72, .98, u)[..., None]
    x = x + (g - x) * (ss(.20, .0, v) * (1 - .75 * ss(.45, .9, u)))[..., None]
    return T.done(x)


def _fib(n, r):
    i = np.arange(n) + .5
    y, a = 1 - 2 * i / n, i * 2.39996 + r.uniform(0, 6.28)
    s = np.sqrt(1 - y * y)
    d = np.stack([np.cos(a) * s, y, np.sin(a) * s], 1) + r.normal(0, .16, (n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _field(q, lo, step, N, k):
    """soft union of balls on a grid: below 0 = inside"""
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


def _light(f, lo, step, m, sun, reach):
    """the open sun and the open sky as every point of the skin sees them, 0..1"""
    from scipy.ndimage import map_coordinates
    g = np.clip(f, -step, step)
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
    for _ in range(6):
        d = s + r.normal(0, .13, 3)
        L += hid(d / np.linalg.norm(d), reach, 12) / 6
    A = np.zeros(len(m.v))
    for d in _fib(12, r):
        e = m.n * 1.05 + d
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        A += hid(e, reach * .34, 6) / 12
    return L, A


def _gaps(f, lo, step):
    """the holes one can look right through, seen from 36 directions, as balls that stop them"""
    from scipy.ndimage import binary_fill_holes, label
    P = lo + step * np.argwhere(f < 0)
    mid, out, c = P.mean(0), [], 1.5 * step
    for pitch in (0, 24, -24):
        for yaw in range(0, 180, 15):
            a, e = math.radians(yaw), math.radians(pitch)
            w = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
            u = np.array([math.cos(a), 0, -math.sin(a)])
            v = np.cross(w, u)
            q = np.stack([(P - mid) @ u, (P - mid) @ v], 1)
            o = q.min(0) - 2 * c
            k = np.round((q - o) / c).astype(int)
            B = np.zeros(k.max(0) + 3, bool)
            B[k[:, 0], k[:, 1]] = True
            lab, n = label(binary_fill_holes(B) & ~B)
            for j in range(1, n + 1):
                g = np.argwhere(lab == j)
                if len(g) < 2:
                    continue
                h, rad = o + c * g.mean(0), c * (np.ptp(g, axis=0).max() + 1) / 2 + 1.6 * step
                near = np.linalg.norm(q - h, axis=1) < rad + 2 * c
                out.append((*(mid + u * h[0] + v * h[1] + w * np.median((P[near] - mid) @ w)), rad))
    return out


def cloud(seed, W, H, D, step, sun, towers=4, peak=.45, base=True, lobe=1.0):
    """one heaped cloud, W long (x), H high, D deep (z), its flat foot on y = 0: broad towers of big round lobes, smaller lobes on their crowns, none of the small lumps that look like clay"""
    r = np.random.default_rng(seed)
    big = []
    for i in range(towers):
        t = (i + .5) / towers + r.uniform(-.2, .2) / towers
        e = max(.20, 1 - (abs(t - peak) / max(peak, 1 - peak)) ** 1.15 * .86) * r.uniform(.82, 1.0)
        h, R = H * e, min(D * .46, W / towers * r.uniform(.70, .90), H * .46)
        x, z, y = (t - .5) * W * .80, r.uniform(-.16, .16) * D, R * .30
        while True:
            q = R * (1 - .34 * min(1, y / H)) * r.uniform(.88, 1.08)
            if y + q > h:
                y = max(q * .30, h - q)
            big.append((x + r.uniform(-.26, .26) * R, y, z + r.uniform(-.22, .22) * R, q))
            if y + q >= h - 1e-6:
                break
            y += q * r.uniform(.72, .92)
        for s in (-1, 1):
            q = R * r.uniform(.50, .70)
            big.append((x + r.uniform(-.5, .5) * R, q * r.uniform(.25, .55), z + s * R * r.uniform(.55, .80), q))
    for s in (-1, 1):                                             # the low ends run out thin
        q = H * r.uniform(.13, .18)
        big.append((s * W * .47, q * .3, r.uniform(-.1, .1) * D, q * 1.25))
    big = np.array(big)
    foot = np.array(sorted(tuple(b) for b in big if b[1] < H * .45))
    core = []                                                     # a solid heart between the towers, so no gap goes right through
    for a, b in zip(foot[:-1], foot[1:]):
        q = min(a[3], b[3]) * .86
        core.append((*((a[:3] + b[:3]) / 2 * [1, 1, .5]), q))
    core = np.array(core).reshape(-1, 4)
    mid, small = [], []
    free = lambda c, rad, o, deep: (np.linalg.norm(o[:, :3] - c, axis=1) - o[:, 3]).min() > -deep * rad
    for b in big:
        for d in _fib(17, r):
            q = b[3] * r.uniform(.40, .62) * lobe
            c = b[:3] + d * b[3] * r.uniform(.74, .92)
            if d[1] > -.12 and c[1] > 0 and free(c, q, big[np.any(big != b, axis=1)], .70):
                mid.append((*c, q))
    mid = np.array(mid).reshape(-1, 4)
    allb = np.vstack([big, mid])
    for i, b in enumerate(mid):
        for d in _fib(13, r):
            q = b[3] * r.uniform(.40, .58)
            c = b[:3] + d * b[3] * r.uniform(.78, .95)
            if d[1] > -.05 and q > 1.15 * step and free(c, q, np.delete(allb, len(big) + i, 0), .40):
                small.append((*c, q))
    small = np.array(small).reshape(-1, 4)
    q = np.vstack([big, mid, small, core])
    lo = np.array([(q[:, i] - q[:, 3]).min() for i in range(3)]) - 2.5 * step
    hi = np.array([(q[:, i] + q[:, 3]).max() for i in range(3)]) + 2.5 * step
    lo[1] = -2.5 * step
    N = [int(math.ceil((hi[i] - lo[i]) / step)) + 1 for i in range(3)]
    f = _field(np.vstack([big, mid, core]), lo, step, N, 9.0 / np.median(mid[:, 3]))
    if len(small):
        g = _field(small, lo, step, N, 8.0 / np.median(small[:, 3]))
        k = 8.0 / np.median(small[:, 3])
        f = -np.log(np.exp(np.clip(-k * f, -30, 30)) + np.exp(np.clip(-k * g, -30, 30))) / k
    for _ in range(3):
        g = _gaps(f, lo, step)
        if not g:
            break
        k = 6.0 / np.median([b[3] for b in g])
        g = _field(g, lo, step, N, k)
        f = -np.log(np.exp(np.clip(-k * f, -30, 30)) + np.exp(np.clip(-k * g, -30, 30))) / k
    if base:
        X, Y, Z = np.meshgrid(*[lo[i] + step * np.arange(N[i]) for i in range(3)], indexing="ij")
        p = -(Y - .07 * H * (vnoise(X, Z, W * .13, seed + 5) - .3))
        k = 1.2 / max(step, .05 * H)
        f = np.log(np.exp(np.clip(k * f, -30, 30)) + np.exp(np.clip(k * p, -30, 30))) / k
    for i in range(3):
        for e in (0, -1):
            np.moveaxis(f, i, 0)[e] = np.maximum(np.moveaxis(f, i, 0)[e], .01 * step)
    m = nets(f, lo, [step] * 3)
    L, A = _light(f, lo, step, m, sun, .8 * H)
    face = m.n @ np.array(sun, float)
    n1 = vnoise(m.v[:, 0] + m.v[:, 1] * .7, m.v[:, 2] - m.v[:, 1] * .7, H * .10, seed + 8) - .5
    light = L * ss(-.42, 1.02, face) * .78 + .20 * ss(.2, .9, A) + .08 * n1 + .10 * (m.v[:, 1] / H - .4)
    light *= .66 + .34 * ss(.15, .75, A)
    m.uv = np.stack([np.clip(light, .01, .99), np.clip(m.v[:, 1] / H, .01, .99)], 1)
    return m


# ---------------------------------------------------------------- soft clouds
def t_cells(n=64):
    """the billows that tear a cloud's edge: 64 x 64 x 64 points that repeat without a seam, 8 x 8 slices. red: broad ones, green: fine ones"""
    def w(c, seed):
        r = np.random.default_rng(seed)
        P, g = r.random((c, c, c, 3)), np.indices((n, n, n)).reshape(3, -1).T.astype(np.float32) / n * c
        i, best = np.floor(g).astype(int), np.full(len(g), 9., np.float32)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for d in (-1, 0, 1):
                    j = i + [a, b, d]
                    best = np.minimum(best, ((j + P[tuple((j % c).T)] - g) ** 2).sum(1))
        return 1 - np.clip(np.sqrt(best), 0, 1).reshape(n, n, n)
    A, B = w(4, 1) * .62 + w(8, 2) * .27 + w(16, 3) * .11, w(6, 4) * .55 + w(12, 5) * .30 + w(24, 6) * .15
    A, B = ((q - q.min()) / np.ptp(q) for q in (A, B))
    return _slices(np.stack([A, B, A * 0], 3), 8)


def _slices(v, cols):
    """v[x, y, z, 3] in 0..1 as one picture: every z is a small picture (x across, y down), `cols` of them in a row"""
    nx, ny, nz = v.shape[:3]
    im = np.zeros((-(-nz // cols) * ny, cols * nx, 3), np.float32)
    for z in range(nz):
        a, b = divmod(z, cols)
        im[a * ny:(a + 1) * ny, b * nx:(b + 1) * nx] = v[:, :, z].transpose(1, 0, 2)
    return T.done(im * 255 + .5)


def _heap(seed, W, H, D, towers, peak):
    """balls (x, y, z, r) of a heaped cloud: a few big lobes, and one ring of middle ones on each. No small ones: those look like clay"""
    r, q = np.random.default_rng(seed), []
    for i in range(towers):
        t = (i + .5) / towers + r.uniform(-.2, .2) / towers
        e = max(.22, 1 - (abs(t - peak) / max(peak, 1 - peak)) ** 1.2 * .85) * r.uniform(.85, 1)
        h, R = H * e, min(D * .40, W / towers * r.uniform(.62, .86), H * .40)
        x, y = (t - .5) * W * .8, R * .45
        while True:
            a = R * (1 - .40 * min(1, y / H)) * r.uniform(.85, 1.1)
            q.append((x + r.uniform(-.3, .3) * R, min(y, h - a * .9), r.uniform(-.25, .25) * D, a))
            if y + a >= h:
                break
            y += a * .85
        for s in (-1, 1):
            a = R * r.uniform(.5, .75)
            q.append((x + r.uniform(-.6, .6) * R, a * .6, s * D * .28, a))
    big, mid = np.array(q), []
    for b in big:
        for d in _fib(11, r):
            if d[1] > -.2:
                mid.append((*(b[:3] + d * b[3] * .85), b[3] * r.uniform(.32, .55)))
    return big, np.array(mid)


def t_volume(q, k, lo, step, n, H, sun, version=1):
    """red: distance to the skin / H (-.10 .. .15), green: how much sun gets there through the cloud, blue: how much open sky"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    f = _field(q, lo, step, n, k)
    Y = (lo[1] + step * np.arange(n[1]))[None, :, None]
    f = np.clip(np.maximum(f, -(Y - .02 * H) * .55) / H, -.25, .25).astype(np.float32)      # the foot is flat but soft
    den = np.clip(-f / .05, 0, 1)
    g, s, K = np.indices(n).reshape(3, -1).T * 1.0, np.array(sun, float), 14
    L, A = np.zeros(len(g)), np.zeros(len(g))
    for i in range(K):
        L += map_coordinates(den, (g + s * (.95 * H * (i + .7) / K / step)).T, order=1)
    for d in _fib(14, np.random.default_rng(1)):
        d = d * [1, .8, 1] + [0, .35, 0]
        d /= np.linalg.norm(d)
        A += np.exp(-.9 * sum(map_coordinates(den, (g + d * (t * H / step)).T, order=1) for t in (.12, .3, .5))) / 14
    L, A = (gaussian_filter(v.reshape(n), .7) for v in (np.exp(-L / K * .95 * 5.5), A))
    return _slices(np.clip(np.stack([(f + .10) / .25, L, A], 3), 0, 1), max(1, int(math.sqrt(n[2] * n[1] / n[0]))))


def soft_tints(look):
    """sun side, half light, shade, foot"""
    c = TINTS[look]
    mid = "#%02x%02x%02x" % tuple(int(round(float(v))) for v in (T.rgb(c[3]) * .25 + T.rgb(c[4]) * .75))
    return [mid, c[2], c[0], c[5]]


def volume(S, look, key, seed, W, H, D, step, towers=4, peak=.45, fog=1.0, tag="", tints=None):
    """one soft cloud, W long (x), H high, D deep (z), its foot on y = 0, lit by the sun of `look`; tints: all looks the place may be shown in.
    Gives the box it lies in; box.mat is its material and box.solid the points apart() measures. fog: 1 = fades with distance like everything else"""
    big, mid = _heap(seed, W, H, D, towers, peak)
    q, pad = np.vstack([big, mid]), .16 * H
    lo, hi = (q[:, :3] - q[:, 3:]).min(0) - pad, (q[:, :3] + q[:, 3:]).max(0) + pad
    lo[1] = -pad
    n = [int(math.ceil((hi[i] - lo[i]) / step)) + 1 for i in range(3)]
    sun = np.round(looks.sun_dir(looks.LOOKS[look]), 4)
    f = T.get(S.texdir, f"map_hv_{look}_{key}{seed}", t_volume, np.round(q, 3), round(float(7 / np.median(big[:, 3])), 5), np.round(lo, 4), step, n, H, sun)
    m = "hv_vol_" + key + tag
    S.mat(m, "#ffffff", f, 1.0, 1, kind="flat")
    S.mats[m].update(vol=dict(n=n, lo=[round(float(v), 4) for v in lo], step=step, H=H, fog=fog if tag != "_nofog" else 0.0), noise=T.get(S.texdir, "map_hv_cells", t_cells), tint={k: soft_tints(k) for k in tints or (look,)})
    e = lo + (np.array(n) - 1) * step
    b = box(*(e - lo), 0).move((lo + e) / 2 * [1, 0, 1] + [0, lo[1], 0])
    b.mat, b.solid = m, np.array([lo + pad, hi - pad])
    return b


def put(S, shapes, at, yaw, scale, node):
    """copies of soft clouds; the places are handed out to the shapes in turn"""
    at, n = np.array(at, float), len(at)
    yaw, scale = np.broadcast_to(np.asarray(yaw, float), n), np.broadcast_to(np.asarray(scale, float), n)
    for i, m in enumerate(shapes):
        k = np.arange(n) % len(shapes) == i
        if k.any():
            S.scatter(m, m.mat, at[k], np.stack([yaw[k] * 0, yaw[k], yaw[k] * 0], 1), scale[k], node=node, shadow=False)


def apart(shapes, at, yaw, scale, placed=(), centre=(0, 0), top=730.0):
    """clouds that stand in each other show the hind one's shaded side as a dark patch. From the inside out, each is moved away from the middle until it stands free; one that finds no place is left out.
    Gives the places back, a list of who stays and all outlines so far"""
    at, yaw, scale = np.array(at, float), np.broadcast_to(np.asarray(yaw, float), len(at)), np.array(scale, float)
    w = np.linspace(0, 2 * math.pi, 28, endpoint=False)
    c = np.array(centre, float)

    def egg(i, p):
        m = shapes[i % len(shapes)]
        v = getattr(m, "solid", m.v)
        lo, hi = v.min(0) * scale[i], v.max(0) * scale[i]
        a = math.radians(yaw[i])
        ax, az = np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])
        mid = np.array([p[0], p[2]]) + ax * (lo[0] + hi[0]) / 2 + az * (lo[2] + hi[2]) / 2
        return mid, ax, az, (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2, p[1] + lo[1], p[1] + hi[1]

    def meet(a, b):
        if a[6] < b[5] or b[6] < a[5]:
            return False
        for p, q in ((a, b), (b, a)):
            e = np.vstack([p[0], *(p[0] + k * (np.cos(w)[:, None] * p[1] * p[3] + np.sin(w)[:, None] * p[2] * p[4]) for k in (.55, 1.0))]) - q[0]
            if (((e @ q[1]) / q[3]) ** 2 + ((e @ q[2]) / q[4]) ** 2 < 1).any():
                return True
        return False
    out, stay = list(placed), np.ones(len(at), bool)
    for i in np.argsort(np.hypot(at[:, 0] - c[0], at[:, 2] - c[1])):
        d = np.array([at[i, 0] - c[0], at[i, 2] - c[1]])
        d /= np.linalg.norm(d) + 1e-9
        p = at[i].copy()
        while any(meet(egg(i, p), o) for o in out):
            p[[0, 2]] += d * 9
            if math.hypot(p[0] - c[0], p[2] - c[1]) > top:
                stay[i] = False
                break
        if stay[i]:
            at[i] = p
            out.append(egg(i, p))
    return at, stay, out


def mats(S, look, tag="", tints=None):
    """hv_cloud (near and middle), hv_cloudfar (paler, for the towers on the horizon), hv_trail (see-through). color = what the edge fades into"""
    q = looks.LOOKS[look]
    c = TINTS[look]
    low = q["sky"]["low"]
    mix = lambda a, k: "#%02x%02x%02x" % tuple(int(round(float(v))) for v in (T.rgb(a) + (T.rgb(low) - T.rgb(a)) * k))
    S.mat("hv_cloud" + tag, mix(c[3], .35), T.get(S.texdir, "hv_cloud_" + look, t_cloud, *c), 1.0, 1, kind="flat")
    S.mat("hv_cloudfar" + tag, mix(c[3], .6), T.get(S.texdir, "hv_cloudfar_" + look, t_cloud, *(mix(k, .30) for k in c)), 1.0, 1, kind="flat")
    S.mat("hv_trail" + tag, mix(c[4], .15), None, 1.0, 1, kind="flat", alpha=.86)
    S.mats["hv_trail" + tag].update(noise=T.get(S.texdir, "map_hv_cells", t_cells), tint={k: soft_tints(k) for k in tints or (look,)})


# ---------------------------------------------------------------- the battle high above
def _smoke(p, r0, r1, seed, sides=11):
    """a vapour trail along the points p: thin and tight at its head (the last point), wider and rougher with age"""
    from scipy.interpolate import CubicSpline
    p = np.array(p, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(12, int(s[-1] / 4.0))
    e = np.linspace(0, s[-1], n)
    q = CubicSpline(s, p, axis=0)(e)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.cross(t, [0, 1, 0])
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b = np.cross(t, a)
    k = 1 - e / s[-1]                                             # age: 1 at the old end
    g = np.random.default_rng(seed)
    lump = 1 + (.10 + .45 * k) * (vnoise(e / 9.0 + g.uniform(0, 90), e * 0 + seed, 1.0, seed) - .5) * 2
    rad = (r0 + (r1 - r0) * k ** .8) * lump * ss(0, .012, 1 - k) * (1 - .92 * ss(.90, 1.0, k))
    w = 2 * math.pi * np.arange(sides + 1) / sides
    V = q[:, None] + rad[:, None, None] * (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None])
    m = sheet(V)
    m.n = (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None]).reshape(-1, 3)
    c = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    if (c * m.n[m.i[:, 0]]).sum() < 0:
        m.i = m.i[:, ::-1]
    m.uv = np.stack([np.repeat(k, sides + 1), np.tile(w / (2 * math.pi), n)], 1)
    return m


def _bomber():
    """a twin-engined bomber as it looks from half a mile: 18 m span, a few hundred triangles; nose to +x"""
    b = lathe([(.02, 0), (.55, 1.0), (.95, 3.4), (.98, 8.0), (.70, 12.0), (.24, 15.6), (.05, 16.2)], 10).move((8.6, 0, 0), (0, 0, 90))
    wing = []
    for s in (-1, 1):
        w = np.array([[[2.6, 0, 0], [-1.9, 0, 0]], [[1.8, .25, s * 5.0], [-1.6, .25, s * 5.0]], [[.35, .55, s * 11.0], [-.85, .55, s * 11.0]]])
        for y, f in ((.16, 1), (-.16, -1)):
            m = sheet(w + [0, y, 0])
            if (m.n[:, 1].mean() > 0) != (f > 0):
                m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
            wing.append(m)
        wing.append(lathe([(.05, 0), (.50, .5), (.56, 2.4), (.1, 4.4)], 8).move((3.6, .1, s * 3.6), (0, 0, 90)))
        wing.append(box(1.5, .12, 3.2, .03).move((-6.4, .3, s * 1.7)))
        wing.append(box(1.4, 1.9, .12, .03).move((-6.7, .1, s * 3.0)))
    for w in wing:
        b = b + w
    return b


def battle(S, sun, seed=7, centre=(40, 0, 0), node="cl_far", high=1.0):
    """two boxes of bombers with their straight trails, and above them the curls the fighters drew. All of it 230 to 420 m away and high, so it is background"""
    r = np.random.default_rng(seed)
    S.mat("hv_bomber", "#46506c", rough=.7)
    P, G = [], []
    c = np.array(centre, float)
    B = _bomber()
    for (az, el, R, head, n, k) in ((-62, 27, 330, 200, 5, 1.0), (118, 31, 350, 20, 5, 1.0), (28, 40, 360, 235, 3, .9)):      # az as in the looks: 0 = -z, 90 = +x
        a, e = math.radians(az), math.radians(el * high)
        o = c + R * np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])
        h = math.radians(head)
        f = np.array([math.sin(h), 0, -math.cos(h)])
        s = np.array([-f[2], 0, f[0]])
        for i in range(n):                                        # vics of three, one behind the other
            v, j = divmod(i, 3)
            p = o - f * (v * 34 + (0, 13, 13)[j]) + s * (0, 17, -17)[j] + np.array([0, v * 5 + r.uniform(-1.5, 1.5), 0]) + s * v * 9
            G.append((*p, math.degrees(math.atan2(-f[2], f[0])), k * 1.15))
            L = r.uniform(170, 230)
            q = p - f * 9                                          # one trail to a plane: two so close together only look like stripes
            P.append(_smoke([q - f * L + [0, r.uniform(-3, 3), 0] + s * r.uniform(-4, 4), q - f * L * .6 + s * r.uniform(-2, 2), q - f * L * .3, q], .55, 3.0 * k, 100 + len(P)))
    G = np.array(G)
    S.scatter(B, "hv_bomber", G[:, :3], np.stack([G[:, 3] * 0, G[:, 3], G[:, 3] * 0], 1), G[:, 4], node=node, shadow=False)
    for i in range(15):                                           # the fighters' curls: a turn and a half, then away
        a, e, R = i / 15 * 2 * math.pi + r.uniform(-.16, .16), math.radians(r.uniform(22, 52) * high), r.uniform(240, 380)
        o = c + R * np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        q, turn, rad = [], r.uniform(3.4, 8.0) * r.choice([-1, 1]), r.uniform(20, 46)
        h0 = r.uniform(0, 6.28)
        for t in np.linspace(0, 1, 13):
            h = h0 + turn * ss(.12, .88, t)
            q.append((q[-1] if q else o) + np.array([math.cos(h) * rad * .62, 6 * math.sin(4 * t + i), math.sin(h) * rad * .62]))
        P.append(_smoke(q, .40, r.uniform(2.0, 3.6), 300 + i))
    for m in P:
        S.add(m, "hv_trail", node=node, shadow=False)
    return len(P)


# ---------------------------------------------------------------- the sky over a place on the ground
def backdrop(S, names, seed=5, war=False, foot=6.0, tag=""):
    """dome, heaped clouds in two rings and, over the airfields, the trails of the battle. names: the looks the place may have; the clouds are painted for the one the film uses"""
    use = [k for k in names if not looks.WANT or k in looks.WANT]
    for k in use:
        dome(S, k)
    if not use:
        return
    look = use[0]
    sun, r = looks.sun_dir(looks.LOOKS[look]), np.random.default_rng(seed)
    mats(S, look, tag, use)                                        # tag "_nofog": the warm dust of a room does not reach them
    S.node("hv_sky", (0, 0, 0))
    far = [volume(S, look, f"far{k}", seed + 40 + k, W, H, D, 3.6, c, p, .34, tag, use) for k, (W, H, D, c, p) in enumerate(((240, 118, 104, 5, .4), (186, 150, 104, 4, .6), (270, 84, 100, 6, .3)))]
    mid = [volume(S, look, f"mid{k}", seed + 20 + k, W, H, D, 1.8, c, p, .36, tag, use) for k, (W, H, D, c, p) in enumerate(((118, 46, 60, 4, .38), (96, 56, 58, 4, .58), (138, 38, 60, 6, .62)))]
    for shapes, n, R0, R1, y0, y1, s0, s1 in ((far, 12, 520, 660, foot, foot + 22, .8, 1.25), (mid, 12, 260, 430, 72, 150, .75, 1.25)):
        a = (np.arange(n) + r.uniform(-.28, .28, n)) / n * 2 * math.pi + r.uniform(0, 6)
        R = r.uniform(R0, R1, n)
        at = np.stack([np.cos(a) * R, r.uniform(y0, y1, n), np.sin(a) * R], 1)
        yaw, sc = r.uniform(-20, 20, n), r.uniform(s0, s1, n)
        at, stay, _ = apart(shapes, at, yaw, sc)
        for i, m in enumerate(shapes):
            k = (np.arange(n) % len(shapes) == i) & stay
            if k.any():
                put(S, [m], at[k], yaw[k], sc[k], "hv_sky")
    if war:
        battle(S, sun, seed + 2, (0, 0, 0), "hv_sky", 1.0)
