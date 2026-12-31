"""Real engine smoke: a cloud with depth, lit by the sun, shaded by itself, blown along by its own wind.
In a plan: flames=[dict(kind="engine", on=[x, y, z] of the chimney at second 0, v=its speed along x,
air=[x, y, z] speed of the air, beat=chuffs a second, L=life in seconds, zero=second of the film at which the shot starts, size=1, soot=0 white steam .. 1 coal smoke, look="line",
jet=[x, y, z] blast in another direction than up, start=second it begins, face=[x, 0, z] the board stands square to this instead of to the camera (long trails beside trees),
shift=metres the board stands nearer to the camera (so the ground does not cut low clouds), tone=brightness)]"""
import hashlib, math, os, sys
import numpy as np
from numba import njit

MARK = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8]
SUN = {"line": (146, 40), "snowy": (140, 30), "indoor": (112, 36), "warmday": (132, 40), "sunset": (52, 13)}
TINT = {"line": ((1.00, .965, .90), (.60, .69, .86)), "snowy": ((1.00, .955, .90), (.62, .69, .85)), "indoor": ((1.00, .87, .68), (.46, .40, .38)), "warmday": ((1.00, .955, .87), (.60, .68, .84)), "sunset": ((1.00, .82, .62), (.56, .52, .70))}


def _light(q):
    """((sun direction, height), (lit colour, shaded colour)) for the look of the scene"""
    n = q.get("look", "line")
    if n in SUN:
        return SUN[n], TINT[n]
    import looks
    L = looks.LOOKS[n]
    c = [np.array([int(L[k][i:i + 2], 16) / 255 for i in (1, 3, 5)]) for k in ("sunc", "shade")]
    dim = min(1.0, L["key"] / 3.2)
    return tuple(L["sun"]), (tuple(np.minimum(1, c[0] * 1.03) * dim), tuple((c[1] * .55 + .30) * (.35 + .65 * dim)))


@njit(cache=True, fastmath=True)
def _h(i, j, k, s):
    n = (i * 374761393 + j * 668265263 + k * 1274126177 + s * 69069) & 0x7fffffff
    n = ((n ^ (n >> 13)) * 1103515245 + 12345) & 0x7fffffff
    return ((n ^ (n >> 16)) & 0xffff) / 65535.0


@njit(cache=True, fastmath=True)
def _n(x, y, z, s):
    i, j, k = math.floor(x), math.floor(y), math.floor(z)
    a, b, c = x - i, y - j, z - k
    i, j, k = int(i), int(j), int(k)
    a, b, c = a * a * (3 - 2 * a), b * b * (3 - 2 * b), c * c * (3 - 2 * c)
    r = 0.0
    for p in range(2):
        for q in range(2):
            for m in range(2):
                r += _h(i + p, j + q, k + m, s) * (a if p else 1 - a) * (b if q else 1 - b) * (c if m else 1 - c)
    return r


@njit(cache=True, fastmath=True)
def _fill(D, C, lo, h, P):
    """P: x y z r density soot seed turn"""
    nx, ny, nz = D.shape
    for q in range(len(P)):
        cx, cy, cz, r, dn, soot, sd, tw = P[q]
        s, R = int(sd), r * 1.42
        ct, st = math.cos(tw), math.sin(tw)
        i0, i1 = max(0, int((cx - R - lo[0]) / h)), min(nx - 1, int((cx + R - lo[0]) / h) + 1)
        j0, j1 = max(0, int((cy - R - lo[1]) / h)), min(ny - 1, int((cy + R - lo[1]) / h) + 1)
        k0, k1 = max(0, int((cz - R - lo[2]) / h)), min(nz - 1, int((cz + R - lo[2]) / h) + 1)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                for k in range(k0, k1 + 1):
                    x, y, z = (lo[0] + i * h - cx) / r, (lo[1] + j * h - cy) / r, (lo[2] + k * h - cz) / r
                    d = math.sqrt(x * x + y * y + z * z)
                    if d > 1.42:
                        continue
                    x, y = x * ct - y * st, x * st + y * ct       # every ball rolls as it rises
                    b1 = 1 - abs(2 * _n(x * 1.9 + 9, y * 1.9 + 5, z * 1.9 + 7, s) - 1)
                    b2 = 1 - abs(2 * _n(x * 4.1 + 3, y * 4.1 + 11, z * 4.1 + 2, s + 1) - 1)
                    b3 = _n(x * 8.7 + 1, y * 8.7 + 4, z * 8.7 + 6, s + 2)
                    e = d + .52 * (b1 - .5) + .30 * (b2 - .5) + .20 * (b3 - .5)
                    f = (.98 - e) / .27
                    if f <= 0:
                        continue
                    f = 1.0 if f > 1 else f * f * (3 - 2 * f)
                    D[i, j, k] += f * dn
                    C[i, j, k] += f * dn * soot


@njit(cache=True, fastmath=True)
def _tri(G, x, y, z):
    nx, ny, nz = G.shape
    if x < 0 or y < 0 or z < 0 or x >= nx - 1 or y >= ny - 1 or z >= nz - 1:
        return 0.0
    i, j, k = int(x), int(y), int(z)
    a, b, c = x - i, y - j, z - k
    return (((G[i, j, k] * (1 - c) + G[i, j, k + 1] * c) * (1 - b) + (G[i, j + 1, k] * (1 - c) + G[i, j + 1, k + 1] * c) * b) * (1 - a)
            + ((G[i + 1, j, k] * (1 - c) + G[i + 1, j, k + 1] * c) * (1 - b) + (G[i + 1, j + 1, k] * (1 - c) + G[i + 1, j + 1, k + 1] * c) * b) * a)


@njit(cache=True, fastmath=True)
def _through(D, h, L, m, step):
    """how much smoke lies between each second voxel and the light"""
    a, b, c = (D.shape[0] + 1) // 2 + 1, (D.shape[1] + 1) // 2 + 1, (D.shape[2] + 1) // 2 + 1
    O = np.zeros((a, b, c), np.float32)
    for i in range(a):
        for j in range(b):
            for k in range(c):
                t, s, d = 0.0, step, step * .6
                for q in range(m):
                    t += _tri(D, 2 * i + L[0] * d / h, 2 * j + L[1] * d / h, 2 * k + L[2] * d / h) * s
                    d += s
                    s *= 1.22
                O[i, j, k] = t
    return O


@njit(cache=True, fastmath=True)
def _march(D, C, OS, OU, lo, h, cam, X0, dx, dy, W, H, sun, lit, amb, out):
    hi = lo + np.array([(D.shape[0] - 1) * h, (D.shape[1] - 1) * h, (D.shape[2] - 1) * h])
    r = np.zeros(3)
    st = h * 1.15
    for y in range(H):
        for x in range(W):
            for i in range(3):
                r[i] = X0[i] + dx[i] * (x + .5) + dy[i] * (y + .5) - cam[i]
            g = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
            t0, t1 = .2, 1e9
            for i in range(3):
                r[i] /= g
                v = r[i] if abs(r[i]) > 1e-7 else 1e-7
                a, b = (lo[i] - cam[i]) / v, (hi[i] - cam[i]) / v
                t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t1 <= t0:
                continue
            mu = r[0] * sun[0] + r[1] * sun[1] + r[2] * sun[2]
            fw = .85 + .55 * max(0.0, mu) ** 6                     # smoke before the sun glows at its thin edges
            T, c0, c1, c2 = 1.0, 0.0, 0.0, 0.0
            t = t0 + st * _h(x, y, 3, 1)
            while t < t1 and T > .012:
                gx, gy, gz = (cam[0] + r[0] * t - lo[0]) / h, (cam[1] + r[1] * t - lo[1]) / h, (cam[2] + r[2] * t - lo[2]) / h
                d = _tri(D, gx, gy, gz)
                if d > .004:
                    so = _tri(C, gx, gy, gz) / d
                    a, b = _tri(OS, gx * .5, gy * .5, gz * .5), _tri(OU, gx * .5, gy * .5, gz * .5)
                    s = (.66 * math.exp(-.85 * a) + .34 * math.exp(-.20 * a)) * fw
                    u = .34 + .66 * math.exp(-.50 * b)
                    k = 1 - math.exp(-d * st)
                    al = .97 - .52 * so
                    c0 += T * k * al * (lit[0] * s + amb[0] * u)
                    c1 += T * k * al * (1 - .030 * so) * (lit[1] * s + amb[1] * u)
                    c2 += T * k * al * (1 - .060 * so) * (lit[2] * s + amb[2] * u)
                    T *= 1 - k
                t += st
            A = 1 - T
            if A > .004:
                out[y, x, 0], out[y, x, 1], out[y, x, 2], out[y, x, 3] = c0 / A, c1 / A, c2 / A, A


def _balls(q, t):
    """the balls of smoke in the air at second t: each keeps its own shape all its life"""
    on, v, air, sz, B, L = np.array(q["on"], float), q.get("v", 0.0), np.array(q.get("air", [0, 0, 0]), float), q.get("size", 1.0), q.get("beat", 4.0), q.get("L", 3.0)
    n = q.get("per", 4)                                            # balls a chuff
    dt = 1 / (B * n)
    o = []
    for j in range(math.ceil((t - L) / dt), math.floor(t / dt) + 1):
        r = np.random.default_rng((j + 5000) * 7 + int(q.get("seed", 1)))
        a = t - j * dt
        if a <= 0 or j * dt < q.get("start", -99):
            continue
        w = (1.0, .74, .46, .30)[j % n] if n == 4 else 1.0         # the blast of one stroke, then a lull
        tau = .30
        k = tau * (1 - math.exp(-a / tau))                         # shot out of the chimney, soon caught by the air
        u = r.normal(0, 1, 3)
        jet = np.array(q["jet"], float) * (.7 + .5 * w) * k + r.normal(0, .5, 3) * [1, .35, .5] * k + [0, .5 * a * a, 0] if "jet" in q else [0, (6.4 + 1.6 * w) * k * sz ** .5 + .55 * a, 0]
        p = on + [v * (j * dt + k), 0, 0] + air * (a - k) + jet + u * [.16, .12, .16] * min(1, a * 1.6) * sz * (1 + .5 * a)
        rad = (.21 + (.62 + .20 * w) * a ** .72 * (1 + .10 * u[0])) * sz
        f = min(1, a / .04) * min(1, max(0, (L - a) / (L * .55))) ** 1.3
        dn = q.get("thick", 1.0) * 9.5 * (.45 + .55 * w) * (.21 / rad * sz) ** 1.12 / sz * f
        so = q.get("soot", .4) * (.65 + .55 * w * r.uniform(.6, 1.2)) * (.55 + .45 * math.exp(-a * .9))
        if dn > .02:
            o.append((*p, rad, dn, min(1, so), r.integers(1, 9999), u[1] * .8 + a * .9 * (1 if u[2] > 0 else -1)))
    return np.array(o, float).reshape(-1, 8)


def _frame(q, t, cam):
    """window of the cloud on the upright board through the chimney that faces the camera"""
    P = _balls(q, t)
    if not len(P):
        return None
    on = np.array(q["on"], float) + [q.get("v", 0) * t, 0, 0]
    f = np.array(q["face"], float) if "face" in q else np.array([cam[0] - on[0], 0, cam[2] - on[2]])
    f /= np.linalg.norm(f)
    on = on + f * q.get("shift", 0.0)
    a = np.array([f[2], 0, -f[0]])
    d = P[:, :3] - cam
    R = P[:, 3] * 1.3
    z = -(d @ f)
    ok = z > R + .3
    if not ok.any():
        return None
    P, d, R, z = P[ok], d[ok], P[ok, 3] * 1.42 + .28, z[ok]
    k = float((cam - on) @ f) / z
    U, V = (cam - on) @ a + d @ a * k, cam[1] - on[1] + d[:, 1] * k
    w = np.array([(U - R * k).min(), (V - R * k).min(), (U + R * k).max(), (V + R * k).max()])
    lim = q.get("window", [-14, -1.5, 14, 14])
    w = np.array([max(w[0], lim[0]), max(w[1], lim[1]), min(w[2], lim[2]), min(w[3], lim[3])])
    if w[2] - w[0] < .05 or w[3] - w[1] < .05:
        return None
    return P, on, f, a, w


def picture(q, t, cam, w, W, H):
    cam = np.array(cam, float)
    P, on, f, a, _ = _frame(q, t, cam)
    lo, hi = (P[:, :3] - P[:, 3:4] * 1.35).min(0), (P[:, :3] + P[:, 3:4] * 1.35).max(0)
    h = max(q.get("grain", .05), float(np.prod(hi - lo) / 5.0e6) ** (1 / 3))
    n = np.ceil((hi - lo) / h).astype(int) + 2
    D, C = np.zeros(n, np.float32), np.zeros(n, np.float32)
    _fill(D, C, lo, h, P)
    az, el = map(math.radians, _light(q)[0])
    sun = np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)])
    lit, amb = (np.array(c) for c in _light(q)[1])
    OS, OU = _through(D, h, sun, 9, .10), _through(D, h, np.array([.05, .99, .1]), 6, .16)
    s = (w[2] - w[0]) / W
    X0 = on + a * w[0] + np.array([0, w[3], 0])
    out = np.zeros((H, W, 4))
    _march(D, C, OS, OU, lo, h, cam, X0, a * s, np.array([0, -(w[3] - w[1]) / H, 0]), W, H, sun, lit * .86 * q.get("tone", 1.0), amb * .56 * q.get("tone", 1.0), out)
    import cv2
    pm = np.dstack([out[..., :3] * out[..., 3:], out[..., 3]]).astype(np.float32)
    pm = cv2.GaussianBlur(pm, (0, 0), .7)                          # takes the grain of the march away
    al = pm[..., 3]
    x, y = np.minimum(np.arange(W), np.arange(W)[::-1]), np.minimum(np.arange(H), np.arange(H)[::-1])
    c = pm[..., :3] / np.maximum(al, 1e-4)[..., None]
    al = al * np.clip(x / 10, 0, 1) * np.clip(y / 10, 0, 1)[:, None]
    return np.dstack([np.clip(c[..., ::-1], 0, 1) * 255, np.clip(al, 0, 1) * 255]).round().astype(np.uint8)


def put(q, t, cam):
    g = {k: v for k, v in q.items() if k not in ("t0", "t1", "at", "until", "kind")}
    t = t - g.pop("zero", 0)                                     # seconds of its own shot
    F = _frame(g, t, np.array(cam, float))
    if F is None:
        return []
    _, on, f, a, w = F
    dist = float(np.hypot(cam[0] - on[0], cam[2] - on[2]))
    px = min(q.get("res", 1500) / dist, q.get("most", 900) / max(w[2] - w[0], w[3] - w[1]))
    W, H = max(24, int((w[2] - w[0]) * px)), max(24, int((w[3] - w[1]) * px))
    w = [round(float(v), 4) for v in w]
    yaw = math.degrees(math.atan2(f[0], f[2]))
    pic = dict(kind="engine", q=g, t=round(float(t), 4), cam=[round(float(c), 4) for c in cam], box=w, w=W, h=H, own=MARK)
    return [(pic, dict(x=float(on[0]), y=float(on[1]), z=float(on[2]), ox=w[0], oy=w[1], w=round(w[2] - w[0], 4), h=round(w[3] - w[1], 4), yaw=round(yaw, 2), gain=1.0))]
