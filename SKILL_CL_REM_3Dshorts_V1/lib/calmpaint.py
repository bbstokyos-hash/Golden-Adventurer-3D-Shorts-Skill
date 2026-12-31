"""Clean painted surfaces: big calm shapes, few drawn marks, crisp edges. Every painter returns a picture array for tex.get."""
import math

import cv2
import numpy as np

import tex as T


def _hook(x, p, s, ang, col, w):
    """a small curved hand-drawn tick, wrapped round the tile"""
    n = x.shape[0]
    t = np.linspace(0, 1, 9)
    q = np.stack([(t - .5) * s, .26 * s * np.sin(t * 2.6)], 1)
    c, d = math.cos(ang), math.sin(ang)
    q = q @ np.array([[c, d], [-d, c]]) + p
    for a in (-n, 0, n):
        for b in (-n, 0, n):
            z = q + [a, b]
            if z.max() > -s and z.min() < n + s:
                for i in range(8):
                    k = math.sin((i + .5) / 8 * math.pi)
                    cv2.line(x, tuple(np.int32(z[i])), tuple(np.int32(z[i + 1])), col, max(1, int(round(w * k))), cv2.LINE_AA)


def boards(base="#b87a42", n=2048, rows=8, seed=2, gap="#4a2a1c", joints=2, var=.09, marks=5, nails=True):
    """flat warm boards: one tone each, a soft light edge, a thin dark seam, a few drawn grain marks, nail dots at the joints"""
    r = np.random.default_rng(seed)
    h = n // rows
    x = np.zeros((n, n, 3), np.float32)
    big = T.noise(n, 3, seed + 3, 3)
    for k in range(rows):
        js = np.sort((r.uniform(0, 1) + np.arange(joints) / joints + r.uniform(-.08, .08, joints)) % 1 * n).astype(int)
        tones = T.rgb(base) * (1 + r.uniform(-var, var, (joints, 1))) * (1 + r.uniform(-.025, .025, (joints, 3)))
        x[k * h:(k + 1) * h] = tones[np.searchsorted(js, np.arange(n)) % joints][None]
    x *= (1 + .10 * (big - .5) * 2)[..., None]
    x = x.copy()
    y = (np.arange(n) % h)[:, None, None]
    x *= 1 + .10 * np.exp(-((y - h * .10) / (h * .07)) ** 2) - .13 * np.exp(-((h - y) / (h * .10)) ** 2)
    x = np.ascontiguousarray(x)
    dk = tuple(float(v) for v in T.rgb(base) * .66)
    r = np.random.default_rng(seed)
    G = tuple(float(v) for v in T.rgb(gap))
    for k in range(rows):
        js = np.sort((r.uniform(0, 1) + np.arange(joints) / joints + r.uniform(-.08, .08, joints)) % 1 * n).astype(int)
        r.uniform(-var, var, (joints, 1)), r.uniform(-.025, .025, (joints, 3))
        cv2.line(x, (0, k * h), (n, k * h), G, max(5, n // 260), cv2.LINE_AA)
        for j in js:
            cv2.line(x, (int(j), k * h), (int(j), (k + 1) * h), G, max(5, n // 300), cv2.LINE_AA)
            if nails:
                for d in (-1, 1):
                    for e in (.27, .73):
                        cv2.circle(x, (int(j + d * n * .013) % n, int((k + e) * h)), max(4, n // 340), G, -1, cv2.LINE_AA)
    r = np.random.default_rng(seed + 99)
    for k in range(rows):
        for _ in range(marks):                                     # grain: short pairs of thin lines, sometimes a knot
            cx, cy, l = r.uniform(0, n), (k + r.uniform(.25, .75)) * h, r.uniform(.05, .13) * n
            t = np.linspace(0, 1, 12)
            for d in range(int(r.integers(1, 3))):
                p = np.stack([cx + t * l + d * l * .18, cy + d * h * .12 + h * .05 * np.sin(t * 3 + d)], 1)
                cv2.polylines(x, [np.int32(p)], False, dk, max(2, n // 700), cv2.LINE_AA)
            if r.random() < .22:
                cv2.ellipse(x, (int(cx), int(cy)), (int(h * .13), int(h * .07)), 0, 0, 360, dk, max(2, n // 700), cv2.LINE_AA)
    return T.done(x)


def timber(base="#8a5630", n=1024, seed=5):
    """a round or square beam: one warm tone, soft patches, small drawn grain ticks along u"""
    r = np.random.default_rng(seed)
    x = np.ascontiguousarray(np.ones((n, n, 1), np.float32) * T.rgb(base) * (1 + .16 * (T.noise(n, 4, seed, 3) - .5) * 2)[..., None])
    dk = tuple(float(v) for v in T.rgb(base) * .60)
    lt = tuple(float(v) for v in T.rgb(base) * 1.22)
    for _ in range(46):
        c = r.uniform(0, n, 2)
        _hook(x, c, r.uniform(.04, .12) * n, r.uniform(-.12, .12), dk, 5)
    for _ in range(20):
        _hook(x, r.uniform(0, n, 2), r.uniform(.04, .10) * n, r.uniform(-.1, .1), lt, 5)
    return T.done(x)


def sea(n=2048, seed=8, base="#2fb0b6", deep="#2196a6", lite="#e9fbf6"):
    """calm clear water: wide soft patches, small hooked strokes, a third of them white"""
    r = np.random.default_rng(seed)
    m = np.clip((T.noise(n, 4, seed, 3) - .42) * 4, 0, 1)[..., None]
    x = T.rgb(base) + (T.rgb(deep) - T.rgb(base)) * m * .75
    x = np.ascontiguousarray(x.astype(np.float32))
    dk, md, lt = (tuple(float(v) for v in T.rgb(c)) for c in ("#177a90", "#5fd0cc", lite))
    for c, k, a, b, w in ((dk, 150, .012, .034, 6), (md, 90, .014, .040, 6), (lt, 80, .008, .024, 6)):
        for _ in range(k):
            _hook(x, r.uniform(0, n, 2), r.uniform(a, b) * n, r.uniform(-.5, .5) + (math.pi if r.random() < .5 else 0), c, w)
    return T.done(x)


def sky(n=0, seed=4, top="#1a3a96", mid="#3a78cc", low="#a6d8ee", lit="#f6fbfb", tone="#cad8f1", body="#9fb4e2", clear=(84, 96)):
    """deep blue fading to a light horizon; clouds as drawn shapes with a hard edge, a lit top on the sun's side and two shade tones"""
    H, W = 3072, 6144
    r = np.random.default_rng(seed)
    el = np.linspace(90, -90, H)
    f = np.interp(el, [0, 4, 14, 36, 60], [0, .12, .5, .92, 1])[:, None]
    c = [T.rgb(q) for q in (low, mid, top)]
    g = np.where(f < .5, c[0] + (c[1] - c[0]) * f * 2, c[1] + (c[2] - c[1]) * (f - .5) * 2).astype(np.float32)
    x = np.repeat(g[:, None], W, 1)
    px = W / 360
    K = []
    for k in range(17): K.append((k * 360 / 17 + r.uniform(-7, 7), r.uniform(3.5, 7), r.uniform(9, 15)))
    for k in range(12): K.append((k * 360 / 12 + r.uniform(-9, 9), r.uniform(13, 20), r.uniform(15, 24)))
    for k in range(9): K.append((k * 360 / 9 + r.uniform(-12, 12), r.uniform(29, 40), r.uniform(26, 36)))
    ss = 2
    for az, e0, wd in K:
        if clear[0] < az % 360 < clear[1] and 8 < e0 < 24: az += 14
        w = int(wd * px)
        h = int(w * .62)
        cw, ch = int(w * 1.3) * ss, int(h * 1.3) * ss
        n_ = int(r.integers(6, 10))
        u = np.sort(np.linspace(.12, .88, n_) + r.uniform(-.03, .03, n_))
        R = (.10 + .13 * np.sin(np.pi * u) ** 1.2 * r.uniform(.75, 1.25, n_)) * w * ss
        foot = ch * .80
        P = [(cw * .115 + q * w * ss, foot - R[i] * .55 - .10 * w * ss * math.sin(math.pi * q) * r.uniform(.3, 1.5), R[i]) for i, q in enumerate(u)]
        M = np.zeros((ch, cw), np.uint8)
        for a, b, q in P: cv2.circle(M, (int(a), int(b)), int(q), 255, -1)
        M[int(foot):] = 0
        a0, a1 = P[0][0] - P[0][2] * .75, P[-1][0] + P[-1][2] * .75
        for q in np.linspace(a0, a1, int(r.integers(7, 11))):          # an uneven round-lobed foot
            z = w * ss * r.uniform(.035, .062) * (1 if a0 < q < a1 else .7)
            cv2.ellipse(M, (int(q), int(foot - z * .35)), (int(z * 1.5), int(z)), 0, 0, 360, 255, -1)
        L1, L2 = np.zeros_like(M), np.zeros_like(M)
        for a, b, q in P:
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
        k_ = al[..., None] * np.interp(e0, [3, 14], [.80, 1.0])      # low clouds sink into the haze
        x[y0:y0 + sz[1]][:, xs] = x[y0:y0 + sz[1]][:, xs] * (1 - k_) + col * k_
    return T.done(x)
