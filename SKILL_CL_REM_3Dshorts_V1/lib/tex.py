"""Painted textures made with numpy. Every function returns an 8-bit RGB (or RGBA) image; get() caches them as PNG."""
import hashlib
import inspect
import os
import re
import math
import numpy as np
import style as ST
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "..", "assets", "caption.ttf")


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def noise(n, cells, seed=0, oct=4, w=None):
    """tileable smooth noise 0..1, n x n (or n x w)"""
    w = w or n
    r = np.random.default_rng(seed)
    out, amp, tot = np.zeros((n, w), np.float32), 1.0, 0.0
    c = cells
    for _ in range(oct):
        ch, cw = max(2, c), max(2, int(c * w / n))
        g = r.random((ch, cw)).astype(np.float32)
        g = np.pad(g, 2, mode="wrap")
        k = n / ch
        big = cv2.resize(g, None, fx=w / cw, fy=k, interpolation=cv2.INTER_CUBIC)
        oy, ox = int(round(2 * k)), int(round(2 * w / cw))
        out += amp * big[oy:oy + n, ox:ox + w]
        tot += amp
        amp *= .5
        c *= 2
    out /= tot
    lo, hi = np.percentile(out, [1, 99])
    return np.clip((out - lo) / (hi - lo), 0, 1)


def paint(base, dark, light, f):
    """three-stop colour ramp"""
    a, b, c = rgb(dark), rgb(base), rgb(light)
    f = f[..., None]
    return np.where(f < .5, a + (b - a) * f * 2, b + (c - b) * (f - .5) * 2)


def done(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def hx(c, k=1.0):
    return [int(min(255, max(0, v * k))) for v in rgb(c)]


def warm(c, d):
    """shift a colour array towards orange (d > 0) or blue (d < 0)"""
    return c * np.array([1 + d, 1, 1 - d], np.float32)


def blur(x, s):
    """soft blur that wraps round, so tiles stay seamless"""
    p = int(s * 3) + 1
    if x.ndim == 2:
        return cv2.GaussianBlur(np.pad(x, p, mode="wrap"), (0, 0), s)[p:-p, p:-p]
    return cv2.GaussianBlur(np.pad(x, ((p, p), (p, p), (0, 0)), mode="wrap"), (0, 0), s)[p:-p, p:-p]


def strokes(n, count, length, width, angle=0, spread=.4, seed=0, w=None):
    """brush marks, -1..1: short curved strokes that wrap round the tile"""
    w = w or n
    r = np.random.default_rng(seed)
    x = np.zeros((n, w), np.float32)
    for _ in range(count):
        p, a, L = r.uniform(0, 1, 2) * [w, n], angle + r.normal(0, spread), length * r.uniform(.4, 1.3)
        c = r.normal(0, .25)
        t = np.linspace(-.5, .5, 6)
        q = p + np.stack([np.cos(a + c * t) * L * t, np.sin(a + c * t) * L * t], 1)
        v, k = float(r.uniform(-1, 1)), max(1, int(width * r.uniform(.4, 1.4)))
        for dx in ((0, w) if q[:, 0].min() < 0 else (0, -w) if q[:, 0].max() > w else (0,)):
            for dy in ((0, n) if q[:, 1].min() < 0 else (0, -n) if q[:, 1].max() > n else (0,)):
                cv2.polylines(x, [np.int32((q + [dx, dy]) * 8)], False, v, k, cv2.LINE_AA, 3)
    return x


def edge(m, d):
    """bevel of a 0..1 height mask: light on the upper left side, dark on the lower right"""
    return np.roll(m, (d, d), (0, 1)) * -1 + np.roll(m, (-d, -d), (0, 1))


def cracks(x, n, count, col, seed, step=22, w=2):
    r = np.random.default_rng(seed)
    for _ in range(count):
        p, a = r.integers(0, n, 2).astype(float), r.uniform(0, 6.28)
        q = [p.copy()]
        for _ in range(int(r.integers(4, 11))):
            a += r.normal(0, .55)
            p = p + np.array([np.cos(a), np.sin(a)]) * r.uniform(.4, 1.3) * step
            q.append(p.copy())
        cv2.polylines(x, [np.int32(np.array(q) + [2, 2])], False, [min(255, int(v * 1.5 + 30)) for v in col], w, cv2.LINE_AA)
        cv2.polylines(x, [np.int32(q)], False, col, w, cv2.LINE_AA)
    return x


def blotch(base, dark, light, n=1024, cells=5, seed=1, specks=0, speck="#ffffff"):
    """sand, soil, plaster: soft patches, brush marks, pebbles with a lit side and a shadow"""
    n = max(n, 1024)
    x = paint(base, dark, light, np.clip(noise(n, cells, seed, 5) * .62 + noise(n, 34, seed + 1, 3) * .22 + .08 + strokes(n, 2600, 70, 9, .3, .5, seed + 2) * .12, 0, 1))
    x = x * (1 + .07 * (noise(n, 150, seed + 3, 2) - .5))[..., None]
    r = np.random.default_rng(seed + 5)
    x = done(x)
    for _ in range(int(specks * 2.2)):
        c = r.integers(0, n, 2)
        a = r.uniform(1.5, 5.5) * (1 + 1.4 * (r.random() < .10))
        ax, rot, k = (int(a * 8), int(a * r.uniform(5, 7))), float(r.uniform(0, 180)), r.uniform(.72, 1.18)
        for d, q in ((1.6, hx(dark, .72)), (0, hx(speck, k)), (-.9, hx(speck, k * 1.22))):
            s = 1 if d >= 0 else .55
            cv2.ellipse(x, [int((v + d) * 8) for v in c], (int(ax[0] * s), int(ax[1] * s)), rot, 0, 360, q, -1, cv2.LINE_AA, 3)
    return x


def grass(base="#6da53a", dark="#3f7a2c", light="#b4d65c", n=2048, seed=62):
    """a lawn painted blade by blade, dark ones first"""
    r = np.random.default_rng(seed)
    f = noise(n, 5, seed, 4)
    x = done(paint(base, dark, light, f * .5 + .1))
    for k in range(5):
        for _ in range(9000):
            p = r.integers(0, n, 2)
            v = np.clip(.10 + .17 * k + .35 * (f[p[1], p[0]] - .5) + r.normal(0, .09), 0, 1)
            c = rgb(dark) * .85 + (rgb(base) - rgb(dark) * .85) * v * 2 if v < .5 else rgb(base) + (rgb(light) - rgb(base)) * (v - .5) * 2
            a, L = -np.pi / 2 + r.normal(0, .45), r.uniform(9, 24)
            q = (p[0] + np.cos(a) * L, p[1] + np.sin(a) * L)
            cv2.line(x, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), [int(u) for u in c], 2, cv2.LINE_AA)
    for _ in range(90):
        c = tuple(int(q) for q in r.integers(8, n - 8, 2))
        cv2.circle(x, c, 5, [(250, 246, 226), (250, 214, 92), (240, 150, 160)][int(r.integers(3))], -1, cv2.LINE_AA)
        cv2.circle(x, c, 2, (226, 160, 40), -1, cv2.LINE_AA)
    return x


def planks(base="#b5793f", n=2048, rows=6, seed=2, gap="#3a2216", joint=True):
    """boards with drawn grain, knots, worn edges and nail heads"""
    r = np.random.default_rng(seed)
    h = n // rows
    out = np.zeros((h * rows, n, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:n].astype(np.float32)
    for k in range(rows):
        warp = cv2.resize(noise(256, 2, seed * 31 + k, 3), (n, 256 * 4))[:h]
        yv = yy / h * r.uniform(5, 8) + warp * 3.2
        for _ in range(int(r.integers(1, 4))):                    # knots push the grain aside
            kx, ky, s = r.uniform(.08, .92) * n, r.uniform(.25, .75) * h, r.uniform(.07, .15) * h
            d = np.hypot((xx - kx) / 2.4, yy - ky) / s
            yv = yv + np.sign(yy - ky) * 1.3 * np.exp(-d * .55)
            yv = np.where(d < 1.6, d * 2.2, yv)
        g = np.abs((yv * 2) % 1 - .5) * 2
        line = np.clip(1 - g / .20, 0, 1)
        fine = cv2.resize(r.random((h, 26)).astype(np.float32), (n, h), interpolation=cv2.INTER_CUBIC)
        t = .86 + .24 * warp + .12 * (fine - .5) - .26 * line * (.4 + .6 * cv2.resize(r.random((4, 14)).astype(np.float32), (n, h), interpolation=cv2.INTER_CUBIC))
        b = warm(rgb(base) * r.uniform(.78, 1.16), r.uniform(-.05, .07))
        q = b * t[..., None]
        e = np.minimum(yy, h - 1 - yy)
        q *= (1 + .28 * np.exp(-((yy - 13) / 6) ** 2) - .42 * np.exp(-((h - yy) / 13) ** 2))[..., None]      # lit top edge, dark bottom edge
        chipd = np.clip((cv2.resize(noise(256, 22, seed + k * 3, 3), (n, 256 * 4))[:h] - .70) * 9, 0, 1) * np.exp(-(e / 26) ** 2)
        q = q + (rgb(base) * 1.42 - q) * chipd[..., None] * .7
        out[k * h:(k + 1) * h] = q
    out = done(out)
    for k in range(rows):
        y = k * h
        cv2.line(out, (0, y), (n, y), hx(gap), 12)
        if joint:
            x = int(r.integers(60, n - 60))
            cv2.line(out, (x, y), (x, y + h), hx(gap), 10)
            cv2.line(out, (x + 8, y + 8), (x + 8, y + h - 8), hx(base, 1.28), 3)
            for s in (-32, 32):
                for q in (h // 4, 3 * h // 4):
                    cv2.circle(out, ((x + s) % n, y + q + 2), 9, hx(gap, .7), -1, cv2.LINE_AA)
                    cv2.circle(out, ((x + s) % n - 2, y + q - 1), 4, hx(base, 1.35), -1, cv2.LINE_AA)
    return cv2.resize(out, (n, n), interpolation=cv2.INTER_AREA)


def slabs(base="#d3b886", line="#7c6544", n=2048, k=4, seed=3, stagger=True, vary=.12, gap=7, ncracks=16):
    """paving: every stone has its own tone, worn rounded edges, brush marks, pits and moss in the joints"""
    r = np.random.default_rng(seed)
    s = n // k
    wob = np.stack([noise(n, 22, seed + 40, 3), noise(n, 22, seed + 41, 3)], 2) - .5
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    X, Y = xx + wob[..., 0] * 20, yy + wob[..., 1] * 20
    a = np.floor(Y / s).astype(int)
    o = np.where(a % 2 == 1, s / 2, 0) if stagger else 0
    b = np.floor((X + o) / s).astype(int)
    dx, dy = np.minimum((X + o) % s, s - (X + o) % s), np.minimum(Y % s, s - Y % s)
    rr = 34.0
    q = np.maximum(rr - dx, 0) ** 2 + np.maximum(rr - dy, 0) ** 2
    d = np.where((dx < rr) & (dy < rr), rr - np.sqrt(q), np.minimum(dx, dy))        # distance to a round-cornered border
    tone = r.uniform(1 - vary, 1 + vary, (k, k))[a % k, b % k]
    hue = r.uniform(-.045, .06, (k, k))[a % k, b % k]
    f = np.clip(noise(n, 7, seed, 5) * .55 + noise(n, 60, seed + 1, 3) * .25 + .10 + strokes(n, 3600, 90, 10, .5, .7, seed + 2) * .13, 0, 1)
    x = paint(base, "#%02x%02x%02x" % tuple(hx(base, .76)), "#%02x%02x%02x" % tuple(hx(base, 1.17)), f) * tone[..., None]
    x = x * np.stack([1 + hue, np.ones_like(hue), 1 - hue * 1.4], 2)
    m = np.clip((d - gap) / 5, 0, 1).astype(np.float32)
    e = edge(blur(m, 3), 5)
    x = x * (1 + .34 * np.clip(e, 0, 1) - .40 * np.clip(-e, 0, 1))[..., None]
    moss = np.clip((noise(n, 9, seed + 6, 4) - .60) * 4, 0, 1)[..., None]
    joint = (rgb(line) * (1 - moss) + rgb("#6f7a3c") * moss) * (.75 + .5 * noise(n, 90, seed + 7, 2))[..., None]
    x = done(joint + (x - joint) * m[..., None])
    for _ in range(420):                                          # pits and chips
        c, w = r.integers(0, n, 2), r.uniform(2, 6)
        cv2.circle(x, (int(c[0] + 2), int(c[1] + 2)), int(w), hx(base, 1.16), -1, cv2.LINE_AA)
        cv2.circle(x, (int(c[0]), int(c[1])), int(w), hx(base, .68), -1, cv2.LINE_AA)
    return cracks(x, n, ncracks, hx(line, .75), seed + 9, 40, 2 if gap < 5 else 4)


def bricks(base="#b4573c", mortar="#d9c7a8", n=2048, rows=12, seed=4):
    """hand-laid bricks: mixed tones, lit edges, chips, stains"""
    r = np.random.default_rng(seed)
    h, w = n / rows, n / 6
    wob = np.stack([noise(n, 30, seed + 40, 3), noise(n, 30, seed + 41, 3)], 2) - .5
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    X, Y = xx + wob[..., 0] * 14, yy + wob[..., 1] * 14
    a = np.floor(Y / h).astype(int)
    o = np.where(a % 2 == 1, w / 2, 0)
    b = np.floor((X + o) / w).astype(int)
    d = np.minimum(np.minimum((X + o) % w, w - (X + o) % w), np.minimum(Y % h, h - Y % h))
    tone = (r.uniform(.74, 1.22, (rows, 6)) * np.where(r.random((rows, 6)) < .10, .66, 1))[a % rows, b % 6]
    hue = r.uniform(-.06, .08, (rows, 6))[a % rows, b % 6]
    x = rgb(base) * (tone * (.80 + .30 * noise(n, 26, seed, 4) + .12 * strokes(n, 3000, 46, 7, 0, .5, seed + 2)))[..., None]
    x = x * np.stack([1 + hue, np.ones_like(hue), 1 - hue], 2)
    m = np.clip((d - 8) / 4, 0, 1).astype(np.float32) * np.clip(1 - 9 * np.clip(noise(n, 60, seed + 5, 2) - .91, 0, 1), 0, 1)
    e = edge(blur(m, 2.2), 4)
    x = x * (1 + .40 * np.clip(e, 0, 1) - .42 * np.clip(-e, 0, 1))[..., None]
    g = rgb(mortar) * (.66 + .34 * noise(n, 80, seed + 7, 3))[..., None]
    x = g + (x - g) * m[..., None]
    return done(x * (1 - .26 * np.clip(noise(n, 5, seed + 8, 5) * 2 - 1.1, 0, 1))[..., None])


def rust_runs(n, count, seed, wide=12, long=220):
    """stains that start at a point and run down, crisp at the top and fading"""
    r = np.random.default_rng(seed)
    run = np.zeros((n, n), np.float32)
    for _ in range(count):
        px, py, L, w = int(r.integers(0, n)), int(r.integers(0, n)), int(r.integers(long // 5, long)), int(r.integers(3, wide))
        for q in range(L):
            k = max(1, int(w * (1 - .6 * q / L)))
            run[(py + q) % n, np.arange(px - k // 2, px + k // 2 + 1) % n] = np.maximum(run[(py + q) % n, np.arange(px - k // 2, px + k // 2 + 1) % n], (1 - q / L) ** .8)
    return blur(run, 1.6)


def ribs(base="#2f7fb0", n=1024, k=8, seed=5, dirt=.35):
    """corrugated metal: a highlight and a shadow on each fold, sheet joints, screws, rust"""
    u = np.linspace(0, k, n, endpoint=False) % 1
    s = np.sin(u * 2 * np.pi)
    sh = .30 * np.clip(s, -1, 1) + .34 * np.exp(-((u - .20) / .035) ** 2) - .34 * np.exp(-((u - .70) / .07) ** 2)
    x = rgb(base) * (1 + sh)[None, :, None] * np.ones((n, 1, 1))
    x = x * (1 - dirt * np.maximum(noise(n, 6, seed, 5) - .5, 0) * 1.4 + .05 * strokes(n, 500, 120, 8, np.pi / 2, .1, seed + 1))[..., None]
    f = np.clip(rust_runs(n, 34, seed + 2, 14, 260) + np.clip(noise(n, 14, seed + 3, 4) * 3 - 2.45, 0, 1), 0, 1)[..., None] * dirt * 1.9
    x = done(x * (1 - f) + rgb("#9a4f22") * f)
    for y in (0, n // 2):
        cv2.line(x, (0, y + 4), (n, y + 4), hx(base, .45), 5)
        cv2.line(x, (0, y + 9), (n, y + 9), hx(base, 1.5), 2)
        for q in range(k):
            c = (int((q + .22) * n / k), y + 22)
            cv2.circle(x, (c[0] + 1, c[1] + 2), 6, hx(base, .4), -1, cv2.LINE_AA)
            cv2.circle(x, c, 4, hx(base, 1.6), -1, cv2.LINE_AA)
    return x


def plates(base="#26303f", n=2048, rows=4, cols=3, seed=6, rust=.5, rivet=True):
    """riveted steel: stepped sheets, rivets with a glint, scratches, defined rust patches and runs"""
    r = np.random.default_rng(seed)
    x = rgb(base) * (.84 + .28 * noise(n, 5, seed, 5) + .10 * strokes(n, 1800, 130, 12, 0, .5, seed + 1))[..., None]
    hh = n // rows
    for a in range(rows):
        g = 1.10 - .22 * np.linspace(0, 1, hh)[:, None, None]      # each sheet catches light at its top
        for b in range(cols):
            o = (n // cols // 2) * (a % 2)
            xs = np.arange(b * n // cols + o, (b + 1) * n // cols + o) % n
            x[a * hh:(a + 1) * hh, xs] = warm(x[a * hh:(a + 1) * hh, xs] * r.uniform(.88, 1.12), r.uniform(-.03, .04)) * g
    if rust:
        p = np.clip((noise(n, 8, seed + 9, 6) - .74) * 12, 0, 1)
        f = np.clip(p + rust_runs(n, 70, seed + 4, 16, 420) * .85, 0, 1)
        rim = np.clip(blur(p, 5) * 2.2 - p * 2, 0, 1)[..., None]
        c = paint("#a5542a", "#5c2c1a", "#dd8a45", noise(n, 46, seed + 3, 3))
        x = x * (1 - f[..., None] * rust) + c * f[..., None] * rust
        x = x * (1 - .35 * rim * rust)
    x = done(x)
    sc = strokes(n, 130, 90, 2, .2, .9, seed + 6)
    x = done(x + np.clip(sc, 0, 1)[..., None] * 46)
    dk, lt = hx(base, .42), [int(min(255, v * 1.45 + 26)) for v in rgb(base)]
    for a in range(rows):
        y = a * hh
        cv2.line(x, (0, y), (n, y), dk, 11)
        cv2.line(x, (0, y + 10), (n, y + 10), lt, 4)
        for b in range(cols):
            o = (b * n // cols + (n // cols // 2) * (a % 2)) % n
            cv2.line(x, (o, y), (o, y + hh), dk, 9)
            cv2.line(x, (o + 8, y + 10), (o + 8, y + hh - 6), lt, 3)
            if rivet:
                for q in range(44, hh - 10, 52):
                    cv2.circle(x, (o + 27, y + q + 3), 9, dk, -1, cv2.LINE_AA)
                    cv2.circle(x, (o + 26, y + q), 6, lt, -1, cv2.LINE_AA)
        if rivet:
            for q in range(0, n, 52):
                cv2.circle(x, (q + 12, y + 35), 9, dk, -1, cv2.LINE_AA)
                cv2.circle(x, (q + 11, y + 32), 6, lt, -1, cv2.LINE_AA)
    return x


def hull(top="#34507c", low="#c23a2a", line="#fbf0d8", n=2048, wl=.46, seed=21):
    """ship side: blue above, white boot line, red below; top of the picture is the rail"""
    a = cv2.resize(plates(top, 2048, 5, 4, seed, .42), (n, n // 2), interpolation=cv2.INTER_AREA)
    b = cv2.resize(plates(low, 2048, 5, 4, seed + 1, .30), (n, n // 2), interpolation=cv2.INTER_AREA)
    h = n // 2
    y = int(h * (1 - wl))
    a[y:] = b[y:]
    a[y - 15:y + 15] = done(rgb(line) * (.82 + .2 * noise(n, 30, seed + 5, 3)[:30])[..., None])
    for q, c in ((y - 15, .35), (y + 15, .35)):
        cv2.line(a, (0, q), (n, q), hx(low, c), 4)
    a[26:40] = hx(line, .92)                                      # rail stripe
    g = np.clip(np.linspace(-.25, 1, h - y), 0, 1)[:, None, None] * (.6 + .8 * noise(n, 20, seed + 6, 4)[:h - y])[..., None]
    a[y:] = done(a[y:] * (1 - .42 * g) + rgb("#6a8244") * .42 * g)      # weed towards the keel
    return a


def water(deep="#0f6d9e", mid="#1fa0c8", light="#c9fbf6", n=2048, seed=7):
    """painted sea: stepped bands of colour with thin bright rims, small glints and darker troughs"""
    f = noise(n, 5, seed, 4)
    w1, w2 = noise(n, 7, seed + 1, 3) - .5, noise(n, 7, seed + 2, 3) - .5
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    g = cv2.remap(np.pad(noise(n, 9, seed + 3, 4), 1, mode="wrap"), ((xx + w1 * 200) % n).astype(np.float32), ((yy + w2 * 200) % n).astype(np.float32), cv2.INTER_LINEAR)
    q = g * 5
    lev, fr = np.floor(q), q % 1
    t = np.clip((lev + np.clip((fr - .80) / .20, 0, 1)) / 5 * .75 + f * .25, 0, 1)
    x = paint(mid, deep, "#4fc9dc", t)
    rim = np.clip(1 - np.abs(fr - .93) / .055, 0, 1) * np.clip(f * 2.2 - .55, 0, 1) * (lev >= 2)
    x = x + (rgb(light) - x) * (rim * .72)[..., None]
    gl = np.clip(strokes(n, 900, 46, 6, 0, .16, seed + 5), 0, 1) ** 2 * np.clip(noise(n, 8, seed + 6, 3) * 3 - 1.5, 0, 1)
    x = x + (rgb("#f4fffc") - x) * np.clip(gl, 0, 1)[..., None] * .75
    return done(x)


def sacks(base="#d6b981", n=1024, seed=8):
    """coarse cloth: over-and-under threads, seams, dust"""
    yy, xx = np.mgrid[0:n, 0:n]
    c = n // 64
    over = ((xx // c + yy // c) % 2).astype(np.float32)
    a, b = np.sin((yy % c + .5) / c * np.pi), np.sin((xx % c + .5) / c * np.pi)
    t = np.where(over > 0, a, b) * .34 + .74
    x = rgb(base) * (t * (.82 + .32 * noise(n, 5, seed, 5)))[..., None]
    return done(x * (1 + .10 * strokes(n, 400, 120, 10, 0, 1.5, seed + 1))[..., None])


def weave(a="#8e2f3a", b="#c9943c", c="#22364f", n=1024, seed=9):
    """patterned rug: borders, lattice and medallion"""
    x = np.zeros((n, n, 3), np.uint8) + np.uint8(rgb(a))
    A, B, C = ([int(v) for v in rgb(q)] for q in (a, b, c))
    for i, (p, col) in enumerate(((0, C), (46, B), (58, A), (96, B), (104, C), (150, B), (158, A))):
        cv2.rectangle(x, (p, p), (n - 1 - p, n - 1 - p), col, -1)
    for q in range(64, n - 60, 38):
        for (u, v) in ((q, 77), (q, n - 78), (77, q), (n - 78, q)):
            cv2.circle(x, (u, v), 8, B, -1, cv2.LINE_AA)
        for (u, v) in ((q, 127), (q, n - 128), (127, q), (n - 128, q)):
            cv2.drawMarker(x, (u, v), B, cv2.MARKER_DIAMOND, 18, 3, cv2.LINE_AA)
    for k in range(-n, n, 64):
        for s in (1, -1):
            p = np.array([[k, 160], [k + n - 320, n - 160]]) if s > 0 else np.array([[k + n - 320, 160], [k, n - 160]])
            lay = x.copy()
            cv2.line(lay, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), [int(v * .78) for v in A], 3, cv2.LINE_AA)
            x[160:n - 160, 160:n - 160] = lay[160:n - 160, 160:n - 160]
    t = np.linspace(0, 2 * np.pi, 200)
    for R, col in ((250, B), (238, C), (170, B), (160, A), (80, B), (66, C)):
        rr = R * (1 + .10 * np.cos(t * 8))
        cv2.fillPoly(x, [np.int32(np.stack([n / 2 + rr * np.cos(t), n / 2 + rr * np.sin(t)], 1))], col, cv2.LINE_AA)
    return done(x * (.9 + .16 * noise(n, 60, seed, 2))[..., None])


_lit = {}


def facade(wall="#e3cfa6", n=2048, floors=4, cols=4, seed=10, glass="#3f6f94", trim="#fbf1da", dark="#54432f", lit=0.0, shutters=None, brick=None):
    """building front: plaster with bare brick patches, framed windows with curtains, shutters, balconies, boxes of flowers, cornices"""
    n = max(n, 2048)
    r = np.random.default_rng(seed)
    f = np.clip(noise(n, 5, seed, 5) * .6 + noise(n, 50, seed + 1, 3) * .2 + .1 + strokes(n, 1800, 120, 14, .2, .6, seed + 2) * .1, 0, 1)
    x = paint(wall, "#%02x%02x%02x" % tuple(hx(wall, .80)), "#%02x%02x%02x" % tuple(hx(wall, 1.12)), f)
    bare = np.clip((noise(n, 6, seed + 3, 5) - .80) * 16, 0, 1) if not brick else np.ones((n, n), np.float32)    # brick = colour of an all-brick front
    br = cv2.resize(bricks(brick or "#b5654a", "#c8b494", 1024, 8 * floors if brick else 16, seed + 4), (n, n)).astype(np.float32)
    rim = np.clip(np.roll(bare, (7, 7), (0, 1)) - bare, 0, 1)
    x = x * (1 - bare[..., None]) + br * bare[..., None]
    x = x * (1 - .45 * rim)[..., None]
    x = x * (1.04 - .16 * np.linspace(0, 1, n) ** 2)[:, None, None]
    x = done(x)
    c = hx
    glow = np.zeros((n, n), np.uint8)
    sh = shutters or ["#2f7d78", "#a8452f", "#3d5f92", "#6b7f3f", "#7a4a2e"][seed % 5]
    fh, fw = n // floors, n // cols

    def slab(x0, y0, x1, y1, col, w=5):
        cv2.rectangle(x, (x0 + 8, y0 + 10), (x1 + 8, y1 + 10), c(wall, .62), -1)
        cv2.rectangle(x, (x0, y0), (x1, y1), c(col), -1)
        cv2.rectangle(x, (x0, y0), (x1, y0 + max(4, (y1 - y0) // 5)), c(col, 1.12), -1)
        cv2.rectangle(x, (x0, y0), (x1, y1), c(dark, .8), w, cv2.LINE_AA)
    for a in range(floors):
        y = a * fh
        cv2.rectangle(x, (0, y), (n, y + 22), c(trim, .94), -1)
        cv2.rectangle(x, (0, y + 22), (n, y + 34), c(wall, .60), -1)
        cv2.line(x, (0, y), (n, y), c(dark, .9), 5)
        for b in range(cols):
            w, h = int(fw * .40), int(fh * .56)
            x0, y0 = b * fw + (fw - w) // 2, y + int(fh * .22)
            m = max(10, fw // 34)
            slab(x0 - m, y0 - m, x0 + w + m, y0 + h + m, trim)
            on = r.random() < lit
            g0, g1 = (rgb("#ffe29a"), rgb("#ffad45")) if on else (rgb(glass) * 1.55, rgb(glass) * .50)
            gr = np.linspace(0, 1, h)[:, None, None]
            x[y0:y0 + h, x0:x0 + w] = done((g0 + (g1 - g0) * gr) * np.ones((1, w, 1)))
            if on:
                glow[y0:y0 + h, x0:x0 + w] = 1
            kind = r.random()
            if kind < .6:                                         # curtains
                cc = ["#f4e9d2", "#d98a6a", "#e6c46a", "#b9d0d8"][int(r.integers(4))]
                for s in (0, 1):
                    q = np.array([[0, 0], [w * .34, 0], [w * .20, h * .55], [w * .26, h], [0, h]])
                    q[:, 0] = x0 + (w - q[:, 0] if s else q[:, 0])
                    q[:, 1] += y0
                    cv2.fillPoly(x, [np.int32(q)], c(cc, .92 if s else 1.0), cv2.LINE_AA)
                    for e in (.08, .16, .24):
                        u = x0 + int((1 - e) * w if s else e * w)
                        cv2.line(x, (u, y0), (u, y0 + int(h * .9)), c(cc, .72), 4, cv2.LINE_AA)
            elif kind < .75:                                      # blind
                for q in range(int(h * r.uniform(.3, .7)) // 16):
                    cv2.rectangle(x, (x0, y0 + q * 16), (x0 + w, y0 + q * 16 + 11), c("#efe3c8", 1 - .04 * (q % 3)), -1)
            if not on:
                lay = x[y0:y0 + h, x0:x0 + w].copy()
                for u, k in ((.10, .16), (.34, .07)):
                    cv2.fillPoly(lay, [np.int32([[w * u, h], [w * (u + k), h], [w * (u + k + .42), 0], [w * (u + .42), 0]])], (214, 236, 246), cv2.LINE_AA)
                x[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(lay, .55, x[y0:y0 + h, x0:x0 + w], .45, 0)
            x[y0:y0 + h // 12, x0:x0 + w] = done(x[y0:y0 + h // 12, x0:x0 + w] * .55)      # the frame's own shadow
            for p, q in (((x0 + w // 2, y0), (x0 + w // 2, y0 + h)), ((x0, y0 + h // 3), (x0 + w, y0 + h // 3))):
                cv2.line(x, p, q, c(dark, .9), 19)
                cv2.line(x, p, q, c(trim), 11)
            cv2.rectangle(x, (x0, y0), (x0 + w, y0 + h), c(dark, .8), 6, cv2.LINE_AA)
            if (b + a * 2 + seed) % 3:                            # shutters, sometimes one half closed
                sw = int(w * .42)
                for s in (-1, 1):
                    xs = x0 - m - sw - 4 if s < 0 else x0 + w + m + 4
                    slab(xs, y0 - 6, xs + sw, y0 + h + 6, sh)
                    for q in range(y0 + 12, y0 + h - 8, 22):
                        cv2.line(x, (xs + 12, q), (xs + sw - 12, q), c(sh, .66), 8)
                        cv2.line(x, (xs + 12, q + 7), (xs + sw - 12, q + 7), c(sh, 1.25), 4)
            slab(x0 - m - 14, y0 + h + m, x0 + w + m + 14, y0 + h + m + max(16, fh // 22), trim)
            u = r.random()
            if u < .30:                                           # flowers on the sill
                yb = y0 + h + m
                slab(x0 - 4, yb - 36, x0 + w + 4, yb + 2, "#a3593a")
                for _ in range(46):
                    p = (int(r.uniform(x0, x0 + w)), int(yb - 40 - r.uniform(0, 34)))
                    cv2.circle(x, p, int(r.uniform(7, 14)), c(["#3f8a3a", "#5aa648", "#2f6f33"][int(r.integers(3))]), -1, cv2.LINE_AA)
                for _ in range(20):
                    p = (int(r.uniform(x0, x0 + w)), int(yb - 42 - r.uniform(0, 34)))
                    cv2.circle(x, p, 7, c(["#f25a5a", "#ffd34d", "#ff9ac0"][(b + a) % 3]), -1, cv2.LINE_AA)
            elif u < .55 and a < floors - 1:                      # iron balcony
                yb, xa, xb = y0 + h + m + 6, x0 - m - 30, x0 + w + m + 30
                cv2.rectangle(x, (xa, yb + 26), (xb, yb + 60), c(wall, .55), -1)
                for q in range(xa, xb + 1, 22):
                    cv2.line(x, (q, yb - int(h * .34)), (q, yb), c("#2a2630"), 5, cv2.LINE_AA)
                cv2.line(x, (xa, yb - int(h * .34)), (xb, yb - int(h * .34)), c("#2a2630"), 10)
                slab(xa - 8, yb, xb + 8, yb + 24, trim)
            elif u < .68:                                         # air cooler
                yb = y0 + h + m + fh // 22 + 4
                if yb + 60 < (a + 1) * fh:
                    slab(x0 + w // 2, yb, x0 + w // 2 + 92, yb + 56, "#d9dcd8")
                    cv2.circle(x, (x0 + w // 2 + 30, yb + 28), 20, c("#59646a"), -1, cv2.LINE_AA)
            for _ in range(3):
                px = int(r.uniform(x0 - 20, x0 + w + 20))
                L = int(r.uniform(.06, .22) * fh)
                y2 = y0 + h + m + fh // 22
                q = x[y2:min(n, y2 + L), px:px + int(r.integers(5, 16))]
                if q.size:
                    q[:] = done(q * (1 - .30 * np.linspace(1, 0, q.shape[0])[:, None, None]))
    _lit["last"] = cv2.resize(x * glow[..., None], (1024, 1024), interpolation=cv2.INTER_AREA)
    return x


def _cumulus(x, az, el, size, r, lit, shade, sun_az, squash=.62):
    """one heaped cloud made of shaded puffs on a flat base. x is the 2:1 sky picture"""
    H, W = x.shape[:2]
    s = size / 180 * H
    cx, cy = az / 360 * W, (90 - el) / 180 * H
    wx = 1 / max(.35, np.cos(np.radians(el)))
    R = int(s * 1.5 * wx) + 4
    h, w = int(s * 1.3) + 4, 2 * R
    col, al = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = 1 if ((sun_az - az + 180) % 360 - 180) > 0 else -1
    P = []
    for k in range(34 if ST.INK else 70):
        u = r.normal(0, .42)
        top = max(.05, 1 - (u / .95) ** 2) * r.uniform(.45, 1)
        if abs(u) < .92:
            P.append((u, r.uniform(0, 1) ** 1.2 * top * .60, (.09 + .21 * max(0, 1 - abs(u)) ** .8) * r.uniform(.65, 1.25)))
    P.sort(key=lambda q: -q[1])
    for u, v, p in P:
        px, py, pr = R + u * s * wx, h * .84 - v * s, p * s
        ry, rx = int(pr * 1.05) + 3, int(pr * wx * 1.1) + 3
        sl = (slice(max(0, int(py) - ry), max(0, int(py) + ry)), slice(max(0, int(px) - rx), max(0, int(px) + rx)))
        dx, dy = (xx[sl] - px) / wx / pr, (yy[sl] - py) / pr / (squash + .30)
        d = np.hypot(dx, dy)
        a = np.clip((1 - d) * (pr / 2.6 if ST.INK else 2.4), 0, 1) ** (1 if ST.INK else 1.3) * np.clip((h * .86 - yy[sl]) / (s * .07 + 1), 0, 1)
        t = np.clip(.60 + .42 * (side * dx * .55 - dy * .8) + .30 * (v - .12), 0, 1)
        t = t * t * (3 - 2 * t)
        if ST.INK:                                                # three clear tones
            t = np.clip((t - .30) / .05, 0, 1) * .5 + np.clip((t - .62) / .05, 0, 1) * .5
        c = rgb(shade) + (rgb(lit) - rgb(shade)) * t[..., None]
        col[sl] = col[sl] * (1 - a[..., None]) + c * a[..., None]
        al[sl] = al[sl] * (1 - a) + a
    y0, x0 = int(cy - h * .84), int(cx - R)
    ys = np.arange(max(0, y0), min(H, y0 + h))
    if not len(ys):
        return
    xs = np.arange(x0, x0 + w) % W
    m = al[ys - y0][..., None]
    x[np.ix_(ys, xs)] = x[np.ix_(ys, xs)] * (1 - m * .97) + col[ys - y0] * .97


def sky(top="#2c74d6", mid="#7fbdf2", low="#e4f3fb", cloud="#ffffff", shade="#a9bfe4", cover=.45, n=1024, seed=11, sun=None, glow="#fff2c8", tall=0.0, belly="#b9a2d8", wisps=0.0):
    """tall > 0: towering heaped clouds that high (1 = normal) with a coloured belly; wisps: brushed ice clouds high up.
    full dome, 6144 x 3072: deep gradient, heaped clouds with lit tops and tinted bases, high streaks, soft sun. sun = (azimuth, height)"""
    H, W = 3072, 6144
    el = np.linspace(90, -90, H)
    f = np.clip(el / 62, 0, 1)[:, None, None] ** .66
    g = np.where(f < .5, rgb(low) + (rgb(mid) - rgb(low)) * f * 2, rgb(mid) + (rgb(top) - rgb(mid)) * (f - .5) * 2)
    x = np.repeat(g, W, 1).astype(np.float32)
    az = np.linspace(0, 360, W, endpoint=False)

    def shine(ks):
        nonlocal x
        d = np.hypot((az[None, :] - sun[0] % 360 + 180) % 360 - 180, (el[:, None] - sun[1]) * 1.0)
        for w, k in ks:
            x = x + (rgb(glow) - x) * np.clip(np.exp(-(d / w) ** 2)[..., None] * k, 0, 1)
    if sun:
        shine(((40, .50), (14, .50), (3.4, 1.0)))
    if cover:
        N = noise(1024, 4, seed, 6)                               # high thin streaks, sampled on a flat ceiling
        yy, xx = np.mgrid[0:H // 2:2, 0:W:2].astype(np.float32)
        e, a = np.radians(90 - yy / (H / 2) * 90), xx / W * 2 * np.pi
        R = 1.0 / np.tan(np.maximum(e, .05)) * .13
        u, v = ((np.cos(a) * R * 2.6 + .37) * 1024) % 1024, ((np.sin(a) * R * .9 + .61) * 1024) % 1024
        c0 = cv2.remap(np.pad(N, ((0, 1), (0, 1)), mode="wrap"), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        m = np.clip((c0 - (1.02 - cover * .72)) / .34, 0, 1) ** 1.2 * np.clip((np.degrees(e) - 16) / 16, 0, 1) * .62
        m = cv2.resize(m, (W, H // 2))[..., None]
        x[:H // 2] = x[:H // 2] * (1 - m) + rgb(cloud) * m
        r = np.random.default_rng(seed)
        for el0, el1, s0, s1, cnt in ((3.0, 7.5, 5, 9, 26), (9, 17, 10, 17, 15), (19, 34, 16, 25, 8)):
            k = int(cnt * (.30 + cover * .9))
            for j in range(k):
                q = (el0 + (el1 - el0) * r.random())
                far = 1 - min(1, q / 16)
                a0, b0 = (rgb(z) + (rgb(low) - rgb(z)) * far * .42 for z in (cloud, shade))
                _cumulus(x, (j + r.uniform(-.35, .35)) / k * 360, q, r.uniform(s0, s1), r, "#%02x%02x%02x" % tuple(int(z) for z in a0), "#%02x%02x%02x" % tuple(int(z) for z in b0), (sun or (140, 40))[0])
    if wisps:
        r = np.random.default_rng(seed + 40)
        lay = np.zeros((H // 2, W), np.float32)
        for _ in range(int(150 * wisps)):                         # long brushed strokes that fan out
            a0, e0 = r.uniform(0, W), r.uniform(.12, .62) * H / 2
            L_, th = r.uniform(300, 1100), r.uniform(-.16, .05)
            t = np.linspace(0, 1, 26)
            for k in range(int(r.integers(4, 11))):
                q = np.stack([a0 + t * L_, e0 + k * r.uniform(4, 15) + t * L_ * th + 26 * np.sin(t * 3 + k * .3)], 1).astype(np.int32)
                cv2.polylines(lay, [q], False, float(r.uniform(.25, .8)), int(r.integers(2, 9)), cv2.LINE_AA)
        lay = np.maximum(cv2.GaussianBlur(lay, (0, 0), 5), .55 * cv2.GaussianBlur(lay, (0, 0), 16))[..., None]
        x[:H // 2] = x[:H // 2] + (rgb(cloud) - x[:H // 2]) * np.clip(lay * .62, 0, .8)
    if tall:                                                      # a second bank of big soft heaps with a coloured underside
        r = np.random.default_rng(seed + 7)
        hx = lambda c: "#%02x%02x%02x" % tuple(int(np.clip(z, 0, 255)) for z in c)
        for el0, el1, s0, s1, cnt in ((2.5, 5, 8, 12, 13), (6, 10, 15, 21, 7)):
            for j in range(cnt):
                far = np.clip(1 - s0 / 20, 0, 1)
                c0, c1 = rgb(cloud) + (rgb(low) - rgb(cloud)) * far * .35, (rgb(shade) + rgb(belly)) / 2
                _cumulus(x, (j + r.uniform(-.4, .4)) / cnt * 360, r.uniform(el0, el1), r.uniform(s0, s1) * (.8 + .3 * tall), r, hx(c0), hx(c1 + (rgb(low) - c1) * far * .4), (sun or (140, 40))[0], .62 + .16 * tall)
    if sun:
        shine(((22, .22), (2.2, .9)))
    return done(x)


def stars(x, n=900, seed=5):
    r = np.random.default_rng(seed)
    H, W = x.shape[:2]
    for _ in range(n):
        p = (int(r.integers(0, W)), int(r.random() ** 1.3 * H * .46))
        if x[p[1], p[0]].sum() < 260:
            cv2.circle(x, p, int(r.integers(1, 4)), (236, 240, 255), -1, cv2.LINE_AA)
    return x


def relief(folder, name, depth=1.0):
    """from a painted surface: a normal map (drawn joints become grooves) and a gloss map (worn edges shine, joints stay dull)"""
    a, b = name[:-4] + "_n.png", name[:-4] + "_r.png"
    if not (os.path.exists(os.path.join(folder, a)) and os.path.exists(os.path.join(folder, b))):
        g = cv2.cvtColor(cv2.imread(os.path.join(folder, name)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        if max(g.shape) > 2048:
            g = cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        big = cv2.GaussianBlur(g, (0, 0), 24)
        h = cv2.GaussianBlur(np.clip(g - big, -.22, .16), (0, 0), 1.1) + .6 * cv2.GaussianBlur(np.clip(g - big, -.22, .16), (0, 0), 4)
        k = 5.0 * depth * g.shape[0] / 1024
        dx, dy = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * k, (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * -k
        N = np.dstack([dx, dy, np.ones_like(g)])
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        half = lambda x: cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if max(g.shape) > 1024 else x      # relief needs less detail than colour; saves graphics memory
        cv2.imwrite(os.path.join(folder, a), half(cv2.cvtColor(done((N * .5 + .5) * 255), cv2.COLOR_RGB2BGR)))
        q = np.clip(.80 - (g - big) * 2.2 + .16 * (cv2.GaussianBlur(g, (0, 0), 7) - big), .35, 1)
        cv2.imwrite(os.path.join(folder, b), half(cv2.cvtColor(done(q * 255), cv2.COLOR_GRAY2BGR)))
    return a, b


def shifted(folder, name, col):
    """a copy of a painted surface whose average colour is `col`; light and dark, joints and stains keep their strength"""
    p = os.path.join(folder, name)
    out = f"{name[:-4]}_{hashlib.md5(open(p, 'rb').read() + col.lower().encode()).hexdigest()[:8]}.png"
    if not os.path.exists(os.path.join(folder, out)):
        a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        x = cv2.cvtColor(a[..., :3].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        w = a[..., 3].astype(np.float32) / 255 + 1e-6 if a.shape[2] == 4 else np.ones(a.shape[:2], np.float32)
        mean = (x * w[..., None]).sum((0, 1)) / w.sum()
        t = cv2.cvtColor((rgb(col) / 255).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
        k = float(np.clip(t[0] / max(mean[0], 1), .45, 1.35))
        x[..., 0] = t[0] + (x[..., 0] - mean[0]) * k
        x[..., 1:] = t[1:] + (x[..., 1:] - mean[1:]) * .8
        y = cv2.cvtColor(x, cv2.COLOR_LAB2BGR)
        a[..., :3] = done(y * 255)
        cv2.imwrite(os.path.join(folder, out), a)
    return out


def print_cloth(a, b, n=512, k=6, kind="stripe"):
    """awning or flag cloth"""
    u = np.arange(n)
    s = ((u * k / n).astype(int) % 2)[None, :] * np.ones((n, 1), int)
    if kind == "check":
        s = (s + s.T) % 2
    x = np.where(s[..., None] > 0, rgb(a), rgb(b)).astype(np.float32)
    return done(x * (.86 + .18 * noise(n, 5, 4, 4) + .05 * strokes(n, 200, 80, 8, np.pi / 2, .2, 3))[..., None])


def caustic(n=1024, seed=44):
    """net of light on the sea floor, RGBA"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    out = np.zeros((n, n), np.float32)
    for k, g in ((7, 1.0), (13, .6)):
        p = (np.stack(np.meshgrid(np.arange(k), np.arange(k)), 2).reshape(-1, 2) + r.uniform(.05, .95, (k * k, 2))) / k
        p = np.vstack([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        q = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2) + .5) / n + (np.stack([noise(n, 6, seed + k), noise(n, 6, seed + k + 1)], 2) - .5) * .12
        d, _ = cKDTree(p).query(q.reshape(-1, 2), k=2, workers=-1)
        e = (d[:, 1] - d[:, 0]).reshape(n, n) * k
        out = np.maximum(out, np.exp(-(e / .16) ** 1.2) * g)
    return np.dstack([np.full((n, n, 3), 255), blur(out.astype(np.float32), 1.5) * 235]).astype(np.uint8)


def sign(text, w=1024, h=256, bg="#1f5f4a", fg="#fff6df", edge="#fff6df", size=.62, sub=None, wear=.25, seed=12):
    """painted board; text in capitals reads best"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(done(rgb(bg) * (1 - wear * .35 + wear * .7 * noise(max(w, h), 6, seed, 5)[:h, :w])[..., None]))
    d = ImageDraw.Draw(im)
    if edge:
        b = max(5, h // 22)
        d.rounded_rectangle([b, b, w - b - 1, h - b - 1], h // 12, outline=edge, width=b)

    def fit(t, hh, ww):
        s = int(hh)
        while s > 8 and ImageFont.truetype(FONT, s).getlength(t) > ww:
            s -= 2
        return ImageFont.truetype(FONT, s)
    lines = text.split("\n")
    H = h * (.86 if not sub else .62)
    for k, t in enumerate(lines):
        f = fit(t, H / len(lines) * size * 1.25, w * .88)
        d.text((w / 2, h * (.5 if not sub else .40) + (k - (len(lines) - 1) / 2) * H / len(lines)), t, font=f, fill=fg, anchor="mm")
    if sub:
        d.text((w / 2, h * .80), sub, font=fit(sub, h * .16, w * .84), fill=fg, anchor="mm")
    return np.array(im)


def blob(n=256):
    """round contact shadow with soft edge, RGBA"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    a = np.clip(1 - np.hypot(x, y), 0, 1) ** 1.1
    return np.dstack([np.zeros((n, n, 3)) + [24, 16, 34], a * 200]).astype(np.uint8)


def shaft(n=256):
    """light beam, RGBA, bright at the top"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    a = np.exp(-((x - .5) / .2) ** 2) * (1 - y) ** 1.1
    return np.dstack([np.full((n, n, 3), 255), a * 150]).astype(np.uint8)


def flat(x):
    """the ink look: melts fine grain into flat painted shapes and keeps the drawn joints"""
    y = cv2.medianBlur(cv2.medianBlur(x, 9), 9)
    l = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY).astype(np.float32)
    n = 15.0                                                      # height of one step of grey
    k = np.floor(l / n)
    f = np.clip((l / n - k - .84) / .16, 0, 1)
    t = (k + f + .5) * n
    y = y * (np.clip(t / (l + 1), .6, 1.5)[..., None])
    mean = y.reshape(-1, 3).mean(0)
    return done(mean + (y - mean) * .92)


def panels(base="#8a5a34", n=1024, cols=3, rows=2, seed=73, rail="#5e3b22"):
    """wood panelling: raised panels between stiles and rails, with grain, lit top edges and shaded bottoms"""
    r = np.random.default_rng(seed)
    g = np.clip(noise(n, 4, seed, 3) * .5 + strokes(n, 2600, 160, 5, 1.5708, .08, seed + 1) * .5, 0, 1)
    x = paint(base, "#%02x%02x%02x" % tuple(hx(base, .70)), "#%02x%02x%02x" % tuple(hx(base, 1.25)), g)
    x = done(x * (.94 + .12 * r.random((1, 1, 3))))
    fw, fh, m = n // cols, n // rows, n // 16
    for a in range(rows):
        for b in range(cols):
            x0, y0, x1, y1 = b * fw + m, a * fh + m, (b + 1) * fw - m, (a + 1) * fh - m
            q = x[y0:y1, x0:x1].astype(np.float32)
            x[y0:y1, x0:x1] = done(q * (1.06 + .05 * r.uniform(-1, 1)))
            k = m // 3
            cv2.rectangle(x, (x0, y0), (x1, y0 + k), hx(base, 1.45), -1)          # bevel lit from above
            cv2.rectangle(x, (x0, y1 - k), (x1, y1), hx(base, .55), -1)
            cv2.rectangle(x, (x0, y0), (x0 + k, y1), hx(base, 1.15), -1)
            cv2.rectangle(x, (x1 - k, y0), (x1, y1), hx(base, .75), -1)
            cv2.rectangle(x, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), hx(rail, .8), 4, cv2.LINE_AA)
            cv2.rectangle(x, (x0 + k, y0 + k), (x1 - k, y1 - k), hx(rail, .9), 2, cv2.LINE_AA)
    for a in range(rows + 1):
        cv2.line(x, (0, a * fh), (n, a * fh), hx(rail, .6), 5)
    return x


def snow(n=2048, seed=71):
    """fresh snow: soft drifts, faint blue hollows, tiny sparkles and a few footprints"""
    r = np.random.default_rng(seed)
    f = noise(n, 4, seed, 4)
    g = noise(n, 18, seed + 1, 3)
    x = paint("#eef3fb", "#bccbe8", "#ffffff", np.clip(f * .7 + g * .3, 0, 1))
    x = done(x)
    for _ in range(26):                                           # footprints in pairs along a few wandering lines
        p, a = r.uniform(0, n, 2), r.uniform(0, 6.28)
        for k in range(6):
            q = p + [math.cos(a) * k * 60, math.sin(a) * k * 60]
            o = [math.cos(a + 1.57) * 14 * (1 if k % 2 else -1), math.sin(a + 1.57) * 14 * (1 if k % 2 else -1)]
            c = (int((q[0] + o[0]) % n), int((q[1] + o[1]) % n))
            cv2.ellipse(x, c, (13, 7), math.degrees(a), 0, 360, (176, 192, 226), -1, cv2.LINE_AA)
    for _ in range(2600):
        c = tuple(int(q) for q in r.integers(2, n - 2, 2))
        cv2.circle(x, c, 1, (255, 255, 255), -1)
    return x


def recipe(fn, a, k):
    """short text that changes when a painter or its settings change"""
    def one(q):
        if callable(q):
            try:
                return inspect.getsource(q)
            except (OSError, TypeError):
                return getattr(q, "__name__", "")
        return q.tobytes().hex() if isinstance(q, np.ndarray) else re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(q))
    return hashlib.md5("|".join([one(fn), *map(one, a), *(f"{x}={one(y)}" for x, y in sorted(k.items()))]).encode()).hexdigest()[:12]


def get(folder, name, fn, *a, **k):
    """make once, save as folder/name.png, return the file name. A picture is painted again when its painter's own code or settings change
    (after a change in a helper function that the painter calls, delete the picture or give it a new name)."""
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name + ".png")
    key = recipe(fn, a, k)
    if os.path.exists(p) and os.path.exists(p[:-4] + ".key") and open(p[:-4] + ".key").read() != key:
        for e in (".png", "_n.png", "_r.png", "_g.png"):
            if os.path.exists(p[:-4] + e):
                os.remove(p[:-4] + e)
    if not os.path.exists(p):
        open(p[:-4] + ".key", "w").write(key)
        im = fn(*a, **k)
        if ST.INK and im.shape[2] == 3 and not name.startswith(("sky", "sign", "board", "chalk", "plan", "map")):
            im = flat(im)
        elif not ST.INK and im.shape[2] == 3 and not name.startswith(("sky", "sign", "board", "chalk", "plan", "map", "shipname")):
            y = cv2.medianBlur(im, 3)                             # calm the finest speckle only: grain, joints and stones stay readable (measured: successful Shorts carry far more surface detail)
            y = y.astype(np.float32) * .55 + im * .45
            b = cv2.GaussianBlur(y, (0, 0), im.shape[0] / 30, borderType=cv2.BORDER_REFLECT)
            d = y - b                                             # faint mottling goes, drawn lines and joints stay
            m = np.clip(np.abs(d).max(2, keepdims=True) / 46, 0, 1)
            im = done(b + d * (.55 + .45 * m * m * (3 - 2 * m)))
        cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA if im.shape[2] == 4 else cv2.COLOR_RGB2BGR))
        if "last" in _lit:                                        # a second picture with only the lit windows, for evening and night
            cv2.imwrite(p[:-4] + "_g.png", cv2.cvtColor(_lit.pop("last"), cv2.COLOR_RGB2BGR))
    return name + ".png"


# ---------------------------------------------------------------- buildings, roads and land
def siding(base="#e9e2cf", n=1024, rows=8, seed=90):
    """wall of overlapping boards: each has a lit top, a shaded lower lip and a drawn gap"""
    r = np.random.default_rng(seed)
    v = np.linspace(0, rows, n, endpoint=False)
    k, u = np.floor(v).astype(int), v % 1
    x = rgb(base) * (r.uniform(.95, 1.04, rows)[k] * (1.05 - .13 * u))[:, None, None] * np.ones((1, n, 1))
    x = x * (1 + .07 * strokes(n, 1500, 160, 4, 0, .03, seed + 1) + .08 * (noise(n, 5, seed + 2, 4) - .5))[..., None]
    x = np.where((u > .91)[:, None, None], rgb(base) * .50 * np.array([.86, .84, 1.0]), x)
    x = np.where((u < .045)[:, None, None], np.minimum(x * 1.12, 255), x)
    x = done(x)
    h = n // rows
    for q in range(rows):
        a = int(r.integers(0, n))
        cv2.line(x, (a, q * h + 2), (a, (q + 1) * h - int(h * .1)), hx(base, .55), 2, cv2.LINE_AA)
        for d in (-9, 9):
            cv2.circle(x, ((a + d) % n, q * h + int(h * .72)), 2, hx(base, .6), -1, cv2.LINE_AA)
    return x


def shingles(base="#8d4b3e", n=1024, rows=10, seed=92):
    """roof of overlapping rounded tiles in mixed tones"""
    r = np.random.default_rng(seed)
    x = done(rgb(base) * np.ones((n, n, 1)) * .6)
    h, cols = n // rows, 12
    w = n / cols
    for k in range(rows + 1, -2, -1):
        for c in range(-1, cols + 1):
            q = np.random.default_rng(seed + (k % rows) * 97 + (c % cols) * 13)
            x0, y0 = (c + (k % 2) * .5) * w, k * h
            a = int(h * (1.22 + q.uniform(-.06, .08)))
            col = hx(base, q.uniform(.78, 1.22))
            p = (int(x0 + 2), int(y0)), (int(x0 + w - 2), int(y0 + a))
            for dy, cc in ((7, hx(base, .40)), (0, col)):
                cv2.rectangle(x, (p[0][0], p[0][1]), (p[1][0], p[1][1] + dy - 12), cc, -1)
                cv2.ellipse(x, ((p[0][0] + p[1][0]) // 2, p[1][1] + dy - 12), ((p[1][0] - p[0][0]) // 2, 12), 0, 0, 180, cc, -1, cv2.LINE_AA)
            cv2.line(x, (p[0][0], p[0][1]), (p[0][0], p[1][1] - 12), hx(base, .42), 3, cv2.LINE_AA)
            cv2.line(x, (p[0][0] + 5, p[0][1]), (p[0][0] + 5, p[1][1] - 16), hx(base, 1.4), 2, cv2.LINE_AA)
    return done(x * (1 + .14 * (noise(n, 6, seed + 3, 4) - .5) + .07 * strokes(n, 900, 50, 4, np.pi / 2, .2, seed + 4))[..., None])


def strata(base="#d2603a", dark="#8c2f3a", light="#f3a258", n=2048, seed=94):
    """layered red rock: bands of different thickness with thin dark ledges, vertical stains"""
    r = np.random.default_rng(seed)
    b = np.sort(r.uniform(0, 1, 17))
    wob = (noise(n, 4, seed + 1, 4) - .5) * .045 + (noise(n, 26, seed + 2, 3) - .5) * .006
    y = (np.linspace(0, 1, n, endpoint=False)[:, None] + wob) % 1
    k = np.searchsorted(b, y) % len(b)
    t = r.uniform(.08, .95, len(b))[k]
    lo, hi = np.r_[b[-1] - 1, b[:-1]][k], b[k]
    d = np.minimum(np.abs(y - lo), np.abs(hi - y))
    f = np.clip(t * .62 + .26 * noise(n, 8, seed + 3, 5) + .10 * strokes(n, 4200, 150, 7, 0, .08, seed + 4) + .05, 0, 1)
    x = paint(base, dark, light, f)
    x = x * (1 - .24 * np.clip(noise(n, 12, seed + 5, 3) * strokes(n, 900, 420, 22, np.pi / 2, .04, seed + 6), 0, 1))[..., None]
    x = x * (1 - .52 * np.clip(1 - d / .0032, 0, 1))[..., None]
    x = x * (1 + .16 * np.clip(1 - np.abs(d - .006) / .0035, 0, 1))[..., None]
    return cracks(done(x), n, 34, hx(dark, .6), seed + 9, 50, 3)


def stones(cols=("#a39a94", "#8a7368", "#b98a72", "#70707c"), n=1024, k=26, seed=96, gap="#3a2f33"):
    """bed of loose stones: every one has its own colour, a lit side and a shadow"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(k), np.arange(k)), 2).reshape(-1, 2)
    p = (g + r.uniform(.08, .92, (k * k, 2))) / k
    P = np.vstack([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    q = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2) + .5) / n
    d, i = cKDTree(P).query(q.reshape(-1, 2), k=2, workers=-1)
    e, c = ((d[:, 1] - d[:, 0]) * k).reshape(n, n), (i[:, 0] % (k * k)).reshape(n, n)
    o = (q.reshape(-1, 2) - P[i[:, 0]]).reshape(n, n, 2) * k
    pal = np.array([rgb(z) for z in cols])[r.integers(0, len(cols), k * k)] * r.uniform(.76, 1.2, (k * k, 1))
    x = pal[c] * (1 - .40 * (o[..., 0] + o[..., 1]) + .10 * (noise(n, 70, seed, 2) - .5))[..., None]
    m = np.clip((e - .12) / .10, 0, 1)[..., None]
    return done(rgb(gap) + (x - rgb(gap)) * m)


def road(kind="town", n=2048, seed=98):
    """8 m of road; across the picture = across the road. kind: town (one broken line), country (double yellow), dirt (wheel ruts)"""
    r = np.random.default_rng(seed)
    v = np.linspace(0, 1, n)[:, None]
    if kind == "dirt":
        x = blotch("#b98a58", "#8d6138", "#d9b07a", n, 6, seed, 420, "#a98e74").astype(np.float32)
        w = (noise(n, 3, seed + 1, 3) - .5) * .05
        for c in (.31, .69):
            d = np.abs(v + w - c) / .085
            x = x * (1 - .30 * np.exp(-d ** 4) + .13 * np.exp(-((d - 1.25) / .22) ** 2))[..., None]
        g = grass(n=n, seed=seed + 3).astype(np.float32)
        m = np.minimum(np.abs(v + w * 1.5 - .5) / .055, np.minimum(v, 1 - v) / .075) + (noise(n, 40, seed + 4, 3) - .5) * 1.5
        m = np.clip((1 - m) * 3, 0, 1)[..., None]
        return done(x * (1 - m) + g * m)
    x = paint("#666a78", "#4f5262", "#80859a", np.clip(.5 + (noise(n, 6, seed, 4) - .5) * .42, 0, 1))
    x = x * (1 + .20 * (blur(r.random((n, n)).astype(np.float32), .8) - .5) * 2)[..., None]
    for c in (.25, .75):
        for s in (-.085, .085):
            x = x * (1 - .10 * np.exp(-((v - c - s) / .035) ** 2))[..., None]
    x = done(x)
    for k in range(7):
        a = [int(r.integers(0, n)), int(r.integers(n // 8, n - n // 8))]
        q = [a]
        for _ in range(9):
            q.append([q[-1][0] + int(r.integers(20, 70)), q[-1][1] + int(r.integers(-34, 34))])
        cv2.polylines(x, [np.int32(q)], False, (48, 49, 62), 6, cv2.LINE_AA)
    wear = np.clip(noise(n, 70, seed + 5, 3) * 5 - .55, 0, 1)
    L = np.zeros((n, n), np.float32)
    Y = np.zeros((n, n), np.float32)
    px = n / 8.0
    for c in (.035, .965):
        L[int(c * n - .05 * px):int(c * n + .05 * px)] = 1
    if kind == "country":
        for c in (-.11, .11):
            Y[int(n / 2 + c * px - .05 * px):int(n / 2 + c * px + .05 * px)] = 1
    else:
        for a in (0, n // 2):
            L[int(n / 2 - .06 * px):int(n / 2 + .06 * px), a + n // 12:a + n // 12 + n // 4] = 1
    x = x + (rgb("#f5f1e6") - x) * (L * wear)[..., None] * .95
    return done(x + (rgb("#f3bf2e") - x) * (Y * wear)[..., None] * .95)


def fields(n=2048, k=6, seed=100):
    """farmland seen from far: patches with crop rows, hedges between them, lanes"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(k), np.arange(k)), 2).reshape(-1, 2)
    p = (g + r.uniform(.12, .88, (k * k, 2))) / k
    P = np.vstack([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    q = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2) + .5) / n + (np.stack([noise(n, 5, seed + 1), noise(n, 5, seed + 2)], 2) - .5) * .03
    d, i = cKDTree(P, ).query(q.reshape(-1, 2), k=2, p=1, workers=-1)
    e, c = ((d[:, 1] - d[:, 0]) * k).reshape(n, n), (i[:, 0] % (k * k)).reshape(n, n)
    pal = np.array([rgb(z) for z in ("#7cb648", "#5f9f45", "#a9c955", "#e3c765", "#cfae55", "#93bf50", "#4f9150", "#b98f55")])
    col = pal[r.integers(0, len(pal), k * k)][c]
    a = r.uniform(0, np.pi, k * k)[c]
    row = np.sin((q[..., 0] * np.cos(a) + q[..., 1] * np.sin(a)) * n / 4.4 * 1.0)
    x = col * (1 + .09 * np.where(r.random(k * k)[c] < .75, row, 0) + .14 * (noise(n, 9, seed + 3, 4) - .5))[..., None]
    h = np.clip((.085 + .05 * (noise(n, 60, seed + 4, 2) - .5) - e) / .02, 0, 1)[..., None]
    return done(x + (rgb("#3d7a3c") * (.8 + .5 * noise(n, 90, seed + 5, 2))[..., None] - x) * h)


def window(n=512, seed=102, glass="#4f7fa8", curtain="#f4e6cf"):
    """one window pane from outside: sky reflection, curtains, a dark room; plus its lit version"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    def make(a, b, cur, k):
        x = rgb(a) + (rgb(b) - rgb(a)) * np.clip(v * .9 + .1 * u, 0, 1)[..., None]
        for s in (u, 1 - u):
            w = .20 + .07 * np.sin(v * 2.4)
            m = np.clip((w - s) * 60, 0, 1)
            fold = .84 + .16 * np.sin(s * 90)
            x = x + (rgb(cur) * fold[..., None] * k - x) * m[..., None]
            x = x * (1 - .30 * np.exp(-((s - w) / .010) ** 2))[..., None]
        m = np.clip((.16 + .02 * np.abs(np.sin(u * 22)) - v) * 60, 0, 1)
        return x + (rgb(cur) * (.80 + .16 * np.sin(u * 70))[..., None] * k - x) * m[..., None]
    x = make("#9ecbe8", "#2f4a6c", curtain, .96)
    t = np.clip(1 - np.abs((u + v * .55) % .62 - .22) / .055, 0, 1) * .42 + np.clip(1 - np.abs((u + v * .55) % .62 - .33) / .018, 0, 1) * .42
    x = x + (np.array([255, 255, 255]) - x) * t[..., None]
    _lit["last"] = done(make("#ffd98a", "#f0a050", curtain, .92))
    return done(x)


def shopin(n=512, seed=103):
    """inside of a shop seen through the glass: back wall, shelves with goods, hanging lamps; plus its lit version"""
    def make(wall, floor, k):
        r = np.random.default_rng(seed)
        v = np.linspace(0, 1, n)[:, None, None]
        x = rgb(wall) * (1.10 - .45 * v) * np.ones((1, n, 1))
        x[int(n * .86):] = rgb(floor)
        x = done(x)
        for y in (.30, .52, .74):
            q = 0.02
            while q < .95:
                w, h = r.uniform(.03, .07), r.uniform(.07, .15)
                c = ("#c9553f", "#e2b24c", "#5f8f6a", "#d9c7a4", "#4c74a8", "#a8693f")[int(r.integers(6))]
                a, b = (int(q * n), int((y - h) * n)), (int((q + w) * n), int(y * n))
                cv2.rectangle(x, a, b, hx(c, k), -1, cv2.LINE_AA)
                cv2.rectangle(x, a, b, hx("#231a26", 1), 2, cv2.LINE_AA)
                q += w + r.uniform(.008, .03)
            cv2.rectangle(x, (0, int(y * n)), (n, int(y * n) + 9), hx("#6b4632", k), -1)
            cv2.line(x, (0, int(y * n) + 10), (n, int(y * n) + 10), hx("#231a26", 1), 2)
        return x
    _lit["last"] = make("#ffcf7a", "#b87440", 1.05)
    return make("#4f6f80", "#4a3a40", .62)


def checker(a="#f4efe2", b="#2b2836", n=1024, k=8, seed=104):
    """polished floor tiles"""
    u = np.arange(n) * k // n
    s = ((u[None] + u[:, None]) % 2)[..., None]
    x = np.where(s > 0, rgb(a), rgb(b)) * (.92 + .12 * noise(n, 7, seed, 4) + .03 * strokes(n, 700, 80, 4, .6, .5, seed + 1))[..., None]
    d = np.minimum(np.arange(n) * k % n, n - np.arange(n) * k % n) / k
    return done(np.where((np.minimum(d[None], d[:, None]) < 1.6)[..., None], rgb("#8c8494"), x))


def strip(a="#1d1b26", b="#fffaf0", n=512):
    """two rows of checks, as on a taxi door"""
    u, v = np.arange(n) * 16 // n, np.arange(n) * 2 // n
    return done(np.where(((u[None] + v[:, None]) % 2)[..., None] > 0, rgb(a), rgb(b)))
