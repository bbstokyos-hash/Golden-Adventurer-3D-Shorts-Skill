"""Effects and pop-in signs. make(spec, shot, clock) returns f(t) -> list of groups.

A group is dict(shape, color, lit, emit, alpha, ink, pts) where pts is n x 5: x, y, z, size, spin.
shape: ball, puff (lumpy cloud), chip (debris), drop.
"""
import math
import os
import numpy as np
from style import INK

G = 9.81


def grp(pts, shape="puff", color="#ffffff", lit=True, emit=0.0, alpha=1.0, ink=0.0):
    return dict(shape=shape, color=color, lit=lit, emit=emit, alpha=alpha, ink=ink, pts=pts)


def _stack(*c):
    return np.stack(np.broadcast_arrays(*c), 1).astype(np.float32)


def make(spec, shot, clock):
    k = spec["kind"]
    if k not in KINDS:
        raise SystemExit(f"shot {shot['id']}: no effect called {k}; there are: {', '.join(KINDS)}")
    q = dict(spec)
    q["t0"], q["shot_t0"] = clock.at(q.get("at", 0), shot["t0"]), shot["t0"]
    q["t1"] = clock.at(q["until"], shot["t0"]) if "until" in q else 1e9
    return KINDS[k](q, np.random.default_rng(int(q.get("seed", 1)) * 97 + shot["index"]))


def fill(q, r):
    """light balls pumped in at `src`; they float up and pack under the ceiling of `box` = [x0,x1,y0,y1,z0,z1].
    share = [from, to] part of the slots filled between at and until"""
    x0, x1, y0, y1, z0, z1 = q["box"]
    R = q.get("r", .11)
    s = R * 1.86
    P = []
    for j, y in enumerate(np.arange(y1 - R, y0 + R, -s * .86)):
        ox, oz = (j % 2) * s / 2, (j % 3) * s / 3
        X, Z = np.meshgrid(np.arange(x0 + R + ox, x1 - R, s), np.arange(z1 - R - oz, z0 + R, -s))
        P.append(np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1))
    P = np.vstack(P)
    src = np.array(q["src"], float)
    d = np.abs(P[:, 0] - src[0])
    P = P[np.argsort(-P[:, 1] * 2.2 + d * .55 + r.normal(0, .16, len(P)))]
    P += r.normal(0, R * .10, P.shape)
    a, b = q.get("share", [0, 1])
    n = len(P)
    launch = np.interp(np.arange(n) / n, [a, max(b, a + 1e-6)], [q["t0"], min(q["t1"], q["t0"] + q.get("dur", 4))])
    launch[np.arange(n) / n < a] = -1e9
    launch[np.arange(n) / n >= b] = 1e9
    wob = r.uniform(0, 6.28, n)
    size = R * r.uniform(.86, 1.05, n)
    front = P[:, 2] > z1 - q.get("show", 1.2)                     # rows hidden behind the front ones are skipped
    tone = r.integers(0, 3, n)

    def f(t):
        u = (t - launch) / (.55 + .10 * np.linalg.norm(P - src, axis=1))
        on = (u > 0) & front
        k = np.clip(u, 0, 1)
        e = 1 - (1 - k) ** 2.4
        c = src + (P - src) * np.stack([e, k ** 1.5 * .55 + e * .45, e], 1)
        c[:, 0] += np.sin(wob + t * 7) * .10 * (1 - k)
        c[:, 1] += np.sin(t * 1.7 + P[:, 0] * 1.3) * .012
        out = []
        for j, col in enumerate(q.get("colors", ["#fffaf0", "#fff1de", "#f3f2ff"])):
            m = on & (tone == j)
            out.append(grp(_stack(*c[m].T, size[m], wob[m]), "ball", col, True, .10))
        return out
    return f


def stream(q, r):
    """balls or drops flowing along a path [[x,y,z], ...]"""
    p = np.array(q["path"], float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n, sp, R, w = q.get("n", 120), q.get("speed", 4.0), q.get("r", .08), q.get("wide", .10)
    o, j = r.uniform(0, 1, n), r.normal(0, 1, (n, 3)) * w

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        u = (o + (t - q["t0"]) * sp / L[-1])
        live = u >= (1 if q.get("prime", True) is False else 0)
        k = (u % 1) * L[-1]
        c = np.stack([np.interp(k, L, p[:, i]) for i in range(3)], 1) + j
        return [grp(_stack(*c[live].T, np.full(live.sum(), R), o[live] * 6), q.get("shape", "ball"), q.get("color", "#fffaf0"), True, q.get("emit", (.62 if INK else .16) if q.get("shape") == "drop" else .08))]
    return f


def heap(q, r):
    """a growing pile of balls on the ground"""
    n, R, c0 = q.get("n", 900), q.get("r", .09), np.array(q["on"], float)
    rad, hh = q.get("wide", 1.6), q.get("tall", 1.1)
    a, d = r.uniform(0, 6.28, n), np.sqrt(r.uniform(0, 1, n))
    y = hh * (1 - d ** 1.5) * r.uniform(.35, 1, n)
    o = np.argsort(y)
    P = np.stack([np.cos(a) * d * rad, y, np.sin(a) * d * rad * .8], 1)[o] + c0
    dur = q.get("dur", 2.0)

    def f(t):
        k = 1.0 if dur <= 0 else np.clip((t - q["t0"]) / dur, 0, 1)
        m = int(n * k)
        return [grp(_stack(*P[:m].T, np.full(m, R), a[:m]), "ball", q.get("color", "#fffaf0"), True, .08)] if t >= q["t0"] else []
    return f


def burst(q, r):
    """things thrown out of a point under gravity: debris, splash drops, sparks"""
    n, c0, v = q.get("n", 60), np.array(q["on"], float), q.get("speed", 5.0)
    d = r.normal(0, 1, (n, 3)) * np.array(q.get("spread", [1, .6, 1]))
    d[:, 1] = np.abs(d[:, 1]) + q.get("up", .8)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) * v * r.uniform(.35, 1, (n, 1))
    sz, sp, life = q.get("r", .08) * r.uniform(.4, 1.2, n), r.uniform(-9, 9, n), q.get("life", 1.2) * r.uniform(.6, 1, n)
    gr = q.get("gravity", 1.0) * G
    fl = q.get("floor", -1e9)

    def f(t):
        u = t - q["t0"]
        if u < 0 or u > life.max():
            return []
        c = c0 + d * u * np.exp(-u * q.get("drag", .4)) - np.array([0, gr / 2, 0]) * u * u
        c[:, 1] = np.maximum(c[:, 1], fl)
        k = np.clip((life - u) / (life * .35), 0, 1) * (u < life)
        return [grp(_stack(*c.T, sz * k, sp * u), q.get("shape", "chip"), q.get("color", "#b5793f"), not q.get("glow"), q.get("glow", 0) or ((.6 if INK else .16) if q.get("shape") == "drop" else .05), 1.0, q.get("ink", .012))]
    return f


def puffs(q, r):
    """dust, smoke or steam: lumpy clouds that grow, drift and shrink. rate > 0 keeps making them"""
    n, c0 = q.get("n", 22), np.array(q["on"], float)
    sp, R, life = q.get("speed", 1.4), q.get("r", .45), q.get("life", 1.3)
    rate = q.get("rate", 0)
    a = r.uniform(0, 6.28, n)
    d = np.stack([np.cos(a), r.uniform(0, 1, n) * q.get("up", .5), np.sin(a) * .8], 1) * r.uniform(.4, 1, (n, 1)) * sp
    rise = np.array(q.get("drift", [0, .3, 0]), float)
    sz, off = R * r.uniform(.5, 1.1, n), r.uniform(0, 1, n)

    def f(t):
        u = t - q["t0"]
        if u < 0 or t >= q["t1"] + life:
            return []
        if rate:
            age = (u * rate / n + off) % 1 * n / rate
            born = t - age
            k = np.where((born >= q["t0"]) & (born < q["t1"]), age / life, 2)
        else:
            k = u / (life * (.7 + .3 * off))
        e = 1 - np.exp(-np.minimum(k, 1) * 3)
        c = c0 + d * life * e[:, None] * .6 + rise * (np.minimum(k, 1) * life)[:, None]
        g = np.where(k < 1, np.sin(np.pi * np.clip(k, 0, 1) ** .55) ** .8, 0)
        return [grp(_stack(*c.T, sz * g, a), "puff", q.get("color", "#e9d7b4"), q.get("lit", True), q.get("emit", .80 if INK else .30), q.get("alpha", .80 if INK else .34), q.get("ink", 0))]
    return f


def bubbles(q, r):
    """air rising in water from `on` up to height `top`"""
    n, c0, top = q.get("n", 90), np.array(q["on"], float), q["top"]
    w, sp = np.array(q.get("wide", [.4, 0, .3]), float), q.get("speed", 2.2)
    o, j, R = r.uniform(0, 1, n), r.uniform(-1, 1, (n, 3)) * w, q.get("r", .12) * r.uniform(.35, 1.15, n)
    H = top - c0[1]
    per = H / sp

    def f(t):
        u = (t - q["t0"]) / per + o
        born = t - (u % 1) * per
        on = (born >= q["t0"]) & (born < q["t1"])
        k = u % 1
        c = c0 + j * (1 + k[:, None] * 1.6)
        c[:, 1] = c0[1] + k * H
        c[:, 0] += .18 * np.sin(k * 9 + o * 20)
        s = R * (.6 + .6 * k) * np.clip(k * 12, 0, 1)
        m = on
        return [grp(_stack(*c[m].T, s[m], o[m] * 6), "ball", "#c9f6ff", True, .35, .50), grp(_stack(c[m, 0] - s[m] * .35, c[m, 1] + s[m] * .38, c[m, 2] + s[m] * .72, s[m] * .24, o[m]), "ball", "#ffffff", False, 1.0)]
    return f


def blast(q, r):
    """cartoon explosion: flash, fireball, smoke crown, debris"""
    c, s = q["on"], q.get("size", 2.0)
    parts = [puffs(dict(q, n=26, r=s * .42, speed=s * 2.6, life=.75, color="#ffb02e", lit=False, emit=1.25, ink=.03 * s, up=1), r), puffs(dict(q, n=16, r=s * .30, speed=s * 1.7, life=.55, color="#fff0a8", lit=False, emit=1.6, ink=0, up=1), r),
             puffs(dict(q, t0=q["t0"] + .12, n=30, r=s * .50, speed=s * 2.4, life=1.7, color="#5a4a52", emit=.05, ink=.03 * s, up=1.3, drift=[0, s * .5, 0]), r), burst(dict(q, n=70, r=.09 * s, speed=s * 6, color="#6b4a33", life=1.6), r)]

    def f(t):
        out = [g for p in parts for g in p(t)]
        k = (t - q["t0"]) * 30
        if 0 <= k < 4:
            out.append(grp(_stack(*(np.array([v]) for v in c), np.array([s * (.8 + k * .25)]), np.array([0.])), "ball", "#fffbe0", False, 2.0))
        return out
    return f


def rain(q, r):
    """falling rain or snow in a box round `on`"""
    n, c0, w = q.get("n", 700), np.array(q.get("on", [0, 0, 0]), float), q.get("wide", 12)
    P, hh, sp = r.uniform(-1, 1, (n, 3)) * w / 2, q.get("tall", 9), q.get("speed", 14)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        y = (P[:, 1] / w + .5 - t * sp / hh) % 1 * hh
        return [grp(_stack(c0[0] + P[:, 0], c0[1] + y, c0[2] + P[:, 2], np.full(n, q.get("r", .022)), P[:, 0]), "drop", q.get("color", "#d9ecff"), False, 1.0, .8)]
    return f


def fire(q, r):
    """steady flames"""
    s = q.get("size", .6)
    a = puffs(dict(q, n=26, rate=32, r=s * .34, speed=s * .5, life=.7, color="#ff8a1f", lit=False, emit=1.3, ink=.016, drift=[0, s * 2.6, 0]), r)
    b = puffs(dict(q, n=18, rate=26, r=s * .20, speed=s * .3, life=.5, color="#ffe27a", lit=False, emit=1.6, ink=0, drift=[0, s * 2.2, .05]), r)
    return lambda t: a(t) + b(t)


def rope(q, r):
    """a tight line through points, shivering a little"""
    p = np.array(q["path"], float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    R = q.get("r", .035)
    n = int(L[-1] / (R * .8))
    k = np.linspace(0, L[-1], n)
    c = np.stack([np.interp(k, L, p[:, i]) for i in range(3)], 1)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        y = c[:, 1] + .012 * np.sin(t * 31 + k * 2.2)
        return [grp(_stack(c[:, 0], y, c[:, 2], np.full(n, R), k), "ball", q.get("color", "#c9a36a"), True, .05, 1.0, .012)]
    return f


def hero_ball(q, r):
    """one foam ball seen very close: hundreds of soft cells with trapped air"""
    c, R, n = np.array(q["on"], float), q.get("r", .8), 260
    i = np.arange(n) + .5
    ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i
    D = np.stack([np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph)], 1)
    s = R * .125 * r.uniform(.85, 1.12, n)

    def f(t):
        if t < q["t0"] - 2:
            return []
        a = t * .35
        M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        b = c + [0, .05 * math.sin(t * 1.9), 0]
        P = D @ M.T * R * .93 + b
        return [grp(_stack(*(np.array([v]) for v in b), np.array([R * .95]), np.array([0.])), "ball", "#e9e2f2", True, .05), grp(_stack(*P.T, s, th), "ball", "#fffaf0", True, .10)]
    return f


def snow(q, r):
    """snowflakes drifting down in a box round `on`; they sway and never fall in straight lines"""
    n, c0, w = q.get("n", 520), np.array(q.get("on", [0, 0, 0]), float), q.get("wide", 12)
    P, hh, sp = r.uniform(-1, 1, (n, 3)) * w / 2, q.get("tall", 8), q.get("speed", 1.1) * r.uniform(.7, 1.3, n)
    ph, sz = r.uniform(0, 6.28, n), q.get("r", .028) * r.uniform(.6, 1.3, n)
    wind = np.array(q.get("wind", [.35, 0, .1]), float)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        y = (P[:, 1] / w + .5 - t * sp / hh) % 1 * hh
        x = c0[0] + (P[:, 0] + wind[0] * t + .18 * np.sin(t * 1.3 + ph) + w / 2) % w - w / 2
        z = c0[2] + (P[:, 2] + wind[2] * t + .14 * np.cos(t * 1.1 + ph * 1.7) + w / 2) % w - w / 2
        return [grp(_stack(x, c0[1] + y, z, sz, ph + t * 2), "ball", q.get("color", "#f4f8ff"), False, 1.15, 1.0)]
    return f


def leaves(q, r):
    """leaves fluttering down and spinning; colours from `colors`"""
    n, c0, w = q.get("n", 90), np.array(q.get("on", [0, 0, 0]), float), q.get("wide", 10)
    P, hh = r.uniform(-1, 1, (n, 3)) * w / 2, q.get("tall", 7)
    sp, ph = q.get("speed", .7) * r.uniform(.6, 1.4, n), r.uniform(0, 6.28, n)
    cols = q.get("colors", ["#e2632a", "#f0a630", "#c23a24", "#f5cf4a"])
    pick = r.integers(0, len(cols), n)
    wind = np.array(q.get("wind", [.6, 0, .15]), float)
    sz = q.get("r", .07) * r.uniform(.7, 1.2, n)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        y = (P[:, 1] / w + .5 - t * sp / hh) % 1 * hh
        x = c0[0] + (P[:, 0] + wind[0] * t + .45 * np.sin(t * 1.9 + ph) + w / 2) % w - w / 2
        z = c0[2] + (P[:, 2] + wind[2] * t + .3 * np.cos(t * 1.4 + ph) + w / 2) % w - w / 2
        o = []
        for k, c in enumerate(cols):
            m = pick == k
            o.append(grp(_stack(x[m], c0[1] + y[m], z[m], sz[m], ph[m] + t * (5.5 if q.get("shape", "chip") == "chip" else 2.6)), q.get("shape", "chip"), c, True, .25, 1.0))
        return o
    return f


def motes(q, r):
    """dust specks hanging in a light beam or a sunny room; they drift slowly and twinkle"""
    n, c0 = q.get("n", 160), np.array(q.get("on", [0, 1.5, 0]), float)
    box = np.array(q.get("size", [4, 2.5, 3]), float)
    P, ph = r.uniform(-.5, .5, (n, 3)) * box, r.uniform(0, 6.28, n)
    sz = q.get("r", .012) * r.uniform(.5, 1.4, n)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        d = np.stack([.10 * np.sin(t * .4 + ph), .06 * np.sin(t * .3 + ph * 2) + .02 * t, .08 * np.cos(t * .35 + ph)], 1)
        p = c0 + (P + d + box / 2) % box - box / 2
        tw = sz * (.6 + .4 * np.sin(t * 2.5 + ph * 3))
        return [grp(_stack(p[:, 0], p[:, 1], p[:, 2], tw, ph), "ball", q.get("color", "#fff1c8"), False, 1.6, .8)]
    return f


def birds(q, r):
    """a loose flock far off, flapping and gliding across the sky; on = middle of the flock, way = direction [x, z]"""
    n, c0 = q.get("n", 7), np.array(q.get("on", [0, 20, -60]), float)
    way = np.array(q.get("way", [1, .15]), float)
    way = np.array([way[0], 0, way[1]]) / max(1e-6, np.linalg.norm(way))
    sp, wide = q.get("speed", 6.0), q.get("wide", 14.0)
    off = r.normal(0, 1, (n, 3)) * [wide, wide * .25, wide * .5]
    ph, hz = r.uniform(0, 6.28, n), r.uniform(2.2, 3.4, n)
    glide = r.uniform(0, 6.28, n)
    yaw = math.atan2(way[0], way[2])
    size = q.get("size", .9) * r.uniform(.8, 1.2, n)

    def f(t):
        if not q["t0"] <= t < q["t1"]:
            return []
        u = t - q["t0"]
        p = c0 + off + way * sp * (u - 4) + np.stack([np.zeros(n), .6 * np.sin(u * .7 + ph), .8 * np.sin(u * .5 + ph)], 1)
        flap = np.sin(u * hz * 6.28 + ph) * (np.sin(u * .4 + glide) > -.4)          # now and then a bird glides
        out = []
        for shape, m in (("bird_up", flap >= 0), ("bird_down", flap < 0)):
            if m.any():
                out.append(grp(_stack(p[m, 0], p[m, 1], p[m, 2], size[m], np.full(m.sum(), yaw)), shape, q.get("color", "#2f2a36"), False, 1.0))
        return out
    return f


# ---------------------------------------------------------------- snow, soil and leaves thrown by a cause (burst goes to all sides, these go where the cause sends them)
# toss: a shovel-load, lumps on arcs that land and melt; "v": [vx, vy, vz] m/s     spray: the tail behind a spinning tyre, "until" a cue
# kick: a boot or a blade going into the ground: a few low lumps and a breath of powder.   colours: color, color2, grain (the fine dust)
WHITE, BLUE = "#f8fbff", "#dfe9fa"


def _land(vy, dy):
    return (vy + np.sqrt(vy * vy + 2 * G * np.maximum(dy, 0))) / G


GRAINS = 44


def _lumps(p, size, spin, col, emit, ink):
    """a snow lump is a dented ball with a square corner stuck in it, so it tumbles and never reads as a bead; what is smaller than 1.6 cm is a grain"""
    big = size > .016
    out = []
    if (~big).any():
        out.append(grp(_stack(*p[~big].T, size[~big], spin[~big]), "ball", col, True, emit, 1.0, 0.0))
    if big.any():
        q, z, a = p[big], size[big], spin[big]
        out.append(grp(_stack(*q.T, z * .92, a), "puff", col, True, emit, 1.0, ink))
        out.append(grp(_stack(*(q + np.stack([np.cos(a * 1.7), np.sin(a * 2.3), np.sin(a)], 1) * z[:, None] * .42).T, z * 1.25, a * 1.4 + 1), "chip", col, True, emit, 1.0, ink))
    return out


def _sizes(r, n, lo=.30, hi=1.45):
    """many small, few big"""
    return lo + (hi - lo) * r.uniform(0, 1, n) ** 2.2


def _cloud(q, pp, size, spin, seed=5):
    """snow dust: every puff is a loose swarm of fine grains, with only a breath of haze between them (large see-through balls read as bubbles)"""
    live = size > 1e-3
    if not live.any():
        return []
    pp, size, spin = pp[live], size[live], spin[live]
    d = np.random.default_rng(seed).normal(0, 1, (GRAINS, 3)) * [.80, .62, .6]
    g = np.random.default_rng(seed + 1).uniform(.45, 1.25, GRAINS)
    P = (pp[:, None, :] + d[None] * size[:, None, None]).reshape(-1, 3)
    rr = (np.clip(size, 0, .30)[:, None] * .050 * g[None]).reshape(-1)
    out = [grp(_stack(*P.T, rr, np.tile(g * 5, len(pp))), "ball", q.get("grain", WHITE), True, .16, 1.0, 0.0)]
    if q.get("haze", False):
        out.append(grp(_stack(*pp.T, size * .85, spin), shape="puff", color=q.get("powder_c", "#f4f8ff"), lit=True, emit=.34, alpha=q.get("powder_a", .13)))
    return out


def toss(q, r):
    n, c0, v = q.get("n", 40), np.array(q["on"], float), np.array(q["v"], float)
    sp = np.linalg.norm(v) * q.get("spread", .22)
    vel = v * r.uniform(.60, 1.08, (n, 1)) + r.normal(0, 1, (n, 3)) * sp * [1, .55, 1]
    c = c0 + r.normal(0, 1, (n, 3)) * q.get("wide", .07)
    fl, melt = q.get("floor", 0.0), q.get("melt", .40)
    sz, spin = q.get("r", .055) * _sizes(r, n), r.uniform(-9, 9, n)
    land = _land(vel[:, 1], c[:, 1] - fl)
    m = int(n * q.get("powder", .28))                              # the first m are powder: slower, floating, fading
    psz = q.get("pr", .26) * r.uniform(.5, 1.1, m)
    two = r.uniform(0, 1, n) < .35                                 # a third of the lumps in a cooler white, so the load has depth

    def f(t):
        u = t - q["t0"]
        if u < 0 or u > land.max() + melt + .8:
            return []
        uu = np.minimum(u, land)[:, None]
        p = c + vel * uu - np.array([0, G / 2, 0]) * uu * uu
        k = np.clip(1 - (u - land) / melt, 0, 1) * np.clip(u / .05, .5, 1)
        out = []
        for sel, col in ((~two, q.get("color", WHITE)), (two, q.get("color2", BLUE))):
            sel = sel & (np.arange(n) >= m)
            if sel.any():
                out += _lumps(p[sel], sz[sel] * k[sel], spin[sel] * uu[sel, 0], col, q.get("emit", .34), q.get("ink", 0.0))
        if m:
            e = 1 - np.exp(-u * 3.2)
            pp = c[:m] + vel[:m] * (e * .30)[..., None] + np.array([0, -.25, 0]) * u * u
            kk = np.clip(u / q.get("plife", .9), 0, 1)
            g = np.where(kk < 1, np.sin(np.pi * kk ** .55) ** .8, 0)
            out += _cloud(q, pp, psz * g, spin[:m])
        return out
    return f


def spray(q, r):
    n, c0, v = q.get("n", 90), np.array(q["on"], float), np.array(q["v"], float)
    sp = np.linalg.norm(v) * q.get("spread", .20)
    vel = v * r.uniform(.55, 1.10, (n, 1)) + r.normal(0, 1, (n, 3)) * sp * [1, .6, 1]
    c = c0 + r.normal(0, 1, (n, 3)) * q.get("wide", .10)
    fl = q.get("floor", 0.0)
    sz, spin, off = q.get("r", .05) * _sizes(r, n), r.uniform(-9, 9, n), r.uniform(0, 1, n)
    land = _land(vel[:, 1], c[:, 1] - fl)
    per = float(land.max()) + .05                                  # every lump flies once in this time, then is thrown again
    m = int(n * q.get("powder", .25))
    psz = q.get("pr", .30) * r.uniform(.5, 1.1, m)
    reach, hits = q.get("reach"), r.uniform(0, 1, n) < q.get("hit", .6)   # what stands in the way: this share of the lumps ends `reach` metres out
    vh = np.hypot(vel[:, 0], vel[:, 2])

    def f(t):
        u = t - q["t0"]
        if u < 0 or t > q["t1"] + per:
            return []
        age = (u / per + off) % 1 * per
        born = t - age
        live = (born >= q["t0"]) & (born < q["t1"]) & (age < land)
        a = age[:, None]
        p = c + vel * a - np.array([0, G / 2, 0]) * a * a
        if reach is not None:
            live &= ~(hits & (vh * age > reach))
        out = []
        s = live & (np.arange(n) >= m)
        if s.any():
            out += _lumps(p[s], sz[s] * np.clip(age[s] / .05, .5, 1), spin[s] * age[s], q.get("color", WHITE), q.get("emit", .10), q.get("ink", 0.0))
        s = live[:m]
        if s.any():
            kk = np.clip(age[:m] / land[:m], 0, 1)
            g = np.sin(np.pi * kk ** .55) ** .8
            pp = c[:m] + vel[:m] * (age[:m] * .55)[:, None] + np.array([0, .35, 0]) * age[:m, None]
            out += _cloud(q, pp[s], (psz * g)[s], spin[:m][s])
        return out
    return f


def kick(q, r):
    n, c0 = q.get("n", 9), np.array(q["on"], float)
    a = r.uniform(0, 6.28, n)
    side = np.array(q.get("side", [0, 0, 0]), float)               # a push to one side (m/s), e.g. away from the tyre
    vel = np.stack([np.cos(a), r.uniform(1.0, 2.2, n), np.sin(a) * .7], 1) * np.array([q.get("speed", 1.0)] * 3) * r.uniform(.5, 1, (n, 1)) + side
    land = _land(vel[:, 1], np.zeros(n) + .02)
    sz, spin = q.get("r", .034) * _sizes(r, n), r.uniform(-9, 9, n)
    m = q.get("puffs", 3)
    pa = r.uniform(0, 6.28, m)
    psz = q.get("pr", .16) * r.uniform(.6, 1.1, m)

    def f(t):
        u = t - q["t0"]
        if u < 0 or u > max(float(land.max()) + .3, .8):
            return []
        uu = np.minimum(u, land)[:, None]
        p = c0 + vel * uu - np.array([0, G / 2, 0]) * uu * uu
        k = np.clip(1 - (u - land) / .25, 0, 1)
        out = _lumps(p, sz * k, spin * uu[:, 0], q.get("color", WHITE), .10, 0.0)
        if m:
            kk = np.clip(u / .6, 0, 1)
            g = np.sin(np.pi * kk ** .55) ** .8 if kk < 1 else 0.0
            pp = c0 + np.stack([np.cos(pa) * .22 * kk, np.full(m, .06 + .16 * kk), np.sin(pa) * .16 * kk], 1) + side * .2 * kk
            out += _cloud(q, pp, psz * g, pa)
        return out
    return f


def wsplash(q, r):
    """drops beside poured water and round the place it lands (pourwater.py)"""
    import pourwater
    return pourwater.wsplash(q, r)


KINDS = dict(wsplash=wsplash, birds=birds, rope=rope, hero_ball=hero_ball, fill=fill, stream=stream, heap=heap, burst=burst, puffs=puffs, bubbles=bubbles, blast=blast, rain=rain, fire=fire,
             snow=snow, leaves=leaves, motes=motes, toss=toss, spray=spray, kick=kick)


# ---------------------------------------------------------------- signs that pop into the scene
def _lay(text, sub, style):
    from PIL import ImageFont
    font = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "caption.ttf")
    F = ImageFont.truetype(font, 150)
    lines = text.split("\n")
    w = max(F.getlength(q) for q in lines)
    Fs = ImageFont.truetype(font, 62)
    if sub:
        w = max(w, Fs.getlength(sub))
    pad = 70
    return F, Fs, lines, int(max(w, 260) + pad * 2), int(168 * len(lines) + (84 if sub else 0) + pad * 1.25)


def card_ratio(text, style="board", sub=None, **_):
    _, _, _, w, h = _lay(_wide(text), sub, style)
    return (h + (60 if style == "bubble" else 0)) / w


def _wide(text):
    """counters keep one width while their digits change"""
    import re
    return re.sub(r"\d", "0", text)


def card(text, style="board", color="#c5432d", ink="#fff6df", sub=None):
    from PIL import Image, ImageDraw
    F, Fs, lines, w, h = _lay(_wide(text), sub, style)
    lines = text.split("\n")
    H = h + (60 if style == "bubble" else 0)
    S = 2
    im = Image.new("RGBA", (w * S, H * S), (27, 20, 32, 0))
    d = ImageDraw.Draw(im)
    R = lambda x0, y0, x1, y1, r, c: d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S, fill=c)
    rd = 24 if style == "board" else h // 2 - 8 if style == "tag" else 54
    R(2, 2, w - 3, h - 3, rd + 6, "#1b1420")
    if style == "bubble":
        d.polygon([(int(w * a) * S, b * S) for a, b in ((.40, h - 20), (.56, h - 20), (.40, H - 2))], fill="#1b1420")
    R(15, 13, w - 17, h - 18, rd, color)
    if style == "bubble":
        d.polygon([(int(w * a) * S, b * S) for a, b in ((.425, h - 24), (.525, h - 24), (.42, H - 28))], fill=color)
    if style == "board":
        d.rounded_rectangle([29 * S, 27 * S, (w - 31) * S, (h - 32) * S], 14 * S, outline=ink, width=7 * S)
    im = im.resize((w, H), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    y = 70 * .55 + 84
    for q in lines:
        d.text((w / 2, y), q, font=F, fill=ink, anchor="mm")
        y += 168
    if sub:
        d.text((w / 2, y - 168 + 84 + 46), sub, font=Fs, fill=ink, anchor="mm")
    return np.array(im)
