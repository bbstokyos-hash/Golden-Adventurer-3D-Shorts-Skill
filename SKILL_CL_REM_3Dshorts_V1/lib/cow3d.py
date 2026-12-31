"""A solid cow and calf: one skin over a skeleton, bent by the joints, lit by the sun of the scene and drawn exactly as the
camera sees it. cattle.py decides what she DOES (st); this file only draws it. Body metres: x forwards, y up, z to her left, feet on y = 0.

    shapes = picture(d, st)            # one entry that carries the animal and its outline box; PU.raster hands it to paint()
"""
import hashlib
import math
import os

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = open(os.path.abspath(__file__), encoding="utf8").read()
MARK = hashlib.md5(_SRC.encode()).hexdigest()[:8]
SHAPE = hashlib.md5(_SRC.split("# ====" + "=" * 60 + " the pose")[0].encode()).hexdigest()[:8]
PITCH0 = math.radians(-40)                                        # the face slopes down when she stands at ease
SKIN, HORN, EAR, EYE_L, EYE_R, STRAP, BELL, STRAW, TONGUE, TAIL, MOUTH, CURL = range(12)
NB = 17                                                           # bones: body, neck, neck 2, head, 4 x (upper, lower, hoof), jaw


def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ================================================================ the shape
class Plan:
    """all sizes of one kind; a calf is the same animal on longer legs with a bigger head"""

    def __init__(s, calf):
        s.calf = calf
        s.sx, s.sz, s.leg = (.46, .52, .58) if calf else (1, 1, 1)
        s.hs = .70 if calf else 1.08
        s.eye = .0465 * (1.16 if calf else 1.0)
        s.N0, s.N1, s.J = (s.p(q) for q in ((.38, .97, 0), (.58, 1.09, 0), (.77, 1.22, 0)))
        s.fore = [s.p(q) for q in ((.40, .86, .135), (.405, .375, .160), (.392, .135, .165))]
        s.hind = [s.p(q) for q in ((-.49, .90, .135), (-.625, .415, .160), (-.565, .135, .165))]

    def y(s, y):
        y = np.asarray(y, float)
        return np.where(y < .5, y * .70, .35 + (y - .5) * .515) if s.calf else y

    def p(s, q):
        return np.array([q[0] * s.sx, float(s.y(q[1])), q[2] * (s.sz if q[1] > .5 else .56) if s.calf else q[2]])

    def head(s, q):                                               # head metres (forwards, up, left) to rest space
        a, b, c = (v * s.hs for v in q)
        cp, sp = math.cos(PITCH0), math.sin(PITCH0)
        return s.J + [a * cp - b * sp, a * sp + b * cp, c]


def _ell(P, c, r):
    r = np.asarray(r, float)
    q = P - c
    k0, k1 = np.linalg.norm(q / r, axis=1), np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1) / (k1 + 1e-9)


def _cone(P, a, b, ra, rb, flat=1.0):
    """round cone from a to b; flat > 1: narrower from side to side"""
    P, a, b = P * [1, 1, flat], np.asarray(a) * [1, 1, flat], np.asarray(b) * [1, 1, flat]
    v = b - a
    t = np.clip((P - a) @ v / (v @ v), 0, 1)
    return (np.linalg.norm(P - a - t[:, None] * v, axis=1) - (ra + (rb - ra) * t)) / (1 + (flat - 1) * .35)


def _min(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def _sdf(pl, P, want="all"):
    """distance to the skin; want: all, or the parts apart (core, legs[4], neck, head, udder)"""
    P = np.asarray(P, float)
    sx, sz, lg = pl.sx, pl.sz, pl.leg
    sy = .515 if pl.calf else 1.0
    e = lambda c, r: _ell(P, pl.p(c), np.array(r) * [sx, sy, sz])
    m = math.sqrt(sx * sy)
    cone = lambda a, b, ra, rb, f=1.0, k=None: _cone(P, pl.p(a), pl.p(b), ra * (k or m), rb * (k or m), f)
    Q = P * [1, 1, np.sign(1)]
    S = np.abs(Q[:, 2])
    M = np.stack([P[:, 0], P[:, 1], S], 1)                        # left and right alike
    em = lambda c, r: _ell(M, pl.p(c), np.array(r) * [sx, sy, sz])
    cm = lambda a, b, ra, rb, f=1.0, k=None: _cone(M, pl.p(a), pl.p(b), ra * (k or m), rb * (k or m), f)
    K = .085 * m
    # ---- trunk
    core = e((.02, .860, 0), (.47, .325, .262))
    core = _min(core, e((-.20, .805, 0), (.42, .315, .300)), K * 1.4)
    core = _min(core, em((.335, .930, .085), (.185, .265, .150)), K)                # shoulder blades
    core = _min(core, e((-.55, .985, 0), (.265, .205, .205)), K * 1.3)              # pelvis
    core = _min(core, cone((.30, 1.140, 0), (-.05, 1.118, 0), .050, .055, 1.0), K)      # withers and the line of the back
    core = _min(core, cone((-.05, 1.118, 0), (-.66, 1.140, 0), .055, .050, 1.0), K)
    core = _min(core, em((-.445, 1.080, .160), (.090, .060, .065)), K * 1.15)          # hook bones
    core = _min(core, em((-.775, 1.040, .085), (.050, .050, .045)), K * .7)          # pin bones
    core = _min(core, e((.405, .735, 0), (.175, .185, .140)), K)                     # brisket
    # ---- legs
    lf = _min(cm((.43, .82, .125), (.345, .665, .150), .125, .092), cm((.355, .665, .152), (.402, .40, .160), .086, .050, k=lg), .05 * lg)
    lf = _min(lf, em((.408, .378, .160), (.050 * lg / sx, .056 * lg / sy, .050 * lg / sz)) if not pl.calf else _ell(M, pl.p((.408, .378, .160)), np.array([.050, .056, .050]) * lg), .030 * lg)
    lf = _min(lf, cm((.402, .35, .161), (.392, .15, .165), .0370, .0320, k=lg), .025 * lg)
    lf = _min(lf, _ell(M, pl.p((.388, .135, .165)), np.array([.044, .040, .043]) * lg), .025 * lg)
    lh = _min(cm((-.565, .930, .105), (-.470, .690, .150), .185, .118), cm((-.480, .690, .150), (-.610, .430, .160), .104, .048, k=lg if pl.calf else None), .07 * lg)
    lh = _min(lh, cm((-.655, .450, .160), (-.625, .385, .160), .032, .044, k=lg), .035 * lg)     # the point of the hock
    lh = _min(lh, cm((-.622, .40, .160), (-.570, .15, .165), .0410, .0350, k=lg), .025 * lg)
    lh = _min(lh, _ell(M, pl.p((-.568, .135, .165)), np.array([.045, .041, .043]) * lg), .025 * lg)

    def hoof(x):
        a = pl.p((x - .008, .125, .165))
        q = M - a
        f = np.clip(-q[:, 1] / a[1], 0, 1)                        # wider towards the ground, the toe in front
        cx, r = .038 * lg * f, (.036 + .020 * f) * lg
        d = (np.sqrt(((q[:, 0] - cx) / 1.18) ** 2 + (q[:, 2] / .96) ** 2) - r) * .9
        slot = np.maximum(np.abs(q[:, 2]) - .0045 * lg * (.6 + f), -(q[:, 0] - cx - .012 * lg))     # cloven
        d = np.maximum(d, -np.where(q[:, 1] < -.055 * lg, slot, 1.0))
        d = np.maximum(d, q[:, 1] - .004)
        d = np.maximum(d, -M[:, 1] + .001)
        dew = _ell(M, a + np.array([-.040, -.018, .0]) * lg, np.array([.017, .020, .030]) * lg)
        return np.minimum(d, dew)
    lf, lh = _min(lf, hoof(.388), .016 * lg), _min(lh, hoof(-.565), .016 * lg)
    # ---- neck
    nk = _cone(P, pl.p((.36, .955, 0)), pl.p((.60, 1.075, 0)), .215 * m, .158 * m, 1.45)
    nk = _min(nk, _cone(P, pl.p((.58, 1.075, 0)), pl.p((.80, 1.170, 0)), .150 * m, .112 * (m + .10 * pl.calf), 1.30), K)
    if not pl.calf:
        nk = _min(nk, e((.585, .860, 0), (.105, .175, .026)), .06)                   # dewlap
    # ---- head
    cp, sp = math.cos(PITCH0), math.sin(PITCH0)
    q = (M - pl.J) / pl.hs
    H = np.stack([q[:, 0] * cp + q[:, 1] * sp, -q[:, 0] * sp + q[:, 1] * cp, q[:, 2]], 1)
    he = lambda c, r: _ell(H, np.array(c, float), r)
    hc = lambda a, b, ra, rb, f=1.0: _cone(H, np.array(a, float), np.array(b, float), ra, rb, f)
    hd = he((.045, -.010, 0), (.125, .105, .112))
    hd = _min(hd, he((.110, .022, 0), (.125, .080, .100)), .05)
    hd = _min(hd, he((.115, -.085, .050), (.125, .092, .050)), .05)                  # cheeks
    sh = .72 if pl.calf else 1.0                                                     # a calf's face is shorter
    hd = _min(hd, hc((.17, -.022, 0), (.40 * sh, -.047, 0), .080, .064, 1.10), .055)
    hd = _min(hd, he((.435 * sh, -.052, 0), (.066, .068, .093)), .040)               # muzzle
    hd = _min(hd, he((.420 * sh, -.100, 0), (.070, .032, .080)), .020)               # upper lip
    hd = np.maximum(hd, -he((.190, .018, .097), (.050, .049, .036)))                 # the eye lies in a hollow
    hd = _min(hd, he((-.012, .082, .070), (.040, .030, .040)), .03)                  # where a horn grows
    nos = he((.487 * sh, -.036, .049), (.030, .0135, .021))
    hd = -_min(-hd, nos, .012)
    hd = hd * pl.hs
    ud = 1.0 + 0 * S
    if not pl.calf:
        ud = _min(e((-.355, .555, 0), (.150, .110, .125)), em((-.35, .53, .06), (.11, .085, .07)), .04)
        for x in (-.405, -.300):
            ud = _min(ud, cm((x, .475, .055), (x + .004, .415, .058), .0165, .0120), .018)
    if want == "parts":
        return core, lf, lh, nk, hd, ud
    if want == "skull":
        return hd
    d = _min(core, nk, .10 * m)
    d = _min(d, lf, .065 * m)
    d = _min(d, lh, .075 * m)
    d = _min(d, ud, .030)
    return _min(d, hd, .050 * pl.hs)


def _jaw(pl, P):
    cp, sp = math.cos(PITCH0), math.sin(PITCH0)
    q = (P - pl.J) / pl.hs
    H = np.stack([q[:, 0] * cp + q[:, 1] * sp, -q[:, 0] * sp + q[:, 1] * cp, np.abs(q[:, 2])], 1)
    sh = .72 if pl.calf else 1.0
    d = _cone(H, np.array([.130, -.104, .044]), np.array([.31 * sh, -.112, .034]), .050, .038)
    d = _min(d, _ell(H, np.array([.385 * sh, -.126, 0]), (.080, .034, .068)), .045)
    d = _min(d, _ell(H, np.array([.22 * sh, -.104, 0]), (.14, .046, .066)), .04)
    return d * pl.hs


def _net(f, lo, hi, h):
    """surface of f = 0 as a mesh (surface nets), its points then pulled onto the surface"""
    n = np.ceil((np.asarray(hi) - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    F = np.empty(n, np.float32)
    for i in range(0, n[0], 12):
        g = np.stack(np.meshgrid(ax[0][i:i + 12], ax[1], ax[2], indexing="ij"), -1)
        F[i:i + 12] = f(g.reshape(-1, 3)).reshape(g.shape[:3])
    C = F < 0
    cn = np.stack([C[a:n[0] - 1 + a, b:n[1] - 1 + b, c:n[2] - 1 + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], -1)
    act = cn.any(-1) & ~cn.all(-1)
    idx = -np.ones(act.shape, np.int64)
    idx[act] = np.arange(act.sum())
    I = np.argwhere(act)
    acc, cnt = np.zeros((len(I), 3)), np.zeros(len(I))
    corners = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if np.abs(a - b).sum() != 1:
                continue
            fa, fb = F[tuple((I + a).T)], F[tuple((I + b).T)]
            x = (fa < 0) != (fb < 0)
            t = (fa / np.where(x, fa - fb, 1))[:, None]
            acc[x] += (a + (b - a) * t)[x]
            cnt[x] += 1
    V = lo + h * (I + acc / cnt[:, None])
    T = []
    for k in range(3):
        u, v = [(1, 2), (2, 0), (0, 1)][k]
        d = np.zeros(3, int)
        d[k] = 1
        A = C[tuple(slice(0, n[j] - d[j]) for j in range(3))] != C[tuple(slice(d[j], n[j]) for j in range(3))]
        E = np.argwhere(A)
        E = E[(E[:, u] > 0) & (E[:, v] > 0) & (E[:, u] < n[u] - 1) & (E[:, v] < n[v] - 1)]
        du, dv = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
        q = [idx[tuple((E - a * du - b * dv).T)] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        T += [np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]
    T = np.vstack(T)
    for _ in range(3):
        G, d = _grad(f, V), f(V)
        V = V - G * np.clip(d, -h, h)[:, None] * .8
    return V, T, _grad(f, V)


def _grad(f, V, e=.004):
    g = np.stack([f(V + d) - f(V - d) for d in np.eye(3) * e], 1)
    return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)


def _tube(P, r, n=10):
    """round tube along points, radius per point"""
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), len(P))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    ref = np.array([0, 0, 1.0]) if abs(T[:, 2]).max() < .9 else np.array([.3, 1.0, .1])
    A = np.cross(T, ref)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
    B = np.cross(T, A)
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    N = (A[:, None] * np.cos(u)[None, :, None] + B[:, None] * np.sin(u)[None, :, None])
    V = P[:, None] + N * r[:, None, None]
    m = len(P)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
    t = np.repeat(np.linspace(0, 1, m), n)
    return V.reshape(-1, 3), np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]), N.reshape(-1, 3), t


def _ball(c, r, n=26, m=16):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, m), indexing="ij")
    N = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    a, b, c_, d = i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + j + 1, i * m + j + 1
    r = np.broadcast_to(np.asarray(r, float), 3)
    nn = N / r
    return np.asarray(c) + N * r, np.vstack([np.stack([a, b, c_], -1).reshape(-1, 3), np.stack([a, c_, d], -1).reshape(-1, 3)]), nn / np.linalg.norm(nn, axis=1, keepdims=True), N


def _spl(P, n):
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    o = []
    for t in np.linspace(0, len(P) - 1 - 1e-9, n):
        i = int(t)
        f, (a, b, c, d) = t - i, Q[i:i + 4]
        o.append(.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(o)


def _weights(pl, V):
    core, lf, lh, nk, hd, ud = _sdf(pl, V, "parts")
    W = np.zeros((len(V), NB))
    m = math.sqrt(pl.sx * (.515 if pl.calf else 1))
    ax = pl.J - pl.N0
    L = np.linalg.norm(ax)
    s = (V - pl.N0) @ ax / L
    n0, n1 = _ss((s / L + .12) / .42), _ss((s / L - .30) / .40)
    h = np.maximum(_ss((s / L - .86) / .30), _ss((np.minimum(nk, core) - hd) / (.07 * m) + .35)) * (V[:, 0] > pl.N1[0])
    low = _ss((V[:, 1] - pl.y(.60)) / (pl.y(.86) - pl.y(.60)))     # the brisket stays with the chest
    n0, n1 = n0 * low, n1 * low
    n0, n1 = np.maximum(n0, h), np.maximum(n1, h)
    left = 1.0 * _ss(V[:, 2] / (.05 * pl.sz) * .5 + .5)
    leg = np.zeros(len(V))
    for k, (d, bn) in enumerate(((lf, pl.fore), (lh, pl.hind))):
        y = V[:, 1]
        top, end = bn[0][1] * 1.02, pl.y(.60 if k == 0 else .64)
        a = _ss((top - y) / (top - end)) * _ss((np.minimum(core, ud) - d) / (.08 * m) + .62)
        w1 = _ss((bn[1][1] - y) / (.085 * pl.leg) + .5)
        w2 = _ss((bn[2][1] - y) / (.040 * pl.leg) + .5)
        for sd in (0, 1):
            f = a * (left if sd == 0 else 1 - left)
            i = 4 + 3 * (2 * k + sd)
            W[:, i] += f * (1 - w1)
            W[:, i + 1] += f * w1 * (1 - w2)
            W[:, i + 2] += f * w2
        leg = np.maximum(leg, a)
    r = np.clip(1 - W.sum(1), 0, 1)
    W[:, 0] = r * (1 - n0)
    W[:, 1] = r * n0 * (1 - n1)
    W[:, 2] = r * n1 * (1 - h)
    W[:, 3] = r * n1 * h
    W /= W.sum(1, keepdims=True)
    return W


def _build(calf):
    pl = Plan(calf)
    h = .0072 if calf else .0100
    f = lambda P: _sdf(pl, P)
    lo, hi = (np.array([-.46, -.02, -.24]), np.array([.72, .86, .24])) if calf else (np.array([-.92, -.02, -.42]), np.array([1.26, 1.42, .42]))
    V, T, N = _net(f, lo, hi, h)
    ao = np.ones(len(V))
    for d, w in ((.03, .9), (.08, .55), (.17, .32)):
        d = d * (.6 if calf else 1)
        ao -= w * np.clip(d - f(V + N * d), 0, d) / d * .62
    parts = [(V, T, N, V, np.clip(ao, .25, 1), _weights(pl, V), SKIN)]
    fj = lambda P: _jaw(pl, P)
    V, T, N = _net(fj, pl.head((-.02, -.40, 0)) - [.1, .1, .12], pl.head((.55, 0, 0)) + [.05, .12, .12], h * .8)
    W = np.zeros((len(V), NB))
    W[:, 16] = 1
    aj = np.clip(.35 + .65 * _ss(_sdf(pl, V, "skull") / (.035 * pl.hs) + .1), .3, 1)
    parts.append((V, T, N, V, aj, W, SKIN))
    one = lambda n, b: np.eye(NB)[np.full(n, b)]
    H = lambda Q: np.array([pl.head(q) for q in np.asarray(Q)])
    hd = lambda n: np.array([pl.head(q) for q in n]) - pl.J
    for sd in (1, -1):
        if not calf:                                              # horns: out, forward and up
            t = _spl([(-.012, .080, .080 * sd), (-.010, .104, .140 * sd), (.012, .150, .188 * sd), (.040, .205, .206 * sd), (.066, .262, .204 * sd)], 22)
            V, T, N, u = _tube(H(t), .0265 * (1 - np.linspace(0, 1, 22) ** 1.4 * .84) * pl.hs, 14)
            parts.append((V, T, N, np.stack([u, u * 0, u * 0], 1), np.clip(.55 + u * 3, 0, 1), one(len(V), 3), HORN))
        c = pl.head((.177, .013, .0765 * sd))                      # eyes
        V, T, N, R = _ball(c, pl.eye * pl.hs, 30, 20)
        parts.append((V, T, N, np.array([pl.head(q) for q in np.zeros((1, 3))]) * 0 + R @ _headrot(), np.ones(len(V)), one(len(V), 3), EYE_L if sd > 0 else EYE_R))
    r = np.random.default_rng(5)                                  # the tuft between the horns
    for i in range(26 if not calf else 18):
        z = r.uniform(-.062, .062)
        l = r.uniform(.75, 1.15) * (.85 if calf else 1)
        q = _spl([(-.030, .088 + r.uniform(-.01, .012), z), (.030, .122 - 5 * z * z, z * 1.15), (.085 * l, .104 - 5 * z * z, z * 1.3 + r.uniform(-.01, .01)), (.122 * l, .080 - 6 * z * z, z * 1.45 + r.uniform(-.018, .018))], 9)
        V, T, N, u = _tube(H(q), .0125 * pl.hs * (1 - np.linspace(0, 1, 9) ** 2 * .88), 6)
        parts.append((V, T, N, np.stack([u, u * 0 + i, u * 0], 1), .72 + .28 * u, one(len(V), 3), CURL))
    hair = _hairs(pl, parts[:2])
    v = np.vstack([p[0] for p in parts])
    k = np.cumsum([0] + [len(p[0]) for p in parts])
    return dict(v=v.astype(np.float32), t=np.vstack([p[1] + j for p, j in zip(parts, k)]).astype(np.int32), n=np.vstack([p[2] for p in parts]).astype(np.float32), r=np.vstack([p[3] for p in parts]).astype(np.float32),
                ao=np.concatenate([p[4] for p in parts]).astype(np.float32), w=np.vstack([p[5] for p in parts]).astype(np.float32), m=np.concatenate([np.full(len(p[1]), p[6]) for p in parts]).astype(np.int32), **hair)


def _hairs(pl, parts, n=125000):
    """short hairs planted evenly on the skin, combed the way a cow's coat lies; root, tip and the bones they follow"""
    r = np.random.default_rng(11)
    o = dict(hr=[], ht=[], hw=[], hn=[])
    area = [np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) for V, T, *_ in parts]
    tot = sum(a.sum() for a in area)
    for (V, T, N, _, _, W, _), a in zip(parts, area):
        w0 = a * (1 + 1.6 * (V[T[:, 0], 0] > pl.N1[0]))            # finer and denser on the head
        i = T[r.choice(len(T), int(n * a.sum() / tot * 1.15), p=w0 / w0.sum())]
        u, v = r.random(len(i)), r.random(len(i))
        x = u + v > 1
        u[x], v[x] = 1 - u[x], 1 - v[x]
        b = np.stack([1 - u - v, u, v], 1)
        mix = lambda A: np.einsum("nk,nkj->nj", b, A[i])
        P, M, Q = mix(V), mix(N), mix(W)
        q = (P - pl.J) / pl.hs
        cp, sp = math.cos(PITCH0), math.sin(PITCH0)
        A, B, C = q[:, 0] * cp + q[:, 1] * sp, -q[:, 0] * sp + q[:, 1] * cp, np.abs(q[:, 2])
        hd = _ss((A + .10) / .08) * (P[:, 0] > pl.J[0] - .14 * pl.hs)
        y = P[:, 1] / (.60 if pl.calf else 1)
        leg = _ss((.62 - y) / .14) * (1 - hd)
        D = np.array([-.86, -.50, 0]) + leg[:, None] * [.72, -.50, 0]
        D = D * (1 - hd[:, None]) + hd[:, None] * np.array([-cp, -sp, 0])
        wv = np.sin(P[:, 0] * 13 / pl.sx + P[:, 1] * 9) * .22 + np.sin(P[:, 1] * 21 + P[:, 2] * 17) * .16
        D = D + np.stack([0 * wv, wv, np.sign(P[:, 2]) * wv * .3], 1) + r.normal(0, .13, P.shape)
        D -= M * np.sum(D * M, 1)[:, None]
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
        L = (.040 - .022 * hd - .018 * leg + .013 * _ss((.66 - y) / .10) * _ss((y - .44) / .06) * (1 - hd)) * r.uniform(.65, 1.3, len(P)) * (.72 if pl.calf else 1)
        sh = .72 if pl.calf else 1.0
        bare = (hd > .5) & ((A > .345 * sh) | (np.hypot((A - .186) / .058, (B - .014) / .056) < 1) & (C > .045))
        ud = ~pl.calf & (np.sqrt(((P[:, 0] + .355) / .172) ** 2 + ((P[:, 1] - .530) / .125) ** 2 + (P[:, 2] / .150) ** 2) < 1.05) & (P[:, 1] < .575)
        ok = ~bare & ~ud & (y > .115)
        o["hr"].append((P - M * .001)[ok]), o["ht"].append((P + D * L[:, None] + M * L[:, None] * .16)[ok]), o["hw"].append(Q[ok]), o["hn"].append(M[ok])
    return {k: np.vstack(v).astype(np.float32) for k, v in o.items()}


def _headrot():
    """rows: rest space to head axes"""
    cp, sp = math.cos(PITCH0), math.sin(PITCH0)
    return np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1.0]])       # for row vectors v @ R


_M = {}


def model(calf):
    if calf not in _M:
        d = os.path.join(HERE, "__pycache__", "solids")      # the shapes are worked out once (some seconds) and kept there
        os.makedirs(d, exist_ok=True)
        f = f"{d}/{'calf' if calf else 'cow'}_{SHAPE}.npz"
        if not os.path.exists(f):
            q = _build(calf)
            tmp = f"{d}/tmp{os.getpid()}_{int(calf)}.npz"
            np.savez(tmp, **q)
            try:
                os.replace(tmp, f)
            except OSError:
                pass
        q = dict(np.load(f)) if os.path.exists(f) else q
        q["pl"] = Plan(calf)
        _M[calf] = q
    return _M[calf]


# ================================================================ the pose
def _T(p):
    m = np.eye(4)
    m[:3, 3] = p
    return m


def _turn(yaw, pitch, roll=0.0):
    """yaw: towards her left, pitch: up, roll about her own long axis"""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Y = np.array([[cy, 0, -sy, 0], [0, 1, 0, 0], [sy, 0, cy, 0], [0, 0, 0, 1.0]])
    P = np.array([[cp, -sp, 0, 0], [sp, cp, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    R = np.array([[1, 0, 0, 0], [0, cr, -sr, 0], [0, sr, cr, 0], [0, 0, 0, 1.0]])
    return Y @ P @ R


def _about(p, M):
    return _T(p) @ M @ _T(-np.asarray(p))


def _limb(b, tgt, bend, up, lift, bob):
    """bones of one leg: b = rest points (hip, knee, fetlock), tgt = where the fetlock goes"""
    A = b[0] + [0, bob, 0]
    l1, l2 = np.hypot(*(b[1] - b[0])[:2]), np.hypot(*(b[2] - b[1])[:2])
    v = (tgt - A)[:2]
    D = float(np.hypot(*v))
    s = max(1.0, D / ((l1 + l2) * .9985))
    L1, L2 = l1 * s, l2 * s
    a = math.acos(np.clip((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D), -1, 1))
    th = math.atan2(v[1], v[0]) + a * bend
    K = A[:2] + L1 * np.array([math.cos(th), math.sin(th)])

    def bone(p0, p1, q0, q1):
        u, w = (p1 - p0)[:2], q1 - q0
        an = math.atan2(w[1], w[0]) - math.atan2(u[1], u[0])
        k = np.hypot(*w) / np.hypot(*u)
        c, s_ = math.cos(an), math.sin(an)
        e = u / np.hypot(*u)
        S = np.eye(2) + (k - 1) * np.outer(e, e)
        R = np.array([[c, -s_], [s_, c]]) @ S
        M = np.eye(4)
        M[:2, :2] = R
        M[:2, 3] = q0 - R @ p0[:2]
        return M
    M1, M2 = bone(b[0], b[1], A[:2], K), bone(b[1], b[2], K, tgt[:2])
    dz, H = tgt[2] - b[2][2], b[0][1] - b[2][1]
    for M in (M1, M2):                                            # sideways: the whole leg swings from the hip
        M[2, 1], M[2, 3] = -dz / H, dz * b[0][1] / H
    F = _T(tgt - b[2]) @ _about(b[2], _turn(0, -.75 * lift))
    return M1, M2, F


def _pose(d, st):
    calf = d["kind"] == "calf"
    q = model(calf)
    pl = q["pl"]
    bob = float(st.get("bob", 0))
    a, b = float(st.get("yaw_b", -90)), float(st.get("yaw_h", -90))
    th = math.radians((b - a + 180) % 360 - 180)
    low, pt = float(st.get("head", 0)), float(st.get("pitch", 0))
    B = np.repeat(np.eye(4)[None], NB, 0)
    br = math.sin(st["t"] * 1.9 + d.get("seed", 1))
    B[0] = _T([0, bob, 0])
    dn, up = max(0, low), max(0, -low)
    hy, hx = float(st.get("hy", 0)), float(st.get("hx", 0))
    ln = np.linalg.norm(pl.J - pl.N0)
    p0 = -1.05 * dn + .20 * up + hy / ln * .9
    B[1] = B[0] @ _about(pl.N0, _turn(.30 * th, p0))
    B[2] = B[1] @ _about(pl.N1, _turn(.34 * th, -.42 * dn + .16 * up))
    B[3] = B[2] @ _about(pl.J, _turn(.36 * th, pt - p0 * .85 + .62 * dn - .10 * up + .10 * abs(math.sin(th)), -float(st.get("tilt", 0)) * 1.0))
    jw, jz = float(st.get("jaw", 0)), float(st.get("jawz", 0))
    hinge = pl.head((.05, -.075, 0))
    B[16] = B[3] @ _T(np.array([0, 0, jz * .55 * pl.hs])) @ _about(hinge, _turn(jz * .9, -.27 * jw))
    G = dict(stag=(.02, -.03, .03, -.03) if calf else (.035, -.055, .05, -.045))
    for i, (dx, dz, u) in enumerate(st.get("legs") or [(0, 0, 0)] * 4):
        bn = [p * [1, 1, 1 if i % 2 == 0 else -1] for p in (pl.fore if i < 2 else pl.hind)]
        lift = min(1.0, max(0.0, u - max(0, bob)) / (.10 * pl.leg)) if abs(dx) + u > .004 and st.get("lift", 1) else 0.0
        tg = bn[2] + [dx + G["stag"][i], u, dz]
        B[4 + 3 * i], B[5 + 3 * i], B[6 + 3 * i] = _limb(bn, tg, 1 if i < 2 else -1, u, lift * st.get("fold", 1.0), bob)
    M = np.einsum("nb,bij->nij", q["w"], B[:, :3, :], optimize=True)
    v0 = q["v"].astype(float)
    if br:                                                        # she breathes
        k = q["w"][:, 0:1] * np.exp(-((v0[:, :1] + .1 * pl.sx) / (.35 * pl.sx)) ** 2) * (1 + br) * .006 * pl.sx
        v0 = v0 + q["n"] * k
    V = np.einsum("nij,nj->ni", M[:, :, :3], v0) + M[:, :, 3]
    N = np.einsum("nij,nj->ni", M[:, :, :3], q["n"].astype(float))
    P = [(V, q["t"], N, q["r"], q["ao"], q["m"])]
    extra = lambda V, T, N, R, ao, m: P.append((V, T, N, R, ao, np.full(len(T), m)))
    on = lambda M, X, w=1: np.asarray(X) @ M[:3, :3].T + (M[:3, 3] if w else 0)
    # ---- ears, each on its own hinge
    for sd in (1, -1):
        fl = float(st.get("flick", (0, 0))[0 if sd > 0 else 1])
        V, T, N, R = _ear(pl, sd, float(st.get("ears", 0)), fl)
        extra(on(B[3], V), T, on(B[3], N, 0), R, .55 + .45 * _ss(R[:, 0] * 4), EAR)
    # ---- tail
    P0, r_ = _tail(pl, st, bob, a)
    V, T, N, u = _tube(P0, r_, 10)
    extra(V, T, N, np.stack([u, u * 0, u * 0], 1), np.clip(.6 + 2 * u, 0, 1), TAIL)
    e = P0[-1] - P0[-3]
    e /= np.linalg.norm(e) + 1e-9
    rg = np.random.default_rng(3)
    k = .60 if calf else 1.0
    for i in range(15):                                           # the switch: strands of long hair
        o = rg.normal(0, 1, 3)
        o -= e * (o @ e)
        dr = e + o * .13
        w = np.array([0, -1, 0.0])
        s = P0[-2 - i % 4] + o * .006 * k
        l = rg.uniform(.13, .20) * k
        V, T, N, u = _tube(_spl([s, s + dr * l * .4 + o * .008 * k, s + dr * l * .75 + w * .02 * k, s + e * l + o * .006 * k + w * .03 * k], 7), .0110 * k * np.array([.7, 1.1, 1.2, 1.1, .85, .5, .10]), 6)
        extra(V, T, N, np.stack([1 + u * .5, u * 0 + i, u * 0], 1), .75 + .25 * u, TAIL)
    # ---- strap and bell
    if not calf or d.get("strap_c"):
        c0 = pl.N0 + (pl.J - pl.N0) * .50
        ax = (pl.J - pl.N0) / np.linalg.norm(pl.J - pl.N0)
        ax = np.array([ax[0] * .93 + ax[1] * .36, ax[1] * .93 - ax[0] * .36, 0])
        upv = np.array([-ax[1], ax[0], 0])
        Q = []
        for u in np.linspace(0, 2 * np.pi, 49)[:-1]:
            dr = upv * math.cos(u) + np.array([0, 0, 1.0]) * math.sin(u)
            Q.append(dr)
        Q = np.array(Q)
        t = np.full(len(Q), .30 * pl.hs)
        for _ in range(14):                                       # out to where the skin of the neck is
            t -= np.clip(_strapd(pl, c0 + Q * t[:, None]), -.05, .05) * .9
        t = (np.roll(t, 1) + t + np.roll(t, -1)) / 3 + .006
        w_ = .021 * pl.hs
        ring = [(c0 + Q * (t + o)[:, None] + ax * s) for o, s in ((-.004, -w_), (.006, -w_), (.008, 0), (.006, w_), (-.004, w_))]
        V = np.stack(ring, 1).reshape(-1, 3)
        N = np.stack([-np.tile(ax, (48, 1)), Q - ax * .4, Q, Q + ax * .4, np.tile(ax, (48, 1))], 1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(48), np.arange(4), indexing="ij")
        a_, b_, c_, d_ = i * 5 + j, ((i + 1) % 48) * 5 + j, ((i + 1) % 48) * 5 + j + 1, i * 5 + j + 1
        T = np.vstack([np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)])
        W = _weights(pl, V)
        Mv = np.einsum("nb,bij->nij", W, B[:, :3, :])
        extra(np.einsum("nij,nj->ni", Mv[:, :, :3], V) + Mv[:, :, 3], T, np.einsum("nij,nj->ni", Mv[:, :, :3], N), np.stack([np.repeat(np.arange(48) / 48, 5), np.tile(np.arange(5) / 4, 48), 0 * V[:, 0]], 1), np.full(len(V), .95), STRAP)
        low_ = 24
        p = c0 + Q[low_] * (t[low_] + .004)
        at = Mv[low_ * 5 + 2]
        p = at[:, :3] @ p + at[:, 3]
        sw = float(st.get("bell", 0))
        hz = pl.hs
        pr = np.array([(.030, -.012), (.040, -.018), (.047, -.045), (.055, -.085), (.068, -.118), (.071, -.126), (.060, -.126), (.040, -.10)]) * hz
        u = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        V = np.array([[r * math.cos(x) * 1.10, y, r * math.sin(x) * .92] for r, y in pr for x in u])
        dy = np.gradient(pr, axis=0)
        nn = np.stack([-dy[:, 1], dy[:, 0]], 1)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        N = np.array([[r * math.cos(x), y, r * math.sin(x)] for r, y in nn for x in u])
        i, j = np.meshgrid(np.arange(len(pr) - 1), np.arange(28), indexing="ij")
        a_, b_, c_, d_ = i * 28 + j, i * 28 + (j + 1) % 28, (i + 1) * 28 + (j + 1) % 28, (i + 1) * 28 + j
        T = np.vstack([np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)])
        Rm = _turn(math.radians(20), sw * .8, sw * .6)[:3, :3]
        R = np.stack([np.repeat(np.linspace(0, 1, len(pr)), 28), V[:, 0] * 0, V[:, 0] * 0], 1)
        extra(V @ Rm.T + p, T, N @ Rm.T, R, np.clip(1.2 - np.repeat(np.arange(len(pr)) > 5, 28) * .8, 0, 1), BELL)
        V, T, N, u = _tube([p + [0, .012 * hz, 0], p - [0, .016 * hz, 0]], .013 * hz, 10)
        extra(V, T, N, np.stack([u * 0, u, u], 1), np.ones(len(V)), BELL)
        cl = np.array([math.sin(st["t"] * 9) * min(1, abs(sw) * 8) * .02, -.128, 0]) * hz
        V, T, N, R = _ball(Rm @ cl + p, .019 * hz, 14, 9)
        extra(V, T, N, R * 0 + [1, 0, 0], np.full(len(V), .6), BELL)
    sh = .72 if calf else 1.0
    H = lambda Q: np.array([pl.head(q_) for q_ in Q])
    # ---- the dark of the mouth, the tongue
    if jw > .22:
        V, T, N, R = _ball(pl.head((.285 * sh, -.098 - .030 * jw, 0)), np.array([.125 * sh, .012 + .034 * jw, .058]) * pl.hs, 18, 10)
        extra(on(B[3], V), T, on(B[3], N, 0), R, np.full(len(V), .8), MOUTH)
    lk = float(st.get("lick") or 0)
    if lk > .02:
        q_ = _spl([(.36, -.115, .0), (.455, -.118, .0), (.500 + .02 * lk, -.100 + .03 * lk, .0), (.512, -.105 + .085 * lk, .004)], 14)
        V, T, N, u = _tube(H(q_), 1, 14)
        c = np.repeat(H(q_), 14, 0)
        w = np.repeat(np.array([1.0] * 9 + [.97, .9, .78, .55, .12]), 14)
        o = (V - c) * w[:, None]
        V = c + o * [.011 * pl.hs, .011 * pl.hs, .034 * pl.hs]
        extra(on(B[3], V), T, on(B[3], N, 0), np.stack([u, u * 0, u * 0], 1), np.ones(len(V)), TONGUE)
    if st.get("straw"):                                           # hay in the corner of the mouth, it goes round with the jaw
        sd = (-1 if th > 0 else 1) if abs(th) > .5 else (1 if math.sin(math.radians(b)) < 0 else -1)
        for i, (an, l) in enumerate(((.05, .17), (-.35, .20), (.45, .13), (-.7, .11))):
            w = an + .28 * math.sin(st["t"] * 6 + i) * min(1, abs(jz) * 30)
            z = (.050 + .006 * i) * sd
            q_ = _spl([(.385, -.112, z * .8), (.44, -.118 + .03 * w, z + .03 * sd), (.44 + l * .25, -.105 + l * .5 * w, z + l * .62 * sd), (.44 + l * .40, -.105 + l * .7 * w - .02, z + l * .98 * sd)], 9)
            V, T, N, u = _tube(H(q_), .0042, 6)
            extra(on(B[16], V), T, on(B[16], N, 0), np.stack([u, u * 0 + i, u * 0], 1), np.ones(len(V)), STRAW)
    if d.get("look", "fur") == "fur":
        Mh = np.einsum("nb,bij->nij", q["hw"], B[:, :3, :], optimize=True)
        f = lambda X: np.einsum("nij,nj->ni", Mh[:, :, :3], X.astype(float)) + Mh[:, :, 3]
        n_ = np.einsum("nij,nj->ni", Mh[:, :, :3], q["hn"].astype(float))
        z0 = np.zeros((0, 3), int)
        for X in (q["hr"], q["ht"]):
            P.append((f(X), z0, n_, X, np.ones(len(X)), np.zeros(0, int)))
    k = np.cumsum([0] + [len(p[0]) for p in P])
    V, N = np.vstack([p[0] for p in P]), np.vstack([p[2] for p in P])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    return pl, B, V, np.vstack([p[1] + j for p, j in zip(P, k)]), N, np.vstack([p[3] for p in P]), np.concatenate([p[4] for p in P]), np.concatenate([p[5] for p in P])


def _strapd(pl, P):
    core, lf, lh, nk, hd, ud = _sdf(pl, P, "parts")
    return _min(nk, core, .10 * math.sqrt(pl.sx * (.515 if pl.calf else 1)))


def _ear(pl, sd, raise_, fl):
    """a soft cup on a short stalk, out to the side and a little back"""
    L, w0 = .205 * (1.12 if pl.calf else 1), .058 * (1.12 if pl.calf else 1)
    ax = np.array([-.20, -.16 + .75 * raise_ + .50 * fl, 1.0 * sd])
    ax /= np.linalg.norm(ax)
    wd = np.array([.18 + .35 * fl, 1.0, 0])
    wd -= ax * (wd @ ax)
    wd /= np.linalg.norm(wd)
    fw = np.cross(ax, wd) * sd                                    # which way the open side looks: forwards
    fw = fw if fw[0] > 0 else -fw
    u, v = np.meshgrid(np.linspace(0, 1, 18), np.linspace(-1, 1, 13), indexing="ij")
    prof = (np.sin(np.pi * np.clip(u, 0, 1) ** .74) ** .62 * .92 + .24 * (1 - u) ** 2) * w0
    cup = (.90 * (1 - u) ** 1.2 + .22)
    ang = v * 1.25 * cup
    base = np.array([-.012, .030, .098 * sd])
    drop = -.030 * u ** 2
    C = base + ax * (u * L)[..., None] + np.array([0, 1.0, 0]) * drop[..., None]
    X = C + wd * (np.sin(ang) / np.maximum(1.25 * cup, .2) * prof * 1.25)[..., None] + fw * ((1 - np.cos(ang)) / np.maximum(1.25 * cup, .2) * prof * 1.5)[..., None]
    n = lambda Q: np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
    N = n(X)
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
    if (N[8, 6] @ fw) < 0:
        N = -N
    X = X.reshape(-1, 3)
    N = N.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(17), np.arange(12), indexing="ij")
    a, b, c, d = i * 13 + j, (i + 1) * 13 + j, (i + 1) * 13 + j + 1, i * 13 + j + 1
    T = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    R = _headrot()                                                # head axes to rest space: v @ R.T
    B = X - N * .007                                              # its hairy back
    V = np.vstack([X, B]) * pl.hs @ R.T + pl.J
    NN = np.vstack([N, -N]) @ R.T
    uu, vv = u.ravel(), v.ravel()
    Rr = np.vstack([np.stack([uu, vv, 0 * uu + 1], 1), np.stack([uu, vv, 0 * uu], 1)])
    return V, np.vstack([T, T + len(X)]), NN, Rr


def _tail(pl, st, bob, yaw=0.0):
    k = .46 if pl.calf else 1.0
    X, Y = -.795 * pl.sx, float(pl.y(1.085))
    up, sw, l = float(st.get("tail", 0)), float(st.get("swish", 0)), .30 if pl.calf else .60
    hang = np.array([(X + .03 * k, Y + .015 * k, 0), (X - .045 * k, Y - l * .10, .02 * sw), (X - .055 * k, Y - l * .50, .12 * sw), (X - .035 * k - .08 * abs(sw), Y - l * (1 - .16 * abs(sw)), .30 * sw)])
    high = np.array([(X + .03 * k, Y + .015 * k, 0), (X - .04, Y + l * .30, 0), (X - .10, Y + l * .66, .06 * math.sin(st["t"] * 7)), (X - .20, Y + l * .80, .12 * math.sin(st["t"] * 7 - .7))])
    hang[:, 2] *= pl.sz * 1.4
    f = float(_ss((math.cos(math.radians(yaw)) - .30) / .45))       # seen from the front a raised tail swings out beside the hip, never up behind the head
    side = -1 if math.sin(math.radians(yaw)) > 0 else 1
    high[:, 1] -= f * (high[:, 1] - Y + .03) * np.array([0, .9, 1.0, 1.1])
    high[:, 2] += f * side * np.array([0, .10, .19, .27])
    P = _spl(hang + (high - hang) * np.clip(up, 0, 1), 22) + [0, bob, 0]
    return P, (.033 * (1 - np.linspace(0, 1, 22) ** .55 * .62)) * (.62 if pl.calf else 1)


# ================================================================ the picture
def _view(d, st):
    """points in the picture frame: right, up, towards us; then where the eye sees them on the plane the engine hangs the picture on"""
    pl, B, V, T, N, R, ao, m = _pose(d, st)
    a = math.radians(st.get("yaw_b", -90))
    sa, ca = math.sin(a), math.cos(a)
    turn = lambda q: np.stack([q[:, 0] * sa + q[:, 2] * ca, q[:, 1], q[:, 0] * ca - q[:, 2] * sa], 1)
    V, N = turn(V), turn(N)
    if "zoom" in st:                                              # a look at the face, for test sheets
        V = (V - turn((B[3] @ np.r_[pl.head((.2, 0, 0)), 1])[None, :3])) * st["zoom"] + [0, .75, 0]
    le, r = float(st.get("lean", 0)), float(st.get("roll", 0))
    if le:
        y = np.clip(V[:, 1] / pl.J[1], 0, 1.4)
        V[:, 0] += math.sin(le) * V[:, 1] * np.minimum(1, y * 1.6)
        V[:, 1] *= math.cos(le)
    ps, fw = math.radians(st.get("plane", 0.0)), st.get("fwd", 0.0)      # the picture stands at her nearest feet, so none sinks into the ground
    V[:, 0] -= fw * math.sin(ps)
    V[:, 2] -= fw * math.cos(ps)
    if r:
        c, s = math.cos(r), math.sin(r)
        for q in (V, N):
            q[:, 0], q[:, 1] = q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c
    Hc, D = st.get("eye", (1.0, 60.0))
    tl = -math.radians(max(-20, min(26, math.degrees(math.atan2(Hc - 1, D)) * .55)))
    e1, zz = np.array([math.cos(ps), 0, -math.sin(ps)]), np.array([math.sin(ps), 0, math.cos(ps)])      # the plane may stand along her body: beside a rail it must not cut through it
    n, up = zz * math.cos(tl) - [0, math.sin(tl), 0], zz * math.sin(tl) + [0, math.cos(tl), 0]
    C = np.array([0, Hc, D])
    q = V - C
    dn = q @ n
    k = -(C @ n) / np.minimum(dn, -.15)
    X = C + q * k[:, None]
    eye = -q / np.linalg.norm(q, axis=1, keepdims=True)
    dn = -np.linalg.norm(q, axis=1)                                # nearness is measured to the eye, whatever plane the picture hangs on
    return pl, B, V, T, N, R, ao, m, np.stack([X @ e1, X @ up], 1), -dn, eye


def picture(d, st):
    *_, S, z, _ = _view(d, st)
    a, b = S.min(0) - .02, S.max(0) + .02
    return [dict(p=np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]), c="#000000", beast=(d, st))]


@njit(cache=True, fastmath=True)
def _raster(S, z, T, w, h, Z, I, U, Vv):
    for k in range(len(T)):
        a, b, c = T[k]
        x0, y0, x1, y1, x2, y2 = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-9:
            continue
        xa, xb = max(0, int(math.floor(min(x0, x1, x2)))), min(w - 1, int(math.ceil(max(x0, x1, x2))))
        ya, yb = max(0, int(math.floor(min(y0, y1, y2)))), min(h - 1, int(math.ceil(max(y0, y1, y2))))
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                px, py = x + .5, y + .5
                u = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar
                v = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar
                if u < -1e-6 or v < -1e-6 or u + v > 1.000001:
                    continue
                q = z[a] + (z[b] - z[a]) * u + (z[c] - z[a]) * v
                if q < Z[y, x]:
                    Z[y, x], I[y, x], U[y, x], Vv[y, x] = q, k, u, v


@njit(cache=True, fastmath=True)
def _comb(A, B, za, order, col, Z, I, out, cov, wd, seed):
    """draws the hairs, far ones first; each takes the colour of the skin where it grows, a little lighter or darker"""
    h, w = Z.shape
    src = out.copy()
    for o in range(len(order)):
        i = order[o]
        x0, y0 = A[i, 0], A[i, 1]
        a, b = int(x0), int(y0)
        if a < 0 or b < 0 or a >= w or b >= h or I[b, a] < 0 or za[i] > Z[b, a] + .012 or col[I[b, a]] != 0:
            continue
        g = .60 + .78 * _h(i, 7, seed)
        c0, c1, c2 = src[b, a, 0] * g, src[b, a, 1] * g, src[b, a, 2] * g
        dx, dy = B[i, 0] - x0, B[i, 1] - y0
        L = math.sqrt(dx * dx + dy * dy)
        n = int(L / .6) + 1
        for k in range(n + 1):
            t = k / n
            x, y = x0 + dx * t, y0 + dy * t
            r = wd * (1 - .80 * t) * .5
            for yy in range(int(y - r + .5), int(y + r + .5) + 1):
                for xx in range(int(x - r + .5), int(x + r + .5) + 1):
                    if 0 <= xx < w and 0 <= yy < h:
                        if I[yy, xx] >= 0 and (Z[yy, xx] < za[i] - .03 or col[I[yy, xx]] != 0):
                            continue
                        m = .62 + .38 * t if I[yy, xx] >= 0 else 1.0
                        q = 1 + .26 * t
                        out[yy, xx, 0] += (min(1.0, c0 * q) - out[yy, xx, 0]) * m
                        out[yy, xx, 1] += (min(1.0, c1 * q) - out[yy, xx, 1]) * m
                        out[yy, xx, 2] += (min(1.0, c2 * q) - out[yy, xx, 2]) * m
                        cov[yy, xx] = 1


@njit(cache=True, fastmath=True)
def _h(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


@njit(cache=True, fastmath=True)
def _n3(x, y, z):
    i, j, k = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    x, y, z = x - i, y - j, z - k
    x, y, z = x * x * (3 - 2 * x), y * y * (3 - 2 * y), z * z * (3 - 2 * z)
    o = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                o += (x if a else 1 - x) * (y if b else 1 - y) * (z if c else 1 - z) * _h(i + a, j + b, k + c)
    return o


@njit(cache=True, fastmath=True)
def _st(a, b, x):
    x = (x - a) / (b - a)
    x = 0.0 if x < 0 else 1.0 if x > 1 else x
    return x * x * (3 - 2 * x)


LN = np.array([(.24, 1.00, .30, .72, -.045, .0), (-.36, .98, -.33, .70, .050, .0)])


@njit(cache=True, fastmath=True)
def _shade(I, U, Vv, T, V, N, R, ao, m, E, SM, sm, L, pal, par, hr, J, G, out):
    """pal: coat, white, patch, pink, hoof, strap, bell, curl, lit, dark (rgb 0..1); par: see paint()"""
    h, w = I.shape
    seed, calf, mark, lid, ang, pup, wide, gx, gy, hs, sh, ink, yb = par[:13]
    col, no = np.zeros(3), np.zeros(3)
    for y in range(h):
        for x in range(w):
            k = I[y, x]
            if k < 0:
                continue
            a, b, c = T[k]
            u, v = U[y, x], Vv[y, x]
            o = 1 - u - v
            r0, r1, r2 = (R[a, 0] * o + R[b, 0] * u + R[c, 0] * v), (R[a, 1] * o + R[b, 1] * u + R[c, 1] * v), (R[a, 2] * o + R[b, 2] * u + R[c, 2] * v)
            nx, ny, nz = (N[a, 0] * o + N[b, 0] * u + N[c, 0] * v), (N[a, 1] * o + N[b, 1] * u + N[c, 1] * v), (N[a, 2] * o + N[b, 2] * u + N[c, 2] * v)
            ex, ey, ez = (E[a, 0] * o + E[b, 0] * u + E[c, 0] * v), (E[a, 1] * o + E[b, 1] * u + E[c, 1] * v), (E[a, 2] * o + E[b, 2] * u + E[c, 2] * v)
            vx, vy, vz = (V[a, 0] * o + V[b, 0] * u + V[c, 0] * v), (V[a, 1] * o + V[b, 1] * u + V[c, 1] * v), (V[a, 2] * o + V[b, 2] * u + V[c, 2] * v)
            q = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
            nx, ny, nz = nx / q, ny / q, nz / q
            if nx * ex + ny * ey + nz * ez < 0 and m[k] != 0:
                nx, ny, nz = -nx, -ny, -nz
            occ = ao[a] * o + ao[b] * u + ao[c] * v
            mt, fur, gloss, glow = m[k], 0.0, 0.0, 0.0
            for i in range(3):
                col[i] = pal[0, i]
            if mt == 0:
                qx, qy = (r0 - J[0]) / hs, (r1 - J[1]) / hs
                A, Bb, C = qx * hr[0] + qy * hr[1], -qx * hr[1] + qy * hr[0], abs(r2) / hs
                hd = A > -.16 and r0 > J[0] - .14 * hs
                s = .46 if calf else 1.0
                e1, e2, e3 = r0 / s, r1 / (.60 if calf else 1.0), r2 / s
                rag = (_n3(e1 * 24, e2 * 30, e3 * 24) - .5) * .034 + (_n3(e1 * 75, e2 * 130, e3 * 75) - .5) * .022
                if ink:
                    rag = (_n3(e1 * 13, e2 * 13, e3 * 13) - .5) * .060
                sf = .0035 if ink else .008
                # ---- white and coloured patches
                f = _n3(e1 * 3.0 + seed * 1.7, e2 * 3.3 + seed, e3 * 1.9 + seed * .6 + 9) + .22 * (_n3(e1 * 8 + seed, e2 * 8, e3 * 6) - .5)
                wt = 0.0
                if mark == 0:
                    wt = _st(-sf, sf, (f - .575) * .34 + rag * .30) if not hd else 0.0
                if mark == 2:
                    pt = _st(-sf, sf, (f - .585) * .34 + rag * .30) if not hd else 0.0
                    for i in range(3):
                        col[i] += (pal[2, i] - col[i]) * pt
                if not hd:
                    under = .640 + .035 * math.sin(e1 * 8 + seed) + .10 * _st(.30, .60, e1) - .10 * _st(-.35, -.60, e1)
                    leg = _st(.560, .50, e2)
                    wt = max(wt, _st(-sf, sf, under - e2 + rag * 1.3) * (1 - leg))      # belly
                    wt = max(wt, _st(-sf, sf, .285 + .03 * math.sin(e1 * 9 + e3 * 14 + seed) - e2 + rag * 1.2))      # socks
                for i in range(3):
                    col[i] += (pal[1, i] - col[i]) * wt
                for i in range(3):                                # darker along the back, dusty at the knees
                    col[i] *= 1 - .10 * _st(1.02, 1.18, e2) * (1 - wt)
                if not ink:                                       # a lived-in coat: darker neck and legs, pale flank, ribs, dried mud below
                    q = _n3(e1 * 4.2 + 3 + seed, e2 * 4.6, e3 * 3.0) - .5
                    k_ = 1 + .34 * q
                    if not hd:
                        k_ *= 1 - .22 * _st(.30, .62, e1) * (1 - wt) - .20 * _st(.62, .40, e2) * (1 - wt)
                        k_ *= 1 + .16 * math.exp(-((e1 + .12) / .26) ** 2 - ((e2 - .86) / .13) ** 2)
                        rb = math.exp(-((e1 - .02) / .20) ** 4 - ((e2 - .86) / .17) ** 4) * (0.0 if calf else 1.0)
                        k_ *= 1 - .13 * rb * (.5 + .5 * math.sin((e1 + .22 * (e2 - .86)) * 74))
                    mud = _st(.40, .10, e2 + .22 * (_n3(e1 * 13, e2 * 9, e3 * 13) - .5)) * (0.0 if hd else .55)
                    for i in range(3):
                        col[i] = col[i] * k_ * (1 - mud) + (.42, .33, .24)[i] * mud * (.75 + .5 * _n3(e1 * 40, e2 * 40, e3 * 40))
                fd = 1.0
                if hd:
                    A2 = A / sh if A > .17 else A
                    wd = .026 + .020 * _st(.05, -.04, A) + .055 * _st(.24, .42, A2) + .008 * math.sin(A * 40 + seed)
                    if mark == 0:
                        wb = _st(-.004, .004, wd - C + rag * .22) * _st(-.05, .0, Bb + .10 * _st(.2, .4, A2) + .02)
                    elif mark == 1:                               # a star on the forehead
                        an = math.atan2(Bb - .4 * 0 + (A - .125) * -1.0, r2 / hs)
                        rr = math.sqrt((A - .125) ** 2 + (r2 / hs) ** 2)
                        wb = _st(-.004, .004, .044 + .013 * math.cos(5 * an) - rr + rag * .15) * (1.0 if Bb > .0 else 0.0)
                    else:
                        wb = 0.0
                        pt = _st(-.006, .006, .075 - math.sqrt((A - .155) ** 2 + (Bb - .02) ** 2) + rag * .4) if r2 > 0 else 0.0
                        for i in range(3):
                            col[i] += (pal[2, i] - col[i]) * pt
                    jw = _st(-.02, .02, -.100 - Bb + rag * .5 - .30 * max(0.0, .11 - A)) * (.95 if mark == 0 else .55) * _st(.0, .09, A + rag * 1.6 - .25 * (Bb + .10))      # pale under the jaw
                    wb = max(wb, jw)
                    for i in range(3):
                        col[i] += (pal[1, i] - col[i]) * wb
                    pk = _st(.372, .418, A2 + rag * .35 - .35 * max(0.0, Bb - .005))
                    for i in range(3):
                        col[i] += (pal[3, i] - col[i]) * pk
                    fd = 1 - pk
                    gloss = .55 * pk
                    if pk > .5:                                   # the damp, finely pitted nose
                        q = _n3(A * 170, Bb * 170, r2 / hs * 170)
                        for i in range(3):
                            col[i] *= .93 + .12 * q
                        q = _st(.50, .68, _n3(A * 24 + seed, Bb * 24, r2 / hs * 20)) * .42      # grey freckles on the pink
                        for i in range(3):
                            col[i] += ((.30, .25, .25)[i] - col[i]) * q
                    dn = math.sqrt(((A - .488 * sh) / .034) ** 2 + ((Bb + .035) / .0165) ** 2 + ((C - .049) / .0235) ** 2)
                    q = _st(1.22, .80, dn)
                    for i in range(3):
                        col[i] *= 1 - .84 * q
                    de = math.sqrt(((A - .186) / .046) ** 2 + ((Bb - .012) / .046) ** 2)      # dark skin round the eye
                    q = _st(1.06, .90, de) * (1.0 if C > .05 else 0.0)
                    for i in range(3):
                        col[i] *= 1 - .80 * q
                elif not calf:
                    du = math.sqrt(((r0 + .355) / .172) ** 2 + ((r1 - .530) / .125) ** 2 + (r2 / .150) ** 2)
                    q = _st(1.08, .98, du) * _st(.585, .555, r1)
                    for i in range(3):
                        col[i] += (pal[3, i] - col[i]) * q
                    fd *= 1 - .8 * q
                hf = _st(.093, .080, r1 / (.70 if calf else 1.0) + rag * .25)
                for i in range(3):
                    col[i] += (pal[4, i] - col[i]) * hf
                if hf > .3:
                    q = .90 + .16 * _n3(r0 * 20, r1 * 190, r2 * 20)
                    for i in range(3):
                        col[i] *= q
                    gloss = .25
                fur = 0.0 if ink else fd * (1 - hf)
                if ink and not hd:
                    ln = 1.0
                    for j in range(len(LN)):
                        ax, ay, bx, by, lx, ly = LN[j]
                        vx_, vy_ = bx - ax, by - ay
                        t_ = ((e1 - ax) * vx_ + (e2 - ay) * vy_) / (vx_ * vx_ + vy_ * vy_)
                        if -.02 < t_ < 1.02:
                            bow = 4 * t_ * (1 - t_)
                            qq = abs((e1 - ax - vx_ * t_ - lx * bow) * vy_ - (e2 - ay - vy_ * t_ - ly * bow) * vx_) / math.sqrt(vx_ * vx_ + vy_ * vy_)
                            ln = min(ln, _st(.6, 1.3, qq / (.0008 + .0062 * bow)))
                    if abs(r2) > .05 * s:
                        for i in range(3):
                            col[i] *= .30 + .70 * ln
                if fur > 0:                                       # short coat: fine hair lying backwards and down
                    s = 1.0 / (hs if calf else 1.0)
                    w1 = _n3(r0 * 11 * s, r1 * 11 * s, r2 * 11 * s + 5) - .5
                    w2 = _n3(r0 * 9 * s + 7, r1 * 9 * s, r2 * 9 * s) - .5
                    g1, g2, g3 = r0 * .92 + r1 * .36 + r2 * .15, -r0 * .33 + r1 * .90 - r2 * .28 + .035 * w1, -r0 * .24 + r1 * .21 + r2 * .95 + .03 * w2
                    q = (_n3(g1 * 38 * s, g2 * 170 * s, g3 * 150 * s) - .5) * .50 + (_n3(g1 * 21 * s + 3, g2 * 62 * s, g3 * 55 * s) - .5) * .50 + .55 * w1
                    for i in range(3):
                        col[i] *= 1 + .26 * q * fur
                    nx += .10 * q * fur
                    ny += .20 * q * fur
            elif mt == 1:
                q = _st(.62, .98, r0)
                for i in range(3):
                    col[i] = (.90, .83, .68)[i] * (1 - q) + (.20, .16, .16)[i] * q
                    col[i] *= .93 + .10 * math.sin(r0 * 60) * (1 - _st(.0, .4, r0))
                gloss = .45
            elif mt == 2:
                if r2 > .5:                                       # inside: pink skin with pale hair at the rim
                    q = _st(.98, .60, abs(r1)) * _st(1.0, .86, r0)
                    f = _n3(r0 * 9, r1 * 26, 4.0)
                    for i in range(3):
                        rim = pal[0, i] * .5 + pal[1, i] * .5
                        col[i] = rim + (pal[3, i] * .88 - rim) * q
                        col[i] *= .84 + .24 * f
                    occ *= .72 + .28 * _st(0, .8, r0)
                else:
                    f = _n3(r0 * 30, r1 * 16, 7.0)
                    for i in range(3):
                        col[i] = pal[0, i] * (.82 + .26 * f)
                fur = .6
            elif mt == 3 or mt == 4:
                sd = 1.0 if mt == 3 else -1.0
                # the eye: axis half forwards, half to the side
                f0, f1, f2 = .72, .0, .69 * sd
                g0, g1, g2 = G[mt - 3, 0], G[mt - 3, 1], G[mt - 3, 2]
                lat = r0 * .69 - r2 * sd * .72                    # + towards the nose
                hgt = -r0 * .31 + r1 * .90 - r2 * sd * .30        # up, for a head that hangs a little
                glat = g0 * .69 - g2 * sd * .72
                ghgt = -g0 * .31 + g1 * .90 - g2 * sd * .30
                fr = r0 * g0 + r1 * g1 + r2 * g2 > .0
                di = math.sqrt((lat - glat) ** 2 + (hgt - ghgt) ** 2)
                ir = .68 * pup ** .5
                q = _st(ir + .03, ir - .03, di) if fr else 0.0
                for i in range(3):
                    col[i] = (.95, .92, .88)[i] * (1 - q) + (.44, .24, .12)[i] * q
                pq = _st(1.06, .92, math.sqrt(((lat - glat) / (.48 * pup)) ** 2 + ((hgt - ghgt) / (.38 * pup)) ** 2)) if fr else 0.0
                rm = _st(ir - .16, ir - .01, di) * q
                for i in range(3):
                    col[i] = col[i] * (1 - .55 * rm) * (1 - pq) + .025 * pq
                occ = .92
                gloss = 0.0
                # lids: the upper one falls, the lower one stands
                tl = -(ang - .40) * lat * 1.1
                top = (-.60 + 1.52 * lid) + tl - .16 * lat * lat
                if wide == 2:
                    top = -1.0
                bot = -.72 + .20 * lat * lat
                ln = -.10 - .35 * lat * lat if wide == 2 else -.34 + .10 * lat * lat
                if lid < .10 or wide == 2:
                    up = True
                    ed = abs(hgt - ln)
                    edge = _st(.13, .08, ed)
                else:
                    up = hgt > top or hgt < bot
                    ed = min(abs(hgt - top), abs(hgt - bot) * 1.6)
                    edge = _st(.13, .07, ed)
                if up:
                    cc = 0 if not (mark == 2 and sd > 0) else 2
                    for i in range(3):
                        col[i] = pal[cc, i] * (.80 - .16 * _st(.25, .0, abs(hgt - top) if lid >= .1 and wide != 2 else .3))
                    gloss, occ = .10, .95
                    if 0.0 < hgt - top < 1.0:
                        occ *= .88 + .12 * _st(.0, .5, hgt - top)
                else:
                    for i in range(3):
                        col[i] *= .74 + .26 * _st(.0, .35, top - hgt)      # the lid's shadow on the eye
                    hx, hy = nx - (-.38 if L[0] < 0 else .38), ny - .46
                    if nz > 0:
                        glow = _st(.27, .19, math.sqrt(hx * hx + hy * hy))
                        hx, hy = nx + (-.30 if L[0] < 0 else .30), ny + .30
                        glow = max(glow, .35 * _st(.26, .10, math.sqrt(hx * hx + hy * hy)))
                for i in range(3):
                    col[i] = col[i] * (1 - edge) + (.085, .055, .06)[i] * edge
            elif mt == 5:
                for i in range(3):
                    col[i] = pal[5, i] * (.86 + .22 * _n3(r0 * 60, r1 * 7, 2.0))
                q = abs(r1 - .5)
                if .27 < q < .33 and (r0 * 90) % 1.0 < .6:        # stitches
                    for i in range(3):
                        col[i] = col[i] * .5 + .42
                gloss = .25
            elif mt == 6:
                for i in range(3):
                    col[i] = pal[6, i] * (.92 + .12 * _n3(r0 * 12, vx * 60, vz * 60))
                if .60 < r0 < .74:
                    for i in range(3):
                        col[i] *= .74
                gloss = .45
                q = _st(.50, .74, _n3(r0 * 9, vx * 38, vz * 38 + vy * 30)) * .5      # old bronze, gone brown and green in places
                for i in range(3):
                    col[i] += ((.27, .29, .22)[i] - col[i]) * q
            elif mt == 7:
                for i in range(3):
                    col[i] = (.95, .78, .32)[i] * (.86 + .1 * r1)
            elif mt == 8:
                for i in range(3):
                    col[i] = (.86, .42, .46)[i]
                gloss = .6
            elif mt == 9:
                f = _n3(r0 * 40, r1 * 3.7, 1.0)
                q = _st(.80, 1.02, r0)
                for i in range(3):
                    col[i] = pal[0, i] * (.88 + .20 * f) * (1 - q) + pal[7, i] * (.75 + .5 * f) * q
            elif mt == 10:
                for i in range(3):
                    col[i] = (.24, .075, .10)[i]
                occ = .6
            else:
                f = _n3(r0 * 6, r1 * 5.3, 2.0)
                for i in range(3):
                    col[i] = pal[7, i] * (.80 + .45 * f)
            q = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
            nx, ny, nz = nx / q, ny / q, nz / q
            # ---- light: the sun with a real cast shadow, blue sky above, a warm glow from the ground
            nl = nx * L[0] + ny * L[1] + nz * L[2]
            s = 1.0
            if sm[3] > 0:
                fx = (vx * sm[4] + vy * sm[5] + vz * sm[6] - sm[0]) * sm[3]
                fy = (vx * sm[7] + vy * sm[8] + vz * sm[9] - sm[1]) * sm[3]
                dz = -(vx * L[0] + vy * L[1] + vz * L[2]) - (.022 + .024 * (1 - max(0.0, nl))) * (.6 if calf else 1.0)
                t, n = 0.0, 0
                H = SM.shape[0]
                for i in range(-2, 3):
                    for j in range(-2, 3):
                        xx, yy = int(fx + j * 1.2), int(fy + i * 1.2)
                        if 0 <= xx < H and 0 <= yy < H:
                            n += 1
                            t += 1.0 if SM[yy, xx] > dz else 0.0
                s = t / n if n else 1.0
            lit = _st(-.10, .62, nl) * s
            if ink:                                               # two clean tones with a soft roll, like the people's clothes
                lit = .84 * _st(.10, .19, nl) * _st(.35, .65, s) + .16 * lit
                occ = .55 + .45 * occ
                fur = 0.0
            sky = .5 + .5 * ny
            fre = 1 - max(0.0, nx * ex + ny * ey + nz * ez)
            hx, hy, hz = L[0] + ex, L[1] + ey, L[2] + ez
            q = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9
            sp = max(0.0, (nx * hx + ny * hy + nz * hz) / q)
            occ = .30 + .70 * occ
            for i in range(3):
                amb = pal[9, i] * (.80 + .34 * sky) * occ + (.10, .062, .03)[i] * (1 - sky) * occ
                g = col[i] * (amb + (pal[8, i] - pal[9, i] * .62) * lit * (.72 + .28 * occ))
                g += .10 * fur * fre * fre * (lit * .8 + .2 * sky) * pal[8, i]                 # light caught in the hair at the edge
                g += gloss * (sp ** 38 * .55 * s + .05 * fre) * pal[8, i]
                if mt == 3 or mt == 4:                            # wet eyes stay readable in the shade
                    g = max(g, col[i] * .80)
                g = g * (1 - glow) + glow
                out[y, x, i] = 0.0 if g < 0 else 1.0 if g > 1 else g


def _hex(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _gaze(pl, B, st):
    """where each eye points, in head axes: at us while the face is turned our way, else ahead; "gx" leads the head"""
    a, yh = math.radians(st.get("yaw_b", -90)), float(st.get("yaw_h", 0))
    sa, ca = math.sin(a), math.cos(a)
    Hc, D = st.get("eye", (1.0, 60.0))
    p = (B[3] @ np.r_[pl.head((.18, 0, 0)), 1])[:3]
    toh = lambda r, u, t: (np.array([r * sa + t * ca, u, r * ca - t * sa]) @ B[3][:3, :3]) @ _headrot()
    c = toh(0, Hc - p[1], D)
    c /= np.linalg.norm(c)
    gx = float(st.get("gx", 0)) - (.55 * math.sin(math.radians(yh)) if abs(yh) < 70 else 0)
    o = []
    for sd in (1, -1):
        f = np.array([.72, .0, .69 * sd])
        rest = np.array([.80, .22, .56 * sd])
        k = float(_ss((c[0] + .05) / .45))
        g = rest * (1 - k) + c * k + toh(1, 0, 0) * .5 * gx + toh(0, 1, 0) * .4 * float(st.get("gy", 0))
        g /= np.linalg.norm(g)
        an = math.acos(np.clip(g @ f, -1, 1))
        if an > .62:                                              # an eye only turns so far
            t = g - f * (g @ f)
            g = f * math.cos(.62) + t / (np.linalg.norm(t) + 1e-9) * math.sin(.62)
        o.append(g)
    return np.array(o)


def sun(st):
    # ---- where the sun stands: its place in the picture is given, its depth follows from how much of it is behind her
    g = st.get("light") or {}
    ld = np.array(g.get("dir") or (.5, .85), float)
    ld /= np.hypot(*ld) + 1e-9
    f = float(g.get("face", .6))
    tw = float(np.clip(1 - 2 * max(0.0, (f - .2) / .8) ** 1.25, -.35, .80))
    L = np.array([*(ld * math.sqrt(1 - tw * tw)), tw])
    if L[1] < .25:
        L[1] = .25
    L /= np.linalg.norm(L)
    mx = lambda a, b, t: [x + (y - x) * t for x, y in zip(a, b)]
    sunc, shc = _hex(g.get("c", "#ffe9c4")), _hex(g.get("shade", "#7f86d6"))
    lit, amb = [1.13 * x for x in mx([1, 1, 1], sunc, .55)], [.66 * x for x in mx([1, 1, 1], shc, .50)]
    return L, lit, amb


def shadow(V, T, L, n):
    """the picture the sun sees: whatever lies behind it there is in the shade"""
    a = np.cross([0, 1.0, .01], L)
    a /= np.linalg.norm(a)
    b = np.cross(L, a)
    q = np.stack([V @ a, V @ b], 1)
    lo, hi = q.min(0) - .02, q.max(0) + .02
    s = (n - 1) / (hi - lo).max()
    SM = np.full((n, n), 1e9)
    _raster((q - lo) * s, -(V @ L), T, n, n, SM, np.zeros((n, n), np.int32), np.zeros((n, n)), np.zeros((n, n)))
    return SM, np.array([lo[0], lo[1], 0, s, *a, *b])


def _order(za, ppm):
    """far hairs first; small in the picture: fewer, and always the same ones, so the coat never flickers"""
    o = np.argsort(-za)
    if ppm < 260:
        rank = np.empty(len(za), np.int64)
        rank[np.random.default_rng(1).permutation(len(za))] = np.arange(len(za))
        o = o[rank[o] < len(za) * max(.25, ppm / 260)]
    return o


def finish(out, I, Z, W, H, k, thin, cov=None):
    import cv2
    # ---- a slim ink line, as on the people: round her, and where one part stands before another
    cov = (I >= 0).astype(np.uint8) if cov is None else cov
    lw = max(1.0, .0125 * k * thin)
    Zf = np.where(I >= 0, Z, 1e3).astype(np.float32)
    r = max(1, int(round(lw * .36)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    step = Zf - cv2.erode(Zf, ker)                                # how far this spot lies behind its neighbour
    cr = np.clip((step - .055 * 1.0) / .05, 0, 1) * (I >= 0)
    ink = np.array([.115, .075, .10])
    out += (ink - out) * (cr * .82)[..., None]
    dist = cv2.distanceTransform(1 - cov, cv2.DIST_L2, 5)
    edge = np.clip(lw + .5 - dist, 0, 1) * (1 - cov)
    al = cov + edge
    rgb = np.where(cov[..., None] > 0, out, ink)
    al = al.astype(np.float32)
    a_ = cv2.resize(al, (W, H), interpolation=cv2.INTER_AREA)
    o = cv2.resize((rgb * al[..., None]).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) / np.maximum(a_, 1e-4)[..., None]
    return np.dstack([np.clip(o * 255, 0, 255), np.clip(a_ * 255, 0, 255)]).round().astype(np.uint8)


def paint(shape, win, ppm, ss=2):
    d, st = shape["beast"]
    calf = d["kind"] == "calf"
    pl, B, V, T, N, R, ao, m, S, z, E = _view(d, st)
    q0 = model(calf)
    W, H = max(1, int(round((win[2] - win[0]) * ppm))), max(1, int(round((win[3] - win[1]) * ppm)))
    ss = 1 if ppm * ss > 1300 else 3 if ppm < 120 else 2
    w, h, k = W * ss, H * ss, ppm * ss
    P = np.stack([(S[:, 0] - win[0]) * k, (win[3] - S[:, 1]) * k], 1)
    Z, I, U, Vv = np.full((h, w), 1e9), np.full((h, w), -1, np.int32), np.zeros((h, w)), np.zeros((h, w))
    T = T.astype(np.int64)
    _raster(P, z, T, w, h, Z, I, U, Vv)
    L, lit, amb = sun(st)
    SM, sm = shadow(V, T, L, 640 if ppm > 200 else 300) if ppm > 60 else (np.full((1, 1), 1e9), np.zeros(10))
    c, wh = _hex(d.get("body_c", "#b04f2c")), _hex(d.get("white_c", "#fff6e8"))
    mx = lambda a, b, t: [x + (y - x) * t for x, y in zip(a, b)]
    dark = sum(c) < .75
    curl = mx(c, [.23, .10, .08], .38) if not dark else mx(c, [.45, .36, .36], .25)
    if calf:
        curl = [x * .88 for x in c]
    pal = np.array([c, [x * .90 for x in wh], _hex(d.get("patch_c", "#a86a3c")), [.74, .55, .49] if not dark else [.70, .52, .50], [.235, .19, .19], _hex(d.get("strap_c", "#3f6f8f")), _hex(d.get("bell_c", "#d9a53a")), curl, lit, amb])
    mood = st.get("mood") or (.6, 0, 1, 0, 0)
    lid = float(mood[0]) * (1 - float(st.get("blink", 0)))
    yh = math.radians(st.get("yaw_h", 0))
    see = .42 * (1 - abs(math.sin(yh)))                           # both eyes come round to us when the face does
    inked = d.get("look", "fur") == "ink"
    par = np.array([float(d.get("seed", 1) % 97), float(calf), {"star": 1.0, "patch": 2.0}.get(d.get("mark"), 0.0), lid, float(mood[1]), float(mood[2]), float(mood[3]), float(st.get("gx", 0)), float(st.get("gy", 0)), pl.hs, .72 if calf else 1.0, float(inked), 0, see * .6])
    out = np.zeros((h, w, 3))
    _shade(I, U, Vv, T, V, N, R, ao, m.astype(np.int64), E, SM, sm, L, pal, par, np.array([math.cos(PITCH0), math.sin(PITCH0)]), pl.J, _gaze(pl, B, st), out)
    cov = (I >= 0).astype(np.uint8)
    if not inked:
        n = len(q0["hr"])
        A, Bt, za = P[-2 * n:-n], P[-n:], z[-2 * n:-n]
        order = _order(za, ppm)
        _comb(A, Bt, za, order, m.astype(np.int64), Z, I, out, cov, max(1.0, .0044 * k), int(d.get("seed", 1)))
    return finish(out, I, Z, W, H, k, (.80 if calf else 1.0) * (1.55 if inked else .42), cov)
