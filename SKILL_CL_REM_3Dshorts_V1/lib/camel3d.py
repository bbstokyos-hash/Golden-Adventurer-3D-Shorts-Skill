"""A solid camel, made with the tools of cow3d.py: x forwards, y up, z to its left, feet on y = 0. It stands, chews, blinks and sways."""
import hashlib
import math
import os

import numpy as np
from numba import njit

import cow3d as C3
from cow3d import _ball, _cone, _ell, _min, _net, _spl, _ss, _st, _n3, _tube

MARK = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8] + C3.MARK
HD = np.array([1.03, 1.99, 0.0])                                  # where the skull sits on the neck
NB = np.array([.50, 1.16, 0.0])                                   # where the neck leaves the chest
TILT = math.radians(-14)


def _head(q):
    c, s = math.cos(TILT), math.sin(TILT)
    q = np.asarray(q, float)
    return HD + np.stack([q[..., 0] * c - q[..., 1] * s, q[..., 0] * s + q[..., 1] * c, q[..., 2]], -1)


def _sdf(P, body_only=False):
    P = np.asarray(P, float)
    M = np.stack([P[:, 0], P[:, 1], np.abs(P[:, 2])], 1)
    K = .09
    d = _ell(P, np.array([.10, 1.18, 0]), (.50, .300, .235))
    d = _min(d, _ell(P, np.array([-.28, 1.22, 0]), (.36, .235, .205)), K * 1.4)      # tucked up behind, as a camel is
    d = _min(d, _ell(P, np.array([.36, 1.13, 0]), (.22, .270, .185)), K)
    d = _min(d, _ell(P, np.array([-.03, 1.50, 0]), (.290, .285, .150)), .13)         # the hump
    d = _min(d, _ell(M, np.array([-.46, 1.17, .085]), (.165, .215, .110)), K)        # haunch
    d = _min(d, _ell(P, np.array([.40, .865, 0]), (.075, .050, .065)), .05)          # the pad under the chest
    if not body_only:
        for x0, kn, ft, r in ((.35, (.345, .60), (.335, .10), 1.0), (-.46, (-.505, .635), (-.445, .10), 1.06)):
            z = .150
            L = _cone(M, (x0, 1.06, z - .02), (kn[0], kn[1] + .05, z), .098 * r, .054)
            L = _min(L, _ell(M, np.array([kn[0], kn[1], z]), (.062, .072, .058)), .04)
            L = _min(L, _cone(M, (kn[0], kn[1] - .04, z), (ft[0], ft[1] + .06, z), .046, .037), .03)
            L = _min(L, _ell(M, np.array([ft[0] + .005, .135, z]), (.050, .050, .048)), .03)
            f = _ell(M, np.array([ft[0] + .040, .045, z]), (.102, .052, .080))       # broad soft foot with two toes
            f = np.maximum(f, -(np.abs(M[:, 2] - z) - .005) if False else f)
            f = np.maximum(f, -M[:, 1] + .001)
            L = _min(L, f, .03)
            d = _min(d, L, .07)
        q = _spl([(.42, 1.12, 0), (.66, 1.05, 0), (.87, 1.20, 0), (.955, 1.50, 0), (.985, 1.80, 0), (1.00, 1.97, 0)], 13)
        r = np.interp(np.linspace(0, 1, 13), [0, .3, .6, 1], [.185, .140, .108, .088])
        n = 1e9 + 0 * d
        for i in range(12):
            n = np.minimum(n, _cone(P, q[i], q[i + 1], r[i], r[i + 1], 1.18))
        d = _min(d, n, .10)
        c, s = math.cos(TILT), math.sin(TILT)
        u = M - HD
        H = np.stack([u[:, 0] * c + u[:, 1] * s, -u[:, 0] * s + u[:, 1] * c, u[:, 2]], 1)
        e = lambda a, b: _ell(H, np.array(a, float), b)
        h = e((.030, .010, 0), (.130, .100, .088))
        h = _min(h, _cone(H, (.10, -.010, 0), (.335, -.050, 0), .080, .054, 1.12), .06)
        h = _min(h, e((.375, -.062, 0), (.066, .056, .060)), .04)                     # upper lip, split
        h = _min(h, _cone(H, (.06, -.075, 0), (.335, -.118, 0), .058, .034, 1.1), .025)
        h = _min(h, e((.350, -.125, 0), (.050, .030, .042)), .02)
        h = _min(h, e((.115, .062, .070), (.055, .022, .026)), .03)
        h = np.maximum(h, -e((.128, .026, .086), (.040, .036, .022)))
        h = -_min(-h, e((.408, -.036, .030), (.026, .0075, .013)), .008)
        d = _min(d, h, .05)
    return d


def _build():
    V, T, N = _net(_sdf, np.array([-.74, -.02, -.36]), np.array([1.52, 2.20, .36]), .0115)
    ao = np.ones(len(V))
    for d, w in ((.03, .9), (.08, .55), (.17, .32)):
        ao -= w * np.clip(d - _sdf(V + N * d), 0, d) / d * .62
    # ---- the woven cloth over the hump
    a, x = np.meshgrid(np.linspace(-1, 1, 170), np.linspace(-.335, .30, 90), indexing="ij")
    th = a * math.radians(112)
    D = np.stack([0 * th, np.cos(th), np.sin(th)], -1).reshape(-1, 3)
    O = np.stack([x, 0 * x + 1.30, 0 * x], -1).reshape(-1, 3)
    t = np.full(len(O), .62)
    for _ in range(26):
        t -= np.clip(_sdf(O + D * t[:, None], True), -.05, .05) * .85
    t = t.reshape(a.shape)
    for _ in range(6):                                            # cloth hangs over hollows
        t = np.maximum(t, (np.roll(t, 2, 0) + np.roll(t, -2, 0)) / 2 * (np.abs(a) < .97) + t * (np.abs(a) >= .97))
    t += .016 + .006 * np.sin(x * 34) * np.abs(a) ** 2
    C = O + D * t.reshape(-1, 1)
    C = C.reshape(*a.shape, 3)
    n = np.cross(np.gradient(C, axis=0), np.gradient(C, axis=1))
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    if (n[85, 45] @ [0, 1, 0]) < 0:
        n = -n
    i, j = np.meshgrid(np.arange(169), np.arange(89), indexing="ij")
    k = lambda p, q: p * 90 + q
    Tc = np.vstack([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], -1).reshape(-1, 3), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], -1).reshape(-1, 3)])
    return dict(v=V, t=T, n=N, ao=np.clip(ao, .25, 1), cv=C.reshape(-1, 3), ct=Tc, cn=n.reshape(-1, 3), ca=a.ravel(), cx=x.ravel())


_M, _H = {}, {}


def model():
    if not _M:
        d = os.path.join(C3.HERE, "__pycache__", "solids")
        os.makedirs(d, exist_ok=True)
        f = f"{d}/camel_{MARK}.npz"
        if os.path.exists(f):
            _M.update(np.load(f))
        else:
            q = _build()
            np.savez(f"{d}/tmpc{os.getpid()}.npz", **q)
            try:
                os.replace(f"{d}/tmpc{os.getpid()}.npz", f)
            except OSError:
                pass
            _M.update(q)
    return _M


def _hairs(q, n=80000):
    """short woolly hairs on the skin: root, tip, normal and the skin point whose colour they share"""
    if not _H:
        r = np.random.default_rng(12)
        V, N, T = q["v"].astype(float), q["n"].astype(float), q["t"]
        a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
        head = lambda P: (P[:, 0] > .92) & (P[:, 1] > 1.75)
        w = a * (1 + 1.4 * head(V[T[:, 0]]))
        i = T[r.choice(len(T), n, p=w / w.sum())]
        b = r.dirichlet((1, 1, 1), n)
        P, M = np.einsum("nk,nkj->nj", b, V[i]), np.einsum("nk,nkj->nj", b, N[i])
        x, y, hd = P[:, 0], P[:, 1], head(P)
        neck, leg = _ss((x - .50) / .2) * (y > .95) * ~hd, _ss((.80 - y) / .15)
        D = np.array([-.75, -.62, 0]) + neck[:, None] * [.55, -.35, 0] + leg[:, None] * [.65, -.40, 0]
        D[hd] = [-math.cos(TILT), -math.sin(TILT), 0]
        wv = np.sin(x * 14 + y * 9) * .24 + np.sin(y * 19 + P[:, 2] * 15) * .18
        D = D + np.stack([0 * wv, wv, np.sign(P[:, 2]) * wv * .3], 1) + r.normal(0, .16, P.shape)
        D -= M * np.sum(D * M, 1)[:, None]
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
        wool = np.clip(_ss((y - 1.56) / .12) * (x < .6) + _ss((M[:, 0] * .35 - M[:, 1] * .75 + .1) / .4) * neck, 0, 1)
        L = (.026 - .013 * hd - .010 * leg + .026 * wool) * r.uniform(.65, 1.3, n)
        nose = np.sum((P - HD) * [math.cos(TILT), math.sin(TILT), 0], 1)
        ok = (y > .06) & ~(hd & (nose > .36))
        _H.update(r=(P - M * .001)[ok], t=(P + D * L[:, None] + M * L[:, None] * .22)[ok], n=M[ok])
    return _H


def _pose(d, st):
    """points, triangles, normals, colours (n x 3), hair 0..1, shade in the hollows"""
    q = model()
    t = st["t"]
    c, dk, pale = np.array(C3._hex("#a9845a")), np.array(C3._hex("#66482e")), np.array(C3._hex("#cdb189"))
    V, N = q["v"].astype(float).copy(), q["n"].astype(float).copy()
    n = lambda f, o=0.0: C3_noise(V * f + o)
    col = np.repeat(c[None], len(V), 0)
    mix = lambda col, b, k: col + (b - col) * np.clip(k, 0, 1)[:, None]
    y, x = V[:, 1], V[:, 0]
    under = _ss((1.02 - y) / .12) * _ss((y - .74) / .06) * (np.abs(x) < .6)
    col = mix(col, pale, .55 * under)
    rag = n(np.array([22, 9, 22.])) - .5
    col = mix(col, dk, .85 * _ss((y - 1.60 + rag * .16) / .10) * (x < .6))             # woolly hump
    nk = _ss((x - .48) / .24) * _ss((y - .90) / .20) * _ss((1.98 - y) / .14)
    front = _ss((N[:, 0] * .35 - N[:, 1] * .75 + .20 + rag * .8) / .4)
    col = mix(col, dk, .70 * front * nk)                                                # beard down the throat
    for kx, ky in ((.345, .60), (-.505, .635), (.40, .845)):                            # bare calluses
        col = mix(col, dk * 1.25, .75 * _ss(1.5 - np.hypot((x - kx - .03) / .055, (y - ky) / .060)))
    col = mix(col, dk * .8, .8 * _ss((.050 - y) / .02))
    H = V - HD
    cs, s = math.cos(TILT), math.sin(TILT)
    A, B, Cc = H[:, 0] * cs + H[:, 1] * s, -H[:, 0] * s + H[:, 1] * cs, np.abs(V[:, 2])
    on = (x > .92) & (y > 1.75)
    col = mix(col, pale, .55 * on * _ss((A - .20) / .10))
    col = mix(col, dk * .45, .95 * on * _ss(1.6 - np.sqrt(((A - .405) / .024) ** 2 + ((B + .036) / .0085) ** 2 + ((Cc - .032) / .015) ** 2)))
    col = mix(col, dk * .40, .90 * on * _ss((.013 - np.abs(B + .098 - .02 * _ss((A - .30) / .1))) / .012) * _ss((A - .17) / .03))
    col = mix(col, dk * .6, .75 * on * _ss((1.18 - np.hypot((A - .128) / .046, (B - .026) / .042)) / .2) * (Cc > .045))
    P = [(V, q["t"], N, col, np.where(y < .05, .2, 1.0), q["ao"])]
    # ---- cloth: red weave with bright bands and a fringe
    a, cx = q["ca"], q["cx"]
    red = np.array(C3._hex("#8f2622"))
    cc = np.repeat(red[None], len(a), 0)
    for k0, w, h in ((.60, .022, "#e6b53f"), (.66, .030, "#2f6f86"), (.725, .022, "#f2e8d2"), (.93, .018, "#e6b53f")):
        cc = mix(cc, np.array(C3._hex(h)), _ss((w - np.abs(np.abs(a) - k0)) / .006))
    zig = np.abs(((cx * 9) % 1) - .5) * .10
    cc = mix(cc, np.array(C3._hex("#e6b53f")), _ss((.012 - np.abs(np.abs(a) - .80 - zig + .02)) / .006))
    cc = mix(cc, np.array(C3._hex("#5d1717")), .8 * _ss((.012 - np.minimum(cx + .335, .30 - cx)) / .004))
    cc *= (.90 + .14 * (np.sin(cx * 420) * np.sin(a * 300) > 0))[:, None]
    P.append((q["cv"].astype(float), q["ct"], q["cn"].astype(float), cc, 0 * a, np.clip(1.05 - .25 * np.abs(a), 0, 1)))
    solid = lambda V, T, N, c, f=0.0, ao=1.0: P.append((V, T, N, np.repeat(np.asarray(c, float)[None], len(V), 0), np.full(len(V), f), np.broadcast_to(np.asarray(ao, float), len(V)).copy()))
    CV = q["cv"].reshape(170, 90, 3)
    for sd, row in ((0, CV[0]), (1, CV[-1])):
        for i in range(2, 90, 3):
            w = .008 * math.sin(t * 2 + i)
            V_, T_, N_, u = _tube(_spl([row[i], row[i] + [w, -.035, 0], row[i] + [w * 2, -.075, 0]], 5), .0062, 6)
            solid(V_, T_, N_, C3._hex("#e6b53f") if i % 2 else C3._hex("#8f2622"))
    # ---- eyes under heavy lids, ears, halter, tail
    bl = float(st.get("blink", 0))
    for sd in (1, -1):
        V_, T_, N_, R = _ball(_head(np.array([.126, .024, .066 * sd])), .034, 34, 24)
        e = R @ np.array([[cs, -s, 0], [s, cs, 0], [0, 0, 1.0]])
        e = np.stack([e[:, 0], e[:, 1], e[:, 2] * sd], 1)
        g = np.array([.42, .02, .90])
        di = np.arccos(np.clip(e @ g, -1, 1))
        ec = np.repeat(np.array([[.93, .90, .86]]), len(e), 0)
        ec = mix(ec, np.array([.16, .085, .055]), _ss((.80 - di) / .06))
        ec = mix(ec, np.array([.02, .015, .02]), _ss((.46 - di) / .06))
        ec = mix(ec, np.array([1.0, 1, 1]), _ss((.17 - np.arccos(np.clip(e @ (np.array([.22, .46, .86]) / 1.0), -1, 1))) / .06))
        top = .16 * (1 - bl) - .62 * bl
        ec = mix(ec, c * .80, _ss((e[:, 1] - top) / .03))
        ec = mix(ec, c * .85, _ss((-.60 - e[:, 1]) / .03))
        ec = mix(ec, dk * .3, _ss((.075 - np.abs(e[:, 1] - top)) / .03))
        P.append((V_, T_, N_, ec, 0 * di, 0 * di + 1))
        for k in range(7):                                        # the long lashes
            z0 = _head(np.array([.126 + .030 * math.sin((k - 3) * .30 + .4), .024 + .034 * top + .003, (.066 + .031 * math.cos((k - 3) * .30)) * sd]))
            V_, T_, N_, u = _tube(_spl([z0, z0 + [.006, -.003, .014 * sd], z0 + [.012, -.001, .024 * sd]], 5), .0024 * np.linspace(1, .3, 5), 5)
            solid(V_, T_, N_, dk * .3)
        fl = .25 * max(0, math.sin(t * 1.3 + sd)) ** 12
        q_ = _spl([(-.055, .080, .055 * sd), (-.085, .118 + .02 * fl, .078 * sd), (-.105, .150 + .04 * fl, .082 * sd)], 9)
        V_, T_, N_, u = _tube(_head(q_), .026 * np.array([.70, .95, 1.1, 1.12, 1.05, .92, .72, .46, .14]), 12)
        solid(V_, T_, N_, c * .92, .8, .7 + .3 * u)
    red2 = C3._hex("#8a2a26")
    for x0, y0, ry, rz, lean in ((.245, -.066, .083, .074, .10), (.035, -.022, .125, .098, -1.05)):      # nose band and head stall
        u = np.linspace(0, 2 * np.pi, 41)
        g = np.stack([x0 + lean * ry * np.cos(u), y0 + ry * np.cos(u), rz * np.sin(u)], 1)
        G_ = _head(g)
        c0 = _head(np.array([x0, y0, 0]))
        r_ = np.linalg.norm(G_ - c0, axis=1)
        w = (G_ - c0) / r_[:, None]
        for _ in range(14):
            r_ = r_ - np.clip(_sdf(c0 + w * r_[:, None]), -.03, .03) * .9
        V_, T_, N_, _u = _tube(c0 + w * (r_ + .003)[:, None], .0085, 8)
        solid(V_, T_, N_, red2)
    sw = math.sin(t * 2.1)
    V_, T_, N_, u = _tube(_spl([(-.60, 1.27, 0), (-.68, 1.16, .02 * sw), (-.69, .98, .05 * sw), (-.67, .84, .09 * sw)], 16), .026 * np.linspace(1, .5, 16), 10)
    solid(V_, T_, N_, c * .9, 1.0)
    rg = np.random.default_rng(2)
    for i in range(12):
        o = rg.normal(0, .012, 3)
        b = np.array([-.67, .85, .09 * sw])
        V_, T_, N_, u = _tube(_spl([b + o * .4, b + o + [0, -.07, .01 * sw], b + o * 1.6 + [.01, -.17, .03 * sw]], 6), .0095 * np.array([.8, 1.1, 1.1, .8, .5, .1]), 6)
        solid(V_, T_, N_, dk, .4)
    hr = _hairs(q)
    for X in (hr["r"], hr["t"]):                                  # loose points at the end; they move with the neck
        P.append((X, np.zeros((0, 3), int), hr["n"], np.zeros((len(X), 3)), np.zeros(len(X)), np.ones(len(X))))
    k = np.cumsum([0] + [len(p[0]) for p in P])
    V, N = np.vstack([p[0] for p in P]), np.vstack([p[2] for p in P])
    # ---- the neck sways a little, the jaw side goes round
    f = _ss((V[:, 0] - .55) / .50) * (V[:, 1] > .95)
    an = (.020 * math.sin(t * 1.1) + .010 * math.sin(t * 2.7) + .05 * float(st.get("pitch", 0))) * f
    r = V - NB
    V = NB + np.stack([r[:, 0] * np.cos(an) - r[:, 1] * np.sin(an), r[:, 0] * np.sin(an) + r[:, 1] * np.cos(an), r[:, 2] + .03 * math.sin(t * .9) * f], 1)
    N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
    return V, np.vstack([p[1] + j for p, j in zip(P, k)]), N, np.vstack([p[3] for p in P]), np.concatenate([p[4] for p in P]), np.concatenate([p[5] for p in P])


@njit(cache=True)
def _nv(P):
    o = np.zeros(len(P))
    for i in range(len(P)):
        o[i] = _n3(P[i, 0], P[i, 1], P[i, 2])
    return o


def C3_noise(P):
    return _nv(np.ascontiguousarray(P))


def _view(d, st):
    V, T, N, col, fur, ao = _pose(d, st)
    R0 = V.copy()
    a = math.radians(st.get("yaw_b", -90))
    sa, ca = math.sin(a), math.cos(a)
    turn = lambda q: np.stack([q[:, 0] * sa + q[:, 2] * ca, q[:, 1], q[:, 0] * ca - q[:, 2] * sa], 1)
    V, N = turn(V), turn(N)
    V[:, 2] -= st.get("fwd", 0.0)
    Hc, D = st.get("eye", (1.0, 60.0))
    tl = -math.radians(max(-20, min(26, math.degrees(math.atan2(Hc - 1, D)) * .55)))
    n, up = np.array([0, -math.sin(tl), math.cos(tl)]), np.array([0, math.cos(tl), math.sin(tl)])
    C = np.array([0, Hc, D])
    q = V - C
    X = C + q * (-(C @ n) / np.minimum(q @ n, -.15))[:, None]
    L = np.linalg.norm(q, axis=1)
    return V, T, N, col, fur, ao, R0, np.stack([X[:, 0], X @ up], 1), L, -q / L[:, None]


def picture(d, st):
    S = _view(d, st)[7]
    a, b = S.min(0) - .02, S.max(0) + .02
    return [dict(p=np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]), c="#000000", camel3d=(d, st))]


@njit(cache=True, fastmath=True)
def _shade(I, U, Vv, T, V, N, R, K, E, SM, sm, L, lit3, amb3, out):
    """K: colour (3), hair, ao per point"""
    h, w = I.shape
    H = SM.shape[0]
    a5, p, n, e, r = np.zeros(5), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for y in range(h):
        for x in range(w):
            k = I[y, x]
            if k < 0:
                continue
            a, b, c = T[k]
            u, v = U[y, x], Vv[y, x]
            o = 1 - u - v
            for i in range(5):
                a5[i] = K[a, i] * o + K[b, i] * u + K[c, i] * v
            for i in range(3):
                p[i], n[i] = V[a, i] * o + V[b, i] * u + V[c, i] * v, N[a, i] * o + N[b, i] * u + N[c, i] * v
                e[i], r[i] = E[a, i] * o + E[b, i] * u + E[c, i] * v, R[a, i] * o + R[b, i] * u + R[c, i] * v
            fur = a5[3]
            q = (_n3(r[0] * 48, r[1] * 90, r[2] * 80) - .5) * .5 + (_n3(r[0] * 20 + 3, r[1] * 30, r[2] * 30) - .5) * .7
            s = 1.0 if n[0] * e[0] + n[1] * e[1] + n[2] * e[2] >= 0 else -1.0
            for i in range(3):
                n[i] = n[i] * s + (.16 * q * fur if i < 2 else 0.0)
            g = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) + 1e-9
            nl = (n[0] * L[0] + n[1] * L[1] + n[2] * L[2]) / g
            fx = (p[0] * sm[4] + p[1] * sm[5] + p[2] * sm[6] - sm[0]) * sm[3]
            fy = (p[0] * sm[7] + p[1] * sm[8] + p[2] * sm[9] - sm[1]) * sm[3]
            dz = -(p[0] * L[0] + p[1] * L[1] + p[2] * L[2]) - (.024 + .026 * (1 - max(0.0, nl)))
            t, m = 0.0, 0
            for i in range(-2, 3):
                for j in range(-2, 3):
                    xx, yy = int(fx + j * 1.2), int(fy + i * 1.2)
                    if 0 <= xx < H and 0 <= yy < H:
                        m += 1
                        t += 1.0 if SM[yy, xx] > dz else 0.0
            lit = _st(-.10, .62, nl) * (t / m if m else 1.0)
            sky, occ = .5 + .5 * n[1] / g, .30 + .70 * a5[4]
            fre = 1 - max(0.0, (n[0] * e[0] + n[1] * e[1] + n[2] * e[2]) / g)
            for i in range(3):
                cc = a5[i] * (1 + .30 * q * fur)
                z = cc * (amb3[i] * (.80 + .34 * sky) * occ + (.10, .062, .03)[i] * (1 - sky) * occ + (lit3[i] - amb3[i] * .62) * lit * (.72 + .28 * occ))
                z += .10 * fur * fre * fre * (lit * .8 + .2 * sky) * lit3[i]
                out[y, x, i] = 0.0 if z < 0 else 1.0 if z > 1 else z


def paint(shape, win, ppm):
    d, st = shape["camel3d"]
    V, T, N, col, fur, ao, R, S, z, E = _view(d, st)
    W, H = max(1, int(round((win[2] - win[0]) * ppm))), max(1, int(round((win[3] - win[1]) * ppm)))
    ss = 2 if ppm < 650 else 1
    w, h, k = W * ss, H * ss, ppm * ss
    T = T.astype(np.int64)
    Z, I, U, Vv = np.full((h, w), 1e9), np.full((h, w), -1, np.int32), np.zeros((h, w)), np.zeros((h, w))
    C3._raster(np.stack([(S[:, 0] - win[0]) * k, (win[3] - S[:, 1]) * k], 1), z, T, w, h, Z, I, U, Vv)
    L, lit, amb = C3.sun(st)
    SM, sm = C3.shadow(V, T, L, 640)
    out = np.zeros((h, w, 3))
    _shade(I, U, Vv, T, V, N, R, np.column_stack([col, fur, ao]), E, SM, sm, L, np.array(lit), np.array(amb), out)
    cov = (I >= 0).astype(np.uint8)
    n = len(_H["r"])
    P = np.stack([(S[:, 0] - win[0]) * k, (win[3] - S[:, 1]) * k], 1)
    za = z[-2 * n:-n]
    kind = (np.arange(len(T)) >= len(model()["t"])).astype(np.int64)                    # 0 = skin that carries hair
    C3._comb(P[-2 * n:-n], P[-n:], za, C3._order(za, ppm), kind, Z, I, out, cov, max(1.0, .0036 * k), 5)
    return C3.finish(out, I, Z, W, H, k, .42, cov)
