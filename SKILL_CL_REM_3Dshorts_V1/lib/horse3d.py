"""Solid draught horses in harness: x forwards, y up, z to its left, feet on y = 0. Jointed legs with planted feet, combed coat, mane, tail, collar, bridle.
Cast: {"kind": "horse3", "coat": "bay" | "grey" | "chestnut"}.
Plan: path=[[t, x, z], ...] (seconds of the shot; may start before 0) or at=[x, y, z]; heading=degrees on the ground (0 = +x, 90 = +z) if it stands;
rear=[[t, 0..1], ...]  scare=[[t, 0..1], ...] (head up, ears back, white of the eye)  head=[[t, -1..1], ...] (+ down)  wind=0..1"""
import hashlib, math, os, sys
import numpy as np
from numba import njit
import cow3d as C3
import camel3d as K3
from cow3d import _ball, _cone, _ell, _min, _net, _spl, _ss, _st, _n3, _tube

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8]
A3 = lambda *q: np.array(q, float)
N0, N1, J = A3(.46, 1.24, 0), A3(.70, 1.52, 0), A3(.90, 1.80, 0)
PH = math.radians(-52)                                            # the head hangs from the poll
CP, SP = math.cos(PH), math.sin(PH)
FORE = [A3(.33, 1.02, .145), A3(.375, .54, .150), A3(.36, .165, .155)]
HIND = [A3(-.50, 1.16, .140), A3(-.735, .585, .155), A3(-.665, .165, .160)]
NBONE = 16                                                        # 0 trunk, 1 neck, 2 upper neck, 3 head, 4.. three bones a leg (fore left, fore right, hind left, hind right)
COATS = dict(bay=dict(c="#42261a", leg="#17110f", mane="#15100f", belly="#5c3826", blaze=1), grey=dict(c="#8f9099", leg="#4a4a52", mane="#d8d6d2", belly="#b0b0b6", blaze=0), chestnut=dict(c="#6d3518", leg="#d9cdbb", mane="#a8733c", belly="#8a4f2a", blaze=1))


def head(q):
    """head metres (forwards along the face, up, left) to rest space"""
    q = np.asarray(q, float)
    return J + np.stack([q[..., 0] * CP - q[..., 1] * SP, q[..., 0] * SP + q[..., 1] * CP, q[..., 2]], -1)


def tohead(P):
    q = P - J
    return np.stack([q[:, 0] * CP + q[:, 1] * SP, -q[:, 0] * SP + q[:, 1] * CP, q[:, 2]], 1)


def _sdf(P, want="all"):
    P = np.asarray(P, float)
    M = np.stack([P[:, 0], P[:, 1], np.abs(P[:, 2])], 1)
    e, em = (lambda c, r: _ell(P, A3(*c), r)), (lambda c, r: _ell(M, A3(*c), r))
    c, cm = (lambda a, b, ra, rb, f=1.0: _cone(P, A3(*a), A3(*b), ra, rb, f)), (lambda a, b, ra, rb, f=1.0: _cone(M, A3(*a), A3(*b), ra, rb, f))
    core = e((.06, 1.15, 0), (.52, .335, .270))
    core = _min(core, e((-.28, 1.18, 0), (.38, .285, .265)), .12)
    core = _min(core, em((-.52, 1.22, .070), (.290, .285, .205)), .11)               # round quarters
    core = _min(core, e((.36, 1.12, 0), (.25, .310, .215)), .10)
    core = _min(core, em((.345, 1.16, .110), (.165, .300, .125)), .08)               # shoulder
    core = _min(core, em((.525, 1.08, .075), (.090, .135, .085)), .07)               # breast muscles
    core = _min(core, c((.34, 1.475, 0), (.02, 1.430, 0), .060, .070), .09)          # withers, back
    core = _min(core, c((.02, 1.430, 0), (-.50, 1.465, 0), .070, .080), .09)
    core = _min(core, e((-.76, 1.33, 0), (.075, .080, .060)), .07)                   # dock
    lf = _min(cm((.36, 1.00, .135), (.372, .78, .150), .108, .070, 1.05), cm((.372, .80, .150), (.377, .55, .150), .068, .046), .05)
    lf = _min(lf, em((.386, .535, .150), (.052, .068, .050)), .025)                  # knee
    lf = _min(lf, cm((.374, .50, .150), (.362, .20, .155), .0365, .0330), .025)
    lf = _min(lf, em((.352, .178, .155), (.046, .044, .043)), .022)                  # fetlock
    lf = _min(lf, cm((.358, .165, .155), (.402, .085, .155), .036, .040), .018)
    lh = _min(cm((-.52, 1.16, .120), (-.480, .86, .155), .205, .120, 1.15), cm((-.500, .88, .155), (-.695, .63, .155), .112, .054), .08)
    lh = _min(lh, cm((-.760, .660, .155), (-.725, .54, .155), .030, .044), .035)     # point of the hock
    lh = _min(lh, em((-.715, .575, .155), (.056, .070, .046)), .03)
    lh = _min(lh, cm((-.712, .54, .155), (-.672, .20, .160), .0400, .0350), .025)
    lh = _min(lh, em((-.672, .178, .160), (.047, .045, .044)), .022)
    lh = _min(lh, cm((-.664, .165, .160), (-.618, .085, .160), .037, .041), .018)

    def hoof(x, z):
        f = np.clip((.100 - M[:, 1]) / .10, 0, 1)
        cx, r = x + .030 * f, .049 + .019 * f
        d = (np.sqrt(((M[:, 0] - cx) / 1.12) ** 2 + (M[:, 2] - z) ** 2) - r) * .9
        return np.maximum(np.maximum(d, M[:, 1] - .100), -M[:, 1] + .001)
    lf, lh = _min(lf, hoof(.405, .155), .012), _min(lh, hoof(-.615, .160), .012)
    nk = _cone(P, A3(.36, 1.20, 0), A3(.62, 1.42, 0), .270, .185, 1.62)
    nk = _min(nk, _cone(P, A3(.60, 1.42, 0), A3(.885, 1.76, 0), .185, .108, 1.55), .09)
    nk = _min(nk, _cone(P, A3(.36, 1.50, 0), A3(.80, 1.83, 0), .055, .050, 1.3), .10)          # crest
    H = tohead(M)
    he, hc = (lambda a, r: _ell(H, A3(*a), r)), (lambda a, b, ra, rb, f=1.0: _cone(H, A3(*a), A3(*b), ra, rb, f))
    hd = he((.055, .000, 0), (.125, .100, .092))
    hd = _min(hd, he((.140, -.075, .030), (.135, .105, .052)), .04)                  # round cheek
    hd = _min(hd, hc((.17, .008, 0), (.47, -.030, 0), .076, .052, 1.10), .05)
    hd = _min(hd, hc((.20, -.075, 0), (.47, -.085, 0), .050, .036, 1.0), .035)
    hd = _min(hd, he((.520, -.048, 0), (.066, .060, .061)), .035)                    # muzzle
    hd = _min(hd, he((.520, -.098, 0), (.048, .030, .042)), .018)
    hd = _min(hd, he((.150, .052, .062), (.052, .024, .030)), .025)                  # brow
    hd = np.maximum(hd, -he((.172, .024, .090), (.036, .033, .020)))
    hd = -_min(-hd, he((.552, -.022, .040), (.026, .015, .020)), .010)
    if want == "parts":
        return core, lf, lh, nk, hd
    if want == "core":
        return _min(core, nk, .11)
    if want == "head":
        return hd
    d = _min(core, nk, .12)
    d = _min(_min(d, lf, .06), lh, .07)
    d = _min(d, hd, .05)
    # ---- muscles under the skin: furrows (+) and swellings (-), (x, y) points seen from the side, half width, depth
    X, Y, Z = M.T
    side = _ss((Z - .035) / .06)
    trunk = _ss((Y - .78) / .10)

    def line(pts, w, k, gate=1.0):
        b = np.full(len(M), 9.0)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            t = np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
            b = np.minimum(b, np.hypot(X - x0 - t * (x1 - x0), Y - y0 - t * (y1 - y0)))
        return k * np.exp(-(b / w) ** 2) * side * gate

    def bulge(x, y, rx, ry, k, gate=1.0):
        return -k * np.exp(-((X - x) / rx) ** 2 - ((Y - y) / ry) ** 2) * side * gate
    g = line([(.17, 1.44), (.10, 1.24), (.13, 1.05), (.22, .96)], .034, .017) + bulge(.24, 1.12, .10, .12, .020) + bulge(.34, 1.33, .07, .12, .010)      # shoulder, elbow
    g += line([(.26, 1.38), (.36, 1.16)], .022, .009) + line([(.33, 1.00), (.37, .66)], .017, .008) + bulge(.40, .90, .04, .12, .008)                   # blade, forearm
    g += bulge(-.27, 1.30, .075, .085, -.024) + bulge(-.36, 1.385, .055, .045, .016) + bulge(-.33, .99, .075, .085, .016)                                # flank, point of the hip, stifle
    g += line([(-.60, 1.44), (-.71, 1.22), (-.70, 1.02), (-.60, .84)], .026, .017) + line([(-.44, 1.34), (-.47, 1.12), (-.40, .92)], .030, .011)          # thigh
    g += bulge(-.56, 1.22, .08, .15, .013) + line([(-.52, .90), (-.68, .68)], .018, .009)                                                              # gaskin
    g += .0017 * np.sin(X * 78 + Y * 16) * np.exp(-((X + .06) / .15) ** 2 - ((Y - 1.14) / .15) ** 2) * side                                             # ribs
    g += line([(.86, 1.60), (.72, 1.38), (.54, 1.20)], .024, .016) + line([(.42, 1.46), (.60, 1.56), (.80, 1.74)], .026, .010) + bulge(.62, 1.42, .09, .09, .010)  # neck
    g *= trunk + (1 - trunk) * .8
    g += line([(.352, .48), (.340, .22)], .008, .0055) + line([(-.728, .50), (-.690, .22)], .008, .0055)                                                # tendons
    fa = _ss((H[:, 0] - .02) / .05) * (X > .82) * _ss((np.abs(H[:, 2]) - .02) / .03)
    hl = lambda x, y, rx, ry, k: k * np.exp(-((H[:, 0] - x) / rx) ** 2 - ((H[:, 1] - y) / ry) ** 2) * fa
    g += hl(.30, .018, .075, .020, .007) + hl(.27, -.028, .090, .011, -.007) + hl(.255, -.085, .024, .055, .008) + hl(.095, .050, .024, .016, .008) + hl(.545, .006, .030, .014, -.006)   # face
    return d + g


def _weights(V):
    core, lf, lh, nk, hd = _sdf(V, "parts")
    W = np.zeros((len(V), NBONE))
    ax = J - N0
    L = np.linalg.norm(ax)
    s = (V - N0) @ ax / L / L
    up = _ss((V[:, 1] - 1.02) / .28)
    n0, n1 = _ss((s + .18) / .50) * up, _ss((s - .28) / .42) * up
    h = _ss((np.minimum(nk, core) - hd) / .07 + .40) * (V[:, 0] > .70)
    n0, n1 = np.maximum(n0, h), np.maximum(n1, h)
    left = _ss(V[:, 2] / .06 * .5 + .5)
    for k, (d, bn) in enumerate(((lf, FORE), (lh, HIND))):
        y = V[:, 1]
        top, end = (1.10, .82) if k == 0 else (1.34, .92)
        a = _ss((top - y) / (top - end)) * _ss((core - d) / .09 + (.62 if k == 0 else .80))
        if k == 0:
            a = a * _ss((V[:, 0] + .05) / .15)
        if k == 1:
            a = a * _ss((-.16 - V[:, 0]) / .20)
        w1, w2 = _ss((bn[1][1] - y) / .10 + .5), _ss((bn[2][1] - y) / .05 + .5)
        for sd in (0, 1):
            f, i = a * (left if sd == 0 else 1 - left), 4 + 3 * (2 * k + sd)
            W[:, i], W[:, i + 1], W[:, i + 2] = f * (1 - w1), f * w1 * (1 - w2), f * w2
    r = np.clip(1 - W.sum(1), 0, 1)
    W[:, 0], W[:, 1], W[:, 2], W[:, 3] = r * (1 - n0), r * n0 * (1 - n1), r * n1 * (1 - h), r * n1 * h
    return W / W.sum(1, keepdims=True)


def _band(c, u, v, r0, half, off, n=64, sdf="core"):
    """a strap round the body: ring in the plane (u, v) through c, pushed onto the skin. Returns V, T, N"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    D = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    ax = np.cross(u, v)
    R = []
    for s in (-1, -.5, .5, 1):
        o, t = c + ax * half * s, np.full(n, r0)
        for _ in range(24):
            t -= np.clip(_sdf(o + D * t[:, None], sdf), -.05, .05) * .85
        t = np.maximum(t, (np.roll(t, 1) + np.roll(t, -1)) / 2)
        R.append(o + D * (t + (off if abs(s) < .9 else off * .3))[:, None])
    V = np.stack(R, 1)
    N = np.repeat(D[:, None], 4, 1) + np.array([-.8, 0, 0, .8])[None, :, None] * ax
    i, j = np.meshgrid(np.arange(n), np.arange(3), indexing="ij")
    k = lambda p, q: (p % n) * 4 + q
    T = np.vstack([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], -1).reshape(-1, 3), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], -1).reshape(-1, 3)])
    return V.reshape(-1, 3), T, N.reshape(-1, 3)


def _build():
    V, T, N = _net(_sdf, A3(-.92, -.02, -.36), A3(1.40, 2.02, .36), .0115)
    ao = np.ones(len(V))
    for d, w in ((.03, .9), (.08, .55), (.17, .32)):
        ao -= w * np.clip(d - _sdf(V + N * d), 0, d) / d * .62
    P = [(V, T, N, np.clip(ao, .25, 1), _weights(V), 0)]
    one = lambda n, b: np.eye(NBONE)[np.full(n, b)]
    add = lambda v, t, n, m, w=None, a=1.0: P.append((v, t, n, np.full(len(v), a), _weights(v) if w is None else w, m))
    x, y, z = np.eye(3)
    # ---- harness: girth and saddle pad, breeching round the quarters, padded collar with pale hames
    v, t, n = _band(A3(.10, 1.15, 0), y, z, .42, .035, .010)
    add(v, t, n, 1, one(len(v), 0))
    q = np.array([(.20, 1.03, .25), (-.10, 1.03, .29), (-.45, 1.03, .275), (-.74, 1.06, .17), (-.83, 1.06, 0), (-.74, 1.06, -.17), (-.45, 1.03, -.275), (-.10, 1.03, -.29), (.20, 1.03, -.25)])
    q = _spl(q, 60)
    for _ in range(12):
        d = _sdf(q)
        g = q - A3(-.2, 1.03, 0)
        g[:, 1] = 0
        q = q - g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9) * np.clip(d - .016, -.04, .04)[:, None]
    v, t, n, u = _tube(q, .017, 8)
    add(v, t, n, 1, one(len(v), 0))
    for sd in (1, -1):                                            # hip strap that carries it
        s = _spl([(-.50, 1.55, 0), (-.50, 1.40, .20 * sd), (-.52, 1.20, .29 * sd), (-.54, 1.04, .27 * sd)], 24)
        for _ in range(12):
            d = _sdf(s)
            g = s - A3(-.5, 1.15, 0)
            g[:, 0] = 0
            s = s - g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9) * np.clip(d - .013, -.04, .04)[:, None]
        v, t, n, u = _tube(s, .013, 8)
        add(v, t, n, 1, one(len(v), 0))
    ax = (N1 - N0) / np.linalg.norm(N1 - N0)
    ax = ax * .80 + A3(.60, 0, 0) * .55
    ax /= np.linalg.norm(ax)
    up = A3(-ax[1], ax[0], 0)
    c0, a = A3(.50, 1.26, 0), np.linspace(0, 2 * np.pi, 72, endpoint=False)
    D = np.cos(a)[:, None] * up + np.sin(a)[:, None] * z
    r = np.full(72, .45)
    for _ in range(26):
        r -= np.clip(_sdf(c0 + D * r[:, None], "core"), -.05, .05) * .85
    r = (np.roll(r, 1) + r + np.roll(r, -1)) / 3
    for off, rad, m, sh in ((.030, .052, 2, 0), (.062, .017, 3, .035)):
        q = c0 + D * (r + off)[:, None] + ax * sh
        q = np.vstack([q, q[:1]])
        v, t, n, u = _tube(q, rad, 14)
        w = np.zeros((len(v), NBONE))
        w[:, 0], w[:, 1] = .62, .38
        add(v, t, n, m, w)
    # ---- bridle: nose band, cheek pieces, brow band, blinkers, bit rings
    def ring(x0, ry, rz, y0, rad, lean=0.0):
        a = np.linspace(0, 2 * np.pi, 41)
        g = head(np.stack([x0 + lean * np.cos(a), y0 + ry * np.cos(a), rz * np.sin(a)], 1))
        c = head(A3(x0, y0, 0))
        l = np.linalg.norm(g - c, axis=1)
        w = (g - c) / l[:, None]
        for _ in range(16):
            l = l - np.clip(_sdf(c + w * l[:, None], "head"), -.03, .03) * .9
        v, t, n, u = _tube(c + w * (l + .004)[:, None], rad, 8)
        add(v, t, n, 1, one(len(v), 3))
    ring(.375, .10, .08, -.045, .011)
    ring(.105, .10, .10, .000, .010, .04)
    for sd in (1, -1):
        q = _spl([(.02, .075, .070 * sd), (.12, -.005, .108 * sd), (.28, -.045, .088 * sd), (.455, -.070, .062 * sd)], 12)
        v, t, n, u = _tube(head(q), .0095, 8)
        add(v, t, n, 1, one(len(v), 3))
        g, h = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9), indexing="ij")
        g, h = g * np.sqrt(1 - h * h * .4), h * np.sqrt(1 - g * g * .4)
        c = head(np.stack([.103 + .040 * g, .026 + .050 * h, (.112 + .030 * g) * sd], -1).reshape(-1, 3))
        i, j = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        k = lambda p, q_: p * 9 + q_
        t = np.vstack([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], -1).reshape(-1, 3), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], -1).reshape(-1, 3)])
        add(c, t, np.repeat(A3(0, 0, sd)[None], len(c), 0), 1, one(len(c), 3))
        a = np.linspace(0, 2 * np.pi, 17)
        v, t, n, u = _tube(head(np.stack([.470 + .026 * np.cos(a), -.074 + .026 * np.sin(a), 0 * a + .066 * sd], 1)), .0055, 6)
        add(v, t, n, 3, one(len(v), 3))
    # ---- where the mane grows: along the crest
    s = np.linspace(.02, 1.04, 58)
    A = N0 + (J - N0) * s[:, None]
    nrm = A3(-(J - N0)[1], (J - N0)[0], 0) / np.linalg.norm(J - N0)
    r = np.full(len(s), .42)
    for _ in range(30):
        r -= np.clip(_sdf(A + nrm * r[:, None]), -.05, .05) * .85
    M = A + nrm * r[:, None]
    k = np.cumsum([0] + [len(p[0]) for p in P])
    hr = _hairs(V, T, N)
    return dict(v=np.vstack([p[0] for p in P]), t=np.vstack([p[1] + j for p, j in zip(P, k)]), n=np.vstack([p[2] for p in P]), ao=np.concatenate([p[3] for p in P]), w=np.vstack([p[4] for p in P]),
                m=np.concatenate([np.full(len(p[0]), p[5]) for p in P]), nskin=np.array(len(T)), mr=M, mw=_weights(M), **hr)


def _hairs(V, T, N, n=170000):
    r = np.random.default_rng(12)
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    hdf = lambda P: _ss((tohead(P)[:, 0] + .06) / .08) * (P[:, 0] > .80)
    w = a * (1 + 1.3 * hdf(V[T[:, 0]]))
    i = T[r.choice(len(T), n, p=w / w.sum())]
    b = r.dirichlet((1, 1, 1), n)
    P, M = np.einsum("nk,nkj->nj", b, V[i]), np.einsum("nk,nkj->nj", b, N[i])
    y, hd = P[:, 1], hdf(P)
    leg, feather = _ss((.78 - y) / .15), _ss((.30 - y) / .08) * (y > .09)
    D = A3(-.82, -.50, 0) + leg[:, None] * A3(.70, -.45, 0)
    D = D * (1 - hd[:, None]) + hd[:, None] * A3(CP, SP, 0)
    wv = np.sin(P[:, 0] * 11 + y * 8) * .16
    D = D + np.stack([0 * wv, wv, 0 * wv], 1) + r.normal(0, .06, P.shape)
    D -= M * np.sum(D * M, 1)[:, None] * (1 - .7 * feather[:, None])
    D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    L = (.0125 - .005 * hd - .003 * leg + .050 * feather) * r.uniform(.65, 1.3, n)      # feathered heels
    H = tohead(P)
    ok = (y > .085) & ~((hd > .5) & ((H[:, 0] > .50) | (np.hypot((H[:, 0] - .172) / .045, (H[:, 1] - .024) / .042) < 1) & (np.abs(H[:, 2]) > .05)))
    return dict(hr=(P - M * .001)[ok], ht=(P + D * L[:, None] + M * L[:, None] * .12)[ok], hn=M[ok], hw=_weights(P[ok]))


_M = {}


def model():
    if not _M:
        d = os.path.join(HERE, "__pycache__", "solids")
        os.makedirs(d, exist_ok=True)
        import inspect
        tag = hashlib.md5("".join(inspect.getsource(f) for f in (_sdf, _weights, _band, _build, _hairs)).encode()).hexdigest()[:8]
        f = f"{d}/horse_{tag}.npz"
        if not os.path.exists(f):
            np.savez(f"{d}/tmp{os.getpid()}.npz", **_build())
            try:
                os.replace(f"{d}/tmp{os.getpid()}.npz", f)
            except OSError:
                pass
        _M.update(np.load(f))
    return _M


def _rz(a, p=None):
    """turn in the side plane, nose up for +"""
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    if p is not None:
        M[:3, 3] = np.asarray(p) - M[:3, :3] @ np.asarray(p)
    return M


def _ry(a, p):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, -s, s, c
    M[:3, 3] = np.asarray(p) - M[:3, :3] @ np.asarray(p)
    return M


def _limb(b, A, tgt, bend, hoof):
    """b: rest hip, knee, fetlock; A: hip now; tgt: fetlock now; hoof: its turn"""
    l1, l2 = np.hypot(*(b[1] - b[0])[:2]), np.hypot(*(b[2] - b[1])[:2])
    v = (tgt - A)[:2]
    D = float(np.hypot(*v))
    s = max(1.0, D / ((l1 + l2) * .9985))
    L1, L2, D = l1 * s, l2 * s, max(D, abs(l1 - l2) * s + .01)
    a = math.acos(np.clip((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D), -1, 1))
    th = math.atan2(v[1], v[0]) + a * bend
    K = A[:2] + L1 * A3(math.cos(th), math.sin(th))

    def bone(p0, p1, q0, q1):
        u, w = (p1 - p0)[:2], q1 - q0
        an, k = math.atan2(w[1], w[0]) - math.atan2(u[1], u[0]), np.hypot(*w) / np.hypot(*u)
        c, s_, e = math.cos(an), math.sin(an), u / np.hypot(*u)
        R = np.array([[c, -s_], [s_, c]]) @ (np.eye(2) + (k - 1) * np.outer(e, e))
        M = np.eye(4)
        M[:2, :2], M[:2, 3] = R, q0 - R @ p0[:2]
        return M
    M1, M2 = bone(b[0], b[1], A[:2], K), bone(b[1], b[2], K, tgt[:2])
    F = np.eye(4)
    F[:3, 3] = tgt - b[2]
    return M1, M2, F @ _rz(hoof, b[2])


def _bones(st):
    B = np.repeat(np.eye(4)[None], NBONE, 0)
    rear = float(st.get("rear", 0))
    B[0] = _rz(float(st.get("tip", 0)) + .72 * rear, A3(-.50, 1.10, 0))
    B[0][1, 3] += float(st.get("bob", 0)) - .10 * rear
    hd, yw, sc = float(st.get("head", 0)), float(st.get("turn", 0)), float(st.get("scare", 0))
    p0 = -.55 * hd + .16 * sc - .20 * rear + float(st.get("nod", 0))
    B[1] = B[0] @ _ry(.30 * yw, N0) @ _rz(p0, N0)
    B[2] = B[1] @ _ry(.35 * yw, N1) @ _rz(-.30 * hd + .10 * sc, N1)
    B[3] = B[2] @ _ry(.35 * yw, J) @ _rz(.45 * hd + .34 * sc - .10 * rear - p0 * .5, J)
    for i, (dx, up, hoof) in enumerate(st.get("legs") or [(0, 0, 0)] * 4):
        sg = 1 if i % 2 == 0 else -1
        b = [p * [1, 1, sg] for p in (FORE if i < 2 else HIND)]
        A = (B[0] @ np.r_[b[0], 1])[:3]
        tg = b[2] + [dx + (.05, -.04, .05, -.05)[i], up, 0]
        if i < 2 and rear > 0:                                    # fore legs folded and pawing in the air
            pw = math.sin(st["t"] * 11 + i * 2.4)
            air = A + [.30 + .12 * pw, -.42 + .16 * pw, 0]
            tg = tg + (air - tg) * min(1, rear * 1.6)
            hoof = hoof - 1.0 * rear
        B[4 + 3 * i], B[5 + 3 * i], B[6 + 3 * i] = _limb(b, A, tg, 1 if i < 2 else -1, hoof)
    return B


def _hex(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def _paintjob(d):
    """colours of the solid parts"""
    q = model()
    key = d.get("coat", "bay")
    if ("col", key) in _M:
        return _M["col", key]
    K = COATS[key]
    c, lg, bl = _hex(K["c"]), _hex(K["leg"]), _hex(K["belly"])
    V, m = q["v"], q["m"]
    col = np.repeat(c[None], len(V), 0)
    mix = lambda col, b, k: col + (b - col) * np.clip(k, 0, 1)[:, None]
    n = lambda f, o=0.0: K3.C3_noise(V * f + o)
    x, y, z = V.T
    col *= (1 + .16 * (n(3.4, 2) - .5) + .08 * (n(9.0, 5) - .5))[:, None]
    if key == "grey":                                             # dapples
        w = n(13.0, 3)
        col = mix(col, bl * 1.12, .75 * _ss((w - .52) / .10) * _ss((y - .85) / .2) * (x < .7))
    col = mix(col, bl, .6 * _ss((.98 - y) / .12) * _ss((y - .74) / .05))
    rag = n(np.array([20, 8, 20.])) - .5
    col = mix(col, lg, _ss(((.50 if K["blaze"] else .66) - y + rag * .16) / .10))
    H = tohead(V)
    on = (x > .84) & (y > 1.05)
    if K["blaze"]:
        col = mix(col, A3(.90, .86, .80), 1.0 * on * _ss((.026 + .012 * np.sin(H[:, 0] * 20) - np.abs(z)) / .006) * _ss((H[:, 1] + .01) / .02) * _ss((H[:, 0] - .07) / .02))
    col = mix(col, A3(.13, .10, .10), .85 * on * _ss((H[:, 0] - .455) / .08))          # dark muzzle
    col = mix(col, A3(.05, .03, .04), .95 * on * _ss(1.5 - np.sqrt(((H[:, 0] - .552) / .024) ** 2 + ((H[:, 1] + .020) / .015) ** 2 + ((np.abs(z) - .046) / .02) ** 2)))
    col = mix(col, A3(.06, .04, .04), .9 * on * _ss((.006 - np.abs(H[:, 1] + .082 - .015 * _ss((H[:, 0] - .44) / .1))) / .006) * _ss((H[:, 0] - .43) / .03))
    col = mix(col, A3(.05, .035, .035), .8 * on * _ss((1.25 - np.hypot((H[:, 0] - .172) / .042, (H[:, 1] - .024) / .038)) / .25) * (np.abs(z) > .05))
    col = mix(col, A3(.17, .14, .13), _ss((.098 - y) / .012))                          # hooves
    for k, h in ((1, "#2f1d15"), (2, "#4a2c1c"), (3, "#b08a4a")):
        col[m == k] = _hex(h) * (.88 + .24 * K3.C3_noise(V[m == k] * 60.0))[:, None]
    fur = np.where((m == 0) & (y > .098), 1.0, .0)
    gl = np.select([m == 1, m == 2, m == 3, y < .098], [.45, .30, .7, .20], 1.0)
    _M["col", key] = col, fur, gl
    return _M["col", key]


def _pose(d, st):
    q = model()
    B = _bones(st)
    t, wind = st["t"], float(st.get("wind", 0))
    K = COATS[d.get("coat", "bay")]
    col, fur, gl = _paintjob(d)
    M = np.einsum("nb,bij->nij", q["w"], B[:, :3, :], optimize=True)
    v0 = q["v"] + q["n"] * (q["w"][:, 0:1] * np.exp(-((q["v"][:, :1]) / .4) ** 2) * (1 + math.sin(t * (7 if wind > .3 else 2.2))) * .006) * (q["m"][:, None] == 0)
    V, N = np.einsum("nij,nj->ni", M[:, :, :3], v0) + M[:, :, 3], np.einsum("nij,nj->ni", M[:, :, :3], q["n"])
    P = [(V, q["t"], N, col, fur, q["ao"], gl)]
    solid = lambda V, T, N, c, f=0.0, ao=1.0, g=0.0: P.append((V, T, N, c if np.ndim(c) == 2 else np.repeat(np.asarray(c, float)[None], len(V), 0), np.full(len(V), f), np.broadcast_to(np.asarray(ao, float), len(V)).copy(), np.full(len(V), g)))
    on = lambda X, M=B[3]: np.asarray(X) @ M[:3, :3].T + M[:3, 3]
    # ---- eyes
    bl, sc = float(st.get("blink", 0)), float(st.get("scare", 0))
    for sd in (1, -1):
        V_, T_, N_, R = _ball(head(A3(.170, .024, .068 * sd)), .031, 30, 20)
        e = np.stack([R[:, 0] * CP + R[:, 1] * SP, -R[:, 0] * SP + R[:, 1] * CP, R[:, 2] * sd], 1)
        g = A3(.34 - .25 * sc, .02, .94)
        g /= np.linalg.norm(g)
        di = np.arccos(np.clip(e @ g, -1, 1))
        ec = np.repeat(A3(.93, .90, .86)[None], len(e), 0)
        mix = lambda a, b, k: a + (b - a) * np.clip(k, 0, 1)[:, None]
        ec = mix(ec, A3(.16, .075, .04), _ss(((1.34 - .20 * sc) - di) / .08))
        ec = mix(ec, A3(.05, .025, .02), _ss(((1.34 - .20 * sc) - di) / .08) * _ss((di - .95) / .2) * .8)
        ec = mix(ec, A3(.015, .012, .015), _ss((.72 - di) / .14))
        hl = A3(.10, .50, .86)
        ec = mix(ec, A3(1, 1, 1), _ss((.19 - np.arccos(np.clip(e @ hl, -1, 1))) / .06))
        top = (.40 + .14 * sc - .30 * np.abs(e[:, 0]) ** 2) * (1 - bl) - .6 * bl
        lid = _hex(K["c"]) * .6
        ec = mix(ec, lid, _ss((e[:, 1] - top) / .03))
        ec = mix(ec, lid, _ss((-.50 + .28 * np.abs(e[:, 0]) ** 2 - e[:, 1]) / .03))
        P.append((on(V_), T_, N_ @ B[3][:3, :3].T, ec, 0 * di, 0 * di + 1, 0 * di))
        # ---- ears: upright cups; back when frightened
        bk = .9 * sc + .35 * max(0, math.sin(t * 1.4 + sd * 1.3)) ** 9
        d0 = A3(-.050 - .060 * bk, .112 - .050 * bk, .030 * sd)
        q_ = np.array([(-.035, .080, .052 * sd), A3(-.035, .080, .052 * sd) + d0 * .5 + [.012, .008, .008 * sd], A3(-.035, .080, .052 * sd) + d0 * 1.15])
        V_, T_, N_, u = _tube(head(_spl(q_, 11)), .031 * np.array([.72, .92, 1.06, 1.14, 1.15, 1.10, .99, .84, .64, .40, .08]), 16)
        fr = _ss((N_ @ (A3(.55, .10, .83 * sd) / 1.0) - .45) / .25) * _ss((u - .12) / .15) * _ss((.95 - u) / .12)
        solid(on(V_), T_, N_ @ B[3][:3, :3].T, _hex(K["c"]) * .85 * (1 - .62 * fr[:, None]), .7, (.65 + .35 * u) * (1 - .35 * fr))
    # ---- mane: locks that fall to the left side of the crest (toward +z) and stream back in the wind
    mane, rg = _hex(K["mane"]), np.random.default_rng(7)
    Mr = np.einsum("nb,bij->nij", q["mw"], B[:, :3, :])
    root = np.einsum("nij,nj->ni", Mr[:, :, :3], q["mr"]) + Mr[:, :, 3]
    for i in range(len(root) * 6):
        a = root[i // 6]
        sd = 1 if i % 3 else -.55
        l = rg.uniform(.17, .28) * (1 if sd > 0 else .55)
        w = wind * (.75 + .25 * math.sin(t * 15 + (i // 6) * .55 + i % 6 * .2))
        j = rg.normal(0, .012, 3)
        o = a + j
        fall = A3(-.02, -.80, .42 * sd) * (1 - .72 * w) + A3(-.95, .30 + .22 * math.sin(t * 17 + (i // 6) * .4), .10 * sd) * w
        fall /= np.linalg.norm(fall)
        p = [o - [0, .012, 0], o + A3(-.010, .022, .034 * sd), o + fall * l * .5 + A3(0, .010, .036 * sd), o + fall * l + rg.normal(0, .028, 3)]
        V_, T_, N_, u = _tube(_spl(p, 9), .0066 * np.array([.8, 1.1, 1.15, 1.1, 1.0, .85, .65, .4, .08]), 6)
        solid(V_, T_, N_, np.repeat(mane[None] * rg.uniform(.75, 1.30), len(V_), 0) * (.75 + .35 * u)[:, None], .5, .70 + .30 * u, .25)
    for i in range(34):                                           # forelock
        z = rg.uniform(-.035, .035)
        p = [(-.030, .085, z), (.035, .108 + .02 * wind, z * 1.2), (.105, .082 + .03 * wind, z * 1.6), (rg.uniform(.13, .19), .072 + .04 * wind, z * 2)]
        V_, T_, N_, u = _tube(on(head(_spl(p, 8))), .0056 * np.array([1, 1.1, 1.1, 1, .85, .65, .4, .08]), 6)
        solid(V_, T_, N_, mane * rg.uniform(.8, 1.3), .5, .75 + .25 * u, .25)
    # ---- tail
    dock = (B[0] @ np.r_[-.800, 1.385, 0, 1])[:3]
    sw = .30 * math.sin(t * 1.9) * (1 - wind)
    for i in range(130):
        o = rg.normal(0, 1, 3) * [.021, .014, .028]
        l = rg.uniform(.78, 1.08)
        s1 = math.sin(t * 9 - 1.0 + o[2] * 20) * wind
        s2 = math.sin(t * 9 - 2.2 + o[2] * 26) * wind
        hang = np.array([(0, 0, 0), (-.085, -.05, .01 * sw), (-.115, -.42 * l, .18 * sw + o[2] * 1.5), (-.075, -.88 * l, .42 * sw + o[2] * 1.2)])
        fly = np.array([(0, 0, 0), (-.13, .07, 0), (-.46 * l, .05 + .07 * s1, o[2] * 2.5 + .05 * s1), (-.92 * l, -.16 + .13 * s2 + o[1] * 8, o[2] * 4.5 + .10 * s2)])
        p = dock + o * [1, 1, .8] + hang + (fly - hang) * wind
        V_, T_, N_, u = _tube(_spl(p, 13), .0080 * np.array([.9, 1.1, 1.15, 1.2, 1.2, 1.15, 1.1, 1.0, .9, .75, .55, .33, .07]), 6)
        solid(V_, T_, N_, np.repeat(mane[None] * rg.uniform(.72, 1.30), len(V_), 0), .5, .65 + .35 * u, .25)
    k_sk = len(q["t"])
    Mh = np.einsum("nb,bij->nij", q["hw"], B[:, :3, :], optimize=True)
    hn = np.einsum("nij,nj->ni", Mh[:, :, :3], q["hn"])
    for X in (q["hr"], q["ht"]):
        P.append((np.einsum("nij,nj->ni", Mh[:, :, :3], X) + Mh[:, :, 3], np.zeros((0, 3), int), hn, np.zeros((len(X), 3)), np.zeros(len(X)), np.ones(len(X)), np.zeros(len(X))))
    k = np.cumsum([0] + [len(p[0]) for p in P])
    N = np.vstack([p[2] for p in P])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    return np.vstack([p[0] for p in P]), np.vstack([p[1] + j for p, j in zip(P, k)]), N, np.vstack([p[3] for p in P]), *(np.concatenate([p[i] for p in P]) for i in (4, 5, 6))


def _view(d, st):
    V, T, N, col, fur, ao, gl = _pose(d, st)
    s = float(d.get("size", 1.0))
    R0, V = V.copy(), V * s
    a = math.radians(st.get("yaw_b", -90))
    sa, ca = math.sin(a), math.cos(a)
    turn = lambda q: np.stack([q[:, 0] * sa + q[:, 2] * ca, q[:, 1], q[:, 0] * ca - q[:, 2] * sa], 1)
    V, N = turn(V), turn(N)
    ps, fw = math.radians(st.get("plane", 0.0)), st.get("fwd", 0.0)
    V[:, 0] -= fw * math.sin(ps)
    V[:, 2] -= fw * math.cos(ps)
    Hc, D = st.get("eye", (1.0, 60.0))
    tl = -math.radians(max(-20, min(26, math.degrees(math.atan2(Hc - 1, D)) * .55)))
    e1, zz = A3(math.cos(ps), 0, -math.sin(ps)), A3(math.sin(ps), 0, math.cos(ps))
    n, up = zz * math.cos(tl) - [0, math.sin(tl), 0], zz * math.sin(tl) + [0, math.cos(tl), 0]
    C = A3(0, Hc, D)
    q = V - C
    X = C + q * (-(C @ n) / np.minimum(q @ n, -.15))[:, None]
    L = np.linalg.norm(q, axis=1)
    return V, T, N, col, fur, ao, gl, R0, np.stack([X @ e1, X @ up], 1), L, -q / L[:, None]


def picture(d, st):
    S = _view(d, st)[8]
    a, b = S.min(0) - .02, S.max(0) + .02
    return [dict(p=np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]), c="#000000", horse3d=(d, st))]


@njit(cache=True, fastmath=True)
def _shade(I, U, Vv, T, V, N, R, K, E, SM, sm, L, lit3, amb3, out):
    """K: colour (3), hair, ao, gloss per point"""
    h, w = I.shape
    H = SM.shape[0]
    a5, p, n, e, r = np.zeros(6), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for y in range(h):
        for x in range(w):
            k = I[y, x]
            if k < 0:
                continue
            a, b, c = T[k]
            u, v = U[y, x], Vv[y, x]
            o = 1 - u - v
            for i in range(6):
                a5[i] = K[a, i] * o + K[b, i] * u + K[c, i] * v
            for i in range(3):
                p[i], n[i] = V[a, i] * o + V[b, i] * u + V[c, i] * v, N[a, i] * o + N[b, i] * u + N[c, i] * v
                e[i], r[i] = E[a, i] * o + E[b, i] * u + E[c, i] * v, R[a, i] * o + R[b, i] * u + R[c, i] * v
            fur = a5[3]
            q = (_n3(r[0] * 60, r[1] * 110, r[2] * 95) - .5) * .5 + (_n3(r[0] * 16 + 3, r[1] * 24, r[2] * 24) - .5) * .5
            s = 1.0 if n[0] * e[0] + n[1] * e[1] + n[2] * e[2] >= 0 else -1.0
            for i in range(3):
                n[i] = n[i] * s + (.05 * q * fur if i < 2 else 0.0)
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
            sh = t / m if m else 1.0
            lit = _st(-.10, .62, nl) * sh
            sky, occ = .5 + .5 * n[1] / g, .30 + .70 * a5[4]
            fre = 1 - max(0.0, (n[0] * e[0] + n[1] * e[1] + n[2] * e[2]) / g)
            hx, hy, hz = L[0] + e[0], L[1] + e[1], L[2] + e[2]
            sp = max(0.0, (n[0] * hx + n[1] * hy + n[2] * hz) / g / (math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9))
            shine = a5[5] * ((.17 * sp ** 9 + .20 * sp ** 34) * (1 + .5 * q) if fur > .8 else .30 * sp ** 14 + .35 * sp ** 60) * sh
            for i in range(3):
                cc = a5[i] * (1 + .13 * q * fur)
                z = cc * (amb3[i] * (.80 + .34 * sky) * occ + (.10, .062, .03)[i] * (1 - sky) * occ + (lit3[i] - amb3[i] * .62) * lit * (.72 + .28 * occ))
                z += (.07 * fur * fre * fre * (lit * .8 + .2 * sky) + shine) * lit3[i]
                out[y, x, i] = 0.0 if z < 0 else 1.0 if z > 1 else z


def paint(shape, win, ppm):
    d, st = shape["horse3d"]
    V, T, N, col, fur, ao, gl, R, S, z, E = _view(d, st)
    W, H = max(1, int(round((win[2] - win[0]) * ppm))), max(1, int(round((win[3] - win[1]) * ppm)))
    ss = 2 if ppm < 650 else 1
    w, h, k = W * ss, H * ss, ppm * ss
    T = T.astype(np.int64)
    Z, I, U, Vv = np.full((h, w), 1e9), np.full((h, w), -1, np.int32), np.zeros((h, w)), np.zeros((h, w))
    P = np.stack([(S[:, 0] - win[0]) * k, (win[3] - S[:, 1]) * k], 1)
    C3._raster(P, z, T, w, h, Z, I, U, Vv)
    L, lit, amb = C3.sun(st)
    SM, sm = C3.shadow(V, T, L, 640)
    out = np.zeros((h, w, 3))
    _shade(I, U, Vv, T, V, N, R, np.column_stack([col, fur, ao, gl]), E, SM, sm, L, np.array(lit), np.array(amb), out)
    cov = (I >= 0).astype(np.uint8)
    q = model()
    n = len(q["hr"])
    za = z[-2 * n:-n]
    kind = (np.arange(len(T)) >= int(q["nskin"])).astype(np.int64)
    plain = out.copy()
    C3._comb(P[-2 * n:-n], P[-n:], za, C3._order(za, ppm), kind, Z, I, out, cov, max(1.0, .0021 * k), 5)
    ins = I >= 0                                                  # a short sleek coat: single hairs hardly show
    out[ins] = plain[ins] * .62 + out[ins] * .38
    return C3.finish(out, I, Z, W, H, k, .42, cov)


# ================================================================ movement
GAITS = dict(walk=(1.65, .62, (.0, .5, .75, .25), .07), trot=(2.5, .40, (0, .5, .5, 0), .13), canter=(2.7, .34, (.62, .32, .32, .0), .22), gallop=(3.9, .21, (.42, .55, .0, .13), .24))


def gait(dist, v):
    """legs and body of a horse that has gone `dist` metres and goes v m/s. Feet stand still on the ground while they carry"""
    g = "walk" if v < 2.2 else "trot" if v < 3.4 else "canter" if v < 6.5 else "gallop"
    S, duty, off, lift = GAITS[g]
    amp = _ss(v / .7)
    legs = []
    for i in range(4):
        p = (dist / S - off[i]) % 1.0
        r = S * duty / 2
        if p < duty:
            x, up, hoof = r - S * p, 0.0, 0.0
        else:
            f = (p - duty) / (1 - duty)
            x = -r + 2 * r * float(_ss(f)) + dict(gallop=.16, canter=.11).get(g, .05) * math.sin(2 * math.pi * f) * (-1)
            up = lift * math.sin(math.pi * f) ** .8 * (1.0 if i < 2 else .8)
            hoof = -1.15 * math.sin(math.pi * min(1, f * 1.35)) * (1 if g != "walk" else .6)
        legs.append((round(x * amp, 4), round(up * amp, 4), round(hoof * amp, 4)))
    ph = 2 * math.pi * dist / S
    if g == "canter":
        return legs, .060 * math.sin(ph + 1.4), .055 * math.sin(ph - .2), .11 * math.sin(ph + 1.9)
    if g == "gallop":
        return legs, .055 * math.sin(ph + 2.2), .075 * math.sin(ph + .6), .13 * math.sin(ph + 2.6)
    return legs, (.022 if g == "trot" else .010) * math.sin(2 * ph) * amp, .008 * math.sin(2 * ph) * amp, .05 * math.sin(2 * ph + 1) * amp


def curve(keys, t):
    if not keys:
        return 0.0
    if t <= keys[0][0]:
        return float(keys[0][1])
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t < b:
            return float(x + (y - x) * _ss((t - a) / (b - a)))
    return float(keys[-1][1])


def _along(path, t):
    """place on the path (smooth through the points)"""
    from scipy.interpolate import PchipInterpolator
    P = np.asarray(path, float)
    f = PchipInterpolator(P[:, 0], P[:, 1:])
    return f(min(max(t, P[0, 0]), P[-1, 0]))


def horse_state(s, t):
    import solids as BC
    sp, T0 = s.spec, t
    t = t - s.t0                                                  # keys count from the start of the shot
    path = sp.get("path")
    if path:
        ts = np.arange(path[0][0], t + 1e-6, 1 / 60)
        Q = np.array([_along(path, x) for x in ts]) if len(ts) > 1 else np.array([_along(path, t)] * 2)
        dist = float(np.hypot(*np.diff(Q, axis=0).T).sum())
        e = .05
        dv = _along(path, t + e) - _along(path, t - e)
        v = float(np.hypot(*dv)) / (2 * e)
        q = _along(path, t)
        w = A3(q[0], curve(sp["y"], t) if isinstance(sp.get("y"), list) else float(sp.get("y", 0)), q[1])
        h = sp.get("heading")
        if h is None or (v > .5 and not sp.get("keep")):
            k = np.asarray(path, float)
            d2 = dv if v > .2 else k[-1, 1:] - k[-2, 1:]
            h = math.degrees(math.atan2(d2[1], d2[0]))
    else:
        w, dist, v, h = np.asarray(s.p0, float).copy(), 0.0, 0.0, float(sp.get("heading", 180))
    dist += sp.get("phase", 0.0)
    legs, tip, bob, nod = gait(dist, v)
    rear, sc = curve(sp.get("rear"), t), curve(sp.get("scare"), t)
    st = dict(t=round(T0, 4), face=s.d.get("_f", {}), hands=[[.25, 0], [-.25, 0]], view="front", yaw=0.0, legs=legs, tip=tip, bob=bob, nod=nod + .015 * math.sin(t * 1.7 + s.seed), rear=rear, scare=sc,
              head=curve(sp.get("head"), t) - .25 * min(1, v / 8), turn=curve(sp.get("turn_head"), t), wind=max(float(sp.get("wind", 0)), min(1.0, v / 7.5)))
    st["blink"] = 1.0 if any(0 <= (T0 - b) * 30 < 4 for b in s.blinks) and sc < .3 else 0.0
    return BC.stand(s, T0, w, h, st)
