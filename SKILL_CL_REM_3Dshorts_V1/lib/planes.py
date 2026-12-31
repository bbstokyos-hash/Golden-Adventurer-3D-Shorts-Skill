"""Aircraft: fighter, biplane (or triplane), bomber, transport, light plane, jet fighter, airliner, glider.

Real size, nose to +x, standing on their wheels on y = 0. With `node` the whole machine hangs on the part `body`: its rotation is the ground attitude; for level flight a plan turns body to rot [0, 0, 0].
Every propeller is a part `prop` (or prop0..) that spins on x; beside it a part `disc` (disc0..) is a see-through blur whose scale is .001: when the engine runs, scale the disc to 1 and the prop to .001.
Points in the returned measures are in the standing attitude in front of the root node; the same points in the body's own space carry the ending _body.
Shapes are our own; markings are only plain bands, tips and letters.
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

import forge as F
import haulers as H
import tex as T
import wheels as W
from haulers import Rig, bx, nuts, pebble, rod, strut, studs, twin, xc, zc
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, trs, tube
from snowkit import loft, tex_dural

PI = math.pi


def tex_doped(base="#d8b04a", n=1024, seed=33, ribs=3, dirt=.3):
    """painted fabric over ribs: one rib tape with stitches every n / ribs, the cloth sagging a little between them"""
    y = np.arange(n)
    u = (y * ribs / n) % 1
    d = np.minimum(u, 1 - u)
    sh = 1 + .09 * np.cos(u * 2 * PI) - .05 * np.sin(u * 2 * PI) + .10 * np.exp(-(d / .035) ** 2) - .16 * np.exp(-((d - .045) / .008) ** 2)
    im = T.rgb(base) * (sh[:, None] * (.92 + .11 * T.noise(n, 5, seed, 4) + .02 * T.strokes(n, 700, 160, 6, 0, .1, seed + 1)))[..., None]
    k = np.clip(T.noise(n, 6, seed + 2, 5) * 2 - 1.15, 0, 1)[..., None] * dirt
    im = im * (1 - .35 * k) + T.rgb("#6b5840") * .35 * k
    im = T.done(im)
    import cv2
    for r in range(ribs):
        c = int(r * n / ribs)
        for x in range(8, n, 24):
            cv2.circle(im, (x, c), 2, T.hx(base, .6), -1, cv2.LINE_AA)
    return im


def mats(S):
    F.basics(S)
    if "pn_inside" in S.mats:
        return
    for n, c, r, m in (("inside", "#6f7f5c", .8, 0), ("black", "#26262b", .5, .05), ("dark", "#17151a", .95, 0), ("alu", "#c2c8ce", .32, .6), ("steel", "#8f979f", .35, .6), ("engine", "#4a4b52", .5, .35), ("exhaust", "#7a5648", .55, .4),
                       ("tyre", "#29282d", .9, 0), ("seat", "#6a4a34", .8, 0), ("cushion", "#3f5470", .95, 0), ("lining", "#d9d3c4", .9, 0), ("wire", "#9aa0a6", .35, .6), ("chrome", "#e6ebf0", .1, .9), ("dial", "#f4efe0", .6, 0)):
        S.mat("pn_" + n, c, rough=r, metal=m)
    S.mat("pn_glass", "#b9d8e6", rough=.04, metal=.1, alpha=.26)
    S.mat("pn_tint", "#33485a", rough=.05, metal=.4)
    S.mat("pn_blur", "#5b5a5e", rough=.6, alpha=.16)
    S.mat("pn_glow", "#ff8a2a", rough=.5, emit=1.6)
    S.mat("pn_flame", "#ffb45a", kind="glow", emit=1.5, alpha=.6)
    S.mat("pn_flame_in", "#cfe0ff", kind="glow", emit=1.8, alpha=.7)
    S.mat("pn_navred", "#ff3a2e", rough=.2, emit=.8)
    S.mat("pn_navgreen", "#2fe07a", rough=.2, emit=.8)
    S.mat("pn_navwhite", "#fff6e0", rough=.2, emit=1.0)
    S.mat("pn_wood", "#ffffff", T.get(S.texdir, "pn_wood", T.planks, "#9a5b2c", 1024, 6, 77, "#5a3014", False), .5, .3, bump=.12)


def metal(S, color, camo=None, worn=.3, rough=.5, metal_=.08, uv=2.6, k=3):
    """painted sheet with panel lines, rivets and an optional second colour in soft patches"""
    n = f"pn_skin_{color[1:]}_{(camo or 'x')[1:]}_{int(worn * 10)}_{k}"
    return F.surf(S, n, F.tex_skin, color, 1024, 91, True, worn, k, camo, uv=uv, rough=rough, metal=metal_, bump=.22)


def fabric(S, color, dirt=.3):
    return F.surf(S, f"pn_fabric_{color[1:]}_{int(dirt * 10)}", tex_doped, color, 1024, 33, 3, dirt, uv=1.0, rough=.72, bump=.35)


# ---------------------------------------------------------------- recorder with a body that can be pitched
class Air(Rig):
    def __init__(s):
        super().__init__()
        s.off["body"] = np.zeros(3)
        s.n["body"] = ((0, 0, 0), (0, 0, 0), None)

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        super().add(m, mat, at, rot, scale, None if part == "root" else part or "body", shadow)

    def line(s, paths, w=.01, mat="ha_gap", part=None):
        super().line(paths, w, mat, part or "body")

    def own(s, name, at, parent=None):
        return super().own(name, at, parent or "body")

    def stand(s, a, b, x0=0.0):
        """sets the machine down so that the contact points a and b (x, y in its own metres) touch the ground; a comes to stand at x0. Returns the pitch in degrees"""
        t = math.atan2(b[1] - a[1], b[0] - a[0])
        t = t - PI if abs(t) > PI / 2 else t
        t = -t if True else t
        c, q = math.cos(t), math.sin(t)
        p = (x0 - (a[0] * c - a[1] * q), -(a[0] * q + a[1] * c), 0.0)
        s.n["body"] = (p, (0, 0, math.degrees(t)), None)
        return math.degrees(t)

    def at(s, p):
        M = s.world("body")
        return tuple(round(float(v), 3) for v in M[:3, :3] @ np.asarray(p, float) + M[:3, 3])

    def measures(s, points, **k):
        M = dict(k)
        for n, p in points.items():
            many_ = isinstance(p, list)
            M[n] = [s.at(q) for q in p] if many_ else s.at(p)
            M[n + "_body"] = [tuple(round(float(v), 3) for v in q) for q in p] if many_ else tuple(round(float(v), 3) for v in p)
        s.meta = M
        return s


# ---------------------------------------------------------------- body
class Fus:
    """a body given by stations (x, half width, bottom, top, p[, middle height 0..1]); p = 2 round, 4 boxy"""

    def __init__(s, st, n=36):
        a = np.array([list(q) + [2.2] * (5 - len(q)) for q in st], float)
        a = a[np.argsort(a[:, 0])]
        s.x0, s.x1, s.n = a[0, 0], a[-1, 0], n
        s.f = [PchipInterpolator(a[:, 0], a[:, k]) for k in range(1, 5)]

    def pt(s, x, deg, off=0.0):
        """surface point(s) at x and the angle deg (0 = right side +z, 90 = top, 180 = left, 270 = bottom)"""
        x = np.clip(np.asarray(x, float), s.x0, s.x1)
        w, lo, hi, p = (f(x) for f in s.f)
        t = np.radians(np.asarray(deg, float))
        c, q = np.cos(t), np.sin(t)
        e = 2 / p
        z = (w + off) * np.sign(c) * np.abs(c) ** e
        y = (lo + hi) / 2 + ((hi - lo) / 2 + off) * np.sign(q) * np.abs(q) ** e
        return np.stack(np.broadcast_arrays(x, y, z), -1)

    def grid(s, xs, a0, a1, off=0.0, n=None):
        n = n or max(3, int(s.n * abs(a1 - a0) / 360) + 1)
        A = np.linspace(a0, a1, n)
        return np.array([s.pt(x, A, off) for x in xs])

    def xs(s, a, b, step=.14):
        return np.linspace(a, b, max(2, int(round((b - a) / step)) + 1))

    def mesh(s, a, b, a0=90, a1=450, off=0.0, step=.14, caps=False):
        G = s.grid(s.xs(a, b, step), a0, a1, off, s.n + 1 if a1 - a0 >= 360 else None)
        m = sheet(G)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, 0], axis=0), axis=1))]
        ref = G[len(G) // 2]
        U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]
        m.uv = np.stack([np.repeat(L[:, None] + a, G.shape[1], 1), np.repeat(U[None], G.shape[0], 0)], 2).reshape(-1, 2)
        m = m.outward((.5 * (a + b), float(s.f[1](.5 * (a + b)) + s.f[2](.5 * (a + b))) / 2, 0))
        if caps:
            for x in (a, b):
                r = s.pt(x, np.linspace(a0, a1, G.shape[1]))
                V = np.vstack([r.mean(0), r])
                k = np.arange(len(r) - 1)
                m = m + twin(Mesh(V, np.stack([k * 0, 1 + k, 2 + k], 1)))
        return m

    def patch(s, x0, x1, a0, a1, off=.006, step=.08, flip=False):
        """a piece of the skin lying just above it, its picture upright and readable from outside (words, bands, windows)"""
        X = np.linspace(x0, x1, max(2, int(abs(x1 - x0) / step) + 1))
        A = np.linspace(a0, a1, max(3, int(abs(a1 - a0) / 7) + 1))
        G = np.array([s.pt(x, A, off) for x in X])
        m = sheet(G)
        u = np.linspace(0, 1, len(X))
        m.uv = np.stack(np.meshgrid(u, np.linspace(0, 1, len(A)), indexing="ij"), 2).reshape(-1, 2)
        m = m.outward(((x0 + x1) / 2, float(s.f[1]((x0 + x1) / 2) + s.f[2]((x0 + x1) / 2)) / 2, 0))
        return m

    def ring(s, x, r=.012, off=.0, a0=0, a1=360, n=40):
        return tube(s.pt(x, np.linspace(a0, a1, n), off), r, 5, caps=False)

    def spar(s, a, b, deg, r=.012, off=0.0, n=16):
        return tube(s.pt(np.linspace(a, b, n), deg, off), r, 5, caps=False)


def two(R, m, part=None, top="TOP", low="UNDER", k=-.25):
    """a painted skin with a paler underside: triangles that look down get the second colour"""
    n = m.n[m.i].mean(1)[:, 1]
    for sel, mt in ((n >= k, top), (n < k, low)):
        if sel.any():
            u, inv = np.unique(m.i[sel], return_inverse=True)
            R.add(Mesh(m.v[u], inv.reshape(-1, 3), m.n[u], m.uv[u]), mt, part=part)


def foil(chord, th, a=0.0, b=1.0, camber=.25, n=26):
    """section between a and b of the chord, leading edge at 0 pointing back to -x: closed ring n x 2"""
    q = (1 - np.cos(np.linspace(0, PI, n // 2 + 1))) / 2
    s = a + (b - a) * (q if a == 0 else np.linspace(0, 1, n // 2 + 1))
    t = 1.48 * np.sqrt(s) * np.clip(1 - s, 0, 1) ** .9 * th * .85 + .004
    up, lo = np.c_[-chord * s, t * (1 + camber)], np.c_[-chord * s, -t * (1 - camber)]
    return np.vstack([up, lo[::-1]])


class Wing:
    """a lifting surface: chord(q), le(q), y(q), th(q) given at stations q = distance from the middle; mode 'z' (wing) or 'y' (fin)"""

    def __init__(s, st, tip=.5, camber=.25, wash=0.0, mode="z", tiplean=.35):
        a = np.array(st, float)                                   # (q, le x, y (or z), chord, thickness / chord)
        s.a, s.tip, s.c, s.wash, s.mode, s.lean = a, tip, camber, wash, mode, tiplean
        s.q0, s.q1 = a[0, 0], a[-1, 0]

    def at(s, q):
        le, y, c, t = (np.interp(q, s.a[:, 0], s.a[:, k]) for k in range(1, 5))
        u = max(0.0, (q - (s.q1 - s.tip)) / s.tip) if s.tip else 0.0
        if u > 0:
            k = math.sqrt(max(1 - u * u, .0025))
            le, c = le - c * (1 - k) * s.lean, c * k
            t *= .55 + .45 * k
        return le, y, c, t * c

    def Q(s, a, b, step=.30):
        q = np.linspace(a, b, max(2, int((b - a) / step) + 1))
        if b > s.q1 - s.tip and s.tip:
            q = np.unique(np.r_[q[q < s.q1 - s.tip], a if a > s.q1 - s.tip else s.q1 - s.tip, s.q1 - s.tip * (1 - np.sin(np.linspace(0, PI / 2, 8)))])
            q = q[(q >= a) & (q <= b)]
        return q

    def rings(s, Qs, a, b, side, n=26):
        out = []
        for q in Qs:
            le, y, c, t = s.at(q)
            f = foil(c, t, a, b, s.c, n)
            if s.wash:
                w = math.radians(-s.wash * (q - s.q0) / (s.q1 - s.q0))
                px = -.25 * c
                f = np.c_[px + (f[:, 0] - px) * math.cos(w) - f[:, 1] * math.sin(w), (f[:, 0] - px) * math.sin(w) + f[:, 1] * math.cos(w)]
            if s.mode == "z":
                out.append(np.c_[le + f[:, 0], y + f[:, 1], np.full(len(f), side * q)])
            else:
                out.append(np.c_[le + f[:, 0], np.full(len(f), q), y + f[:, 1]])
        return out

    def mesh(s, q0, q1, a=0.0, b=1.0, side=1, n=26):
        m = loft(s.rings(s.Q(q0, q1), a, b, side, n))
        return m.outward()

    def hinge(s, q, a, side=1):
        le, y, c, t = s.at(q)
        return np.array([le - a * c, y, side * q]) if s.mode == "z" else np.array([le - a * c, q, y])

    def put(s, R, side=1, cut=.75, ctl=(), top="TOP", low="UNDER", q0=None, ctlmat=None, gap=.012):
        """adds the surface; ctl = [(q from, q to, part name)] become hinged parts behind `cut` of the chord"""
        q0 = s.q0 if q0 is None else q0
        go = lambda m, part=None, t=top, l=low: two(R, m, part, t, l, -.02) if s.mode == "z" else R.add(m, t, part=part)
        if not ctl:
            go(s.mesh(q0, s.q1, 0, 1, side))
            return
        go(s.mesh(q0, s.q1, 0, cut, side))
        e = sorted({q0, s.q1, *[v for c in ctl for v in c[:2]]})
        for a, b in zip(e[:-1], e[1:]):
            nm = next((c[2] for c in ctl if c[0] <= a + 1e-6 and c[1] >= b - 1e-6), None)
            m = s.mesh(a + (gap if nm else 0), b - (gap if nm else 0), cut + (.012 if nm else 0), 1, side, 12)
            if nm:
                R.own(nm, tuple(s.hinge((a + b) / 2, cut + .012, side)))
                go(m, nm, ctlmat or top, ctlmat or low)
            else:
                go(m)


# ---------------------------------------------------------------- engines, propellers, wheels
def _blade(r0, r1, chord, th, p0=52, p1=17, n=15, shape="round"):
    """one propeller blade standing on +y, the shaft along x"""
    out = []
    for u in np.linspace(0, 1, n):
        y = r0 + (r1 - r0) * u
        k = np.interp(u, [0, .10, .35, .70, .92, .985, 1], [.34, .52, .95, 1, .74, .38, .08] if shape == "round" else [.45, .6, .95, 1.0, .9, .66, .30])
        t = np.interp(u, [0, .12, .4, 1], [1.0, .62, .26, .10]) * th
        c = chord * k
        f = foil(c, 1.0, 0, 1, .5, 14)
        f = np.c_[f[:, 0] + c * .40, f[:, 1] * t]
        a = math.radians(p0 + (p1 - p0) * u ** .6)
        out.append(np.c_[f[:, 1] * math.cos(a) + f[:, 0] * math.sin(a), np.full(len(f), y), -f[:, 0] * math.cos(a) + f[:, 1] * math.sin(a)])
    return loft(out).outward()


def propeller(R, name, disc, at, r, blades=3, chord=.24, spin=.0, spinner=None, mat="pn_black", tips="TIPS", wood=False, hub=.10):
    """blades, hub and spinner on a part that turns on x, and the blur disc beside it"""
    R.own(name, at)
    b = _blade(hub * .8, r, chord, chord * .30, shape="wood" if wood else "round")
    for k in range(blades):
        m = b.move(rot=(k * 360 / blades + spin, 0, 0))
        R.add(m, "pn_wood" if wood else mat, at, part=name)
        if tips and not wood:
            y0 = r * .91
            t = _tip(b, y0).move(rot=(k * 360 / blades + spin, 0, 0))
            R.add(Mesh(t.v + t.n * .003, t.i, t.n, t.uv), tips, at, part=name)
    if spinner:
        sr, sl = spinner
        q = np.linspace(0, 1, 13)
        R.add(W.xlathe([(.001, -.03), (sr * .97, -.03), (sr, .0)] + [(max(.001, sr * math.sqrt(max(0, 1 - (u ** 1.55)))), u * sl) for u in q[1:]], 30), "NOSE", at, part=name)
    else:
        R.add(W.xlathe([(.001, -.10), (hub, -.10), (hub * 1.05, .0), (hub, .10), (hub * .6, .14), (.001, .15)], 18), "pn_steel", at, part=name)
        R.add(nuts([(.105, math.cos(a) * hub * .72, math.sin(a) * hub * .72) for a in np.arange(6) * PI / 3], .018, (0, 0, -90)), "pn_chrome", at, part=name)
    R.own(disc, at)
    a = np.linspace(0, 2 * PI, 49)
    g = np.array([[(0, math.cos(v) * q, math.sin(v) * q) for v in a] for q in (r * .12, r * .6, r)])
    R.add(twin(sheet(g)), "pn_blur", at, part=disc, shadow=False)
    R.discs = getattr(R, "discs", []) + [disc]


def _tip(m, y0):
    return W.clip(m, lambda p: p[:, 1] - y0)[0]


def radial(R, x, y, z, r, n=9, part=None, exhaust=True):
    """star engine, front face at x: finned cylinders round a crankcase, push rods, wires, exhaust ring behind"""
    A = lambda m, mt: R.add(m, mt, (x, y, z), part=part)
    A(W.xlathe([(.001, .14), (r * .16, .13), (r * .22, .06), (r * .34, .0), (r * .40, -.10), (r * .40, -.32), (.001, -.33)][::-1], 26), "pn_engine")
    A(W.xlathe([(r * .10, .13), (r * .11, .22), (.001, .23)][::-1], 14), "pn_steel")
    p = [(r * .15, 0)]
    for k in range(9):
        h = r * (.0 + .055 * k)
        p += [(r * .185, h + r * .008), (r * .185, h + r * .024), (r * .145, h + r * .030), (r * .145, h + r * .050)]
    p += [(r * .16, r * .52), (r * .15, r * .58), (.001, r * .60)]
    cy = lathe(p, 14)
    for k in range(n):
        a = k * 360 / n
        q = math.radians(a)
        f = lambda m: m.move((-.16, 0, 0)).move(rot=(a, 0, 0))
        A(f(cy.move((0, r * .38, 0))), "pn_engine")
        for d in (-.06, .06):                                     # rocker boxes and push rods
            A(f(box(.05, r * .07, .06, .012, False).move((.05, r * .97, d * r * 1.6))), "pn_steel")
            A(f(rod((.12, r * .38, d * r * .9), (.09, r * .95, d * r * 1.5), .010, 6)), "pn_chrome")
        A(f(tube(W.crv([(-.02, r * .72, .10 * r), (-.14, r * .66, .16 * r), (-.24, r * .56, .10 * r)], 4), .030 * r / .6, 7)), "pn_exhaust")
    if exhaust:
        A(W.torus(r * .60, .045 * r / .6, 34, 8).move((-.40, 0, 0), (0, 90, 0)), "pn_exhaust")
    A(W.torus(r * .42, .012, 30, 5).move((.02, 0, 0), (0, 90, 0)), "pn_black")


def cowl(R, x, y, z, r, L, mat="TOP", part=None, lip="NOSE", flaps=True):
    """round engine cover, open in front; lip at x"""
    A = lambda m, mt: R.add(m, mt, (x, y, z), part=part)
    A(W.xlathe([(r * .74, .02), (r * .80, .055), (r * .88, .05), (r * .95, .0), (r * .985, -.08)][::-1], 40), lip)
    A(W.xlathe([(r * .985, -.08), (r, -.22), (r * 1.0, -L * .7), (r * .97, -L)][::-1], 40), mat)
    A(W.inside(W.xlathe([(r * .74, .02), (r * .93, -.06), (r * .95, -L * .7), (r * .93, -L)][::-1], 34)), "pn_dark")
    if flaps:
        for k in range(20):
            a = k * 18
            A(box(.16, .008, r * .27, .002, False).move((-L + .02, r * 1.005, 0), (0, 0, 8)).move(rot=(a, 0, 0)), mat)


def wheel(R, part, at, r, w, parent=None, hub="pn_alu", spokes=False):
    """aircraft wheel on a part turning on z"""
    R.own(part, at, parent)
    A = lambda m, mt: R.add(m, mt, at, part=part)
    if spokes:
        A(W.zlathe([(r * .80, -w * .5), (r * .90, -w * .55), (r * .98, -w * .30), (r, 0), (r * .98, w * .30), (r * .90, w * .55), (r * .80, w * .5)], 34), "pn_tyre")
        A(W.zlathe([(r * .80, -w * .45), (r * .82, 0), (r * .80, w * .45), (r * .76, w * .45), (r * .77, 0), (r * .76, -w * .45), (r * .80, -w * .45)], 34), "pn_steel")
        for k in range(20):
            a, b = 2 * PI * k / 20, 2 * PI * k / 20 + (.5 if k % 2 else -.5)
            s = 1 if k % 4 < 2 else -1
            A(rod((math.cos(b) * r * .10, math.sin(b) * r * .10, s * w * .7), (math.cos(a) * r * .77, math.sin(a) * r * .77, 0), .0055, 4), "pn_wire")
        A(zc(r * .09, w * 1.7, 14), "pn_steel")
        return
    A(W.zlathe([(r * .58, -w * .42), (r * .70, -w * .50), (r * .90, -w * .42), (r * .985, -w * .20), (r, 0), (r * .985, w * .20), (r * .90, w * .42), (r * .70, w * .50), (r * .58, w * .42)], 34), "pn_tyre")
    for s in (-1, 1):
        f = lambda m: m.move(rot=(0, 0 if s > 0 else 180, 0))
        A(f(W.zlathe([(r * .60, w * .36), (r * .58, w * .44), (r * .50, w * .36), (r * .30, w * .26), (r * .20, w * .34), (r * .17, w * .46), (.001, w * .47)], 26)), hub)
        A(f(nuts([(math.cos(a) * r * .24, math.sin(a) * r * .24, w * .33) for a in np.arange(6) * PI / 3], r * .035)), "pn_steel")
        A(f(many(xc(1, 1, 10).move(rot=(0, 90, 0)), [((math.cos(a) * r * .42, math.sin(a) * r * .42, w * .30), (0, 0, 0), (r * .055, r * .055, .012)) for a in np.arange(6) * PI / 3 + .5])), "pn_dark")


def cockpit(R, x, y, w=.40, part=None, stick=True, seat_=True, back=.62, panel=.50, dials=6, floor=-.30):
    """what a pilot sits in: seat pan and back with belts, stick or yoke, pedals, throttle, instrument panel; (x, y) = hip point"""
    A = R.add
    if seat_:
        A(bx(x - .22, x + .24, y - .16, y - .10, -.22, .22, .03), "pn_seat", part=part)
        A(pebble(.44, .09, .40, 5), "pn_cushion", (x, y - .08, 0), part=part)
        A(box(.06, back, .42, .03), "pn_seat", (x - .28, y - .10, 0), (0, 0, 12), part=part)
        A(pebble(.09, back * .82, .36, 5), "pn_cushion", (x - .30 + .04, y + back * .42, 0), (0, 0, 12), part=part)
        for s in (-1, 1):
            A(tube(W.crv([(x - .33, y + back * .84, s * .09), (x - .22, y + .26, s * .11), (x - .12, y + .02, s * .19)], 5), .013, 5), "ha_canvas", part=part)
    xp = x + panel + .30
    A(bx(xp - .02, xp + .02, y + .08, y + .50, -w * .92, w * .92, .012), "pn_black", part=part)
    q = np.linspace(-.72, .72, max(2, dials // 2)) * w
    for k, z in enumerate(q):
        for yy, rr in ((y + .38, .052), (y + .22, .042)):
            A(W.xlathe([(rr * 1.15, .0), (rr * 1.15, .016), (rr * .95, .018), (rr * .92, .006)], 16).move(rot=(0, 180, 0)), "pn_steel", (xp - .02, yy, z), part=part)
            A(W.xlathe([(rr * .94, .006), (.001, .006)], 16).move(rot=(0, 180, 0)), "pn_dial", (xp - .02, yy, z), part=part)
            A(box(.004, rr * .75, .008, 0), "pn_black", (xp - .028, yy, z), (40 + 70 * k, 0, 0), part=part)
    if stick:
        A(tube([(x + .36, y + floor, 0), (x + .34, y + .02, 0), (x + .30, y + .16, 0)], .014, 7), "pn_steel", part=part)
        A(W.torus(.05, .013, 16, 6).move((x + .30, y + .20, 0), (0, 80, 0)), "pn_black", part=part)
    for s in (-1, 1):
        A(box(.03, .13, .10, .01), "pn_steel", (x + panel + .10, y + floor + .02, s * .15), (0, 0, 25), part=part)
    A(bx(x - .05, x + .20, y + .02, y + .10, -w * .98, -w * .82, .012), "pn_black", part=part)
    for k in (0, 1):
        A(rod((x + .04 + k * .07, y + .10, -w * .9), (x + .08 + k * .07, y + .20, -w * .9), .009, 6), "pn_steel", part=part)
        A(sphere(.018, 8, 6), ("fg_red", "pn_black")[k], (x + .08 + k * .07, y + .21, -w * .9), part=part)


def canopy(st, n=17):
    """glass hood: stations (x, half width, base y, top y) -> (mesh, function (x, deg 0..180) -> point)"""
    a = np.array(sorted(st), float)
    f = [PchipInterpolator(a[:, 0], a[:, k]) for k in (1, 2, 3)]

    def pt(x, deg, off=0.0):
        w, b, t = (float(g(x)) for g in f)
        q = np.radians(np.asarray(deg, float))
        return np.stack(np.broadcast_arrays(x, b + (t - b + off) * np.abs(np.sin(q)) ** .8, (w + off) * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** .8), -1)

    def mesh(x0, x1, a0=0, a1=180, off=0.0):
        X = np.linspace(x0, x1, max(3, int(abs(x1 - x0) / .10)))
        return sheet(np.array([pt(x, np.linspace(a0, a1, n), off) for x in X])).outward(((x0 + x1) / 2, float(f[1]((x0 + x1) / 2)), 0))
    return mesh, pt


def navlights(R, w, q, off=.02):
    """red on the left tip, green on the right"""
    for s, mt in ((-1, "pn_navred"), (1, "pn_navgreen")):
        le, y, c, t = w.at(q)
        R.add(pebble(.12, .06, .09, 2.4), mt, (le - c * .10, y + .0, s * (q + off)))


def _leg(R, name, piv, foot, r, side=1, wheel_name=None, wr=.36, ww=.18, cover=True, fork=False, tw=False, mat="pn_alu"):
    """a sprung gear leg as a part: outer tube, bright piston, scissors, brake pipe, wheel; piv = top, foot = middle of the wheel"""
    R.own(name, piv)
    P = dict(part=name)
    a, b = np.asarray(piv, float), np.asarray(foot, float)
    d = b - a
    ax = a + d * 1.0
    zoff = 0 if (fork or tw) else -side * (ww * .5 + .05)
    top, bot = a, np.array([b[0], b[1], b[2] + zoff])
    mid = top + (bot - top) * .58
    R.add(rod(top, mid, r, 14), mat, **P)
    R.add(rod(mid, bot, r * .72, 12), "pn_chrome", **P)
    R.add(rod(mid - (mid - top) * .06, mid + (bot - mid) * .02, r * 1.18, 14), mat, **P)
    e = top + (bot - top) * .80 + np.array([.12, 0, 0])
    for p in (mid, bot):
        R.add(strut(p + [.02, 0, 0], e, .05, .018), mat, **P)
    R.add(tube(W.crv([top + [-.04, 0, 0], mid + [-.05, 0, 0], bot + [-.05, .08, 0]], 5), .008, 5), "ha_hose", **P)
    if fork:
        for s in (-1, 1):
            R.add(strut(bot + [0, wr * 1.16, 0], b + [0, 0, s * (ww * .5 + .035)], .035, .06), mat, **P)
            R.add(bx(b[0] - .035, b[0] + .035, b[1] + wr * 1.10, b[1] + wr * 1.20, min(0, s * (ww * .5 + .05)), max(0, s * (ww * .5 + .05)), .01), mat, **P)
        R.add(zc(.025, ww + .10, 10), "pn_steel", tuple(b), **P)
    else:
        R.add(zc(.035, abs(zoff) * 2 + (ww + .5 if tw else .06), 12), "pn_steel", tuple(b + [0, 0, zoff / 2]), **P)
    if wheel_name:
        if tw:
            for k, s in enumerate((-1, 1)):
                wheel(R, f"{wheel_name}{'ab'[k]}", tuple(b + [0, 0, s * (ww * .5 + .09)]), wr, ww, name)
        else:
            wheel(R, wheel_name, tuple(b), wr, ww, name)


# ---------------------------------------------------------------- 1. fighter
SCHEMES = dict(olive=("#6d7046", "#4d5434", "#b9c4c6"), sand=("#c2a06c", "#8a6b48", "#b4cad2"), grey=("#7d8790", "#57606a", "#c3cbd0"), silver=("#c9ced4", None, "#d5d9dd"), white=("#e9e6dd", None, "#dcdcd6"), red=("#a8302a", None, "#a8302a"), blue=("#2f5a8c", None, "#c9d2d8"), yellow=("#e2ab35", None, "#e2ab35"))


def _paint(S, scheme, worn, tips, nose):
    a, b, c = SCHEMES[scheme] if isinstance(scheme, str) else scheme
    bare = scheme == "silver"
    q = dict(rough=.28 if bare else .5, metal_=.45 if bare else .06)
    P = dict(TOP=metal(S, a, b, worn, **q), UNDER=metal(S, c, None, worn * .7, **q), TIPS=F.plain(S, "paint_" + tips[1:], tips, .5), NOSE=F.plain(S, "paint_" + nose[1:], nose, .35))
    return P


def _code(R, B, x, a, h, w, side, mat="CODE", off=.008):
    """letters on the side of a body round the angle a (degrees above the middle)"""
    if side > 0:
        m = B.patch(x - w / 2, x + w / 2, a - h, a + h, off)
    else:
        m = B.patch(x + w / 2, x - w / 2, 180 - a + h, 180 - a - h, off)
        m.uv = m.uv * [1, -1] + [0, 1]
        m = m.outward((x, float(B.f[1](x) + B.f[2](x)) / 2, 0))
    if side < 0:
        pass
    R.add(m, mat)


def _fighter(gear, code, band, cannon):
    R = Air()
    A = R.add
    B = Fus([(3.28, .37, -.40, .36, 2), (2.9, .43, -.50, .43, 2.2), (2.0, .49, -.66, .49, 2.5), (1.0, .52, -.76, .52, 2.5), (0, .52, -.76, .55, 2.4), (-1, .50, -.68, .60, 2.3), (-2.0, .43, -.50, .62, 2.1), (-3.4, .29, -.22, .52, 2), (-4.8, .15, .02, .40, 2), (-5.75, .04, .13, .30, 2)], 40)
    xa, xb, al = .12, -1.36, 42                                   # the opening for the pilot
    two(R, B.mesh(xa, B.x1), k=-.35)
    two(R, B.mesh(B.x0, xb), k=-.35)
    two(R, B.mesh(xb, xa, 90 + al, 450 - al), k=-.35)
    A(W.inside(B.mesh(xb, xa, 90 + al, 450 - al, -.02)), "pn_inside")
    for x in (xa, xb):
        r = B.pt(x, np.linspace(0, 360, 41))
        A(twin(Mesh(np.vstack([[x, -.05, 0], r]), [[0, 1 + k, 2 + k] for k in range(40)])), "pn_inside")
    for s in (1, -1):
        A(tube(B.pt(np.linspace(xb, xa, 12), 90 - s * al), .018, 6), "pn_black")
    A(bx(xb, xa, -.52, -.48, -.40, .40, .0), "pn_inside")
    cockpit(R, -.72, -.10, .38, panel=.42, floor=-.34)
    A(B.patch(xa, xa + 1.5, 62, 118, .003, .1), "ANTI")           # dull panel ahead of the windscreen
    # hood
    yb = lambda x: float(B.pt(x, 90 + al)[1])
    wb = lambda x: abs(float(B.pt(x, 90 + al)[2]))
    X = [.62, .30, .0, -.35, -.8, -1.3, -1.8, -2.35]
    mesh, pt = canopy([(x, wb(max(min(x, xa), xb)) * (1.02 if -1.5 < x < .2 else .78 if x > .2 else .66) * (1 if abs(x + 1) < 1.4 else .7), yb(max(min(x, xa), xb)) - (.02 if x < .2 else .0) + (.10 if x > .4 else .0) * 0, t) for x, t in zip(X, (.60, .86, 1.05, 1.12, 1.12, 1.04, .88, .66))])
    A(mesh(.0, .62), "pn_glass", shadow=False)
    for x in (.0, .02):
        A(tube(pt(x, np.linspace(0, 180, 21)), .017, 6), "FRAME")
    for d in (62, 118):
        A(tube(np.array([pt(x, d) for x in np.linspace(.02, .58, 8)]), .013, 6), "FRAME")
    A(tube(np.array([pt(.60, d) for d in np.linspace(5, 175, 15)]), .014, 6), "FRAME")
    R.own("canopy", (0, 0, 0))
    A(mesh(-2.33, -.03), "pn_glass", part="canopy", shadow=False)
    for x in (-.04, -.52, -1.05, -1.62):
        A(tube(pt(x, np.linspace(0, 180, 21)), .013, 6), "FRAME", part="canopy")
    for d in (4, 176):
        A(tube(np.array([pt(x, d) for x in np.linspace(-2.32, -.03, 18)]), .017, 6), "FRAME", part="canopy")
    A(bx(-1.32, -1.28, .10, .78, -.20, .20, .03), "pn_inside")    # head armour behind the pilot
    # wings
    w = Wing([(0, 1.12, -.58, 2.55, .155), (.7, 1.08, -.55, 2.5, .15), (5.5, .52, -.10, 1.22, .10)], .75, .28, 2.0)
    for s in (1, -1):
        w.put(R, s, .76, [(3.15, 4.95, "ail_r" if s > 0 else "ail_l"), (.75, 3.1, "flap_r" if s > 0 else "flap_l")])
        fl = [B.pt(x, 270 + s * 60 * 1.0) for x in (1.2,)]
        t = np.linspace(0, 1, 9)                                  # fillet between wing and body
        G = []
        for x in np.linspace(1.05, -1.42, 20):
            le, y, c, th = w.at(.62)
            u = np.clip((le - x) / c, 0, 1)
            h = 1.48 * math.sqrt(u) * (1 - u) ** .9 * th * .85 * 1.28
            p0 = np.array([x, y + h + .008, s * (.62 + .12 * u)])
            yb_ = y + h + .10 + .14 * u
            p1 = B.pt(x, 0 if False else 0)
            ang = np.degrees(math.asin(np.clip((yb_ - (float(B.f[1](x)) + float(B.f[2](x))) / 2) / ((float(B.f[2](x)) - float(B.f[1](x))) / 2), -1, 1)))
            p1 = B.pt(x, ang if s > 0 else 180 - ang, .004)
            c_ = np.array([x, p0[1] + .02, p1[2]])
            G.append([(1 - q) ** 2 * p0 + 2 * q * (1 - q) * c_ + q * q * p1 for q in t])
        m = sheet(np.array(G))
        A(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "TOP")
        for q in (1.95, 2.25) if not cannon else (2.1,):          # gun ports, a long barrel for the cannon
            le, y, c, th = w.at(q)
            A(xc(.045, .16, 14), "TOP", (le + .02, y + .005, s * q))
            A(xc(.026, .012, 12), "pn_dark", (le + .101, y + .005, s * q))
            if cannon:
                A(xc(.028, .62, 12), "pn_black", (le + .38, y + .005, s * q))
        q0, q1 = 3.45, 3.95
        for a, b in ((4.72, 5.0),):                               # coloured wing tips lie on top as thin skins
            pass
        le, y, c, th = w.at(1.62)
        A(W.shift(_disc_under(w, 1.62, s, .52, .40, c * .42), .004), "pn_dark")
        le, y, c, th = w.at(4.4)
        A(rod((le + .32, y - .06, s * 4.4), (le - .2, y - .05, s * 4.4), .010, 6), "pn_steel") if s < 0 else None
    navlights(R, w, 5.40)
    # tail
    tp = Wing([(0, -4.18, .30, 1.15, .10), (.2, -4.2, .30, 1.12, .10), (1.85, -4.52, .30, .70, .09)], .40, 0, mode="z")
    for s in (1, -1):
        tp.put(R, s, .60, [(.18, 1.83, "elev_r" if s > 0 else "elev_l")])
    fin = Wing([(.22, -4.02, 0, 1.45, .09), (1.62, -4.80, 0, .92, .08)], .42, 0, mode="y")
    fin.put(R, 1, .56, [(.34, 1.60, "rudder")], q0=.22)
    A(rod((-.95 - .9, .86, 0), (-.95 - .9, 1.5, 0), .009, 6), "pn_black")
    A(tube([(-1.85, 1.48, 0), (-4.85, 1.58, 0)], .0045, 4), "pn_wire")
    # engine: stubs, intake, belly radiator, propeller
    for s in (1, -1):
        for k in range(6):
            x = 2.78 - k * .245
            p = B.pt(x, 14 if s > 0 else 166)
            A(tube(W.crv([p + [.02, 0, -s * .03], p + [-.03, .0, s * .07], p + [-.17, .01, s * .10]], 4), [.040] * 9 if False else .040, 9, caps=False), "pn_exhaust")
            A(xc(.031, .004, 9), "pn_dark", tuple(p + [-.168, .01, s * .10]))
        A(B.patch(1.30, 2.95, 8 if s > 0 else 152, 28 if s > 0 else 172, .004, .1), "pn_exhaust") if False else None
        for x in (2.95, 2.15, 1.32):                              # cowling panel joints with fasteners
            A(B.ring(x, .0045, .002, -80 if s > 0 else 100, 80 if s > 0 else 260, 20), "ha_gap")
        A(studs([tuple(B.pt(x, a if s > 0 else 180 - a, .004)) for x in np.arange(1.40, 3.0, .11) for a in (38,)], .011), "pn_steel")
        A(B.spar(1.32, 2.95, 36 if s > 0 else 144, .0045, .002), "ha_gap")
    g = Fus([(-.05, .30, -1.02, -.66, 3), (-.4, .34, -1.06, -.6, 3), (-1.2, .33, -1.0, -.5, 2.8), (-2.2, .12, -.62, -.4, 2.4)], 26)
    two(R, g.mesh(g.x0, g.x1), k=-.9, low="UNDER", top="UNDER")
    A(holed_ring(g, -.05, .86), "UNDER")
    A(twin(Mesh(np.vstack([[-.10, -.84, 0], g.pt(-.10, np.linspace(0, 360, 27), -.03)]), [[0, 1 + k, 2 + k] for k in range(26)])), "pn_dark")
    propeller(R, "prop", "disc", (3.34, -.02, 0), 1.62, 4 if cannon else 3, .27, 20, (.375, .78))
    if band:
        A(B.patch(-3.15, -3.60, 0, 359.9, .006, .08), "BAND")
    if code:
        for s in (1, -1):
            _code(R, B, -2.55, 4, 34, .84, s)
    # gear
    ym, yt = -1.92, -.50
    if gear:
        for s, n in ((-1, "l"), (1, "r")):
            _leg(R, f"gear_{n}", (.62, -.42, s * 1.95), (.80, ym + .36, s * 1.95), .055, s, f"w{int(s > 0)}", .36, .19)
            P = dict(part=f"gear_{n}")
            A(box(.42, .95, .02, .008), "UNDER", (.66, -1.42, s * 2.02), (0, 0, 7), **P)
            A(rod((.66, -.98, s * 1.98), (.10, -.52, s * 1.70), .018, 7), "pn_steel", **P)
        _leg(R, "tailgear", (-4.55, .06, 0), (-4.72, yt + .15, 0), .030, 1, "w2", .15, .09, fork=True)
        pitch = R.stand((.80, ym), (-4.72, yt), .80)
    else:
        pitch = 0.0
    R.measures(dict(pilot=(-.72, -.10, 0), prop_at=(3.34, -.02, 0), exhaust=(2.2, .10, .55), step=(-1.2, -.2, -1.2)), wingspan=11.0, length=9.9, height=3.4, prop_r=1.62, wheel_r=.36, wheels=["w0", "w1"], pitch=round(pitch, 2), body=R.n["body"][0], canopy=dict(part="canopy", slide=(-.95, .02, 0)), gear=dict(gear_l=(86, 0, 0), gear_r=(-86, 0, 0), tailgear=(0, 0, 70)))
    return R


def holed_ring(B, x, k, n=30):
    """a flat rim across a body at x: from its outline in to k times its size"""
    a = np.linspace(0, 360, n + 1)
    o = B.pt(x, a)
    c = np.array([x, float(B.f[1](x) + B.f[2](x)) / 2, 0])
    return twin(sheet(np.stack([o, c + (o - c) * k])))


def _disc_under(w, q, s, a, b, dx):
    """an oval lying on the underside of a wing: a along x, b along z"""
    t = np.linspace(0, 2 * PI, 21)
    P = []
    for r in (0, .5, 1.0):
        row = []
        for v in t:
            z = q - .55 * 0 + math.sin(v) * b * r
            le, y, c, th = w.at(abs(z))
            x = le - dx + math.cos(v) * a * r
            u = np.clip((le - x) / c, .001, 1)
            h = -1.48 * math.sqrt(u) * (1 - u) ** .9 * th * .85 * (1 - w.c) - .004
            row.append((x, y + h - .002, s * z))
        P.append(row)
    m = sheet(np.array(P))
    return m if m.n[:, 1].mean() < 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _done(S, R, at, yaw, node, P):
    F.put(S, R, at, yaw, node, P)
    if node:
        for d in getattr(R, "discs", []):
            S.nodes[f"{node}_{d}"]["scale"] = [.001, .001, .001]
    return F.meta(R)


def _put(S, R, at, yaw, node, P):
    """like _done, but without `node` the blur discs are left out"""
    if not node:
        Q = Air()
        Q.__dict__.update(R.__dict__)
        Q.p = [p for p in R.p if p[2] not in getattr(R, "discs", [])]
        return _done(S, Q, at, yaw, None, P)
    return _done(S, R, at, yaw, node, P)


def letters(S, text, color="#e9e4d4", ratio=1.0):
    import trains
    return trains.word(S, text, color, ratio)


def fighter(S, at=(0, 0, 0), yaw=0, node=None, scheme="olive", code="7", band=None, nose="#c8a03a", tips="#e2b13c", cannon=False, gear=True, worn=.35):
    """single-engine fighter of the 1940s kind, span 11 m, length 9.9 m. scheme: olive, sand, grey, silver, blue, red, or (top, patches, underside) colours. band = colour of a ring round the tail; cannon=True: long barrels and four blades.
    Parts: body (rot z 0 = level flight), prop (spins on x) and disc, canopy slides pos x -.95, gear_l gear_r rot x 86 / -86 folded, w0 w1, tailgear, ail_l ail_r flap_l flap_r elev_l elev_r rot z -20..20, rudder rot y -25..25"""
    mats(S)
    R = F.keep(("fighter", gear, bool(code), bool(band), cannon), _fighter, gear, code, band, cannon)
    P = _paint(S, scheme, worn, tips, nose)
    P.update(ANTI=F.plain(S, "antiglare", "#3a3d36", .95), FRAME=P["TOP"], BAND=F.plain(S, "paint_" + (band or "#ffffff")[1:], band or "#ffffff", .5), CODE=letters(S, code) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 2. biplane, triplane
def _biplane(wings, code):
    R = Air()
    A = R.add
    B = Fus([(2.12, .42, -.44, .42, 2.0), (1.6, .43, -.50, .46, 2.6), (.8, .43, -.52, .50, 3.2), (-.2, .43, -.52, .52, 3.4), (-1.4, .42, -.48, .54, 3.4), (-2.4, .33, -.34, .50, 3.0), (-3.6, .17, -.12, .40, 2.8), (-4.45, .04, .04, .32, 2.4)], 40)
    al = 38
    holes = [(-.42, .38), (-1.62, -.82)]                          # rear and front cockpit ... (from, to)
    e = [B.x0, -1.62, -.82, -.42, .38, B.x1]
    for k in range(5):
        a, b = e[k], e[k + 1]
        op = k in (1, 3)
        m = B.mesh(a, b, *((90 + al, 450 - al) if op else (90, 450)))
        metal_ = k == 4
        if metal_:
            f, n = W.clip(m, lambda p: .92 - p[:, 0])
            A(f, "FAB")
            A(n, "NOSEP")
        else:
            A(m, "FAB")
        if op:
            A(W.inside(B.mesh(a, b, 90 + al, 450 - al, -.02)), "pn_inside")
            A(bx(a, b, -.44, -.41, -.36, .36, 0), "ha_deck")
            for x in (a, b):
                r = B.pt(x, np.linspace(0, 360, 41))
                A(twin(Mesh(np.vstack([[x, 0, 0], r]), [[0, 1 + j, 2 + j] for j in range(40)])), "pn_inside")
            rim = np.vstack([B.pt(np.linspace(a, b, 9), 90 - al), B.pt(b, np.linspace(90 - al, 90 + al, 9))[1:], B.pt(np.linspace(b, a, 9), 90 + al)[1:], B.pt(a, np.linspace(90 + al, 90 - al, 9))[1:]])
            A(tube(np.vstack([rim, rim[1:2]]), .034, 9, caps=False), "pn_seat")
            xw = b + .06                                          # little windscreen
            g = np.array([[(xw - .16 * v - .10 * abs(u) ** 2, float(B.pt(xw, 90)[1]) + .02 + .27 * v - .12 * abs(u) ** 2 * (1 - v * .4), u * .30) for u in np.linspace(-1, 1, 11)] for v in (0, .5, 1)])
            A(twin(sheet(g)), "pn_glass", shadow=False)
            A(tube(np.vstack([g[0, 0], g[2], g[0, -1]]), .010, 6), "pn_steel")
    for x in (-.55, -1.75):
        cockpit(R, x + .28 - (.0 if x > -1 else .0), -.06, .34, seat_=True, panel=.24, dials=4, back=.50, floor=-.32)
    for x in np.arange(-3.9, -1.7, .55):                          # stringers show through the cloth
        pass
    for d in (20, -20, 160, 200):
        A(B.spar(-4.2, .85, d, .009, .002, 26), "FAB")
    radial(R, 2.42, 0, 0, .64, 9 if wings == 2 else 7)
    A(W.xlathe([(.42, -.06), (.445, .0), (.40, .03), (.30, .02)][::-1], 34), "NOSEP", (2.12, -.01, 0))
    propeller(R, "prop", "disc", (2.70, 0, 0), 1.35, 2, .24, 12, None, wood=True, hub=.10)
    for s in (1, -1):
        A(tube(W.crv([(2.02, -.36, s * .30), (1.7, -.52, s * .44), (.9, -.60, s * .46), (.3, -.62, s * .47)], 6), .045, 9), "pn_exhaust")
    if wings == 2:
        P_ = [(1.42, .78, 4.5, 1.42, 1.0), (-.42, .32, 4.2, 1.36, 2.0)]      # y, leading edge, half span, chord, dihedral
    else:
        P_ = [(1.50, .92, 3.75, 1.12, 0), (.42, .50, 3.6, 1.08, 1.0), (-.50, .14, 3.4, 1.05, 1.5)]
    WG = []
    for k, (y, le, h, c, dh) in enumerate(P_):
        t = math.tan(math.radians(dh))
        w = Wing([(0, le, y, c, .10), (h, le - .06, y + h * t, c * .97, .095)], .55, .5, .8)
        WG.append(w)
        q0 = 0.0 if k == 0 else .36
        for s in (1, -1):
            m = w.put(R, s, .76, [(h * .52, h * .90, f"ail{k}_{'r' if s > 0 else 'l'}")] if k != 1 or wings == 2 else [], "FAB2", "FAB2", q0=q0)
            for q in np.arange(.55 if k else .3, h - .5, .36):    # raised ribs you can see from the ground
                le_, y_, c_, th = w.at(q)
                f = foil(c_, th, .02, .75, .5, 16)
                A(tube([(le_ + p[0], y_ + p[1] + .003 * np.sign(p[1]), s * q) for p in f[:9]], .007, 4, caps=False), "FAB2")
    if wings == 2:
        navlights(R, WG[0], 4.42)
    a, b = WG[0], WG[-1]
    mid = WG[1:-1]

    def pt(w, q, u, s, top):
        le, y, c, th = w.at(q)
        h = 1.48 * math.sqrt(u) * (1 - u) ** .9 * th * .85
        return np.array([le - u * c, y + (h * (1 + w.c) if top else -h * (1 - w.c)), s * q])

    def bar(p, q, w=.052, th=.022):
        d = np.asarray(q) - np.asarray(p)
        R.add(strut(p, q, th, w, .008), "pn_wood")
        for e in (p, q):
            R.add(box(.09, .02, .04, .005, False), "pn_steel", tuple(e))
    zs = [2.95] if wings == 2 else [2.65]
    chain_ = [a] + mid + [b]
    for s in (1, -1):
        for q in zs:
            for w0, w1 in zip(chain_[:-1], chain_[1:]):
                f0, r0 = pt(w0, q, .16, s, False), pt(w0, q, .66, s, False)
                f1, r1 = pt(w1, q, .16, s, True), pt(w1, q, .66, s, True)
                bar(f0, f1)
                bar(r0, r1)
                bar(f1 if w0 is a else f0, r0 if w0 is a else r1, .045, .02)
                g = .62
                for u in (.18, .64):                              # crossed bracing wires between body and struts
                    p0, p1 = pt(w0, q, u, s, False), pt(w1, .50, u, s, True)
                    p2, p3 = pt(w0, g, u, s, False), pt(w1, q, u, s, True)
                    A(tube([p0, p1], .0055, 4), "pn_wire")
                    A(tube([p2, p3], .0055, 4), "pn_wire")
        for x, u in ((.62, .15), (-.10, .62)):                    # struts from the body to the top wing
            p = pt(a, .46, u, s, False)
            bar(p, B.pt(p[0] + (.12 if u < .3 else -.02), 58 if s > 0 else 122), .05)
    A(pebble(.62, .10, .60, 4), "FAB2", (.35, P_[0][0] + .10, 0)) if wings == 2 else None
    tp = Wing([(0, -3.40, .30, 1.10, .05), (1.55, -3.62, .30, .82, .05)], .55, 0)
    for s in (1, -1):
        tp.put(R, s, .55, [(.08, 1.53, "elev_r" if s > 0 else "elev_l")], "FAB2", "FAB2")
        A(tube([(-3.75, .31, s * 1.05), (-3.85, 1.05, 0)], .0055, 4), "pn_wire")
        A(tube([(-3.75, .29, s * 1.05), (-3.7, -.05, s * .08)], .010, 5), "pn_steel")
    fin = Wing([(.28, -3.45, 0, 1.22, .05), (1.30, -3.72, 0, .98, .05)], .50, 0, mode="y")
    fin.put(R, 1, .42, [(.05 + .28, 1.28, "rudder")], "FAB", "FAB", ctlmat="FAB2")
    # undercarriage: V struts, spreader bar, wire wheels, tail skid
    yw, xw = -1.36, 1.05
    for s in (1, -1):
        for x in (1.55, .35):
            bar(B.pt(x, -58 if s > 0 else 238), (xw, yw + .02, s * .78), .05)
        A(rod((xw, yw + .02, s * .78), (xw + .25, -.52, 0 * s), .0055, 4), "pn_wire")
        A(tube([(xw, yw + .02, -s * .78), B.pt(1.5, -58 if s > 0 else 238)], .0055, 4), "pn_wire")
        A(many(W.torus(.05, .011, 12, 5), [((xw, yw + .01, s * (.74 + .02 * k)), (0, 0, 0), 1.0) for k in range(5)]), "ha_rope")
        wheel(R, f"w{int(s > 0)}", (xw, yw, s * .92), .37, .10, spokes=True)
    A(zc(.026, 1.96, 12), "pn_steel", (xw, yw, 0))
    A(pebble(.26, .05, 1.42, 6), "FAB2", (xw, yw + .04, 0))
    A(tube(W.crv([(-3.75, -.10, 0), (-3.95, -.30, 0), (-4.08, -.44, 0)], 4), .028, 8), "pn_wood")
    A(strut((-3.95, -.28, 0), (-3.95, .0, 0), .03, .03), "pn_steel")
    A(box(.18, .02, .07, .006, False), "pn_steel", (-4.10, -.45, 0), (0, 0, 20))
    if code:
        for s in (1, -1):
            _code(R, B, -2.32, 0, 36, .72, s, off=.012)
    pitch = R.stand((xw, yw - .37), (-4.10, -.46), xw)
    R.measures(dict(pilot=(-1.47, -.06, 0), passenger=(-.27, -.06, 0), prop_at=(2.70, 0, 0), step=(-1.2, -.5, -.9)), wingspan=2 * P_[0][2], length=7.0, height=3.2, prop_r=1.35, wheel_r=.37, wheels=["w0", "w1"], pitch=round(pitch, 2), body=R.n["body"][0])
    return R


def biplane(S, at=(0, 0, 0), yaw=0, node=None, color="#a8322a", wing="#e8dcb8", nose="#b9bec4", wings=2, code="3", code_color="#f2ead6"):
    """open two-seat plane of the 1920s kind with fabric wings, struts, wires and a bare star engine; span 9 m, length 7 m. wings=3: a triplane, span 7.5 m.
    Parts: body (rot z 0 = level), prop on x and disc, w0 w1 (r .37), ail0_l ... rot z, elev_l elev_r rot z, rudder rot y. Returns pilot (rear cockpit) and passenger"""
    mats(S)
    if wings not in (2, 3):
        raise ValueError("wings: 2 or 3")
    R = F.keep(("biplane", wings, bool(code)), _biplane, wings, code)
    P = dict(FAB=fabric(S, color), FAB2=fabric(S, wing), NOSEP=metal(S, nose, None, .2, .3, .5), NOSE=metal(S, nose, None, .2, .3, .5), TIPS="pn_black", CODE=letters(S, code, code_color) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- openings in a skin
def cut(m, outline, pick, ax=(0, 1)):
    """cuts an outline (in the two axes ax) out of a skin where pick(points) is true: (what stays, the piece cut away)"""
    g = W.Prof(outline)
    return W.clip(m, lambda p: np.where(pick(p), g(p[:, ax[0]], p[:, ax[1]]), 1.0))


def rims(m, r=.012, seg=6):
    """a bead along every open edge of a piece of skin (the frame of a window or door)"""
    key = np.round(m.v * 2e3).astype(int)
    _, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    e = np.vstack([inv[m.i[:, [0, 1]]], inv[m.i[:, [1, 2]]], inv[m.i[:, [2, 0]]]])
    e = e[e[:, 0] != e[:, 1]]
    k, c = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    b = k[c == 1]
    nx = {}
    for u, v in b:
        nx.setdefault(u, []).append(v)
        nx.setdefault(v, []).append(u)
    out, seen = [], set()
    for st in nx:
        if st in seen:
            continue
        path, cur, prev = [st], st, None
        while True:
            seen.add(cur)
            q = [w for w in nx[cur] if w != prev and w not in seen]
            if not q:
                break
            prev, cur = cur, q[0]
            path.append(cur)
        if len(path) > 2:
            P = m.v[ix[path]]
            d = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > .012]
            P = P[d]
            if len(P) > 2:
                out.append(tube(np.vstack([P, P[:2]]), r, seg, caps=False))
    return W.join(out) if out else None


def part_door(R, name, leaf, hinge, mat=("TOP", "UNDER"), lining="pn_lining", th=.05, k=-.35):
    """a cut-away piece of skin as a door with thickness, on a part"""
    R.own(name, hinge)
    two(R, leaf, name, *mat, k=k)
    inn, rim = H.skin(leaf, th)
    R.add(inn, lining, part=name)
    R.add(rim, mat[0], part=name)


def nacelle(R, k, x, y, z, r, L, blades, pr, chord=.30, n=9, spinner=None, start=10):
    """star engine in its cowling with propeller (prop<k>, disc<k>) and the tapering body behind it; x = front lip"""
    radial(R, x - .10, y, z, r * .86, n, exhaust=False)
    cowl(R, x, y, z, r, 1.15)
    B = Fus([(x - .95, r * .90, -r * .90, r * .90, 2), (x - 1.6, r * .95, -r * .95, r * .92, 2.1), (x - L * .6, r * .80, -r * .86, r * .62, 2.2), (x - L * .9, r * .36, -r * .5, r * .10, 2), (x - L, r * .05, -r * .26, -r * .12, 2)], 32)
    two(R, B.mesh(B.x0, B.x1).move((0, y, z)), k=-.5)
    s = 1 if z > 0 else -1
    R.add(tube(W.crv([(x - .95, y - r * .55, z + s * r * .78), (x - 1.4, y - r * .62, z + s * r * .98), (x - 2.0, y - r * .60, z + s * r * 1.0)], 5), .075, 10, caps=False), "pn_exhaust")
    R.add(xc(.066, .01, 10), "pn_dark", (x - 1.99, y - r * .60, z + s * r * 1.0))
    R.add(bx(x - 1.5, x - .7, y + r * .90, y + r * 1.12, z - .15, z + .15, .06), "TOP")
    R.add(bx(x - .705, x - .69, y + r * .93, y + r * 1.09, z - .12, z + .12, .02), "pn_dark")
    propeller(R, f"prop{k}", f"disc{k}", (x + .28, y, z), pr, blades, chord, start, spinner)
    return B


# ---------------------------------------------------------------- 3. bomber
def _bomber(engines, tail, gear, code, band, doors):
    R = Air()
    A = R.add
    kx, kr = (1.0, 1.0) if engines == 2 else (1.24, 1.14)
    st = [(6.78, .10, -.30, .00, 2), (6.52, .44, -.64, .36, 2), (5.8, .69, -.88, .66, 2.1), (4.6, .81, -.99, .86, 2.3), (3.2, .85, -1.03, 1.0, 2.4), (0, .87, -1.03, 1.02, 2.5), (-2.5, .81, -.93, 1.0, 2.4), (-5, .56, -.52, .92, 2.2), (-7.5, .27, .0, .74, 2), (-9.3, .06, .36, .58, 2)]
    B = Fus([(x * kx, w * kr, lo * kr, hi * kr, p) for x, w, lo, hi, p in st], 44)
    xn = 4.72 * kx
    top = lambda x: float(B.f[2](x))
    bot = lambda x: float(B.f[1](x))
    m = B.mesh(B.x0, xn, step=.12)
    cx = 3.0 * kx                                                 # pilots
    m, _ = cut(m, F.rect(cx - .62, cx + .92, -.46, .46, .10), lambda p: p[:, 1] > .3, (0, 2))
    b0, b1, bz = -1.75 * kx, 1.95 * kx, .50
    m, belly = cut(m, F.rect(b0, b1, -bz, bz, .02, 2), lambda p: p[:, 1] < -.4, (0, 2))
    panes = []
    for x, w_, h_ in ((-3.35 * kx, .62, .44), (1.0 * kx, .34, .28), (.2 * kx, .34, .28)):
        m, o = cut(m, F.rect(x - w_ / 2, x + w_ / 2, .22, .22 + h_, .07), lambda p: np.abs(p[:, 2]) > .3)
        panes.append(o)
    two(R, m, k=-.35)
    A(W.inside(m, .03), "pn_inside")
    for o in panes:
        A(o, "pn_glass", shadow=False)
        A(rims(o, .016), "FRAME")
    # glazed nose
    A(B.mesh(xn, B.x1, step=.10), "pn_glass", shadow=False)
    for x in np.linspace(xn, 6.60 * kx, 6):
        A(B.ring(x, .020 if x == xn else .014, .0), "FRAME")
    for d in range(0, 360, 30):
        A(B.spar(xn, 6.72 * kx, d, .013, 0, 22), "FRAME")
    A(pebble(.10, .34, .24, 2.6), "FRAME", (6.78 * kx, -.15 * kr, 0))
    fl = bot(xn) + .22
    A(bx(cx - 1.6, 6.0 * kx, fl - .04, fl, -.52, .52, .0), "pn_inside")
    A(pebble(.40, .12, .40, 5), "pn_cushion", (5.05 * kx, fl + .30, 0))
    A(cyl(.05, .28, None, 10), "pn_steel", (5.05 * kx, fl, 0))
    A(sphere(.085, 14, 9), "pn_steel", tuple(B.pt(6.45 * kx, -20)))
    A(xc(.020, .75, 10), "pn_black", tuple(B.pt(6.45 * kx, -20) + [.30, 0, 0]))
    A(bx(5.75 * kx, 5.95 * kx, fl, fl + .42, -.10, .10, .02), "pn_black")
    A(F.holed(_disc(B, xn), [F.rect(-.38, .38, fl, .52, .06)], .03).move((xn, 0, 0), (0, 90, 0)), "pn_inside")
    # pilots' hood
    cy = top(cx)
    mesh, pt = canopy([(cx + 1.02, .40, cy - .10, cy - .02), (cx + .78, .52, cy - .10, cy + .24), (cx + .36, .60, cy - .08, cy + .50), (cx - .3, .60, cy - .08, cy + .52), (cx - .9, .54, cy - .08, cy + .34), (cx - 1.5, .34, cy - .06, cy + .06)])
    A(mesh(cx - 1.48, cx + 1.0), "pn_glass", shadow=False)
    for x in (cx + .74, cx + .36, cx - .02, cx - .42, cx - .92):
        A(tube(pt(x, np.linspace(0, 180, 21)), .015, 6), "FRAME")
    for d in (3, 52, 90, 128, 177):
        A(tube(np.array([pt(x, d) for x in np.linspace(cx - 1.46, cx + .98, 20)]), .014, 6), "FRAME")
    for z in (-.32, .32):
        R_ = _shift_cockpit(R, cx - .05, cy - .52, z)
    A(bx(cx + .46, cx + .52, cy - .55, cy - .02, -.62, .62, .02), "pn_black")
    # turret
    tx = -1.0 * kx if engines == 2 else -1.6
    ty = top(tx) - .06
    A(cyl(.60, .10, None, 34), "FRAME", (tx, ty - .02, 0))
    R.own("turret", (tx, ty, 0))
    P = dict(part="turret")
    prof = [(.54, .08), (.545, .24), (.50, .42), (.38, .56), (.20, .635), (.001, .65)]
    A(lathe(prof, 28), "pn_glass", (tx, ty, 0), shadow=False, **P)
    A(lathe([(.56, .04), (.575, .06), (.575, .12), (.55, .14)], 34), "FRAME", (tx, ty, 0), **P)
    for a in range(0, 360, 45):
        c, q = math.cos(math.radians(a + 22)), math.sin(math.radians(a + 22))
        A(tube([(tx + r * 1.005 * c, ty + h, r * 1.005 * q) for r, h in prof], .012, 6), "FRAME", **P)
    A(W.torus(.505, .012, 30, 5).move((tx, ty + .42, 0), (90, 0, 0)), "FRAME", **P)
    A(pebble(.34, .10, .34, 5), "pn_cushion", (tx - .18, ty - .34, 0), **P)
    R.own("guns", (tx + .20, ty + .28, 0), "turret")
    for z in (-.16, .16):
        A(xc(.034, .55, 10), "pn_black", (tx + .25, ty + .28, z), part="guns")
        A(xc(.018, .80, 10), "pn_steel", (tx + .85, ty + .28, z), part="guns")
    R.n["guns"] = (R.n["guns"][0], (0, 0, 12), "turret")
    # bomb bay with doors
    yb_ = bot(0)
    A(W.inside(box(b1 - b0, .75, 2 * bz, 0).move(((b0 + b1) / 2, yb_ + .06, 0))), "pn_inside")
    for x in np.linspace(b0 + .55, b1 - .55, 3):
        for z in (-.23, .23):
            A(W.xlathe([(.001, -.46), (.10, -.42), (.13, -.18), (.13, .16), (.08, .34), (.001, .40)], 18), "ha_grey", (x, yb_ + .44, z))
            for a in (0, 90):
                A(box(.24, .26, .012, .003, False), "ha_grey", (x - .44, yb_ + .44, z), (a + 45, 0, 0))
    for s, n in ((1, "bomb_r"), (-1, "bomb_l")):
        leaf = H.half_of(belly, s)
        if len(leaf.i):
            part_door(R, n, leaf, (0, yb_ + .06, s * bz), ("UNDER", "UNDER"), "pn_inside", .03)
    if doors:
        for s, n in ((1, "bomb_r"), (-1, "bomb_l")):
            R.n[n] = (R.n[n][0], (s * -82, 0, 0), "body")
    # wing and engines
    if engines == 2:
        w = Wing([(0, 2.0, -.52, 3.5, .16), (3.2, 1.9, -.48, 3.2, .155), (10.9, .75, .34, 1.35, .10)], 1.0, .28, 2.0)
        E, pr, er, gx = [3.0], 1.72, .70, 1.75
    else:
        w = Wing([(0, 2.6, -.35, 4.7, .17), (3.4, 2.4, -.25, 4.2, .165), (15.5, .75, .85, 1.5, .10)], 1.3, .28, 2.0)
        E, pr, er, gx = [3.55, 7.35], 1.78, .74, 2.35
    h = w.q1
    for s in (1, -1):
        t = "r" if s > 0 else "l"
        w.put(R, s, .76, [(h * .55, h * .92, "ail_" + t), (.95, h * .52, "flap_" + t)])
    navlights(R, w, h - .22)
    k = 0
    for i, e in enumerate(E):
        for s in (-1, 1):
            le, y, c, th = w.at(e)
            nacelle(R, k, le + 1.75, y - .02, s * e, er, 5.2, 3, pr, start=25 * k)
            k += 1
    # tail
    ty_ = .60 * kr
    tl = -7.3 * kx
    tw = 2.95 * (1 if engines == 2 else 1.35)
    tp = Wing([(0, tl + .1, ty_, 1.75 * kr, .10), (tw, tl - .25, ty_, 1.15 * kr, .09)], 0 if tail == "twin" else .5, 0)
    for s in (1, -1):
        tp.put(R, s, .60, [(.35, tw - .12, "elev_r" if s > 0 else "elev_l")])
    if tail == "twin":
        for s in (1, -1):
            f = Wing([(ty_ - .75, tl - .1, s * tw, 1.15, .08), (ty_ - .1, tl + .28, s * tw, 1.75, .09), (ty_ + .6, tl + .1, s * tw, 1.6, .09), (ty_ + 1.45, tl - .25, s * tw, 1.0, .08)], .5, 0, mode="y")
            f.put(R, 1, .58, [(ty_ - .55, ty_ + 1.3, "rudder" if s > 0 else "rudder2")])
    else:
        f = Wing([(ty_ - .1, tl + 1.0, 0, 3.0 * kr, .09), (ty_ + .5, tl + .35, 0, 2.3 * kr, .09), (ty_ + 2.6 * kr, tl - .85, 0, 1.2 * kr, .08)], .55, 0, mode="y")
        f.put(R, 1, .60, [(ty_ + .15, ty_ + 2.45 * kr, "rudder")])
    if band:
        A(B.patch(-5.6 * kx, -5.1 * kx, 0, 359.9, .006, .08), "BAND")
    if code:
        for s in (1, -1):
            _code(R, B, -4.3 * kx, 6, 32, 1.0 * kr, s)
    A(tube([(cx - 1.2, cy + .25, 0), (tl - .3, ty_ + (2.3 if tail == "single" else .3), 0)], .006, 4), "pn_wire")
    A(rod((cx - 1.25, cy - .02, 0), (cx - 1.3, cy + .45, 0), .012, 6), "pn_black")
    ym, yt = (-2.85, -1.0) if engines == 2 else (-3.05, -1.05)
    xt = -6.6 * kx
    if gear:
        for s, n in ((-1, "l"), (1, "r")):
            z = s * E[0]
            le, y, c, th = w.at(E[0])
            _leg(R, f"gear_{n}", (gx - .15, y - .45, z), (gx + .15, ym + .58, z), .075, s, f"w{int(s > 0)}", .58, .36, fork=True)
            R.add(rod((gx - .10, y - 1.1, z), (gx - 1.3, y - .5, z), .035, 9), "pn_steel", part=f"gear_{n}")
            for q in (-1, 1):
                A(box(1.7, .62, .025, .008), "UNDER", (gx - .55, y - 1.12, z + q * .42), (q * 6, 0, 0))
            A(_disc_under(w, E[0], s, .8, .36, c * .5), "pn_dark")
        _leg(R, "tailgear", (xt + .1, bot(xt) + .2, 0), (xt - .1, yt + .25, 0), .045, 1, "w2", .25, .15, fork=True)
        pitch = R.stand((gx + .15, ym), (xt - .1, yt), gx)
    else:
        pitch = 0.0
    R.measures(dict(pilot=(cx - .05, cy - .52, .32), copilot=(cx - .05, cy - .52, -.32), gunner=(tx - .18, ty - .28, 0), bombardier=(5.05 * kx, fl + .36, 0), bay=(0, yb_, 0), prop_at=[(w.at(e)[0] + 2.03, w.at(e)[1], s * e) for e in E for s in (-1, 1)]), wingspan=2 * h, length=round(16.1 * kx, 1), height=4.6, prop_r=pr, wheel_r=.58, wheels=["w0", "w1"], pitch=round(pitch, 2), body=R.n["body"][0])
    return R


def _disc(B, x, n=32):
    p = B.pt(x, np.linspace(0, 360, n + 1)[:-1])
    return np.c_[-p[:, 2], p[:, 1]] * .985


def _shift_cockpit(R, x, y, z):
    """a pilot's place beside the middle line"""
    Q = Air()
    cockpit(Q, x, y, .26, panel=.26, dials=4, back=.55, floor=-.28)
    for m, mt, part, sh in Q.p:
        R.add(m.move((0, 0, z)), mt, part=part, shadow=sh)


def bomber(S, at=(0, 0, 0), yaw=0, node=None, scheme="olive", engines=2, tail="twin", code="4", band=None, nose="#3a3d40", tips="#e2b13c", gear=True, doors=False, worn=.4):
    """bomber of the 1940s kind with a glazed nose, a turret, bomb bay and star engines: engines=2 span 21.8 m, engines=4 span 31 m; tail: twin, single; doors=True: bay open.
    Parts: body (rot z 0 = level), prop0.. and disc0.. on x, turret rot y, guns rot z 0..70, bomb_r bomb_l rot x -82 / 82 open, gear_l gear_r rot z -92 folded, w0 w1, tailgear, ail_ flap_ elev_ rot z, rudder (rudder2) rot y"""
    mats(S)
    if engines not in (2, 4) or tail not in ("twin", "single"):
        raise ValueError("engines: 2 or 4; tail: twin or single")
    R = F.keep(("bomber", engines, tail, gear, bool(code), bool(band), doors), _bomber, engines, tail, gear, code, band, doors)
    P = _paint(S, scheme, worn, tips, nose)
    P.update(FRAME=P["TOP"], BAND=F.plain(S, "paint_" + (band or "#ffffff")[1:], band or "#ffffff", .5), CODE=letters(S, code) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 4. transport
def _transport(code, gear, steps, text):
    R = Air()
    A = R.add
    B = Fus([(9.0, .06, -.46, -.32, 2), (8.72, .42, -.82, .02, 2), (8.1, .80, -1.08, .42, 2), (7.3, 1.06, -1.2, .92, 2), (6.3, 1.21, -1.26, 1.22, 2), (4, 1.26, -1.26, 1.26, 2), (-3, 1.26, -1.26, 1.26, 2), (-5.6, 1.0, -.88, 1.20, 2), (-8.2, .48, -.06, .98, 2), (-10.6, .05, .50, .76, 2)], 48)
    m = B.mesh(B.x0, B.x1, step=.11)
    X = [4.6 - 1.22 * k for k in range(7)]
    panes = []
    for x in X:
        m, o = cut(m, F.rect(x - .23, x + .23, .10, .52, .07), lambda p: np.abs(p[:, 2]) > .6)
        panes.append(o)
    for z0, z1 in ((.05, .66), (-.66, -.05)):                     # windscreen: two panes ahead, one on each side
        m, o = cut(m, W.rpoly([(z0, .56), (z1, .50 if z0 > 0 else .56), (z1, .92 if z0 > 0 else .98), (z0, .98 if z0 > 0 else .92)], .05, 3), lambda p: p[:, 0] > 6.95, (2, 1))
        panes.append(o)
    m, o = cut(m, W.rpoly([(6.05, .52), (6.86, .52), (6.80, .90), (6.05, 1.0)], .06, 3), lambda p: np.abs(p[:, 2]) > .72)
    panes.append(o)
    dx = -4.55
    m, leaf = cut(m, F.rect(dx - .42, dx + .42, -.78, .86, .12), lambda p: p[:, 2] < -.3)
    two(R, m, k=-.6)
    A(W.inside(m, .05), "pn_lining")
    for o in panes:
        A(o, "pn_glass", shadow=False)
        A(rims(o, .020), "pn_alu")
    A(rims(leaf, .018), "pn_steel")
    leaf, o = cut(leaf, F.rect(dx - .18, dx + .18, .14, .50, .07), lambda p: p[:, 2] < 0)
    zz = float(B.pt(dx + .42, 180)[2])
    part_door(R, "door", leaf, (dx + .42, 0, zz), k=-.6)
    R.add(o, "pn_glass", part="door", shadow=False)
    A(B.patch(-9.4, 8.2, -9, 1.5, .005, .3), "STRIPE")
    A(B.patch(-9.4, 8.2, 178.5, 189, .005, .3), "STRIPE")
    if text:
        for s in (1, -1):
            _code(R, B, .9, 47, 9, 6.0, s, "WORD", .010)
    if code:
        for s in (1, -1):
            _code(R, B, -6.7, 20, 20, 1.2, s)
    fl = -.72
    A(bx(-6.0, 7.2, fl - .05, fl, -1.05, 1.05, 0), "pn_seat")
    for x in X:                                                   # two seats on one side, one on the other
        for z in (.86, .40, -.80):
            A(pebble(.44, .15, .42, 5), "pn_cushion", (x - .05, fl + .42, z))
            A(pebble(.12, .66, .42, 5), "pn_cushion", (x - .31, fl + .74, z), (0, 0, 10))
            A(bx(x - .2, x + .1, fl, fl + .36, z - .16, z + .16, .02), "pn_steel")
            A(pebble(.10, .13, .30, 4), "fg_white", (x - .36, fl + 1.0, z), (0, 0, 10))
    A(F.holed(_disc(B, 5.55), [F.rect(-.36, .36, fl, 1.02, .08)], .05).move((5.55, 0, 0), (0, 90, 0)), "pn_lining")
    A(twin(Mesh(np.vstack([[-6.0, .1, 0], B.pt(-6.0, np.linspace(0, 360, 33), -.05)]), [[0, 1 + k, 2 + k] for k in range(32)])), "pn_lining")
    for z in (-.46, .46):
        _shift_cockpit(R, 6.35, fl + .52, z)
    w = Wing([(0, 3.5, -1.10, 4.6, .15), (4.0, 3.35, -1.06, 4.2, .145), (14.5, .55, .46, 1.35, .10)], 1.4, .28, 2.0)
    for s in (1, -1):
        t = "r" if s > 0 else "l"
        w.put(R, s, .77, [(8.2, 13.2, "ail_" + t), (1.3, 7.8, "flap_" + t)])
        nacelle(R, int(s > 0), 5.55, -.98, s * 3.05, .74, 6.2, 3, 1.75, start=15 + 30 * (s > 0))
    navlights(R, w, 14.25)
    tp = Wing([(0, -8.1, .62, 2.1, .10), (3.9, -8.75, .62, 1.0, .09)], .8, 0)
    for s in (1, -1):
        tp.put(R, s, .58, [(.45, 3.7, "elev_r" if s > 0 else "elev_l")])
    f = Wing([(.75, -6.2, 0, 4.2, .07), (1.3, -7.5, 0, 3.0, .09), (3.2, -8.95, 0, 1.55, .08)], .8, 0, mode="y")
    f.put(R, 1, .58, [(1.0, 3.05, "rudder")], top="TAIL", low="TAIL")
    for x, y, L_ in ((5.0, 1.22, .5), (-1.0, 1.24, .42)):
        A(rod((x, y, 0), (x - .12, y + L_, 0), .016, 7), "pn_black")
    A(tube([(4.88, 1.70, 0), (-8.9, 3.15, 0)], .006, 4), "pn_wire")
    A(W.torus(.16, .022, 22, 7).move((3.4, 1.46, 0)), "pn_black")
    for s in (-1, 1):
        A(rod((7.6, -1.05, s * .42), (8.05, -1.28, s * .42), .014, 6), "pn_steel")
    ym, yt = -3.05, -.80
    if gear:
        for s, n in ((-1, "l"), (1, "r")):
            z = s * 3.05
            _leg(R, f"gear_{n}", (2.95, -1.55, z), (3.45, ym + .60, z), .085, s, f"w{int(s > 0)}", .60, .40, fork=True)
            R.add(rod((3.1, -2.0, z), (1.7, -1.45, z), .04, 9), "pn_steel", part=f"gear_{n}")
        _leg(R, "tailgear", (-8.0, .15, 0), (-8.25, yt + .27, 0), .05, 1, "w2", .27, .17, fork=True)
        pitch = R.stand((3.45, ym), (-8.25, yt), 3.45)
    else:
        pitch = 0.0
    if steps and gear:
        a = np.array(R.at((dx, fl, zz - .02)))
        n = 4
        for k in range(n):                                        # a little stair that stands on the ground
            y = a[1] - (k + 1) * a[1] / (n + 1)
            A(bx(a[0] - .36, a[0] + .36, y - .03, y, a[2] - .06 - (k + 1) * .27, a[2] - .06 - k * .27, .006), "ha_checker", part="root")
        for d in (-.37, .37):
            A(strut((a[0] + d, a[1] - .06, a[2] - .06), (a[0] + d, .0, a[2] - .10 - (n + 1) * .27), .03, .12), "STRIPE", part="root")
            A(tube([(a[0] + d, .0, a[2] - .10 - (n + 1) * .27), (a[0] + d, .85, a[2] - .10 - (n + .8) * .27), (a[0] + d, a[1] + .85, a[2] - .22)], .018, 7), "pn_steel", part="root")
    R.measures(dict(pilot=(6.35, fl + .52, -.46), copilot=(6.35, fl + .52, .46), seats=[(x - .05, fl + .52, z) for x in X for z in (.86, .40, -.80)], door_at=(dx, fl, zz), prop_at=[(5.83, -.98, s * 3.05) for s in (-1, 1)]), wingspan=29.0, length=19.6, height=5.2, prop_r=1.75, wheel_r=.60, wheels=["w0", "w1"], pitch=round(pitch, 2), body=R.n["body"][0], floor_body=fl)
    return R


def transport(S, at=(0, 0, 0), yaw=0, node=None, skin="smooth", color="#d3d7db", stripe="#2c4a78", tail=None, text=None, code=None, nose=None, gear=True, steps=True):
    """twin-engine airliner and freighter of the 1930s to 1940s kind, span 29 m, length 19.6 m, with seats behind real windows. skin: smooth, ribbed (corrugated metal). steps=True: a small stair at the open door's place.
    Parts: body (rot z 0 = level), prop0 prop1 and disc0 disc1 on x, door (left side, rear) rot y 0..100, gear_l gear_r rot z -80, w0 w1, tailgear, ail_ flap_ elev_ rot z, rudder rot y"""
    mats(S)
    R = F.keep(("transport", bool(code), gear, steps, bool(text)), _transport, code, gear, steps, text)
    if skin == "ribbed":
        n = "pn_ribbed_" + color[1:]
        if n not in S.mats:
            S.mat(n, color, T.get(S.texdir, "pn_dural", tex_dural, 1024, 16, 5, 2), 1.3, .30, .5, bump=.7)
        top = n
    else:
        top = metal(S, color, None, .25, .24, .5, 3.2)
    P = dict(TOP=top, UNDER=top, NOSE=F.plain(S, "paint_" + (nose or stripe)[1:], nose or stripe, .35), TIPS=F.plain(S, "paint_e2b13c", "#e2b13c", .5), STRIPE=F.plain(S, "paint_" + stripe[1:], stripe, .35), TAIL=F.plain(S, "paint_" + tail[1:], tail, .35) if tail else top, CODE=letters(S, code, stripe) or "pn_black", WORD=letters(S, text, stripe, 14) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 5. light plane
def _light(floats, code):
    R = Air()
    A = R.add
    B = Fus([(2.42, .30, -.36, .16, 2.4), (2.2, .42, -.46, .22, 2.8), (1.6, .50, -.54, .28, 3), (1.02, .55, -.60, .38, 3.2), (.52, .58, -.62, .80, 3.4), (-.9, .58, -.62, .84, 3.4), (-1.9, .44, -.44, .62, 3), (-3.6, .20, -.06, .40, 2.6), (-4.95, .05, .16, .38, 2.4)], 44)
    m = B.mesh(B.x0, B.x1, step=.09)
    pan = []
    m, o = cut(m, W.rpoly([(1.06, .40), (.62, .80), (.56, 1.2), (1.4, 1.2), (1.4, .40)], .02, 2), lambda p: p[:, 1] > .3)
    pan.append(o)
    m, o = cut(m, W.rpoly([(-1.62, .24), (-.62, .20), (-.62, .68), (-1.36, .66)], .09, 4), lambda p: np.abs(p[:, 2]) > .25)
    pan.append(o)
    D = W.rpoly([(-.50, -.44), (.40, -.44), (.62, .26), (.46, .72), (-.50, .72)], .09, 4)
    m, leaf = cut(m, D, lambda p: np.abs(p[:, 2]) > .3)
    two(R, m, k=-.6)
    A(W.inside(m, .03), "pn_lining")
    for o in pan:
        A(o, "pn_glass", shadow=False)
        A(rims(o, .015), "FRAME")
    A(tube(np.array([B.pt(x, 90, .004) for x in (1.02, .9, .75, .6)]), .014, 6), "FRAME")
    A(rims(leaf, .010), "pn_black")
    leaf, o = cut(leaf, W.rpoly([(-.42, .18), (.46, .20), (.40, .65), (-.42, .65)], .08, 4), lambda p: np.abs(p[:, 2]) > .3)
    for s, n in ((-1, "door"), (1, "door2")):
        z = float(abs(B.pt(.50, 0)[2])) * s
        part_door(R, n, H.half_of(leaf, s), (.50, 0, z), k=-.6, th=.035)
        R.add(H.half_of(o, s), "pn_glass", part=n, shadow=False)
        r = rims(H.half_of(o, s), .013)
        if r:
            R.add(r, "FRAME", part=n)
        R.add(bx(-.42, -.28, .02, .055, s * .57, s * .60, .008), "pn_chrome", part=n)
        A(B.patch(-4.6, 2.2, (2, 9)[0] if s > 0 else 171, 9 if s > 0 else 178, .004, .2), "STRIPE")
        A(B.patch(-4.6, 2.2, 11.5 if s > 0 else 166.5, 13.5 if s > 0 else 168.5, .004, .2), "STRIPE")
        if code:
            _code(R, B, -2.75, 36, 20, .95, s)
    fl = -.52
    A(bx(-1.5, 1.3, fl - .03, fl, -.50, .50, 0), "pn_seat")
    for x, zs in ((.02, (-.27, .27)), (-.86, (-.27, .27))):
        for z in zs:
            A(pebble(.44, .14, .42, 5), "pn_cushion", (x, fl + .30, z))
            A(pebble(.11, .60, .42, 5), "pn_cushion", (x - .27, fl + .60, z), (0, 0, 14))
            A(bx(x - .18, x + .16, fl, fl + .24, z - .16, z + .16, .02), "pn_black")
    A(bx(.86, .98, -.02, .38, -.52, .52, .05), "pn_black")
    for z in (-.27, .27):
        A(rod((.90, .10, z), (.58, .12, z), .014, 7), "pn_steel")
        A(tube(W.crv([(.58, .25, z - .15), (.58, .12, z - .13), (.58, .10, z), (.58, .12, z + .13), (.58, .25, z + .15)], 5), .016, 7), "pn_black")
        W.dials(R, .855, .22, ((z - .09, .042), (z + .09, .042), (z, .034)))
    # wing with struts
    w = Wing([(0, .72, .92, 1.62, .13), (2.6, .72, .97, 1.60, .13), (5.45, .60, 1.04, 1.12, .11)], .45, .35, 1.5)
    for s in (1, -1):
        t = "r" if s > 0 else "l"
        w.put(R, s, .75, [(2.75, 4.9, "ail_" + t), (.65, 2.65, "flap_" + t)])
        le, y, c, th = w.at(2.7)
        p, q = np.array([.18, -.48, s * .56]), np.array([le - .30 * c, y - th * .40, s * 2.7])
        d = q - p
        A(W.turn(pebble(float(np.linalg.norm(d)), .035, .11, 6), (p + q) / 2, d, (0, 1, 0)).move((0, 0, 0)), "TOP")
    navlights(R, w, 5.3)
    tp = Wing([(0, -4.0, .30, 1.05, .08), (1.75, -4.15, .30, .75, .08)], .3, 0)
    for s in (1, -1):
        tp.put(R, s, .56, [(.12, 1.70, "elev_r" if s > 0 else "elev_l")])
    f = Wing([(.32, -3.1, 0, 1.75, .06), (.62, -3.75, 0, 1.25, .08), (1.72, -4.45, 0, .68, .08)], .22, 0, mode="y")
    f.put(R, 1, .58, [(.45, 1.64, "rudder")], top="TAIL", low="TAIL")
    propeller(R, "prop", "disc", (2.55, -.10, 0), .95, 2, .17, 35, (.19, .34), mat="pn_alu", hub=.09)
    for s in (-1, 1):
        A(pebble(.05, .16, .28, 3.5), "pn_dark", (2.40, -.10, s * .25))
        A(W.xlathe([(.055, 0), (.045, .02), (.001, .03)], 14), "pn_navwhite", (2.37, -.33, s * .10)) if s > 0 else None
    A(tube(W.crv([(1.7, -.52, .18), (1.62, -.66, .18), (1.4, -.70, .18)], 4), .028, 8), "pn_exhaust")
    A(rod((-1.4, .82, 0), (-1.5, 1.22, 0), .008, 6), "pn_black")
    if not floats:
        yg = -1.36
        for s, n in ((-1, "l"), (1, "r")):
            A(tube(W.crv([(-.52, -.55, s * .35), (-.55, -.78, s * .80), (-.56, yg + .24, s * 1.18)], 6), .036, 8), "TOP", scale=(1, 1, 1))
            wheel(R, f"w{int(s > 0)}", (-.56, yg + .21, s * 1.26), .21, .13)
            A(W.clip(_spat(.62, .40, .20), lambda p: p[:, 1] + .10)[0], "TOP", (-.60, yg + .25, s * 1.26))
        _leg(R, "nosegear", (1.72, -.50, 0), (1.80, yg + .18, 0), .032, 1, "w2", .18, .11, fork=True)
        A(W.clip(_spat(.54, .34, .17), lambda p: p[:, 1] + .08)[0], "TOP", (1.76, yg + .22, 0), part="nosegear")
        R.stand((-.56, yg), (1.80, yg), -.56)
        kw = dict(wheel_r=.21, wheels=["w0", "w1", "w2"], height=2.6)
    else:
        fy = -1.55
        G = Fus([(3.0, .03, .10, .26, 2.2), (2.75, .20, -.10, .33, 2.6), (2.0, .32, -.34, .36, 3), (.6, .36, -.44, .34, 3.2), (-.35, .36, -.44, .33, 3.2), (-.36, .36, -.28, .33, 3.2), (-1.6, .28, -.16, .30, 3), (-3.0, .08, .06, .26, 2.4)], 30)
        for s in (-1, 1):
            z = s * 1.25
            two(R, G.mesh(G.x0, G.x1).move((0, fy, z)), k=-.5, top="FLOAT", low="FLOAT")
            A(G.patch(-2.9, 2.9, 0, 9, .004, .2).move((0, fy, z)), "STRIPE")
            A(G.patch(-2.9, 2.9, 171, 180, .004, .2).move((0, fy, z)), "STRIPE")
            for a, b in (((1.35, fy + .32, z), (1.30, -.50, s * .45)), ((-.75, fy + .30, z), (-.65, -.55, s * .45)), ((1.35, fy + .32, z), (-.65, -.55, s * .45))):
                A(strut(a, b, .03, .08, .01), "TOP")
            A(bx(-3.12, -3.0, fy - .22, fy + .22, z - .015, z + .015, .005), "FRAME")
            for x in (2.1, -1.3):
                A(tube(W.crv([(x - .08, fy + .33, z), (x, fy + .40, z), (x + .08, fy + .33, z)], 4), .014, 6), "pn_steel")
        for x in (1.35, -.75):
            A(rod((x, fy + .22, -1.2), (x, fy + .22, 1.2), .028, 9), "TOP")
        A(tube([(1.35, fy + .3, -1.2), (-.75, fy + .3, 1.2)], .006, 4), "pn_wire")
        A(tube([(1.35, fy + .3, 1.2), (-.75, fy + .3, -1.2)], .006, 4), "pn_wire")
        R.n["body"] = ((0, -fy + .06, 0), (0, 0, 1.5), None)
        kw = dict(height=3.2, waterline=round(-fy + .06, 2), float_top=round(.42, 2))
    R.measures(dict(pilot=(.02, fl + .38, -.27), seats=[(x, fl + .38, z) for x in (.02, -.86) for z in (-.27, .27)], prop_at=(2.55, -.10, 0), step=(.0, -.55, -1.1)), wingspan=10.9, length=7.9, prop_r=.95, pitch=round(R.n["body"][1][2], 2), body=R.n["body"][0], **kw)
    return R


def _spat(L, h, w):
    m = sphere(1, 24, 14)
    v = m.v * [L / 2, h / 2, w / 2]
    v[:, 0] = np.where(v[:, 0] < 0, v[:, 0] * 1.35, v[:, 0])
    return Mesh(v, m.i)


def light_plane(S, at=(0, 0, 0), yaw=0, node=None, color="#f1ede2", stripe="#b8322a", tail=None, floats=False, code="A12"):
    """high-wing four-seat cabin plane, span 10.9 m. floats=True: a seaplane; `at` is then on the water surface.
    Parts: body, prop on x and disc, door (left) rot y 0..75, door2 0..-75, ail_ flap_ elev_ rot z, rudder rot y, w0..w2, nosegear rot y (steers)"""
    mats(S)
    R = F.keep(("light", floats, bool(code)), _light, floats, code)
    P = dict(TOP=metal(S, color, None, .1, .25), UNDER=metal(S, color, None, .1, .25), FRAME=F.plain(S, "frame_d8d4c8", "#d8d4c8", .4), NOSE=F.plain(S, "paint_" + stripe[1:], stripe, .3), TIPS=F.plain(S, "paint_" + stripe[1:], stripe, .3), STRIPE=F.plain(S, "paint_" + stripe[1:], stripe, .3), TAIL=F.plain(S, "paint_" + (tail or stripe)[1:], tail or stripe, .3), FLOAT=metal(S, "#cfd4d8", None, .3, .32, .3), CODE=letters(S, code, stripe, 1.9) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 6. jet fighter
def _jet(gear, code, burner, tanks):
    R = Air()
    A = R.add
    B = Fus([(7.0, .43, -.43, .43, 2), (6.7, .49, -.49, .48, 2), (5.2, .58, -.62, .60, 2.1), (3.4, .66, -.76, .70, 2.2), (1.0, .76, -.82, .80, 2.3), (-1.5, .78, -.80, .84, 2.3), (-4.2, .66, -.60, .78, 2.1), (-6.2, .50, -.42, .60, 2), (-7.3, .43, -.36, .52, 2)], 44)
    xa, xb, al = 4.05, 2.62, 40
    for a, b in ((xa, B.x1), (B.x0, xb)):
        two(R, B.mesh(a, b), k=-.45)
    two(R, B.mesh(xb, xa, 90 + al, 450 - al), k=-.45)
    A(W.inside(B.mesh(xb, xa, 90 + al, 450 - al, -.02)), "pn_inside")
    for x in (xa, xb):
        A(twin(Mesh(np.vstack([[x, 0, 0], B.pt(x, np.linspace(0, 360, 41))]), [[0, 1 + k, 2 + k] for k in range(40)])), "pn_inside")
    A(W.xlathe([(.43, 0), (.42, .035), (.385, .02), (.375, -.10), (.36, -1.2)][::-1], 36), "pn_alu", (7.0, 0, 0))      # intake lip and duct
    A(W.inside(W.xlathe([(.375, -.05), (.36, -1.4)][::-1], 36)), "pn_dark", (7.0, 0, 0))
    A(bx(5.6, 6.85, -.37, .37, -.018, .018, .006), "pn_alu")
    A(W.xlathe([(.001, -1.4), (.37, -1.4)], 30), "pn_dark", (7.0, 0, 0))
    y0 = .08
    A(W.xlathe([(.44, 0), (.445, -.25), (.40, -.55), (.36, -.56), (.38, -.20), (.41, .05)][::-1], 36), "pn_exhaust", (-7.25, y0, 0))      # jet pipe
    A(W.inside(W.xlathe([(.40, -.5), (.38, .8)], 34)), "pn_dark", (-7.25, y0, 0))
    A(W.xlathe([(.37, .75), (.001, .75)][::-1], 30), "GLOW", (-7.25, y0, 0), (0, 0, 0))
    for r in (.14, .26):
        A(W.torus(r, .012, 26, 5).move((-7.05, y0, 0), (0, 90, 0)), "pn_exhaust")
    if burner:
        R.own("flame", (-7.75, y0, 0))
        for r, L, mt in ((.34, 3.4, "pn_flame"), (.20, 2.2, "pn_flame_in")):
            q = np.linspace(0, 1, 12)
            A(W.xlathe([(max(.002, r * (1 + .25 * math.sin(u * 9)) * (1 - u) ** .7), -L * u) for u in q][::-1], 20), mt, (-7.75, y0, 0), part="flame", shadow=False)
    cockpit(R, 3.22, .12, .40, panel=.42, floor=-.42)
    A(bx(2.86, 2.95, .3, .98, -.14, .14, .04), "pn_seat")
    yb = float(B.pt(3.4, 90 + al)[1])
    wb = lambda x: abs(float(B.pt(np.clip(x, xb, xa), 90 + al)[2]))
    mesh, pt = canopy([(4.62, .20, yb + .02, yb + .10), (4.35, .34, yb, yb + .36), (4.0, wb(4.0), yb - .02, yb + .60), (3.3, wb(3.3) * 1.04, yb - .02, yb + .70), (2.6, wb(2.6), yb, yb + .60), (1.9, .30, yb + .06, yb + .36), (1.4, .14, yb + .10, yb + .2)])
    A(mesh(4.02, 4.62), "pn_glass", shadow=False)
    for x in (4.02,):
        A(tube(pt(x, np.linspace(0, 180, 21)), .020, 6), "TOP")
    A(tube(np.array([pt(4.6, d) for d in np.linspace(2, 178, 13)]), .016, 6), "TOP")
    R.own("canopy", (1.55, yb + .08, 0))
    A(mesh(2.35, 4.0), "pn_glass", part="canopy", shadow=False)
    A(W.shift(mesh(1.42, 2.35), .002), "TOP", part="canopy")
    A(tube(pt(4.0, np.linspace(0, 180, 21)), .018, 6), "TOP", part="canopy")
    A(tube(pt(2.35, np.linspace(0, 180, 21)), .018, 6), "TOP", part="canopy")
    for d in (3, 177):
        A(tube(np.array([pt(x, d) for x in np.linspace(1.45, 4.0, 14)]), .018, 6), "TOP", part="canopy")
    w = Wing([(0, 2.45, -.30, 4.6, .075), (.75, 1.75, -.32, 4.1, .075), (5.1, -2.65, -.52, 1.75, .07)], .35, .1, 1.0, tiplean=.1)
    for s in (1, -1):
        t = "r" if s > 0 else "l"
        w.put(R, s, .78, [(3.0, 4.7, "ail_" + t), (.85, 2.9, "flap_" + t)])
        for q in (2.0, 3.45):                                     # fences on the wing
            le, y, c, th = w.at(q)
            A(W.rpoly and extrude(W.rpoly([(le + .06, y - .02), (le - c * .70, y + .0), (le - c * .68, y + .10), (le - .12, y + .17)], .04, 3), .014).move((0, 0, s * q)), "TOP")
        if tanks:
            le, y, c, th = w.at(2.75)
            A(W.xlathe([(.001, -2.1), (.10, -1.9), (.24, -1.1), (.28, 0), (.24, 1.0), (.11, 1.75), (.001, 2.0)], 24), "TANK", (le - c * .30, y - .52, s * 2.75))
            for a in (45, 135, 225, 315):
                A(box(.46, .20, .012, .003, False).move((-1.82, .19, 0)).move(rot=(a, 0, 0)), "TANK", (le - c * .30, y - .52, s * 2.75))
            A(extrude(W.rpoly([(le - .35, y + .02), (le - c * .78, y + .02), (le - c * .62, y - .30), (le - .55, y - .30)], .05, 3), .06).move((0, 0, s * 2.75)), "UNDER")
    navlights(R, w, 4.95)
    f = Wing([(.62, -3.0, 0, 3.7, .06), (1.0, -3.9, 0, 2.9, .07), (3.2, -6.15, 0, 1.35, .06)], .18, 0, mode="y", tiplean=.1)
    f.put(R, 1, .74, [(1.2, 3.0, "rudder")])
    A(pebble(.60, .12, .10, 3), "TAILTIP", (-6.75, 3.22, 0))
    tp = Wing([(0, -5.0, .82, 1.9, .06), (2.15, -6.6, .82, .85, .06)], .15, 0, tiplean=.1)
    for s in (1, -1):
        R.own("stab_r" if s > 0 else "stab_l", (-5.9, .82, s * .2))
        two(R, tp.mesh(0, tp.q1, 0, 1, s), "stab_r" if s > 0 else "stab_l", k=-.02)
        for x, y in ((1.6, .62), (-.6, .66)):                     # small intakes and hatches on the sides
            p = B.pt(x, 48 if s > 0 else 132)
            A(pebble(.42, .10, .12, 3), "TOP", tuple(p))
            A(pebble(.03, .07, .09, 3), "pn_dark", tuple(p + [.20, 0, 0]))
        q = B.pt(-4.6, -8 if s > 0 else 188)
        A(B.patch(-5.2, -4.1, -24 if s > 0 else 176, 4 if s > 0 else 204, .006, .1), "pn_steel")
    A(rod((6.9, .50, 0), (8.2, .56, 0), .018, 8), "pn_steel")
    A(rod((8.2, .56, 0), (8.45, .565, 0), .009, 6), "pn_steel")
    A(B.patch(4.62, 6.85, 62, 118, .004, .1), "ANTI")
    if code:
        for s in (1, -1):
            _code(R, B, 5.55, 6, 32, .85, s)
    yg = -2.0
    if gear:
        _leg(R, "nosegear", (4.75, -.45, 0), (4.95, yg + .30, 0), .05, 1, "w2", .30, .17, fork=True)
        for s, n in ((-1, "l"), (1, "r")):
            le, y, c, th = w.at(1.75)
            _leg(R, f"gear_{n}", (-1.10, y - .06, s * 1.95), (-1.05, yg + .37, s * 1.95), .062, s, f"w{int(s > 0)}", .37, .21)
            R.add(box(.62, .95, .022, .008), "UNDER", (-1.12, -1.42, s * 2.06), part=f"gear_{n}")
            A(_disc_under(w, 1.45, s, .5, .42, c * .72), "pn_dark")
        for s in (-1, 1):
            A(box(1.0, .42, .02, .008), "UNDER", (4.65, -.86, s * .27), (s * 8, 0, 0))
        pitch = R.stand((-1.05, yg), (4.95, yg - .02), -1.05)
    else:
        pitch = 0.0
    R.measures(dict(pilot=(3.22, .12, 0), jet_at=(-7.8, y0, 0), step=(3.3, -.3, -1.2)), wingspan=10.2, length=14.6, height=5.2, wheel_r=.37, wheels=["w0", "w1", "w2"], pitch=round(pitch, 2), body=R.n["body"][0])
    return R


def jet_fighter(S, at=(0, 0, 0), yaw=0, node=None, scheme="silver", code="21", tail="#c8352b", nose="#c8352b", tanks=True, gear=True, afterburner=False, worn=.25):
    """swept-wing jet fighter with a nose intake, 14.6 m. afterburner=True: a flame as part `flame` (scale it to grow and flicker). tanks: drop tanks.
    Parts: body, canopy rot z 0..42 (opens up at the back hinge: use rot z -42..0 for closed 0), nosegear rot z 95 folded, gear_l gear_r rot x 85 / -85 folded, w0 w1 w2, ail_ flap_ rot z, stab_l stab_r rot z, rudder rot y"""
    mats(S)
    R = F.keep(("jet", gear, bool(code), afterburner, tanks), _jet, gear, code, afterburner, tanks)
    P = _paint(S, scheme, worn, tail, nose)
    P.update(ANTI=F.plain(S, "antiglare", "#3a3d36", .95), GLOW="pn_glow" if afterburner else "pn_exhaust", TANK=P["UNDER"], TAILTIP=P["TIPS"], CODE=letters(S, code, "#2b2d33" if scheme in ("silver", "white") else "#e9e4d4", 1.3) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 7. airliner
def _airliner(gear, text):
    R = Air()
    A = R.add
    r = 1.98
    B = Fus([(18.2, .10, -.85, -.55, 2), (17.9, .55, -1.20, -.15, 2), (17.2, 1.05, -1.55, .42, 2), (16.0, 1.55, -1.82, 1.15, 2), (14.6, 1.86, -1.95, 1.72, 2), (12.6, r, -r, r, 2), (-6.0, r, -r, r, 2), (-10.0, 1.72, -1.45, r, 2), (-14.0, 1.02, -.40, 1.80, 2), (-17.6, .36, .75, 1.50, 2), (-19.2, .12, 1.10, 1.40, 2)], 56)
    m = B.mesh(B.x0, B.x1, step=.20)
    pan = []
    for z0, z1 in ((.05, .72), (-.72, -.05)):
        a, b = abs(z0), abs(z1)
        lo = lambda z: .62 if z < .1 else .56
        q = [(z0, lo(a)), (z1, lo(b)), (z1, 1.18 if b > a else 1.26), (z0, 1.26 if b > a else 1.18)]
        m, o = cut(m, W.rpoly(q, .05, 3), lambda p: p[:, 0] > 15.0, (2, 1))
        pan.append(o)
    m, o = cut(m, W.rpoly([(14.75, .60), (16.05, .56), (15.72, 1.12), (14.80, 1.18)], .10, 4), lambda p: np.abs(p[:, 2]) > .80)
    pan.append(o)
    leaves = []
    for x, sd in ((12.6, -1), (12.6, 1), (-11.6, -1)):
        m, o = cut(m, F.rect(x - .44, x + .44, -.62, 1.28, .16), (lambda sd: lambda p: p[:, 2] * sd > .4)(sd))
        leaves.append((x, sd, o))
    two(R, m, k=-.80)
    for o in pan:
        A(o, "pn_tint")
        A(rims(o, .022), "pn_black")
    A(W.inside(B.mesh(9.0, 14.4, step=.3), .06), "pn_lining")
    A(bx(8.0, 14.4, -.72, -.64, -1.8, 1.8, 0), "pn_seat")
    for i, (x, sd, o) in enumerate(leaves):
        A(rims(o, .016), "pn_steel")
        if i == 0:
            part_door(R, "door", o, (x + .44, .3, sd * r * .99), k=-.8, th=.10)
            R.add(bx(x - .3, x - .12, .22, .30, sd * r - .02, sd * r + .02, .01), "pn_steel", part="door")
        else:
            two(R, o, k=-.8)
        wx = B.pt(x, 14 if sd > 0 else 166)
        R.add(pebble(.22, .30, .05, 4), "pn_tint", tuple(wx), part="door" if i == 0 else None)
    for s in (1, -1):                                             # cabin windows: frame and pane
        P0, P1 = [], []
        for x in np.arange(-10.6, 11.7, .54):
            if abs(x + 11.6) < .8:
                continue
            P0.append((tuple(B.pt(x, 12 if s > 0 else 168, .002)), (s * -12, 0, 0), 1.0))
        A(many(pebble(.30, .42, .030, 4.5, 14, 6), P0), "RIMW")
        A(many(pebble(.235, .345, .046, 4.5, 14, 6), P0), "pn_tint")
        A(B.patch(-17.2, 16.6, -14 if s > 0 else 184, -4 if s > 0 else 194, .008, .5), "STRIPE")
        A(B.patch(-17.0, 16.2, -18.5 if s > 0 else 196, -16 if s > 0 else 198.5, .008, .5), "STRIPE2")
        if text:
            _code(R, B, 7.6, 38, 9, 8.4, s, "WORD", .012)
    w = Wing([(0, 6.2, -1.35, 7.6, .13), (1.9, 5.0, -1.32, 6.6, .13), (5.8, 2.75, -1.02, 4.4, .115), (16.6, -3.45, -.10, 1.55, .10)], .10, .28, 2.5, tiplean=.0)
    for s in (1, -1):
        t = "r" if s > 0 else "l"
        w.put(R, s, .78, [(12.0, 15.6, "ail_" + t), (2.4, 11.6, "flap_" + t)])
        for q in (3.9, 7.8, 10.6):                                # flap track fairings
            le, y, c, th = w.at(q)
            A(W.xlathe([(.001, -1.2), (.10, -.9), (.17, -.1), (.13, .8), (.001, 1.3)], 16), "UNDER", (le - c * .88, y - .22, s * q))
        wl = Wing([(0, 0, 0, 1.55, .09), (1.6, -1.15, 0, .55, .08)], .2, 0, mode="y", tiplean=.2)      # winglet
        q = wl.mesh(0, 1.6).move((-3.45, -.12, s * 16.6), (s * 14, 0, 0))
        A(q, "TAIL")
        # engine on its pylon
        ex, ey, ez, er = 6.6, -2.05, s * 5.75, 1.06
        A(W.xlathe([(er * .90, .05), (er * .97, .08), (er * 1.03, .0), (er * 1.05, -.35)][::-1], 40), "pn_chrome", (ex, ey, ez))
        A(W.xlathe([(er * 1.05, -.35), (er * 1.08, -1.2), (er * .98, -2.6), (er * .88, -3.1)][::-1], 40), "ENG", (ex, ey, ez))
        A(W.inside(W.xlathe([(er * .90, .05), (er * .88, -.4), (er * .88, -1.2)][::-1], 40)), "pn_steel", (ex, ey, ez))
        A(W.inside(W.xlathe([(er * .86, -2.2), (er * .87, -3.1)][::-1], 36)), "pn_dark", (ex, ey, ez))
        A(W.xlathe([(.001, -4.35), (.16, -4.0), (.40, -3.4), (.56, -2.7), (.58, -2.2), (.001, -2.2)], 30), "pn_steel", (ex, ey, ez))
        A(W.xlathe([(.001, -1.0), (er * .88, -1.0)], 34), "pn_dark", (ex, ey, ez))
        n = f"fan{int(s > 0)}"
        R.own(n, (ex - .75, ey, ez))
        bl = loft([np.c_[np.cos(a_) * np.array([-.20, 0, .20, 0]) + np.sin(a_) * np.array([0, .014, 0, -.014]), np.full(4, y_), np.sin(a_) * np.array([-.20, 0, .20, 0]) - np.cos(a_) * np.array([0, .014, 0, -.014])] for y_, a_ in ((.22, .3), (.55, .75), (er * .87, 1.15))]).outward()
        A(many(bl, [((0, 0, 0), (k * 360 / 22, 0, 0), 1.0) for k in range(22)]), "pn_steel", (ex - .75, ey, ez), part=n)
        A(W.xlathe([(.25, -.12), (.24, .08), (.15, .30), (.001, .42)][::-1] if False else [(.001, -.14), (.25, -.12), (.24, .08), (.15, .30), (.001, .42)], 24), "pn_black", (ex - .75, ey, ez), part=n)
        A(tube(W.crv([(.13, 0), (.10, .09), (.0, .13)], 5) @ np.array([[0, 1, 0], [0, 0, 1]]) + [.32, 0, 0], .012, 5), "fg_white", (ex - .75, ey, ez), part=n)
        A(extrude(W.rpoly([(ex - .6, ey + er * .95), (ex - 1.9, ey + er * 1.55), (ex - 4.9, ey + er * 1.20), (ex - 4.3, ey + er * .55), (ex - 2.8, ey + er * .80)], .15, 4), .26).move((0, 0, ez)), "ENG")
    navlights(R, w, 16.4)
    f = Wing([(1.55, -11.2, 0, 7.4, .07), (2.4, -13.2, 0, 5.4, .09), (7.6, -17.5, 0, 2.1, .09)], .25, 0, mode="y", tiplean=.1)
    f.put(R, 1, .72, [(2.5, 7.2, "rudder")], top="TAIL", low="TAIL")
    tp = Wing([(0, -15.0, 1.15, 3.7, .09), (6.2, -18.3, 1.55, 1.25, .08)], .2, 0, tiplean=.1)
    for s in (1, -1):
        tp.put(R, s, .72, [(.9, 5.9, "elev_r" if s > 0 else "elev_l")])
    A(W.xlathe([(.12, 0), (.10, -.12), (.001, -.13)], 16), "pn_dark", (-19.18, 1.25, 0))
    for x, y in ((8.0, 2.0), (-2.0, 2.0)):
        A(extrude([(x, y - .05), (x - .55, y - .05), (x - .45, y + .34), (x - .22, y + .34)], .03), "fg_white")
    A(sphere(.10, 10, 6), "pn_navred", (1.5, r + .02, 0))
    yg = -3.72
    if gear:
        _leg(R, "nosegear", (14.1, -1.75, 0), (14.3, yg + .38, 0), .085, 1, "wn", .38, .24, tw=True)
        for s in (-1, 1):
            A(box(1.5, .75, .03, .01), "UNDER", (14.0, -2.15, s * .52), (s * 8, 0, 0))
        for s, n in ((-1, "l"), (1, "r")):
            _leg(R, f"gear_{n}", (-.55, -1.25, s * 3.55), (-.45, yg + .57, s * 3.55), .14, s, f"w{int(s > 0)}", .57, .40, tw=True)
            R.add(rod((-.5, -2.4, s * 3.5), (-.4, -1.55, s * 2.2), .06, 9), "pn_steel", part=f"gear_{n}")
            R.add(box(1.2, 1.35, .035, .01), "UNDER", (-.5, -2.1, s * 3.92), part=f"gear_{n}")
        R.stand((-.45, yg), (14.3, yg), -.45)
        off = 0
    R.measures(dict(door_at=(12.6, -.64, -r), engine_at=[(6.6, -2.05, s * 5.75) for s in (-1, 1)], cockpit=(15.4, .2, -.45)), wingspan=34.0, length=37.5, height=11.4, wheel_r=.57, wheels=["w0a", "w0b", "w1a", "w1b"], nose_wheels=["wna", "wnb"], pitch=0.0, body=R.n["body"][0])
    return R


def airliner(S, at=(0, 0, 0), yaw=0, node=None, color="#f3f2ee", stripe="#1f5fa8", second="#e0a22e", tail=None, text=None, gear=True):
    """present-day twin-jet airliner, 37.5 m long, span 34 m. Parts: body, fan0 fan1 spin on x, door (left front) rot y 0..100, nosegear rot z 95, gear_l gear_r rot x 82 / -82, w0a w0b w1a w1b (r .57), wna wnb, ail_ flap_ elev_ rot z, rudder rot y"""
    mats(S)
    R = F.keep(("airliner", gear, bool(text)), _airliner, gear, text)
    a = metal(S, color, None, .0, .22, .05, 5.2, 2)
    P = dict(TOP=a, UNDER=metal(S, "#c4cacf", None, .1, .3, .2, 5.2, 2), RIMW=F.plain(S, "rim_cfd3d6", "#cfd3d6", .3, .3), STRIPE=F.plain(S, "paint_" + stripe[1:], stripe, .25), STRIPE2=F.plain(S, "paint_" + second[1:], second, .25), TAIL=F.plain(S, "paint_" + (tail or stripe)[1:], tail or stripe, .25), ENG=F.plain(S, "paint_" + stripe[1:], stripe, .25), WORD=letters(S, text, stripe, 13) or "pn_black")
    return _put(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 8. glider
def _glider(code):
    R = Air()
    A = R.add
    B = Fus([(2.75, .03, -.22, -.12, 2), (2.45, .19, -.38, .08, 2), (1.7, .29, -.48, .28, 2.1), (.9, .31, -.48, .40, 2.2), (.1, .28, -.40, .40, 2.1), (-.9, .16, -.18, .28, 2), (-2.6, .09, .02, .20, 2), (-4.2, .07, .08, .22, 2)], 34)
    xa, xb, al = 2.05, .62, 62
    two(R, B.mesh(xa, B.x1), k=-9)
    two(R, B.mesh(B.x0, xb), k=-9)
    two(R, B.mesh(xb, xa, 90 + al, 450 - al), k=-9)
    A(W.inside(B.mesh(xb, xa, 90 + al, 450 - al, -.015)), "pn_lining")
    for x in (xa, xb):
        A(twin(Mesh(np.vstack([[x, -.1, 0], B.pt(x, np.linspace(0, 360, 35), -.004)]), [[0, 1 + k, 2 + k] for k in range(34)])), "pn_lining")
    cockpit(R, 1.02, -.20, .24, panel=.42, dials=4, back=.46, floor=-.12)
    R.own("canopy", (1.3, float(B.pt(1.3, 90 - al)[1]), float(B.pt(1.3, 90 - al)[2])))
    m = B.mesh(xb, xa, 90 - al, 90 + al, .004)
    v = m.v.copy()
    u = np.clip((v[:, 0] - xb) / (xa - xb), 0, 1)
    v[:, 1] += .10 * np.sin(u * PI) * np.clip((v[:, 1] - .0) / .3, 0, 1)
    A(Mesh(v, m.i).outward((1.3, -.2, 0)), "pn_glass", part="canopy", shadow=False)
    A(rims(Mesh(v, m.i), .010), "fg_white", part="canopy")
    w = Wing([(0, .72, .34, .95, .13), (4.2, .70, .46, .80, .12), (7.5, .48, .70, .40, .11)], .30, .45, 1.5)
    for s in (1, -1):
        w.put(R, s, .80, [(4.3, 7.1, "ail_r" if s > 0 else "ail_l")])
        A(Mesh(*(lambda q: (q.v + q.n * .003, q.i, q.n, q.uv))(w.mesh(6.75, 7.5, 0, 1, s))), "TIPS")
    f = Wing([(.16, -3.4, 0, 1.0, .10), (1.35, -3.75, 0, .72, .10)], .05, 0, mode="y")
    f.put(R, 1, .60, [(.24, 1.30, "rudder")], top="TOP", low="TOP")
    tp = Wing([(0, -3.62, 1.38, .62, .10), (1.45, -3.78, 1.38, .38, .09)], .2, 0)
    for s in (1, -1):
        tp.put(R, s, .68, [(.05, 1.38, "elev_r" if s > 0 else "elev_l")], low="TOP")
    if code:
        for s in (1, -1):
            _code(R, B, -1.7, 0, 50, .62, s)
    wheel(R, "w0", (.55, -.50, 0), .20, .11)
    A(rod((.55, -.5, -.12), (.55, -.5, .12), .02, 8), "pn_steel")
    wheel(R, "w1", (-3.95, .02, 0), .10, .05)
    p = R.stand((.55, -.70), (-3.95, -.08), .55)
    a = R.n["body"]
    R.n["body"] = (a[0], (6.6, 0, a[1][2]), None)
    R.measures(dict(pilot=(1.02, -.20, 0), rope=(2.2, -.45, 0)), wingspan=15.0, length=7.0, height=1.9, wheel_r=.20, wheels=["w0", "w1"], pitch=round(p, 2), body=R.n["body"][0])
    return R


def glider(S, at=(0, 0, 0), yaw=0, node=None, color="#f4f2ec", tips="#d8412f", code="K7"):
    """slim sailplane, span 15 m, resting on its wheel with the right wing tip on the grass. Parts: body (rot [0, 0, 0] = level flight), canopy rot x 0..70 (swings to the right), ail_l ail_r elev_l elev_r rot z, rudder rot y, w0 w1"""
    mats(S)
    R = F.keep(("glider", bool(code)), _glider, code)
    a = F.plain(S, "gel_" + color[1:], color, .16)
    P = dict(TOP=a, UNDER=a, TIPS=F.plain(S, "paint_" + tips[1:], tips, .3), CODE=letters(S, code, tips, 1.5) or "pn_black")
    return _put(S, R, at, yaw, node, P)
