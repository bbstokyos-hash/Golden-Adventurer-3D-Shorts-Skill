"""Two detailed fighter aircraft of the 1940s: fighter() and raider(), the parked fighter and its loose engine covers.

Plane metres: nose to +x, y up, right wing to +z, the origin on the propeller's thrust line at the wing's quarter chord (the balance point).
Node tree: <node> (pos, rot y = heading, rot z = pitch, nose down is negative) -> <node>_roll (rot x) -> every part.
All shapes and painted skins are our own drawings; markings lie in the painted skin.
"""
import hashlib
import inspect
import math
import re

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

import forge as F
import kit
import tex as T
import wheels as W
from haulers import bx, nuts, pebble, rod, strut, twin, xc, zc
from kit import Mesh, box, cyl, lathe, many, sheet, sphere, trs, tube
from snowkit import loft

PI = math.pi
SEAT, HEAD = (-1.30, .02, 0.0), (-1.30, .80, 0.0)                # hip point and middle of the head, the same in both planes
XP = -.55                                                         # the instrument panel's face
SILL = .45
XA, XB = -5.0, 2.12                                               # what the body's picture covers along x
WX, WZ = (-2.40, .72), 5.20                                       # what a wing's picture covers: x from .. to, z to both sides
TS, TT, TF = .0022, (-1.80, -5.20), (-5.50, -.20)                 # tail picture: metres per dot, corner of the tailplane, corner of the fin


# ---------------------------------------------------------------- shapes
class Hull:
    """a body from stations (x, half width, bottom, height of the widest line, top, roundness below, roundness above)"""

    def __init__(s, st):
        a = np.array(sorted(st), float)
        s.f = [PchipInterpolator(a[:, 0], a[:, k]) for k in range(1, 7)]
        s.x0, s.x1 = a[0, 0], a[-1, 0]

    def pt(s, x, deg, off=0.0):
        """points of the skin at x and the angle deg (0 = right side, 90 = top, 180 = left, 270 = belly)"""
        x = np.clip(np.asarray(x, float), s.x0, s.x1)
        w, lo, ym, hi, pl, ph = (f(x) for f in s.f)
        t = np.radians(np.asarray(deg, float))
        c, q = np.cos(t), np.sin(t)
        h, p = np.where(q >= 0, hi - ym, ym - lo), np.where(q >= 0, ph, pl)
        r = (np.abs(c) ** p + np.abs(q) ** p) ** (-1 / p)
        return np.stack(np.broadcast_arrays(x, ym + (h + off) * r * q, (w + off) * r * c), -1)

    def deg(s, x, y, side=1):
        """the angle where the skin has the height y"""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        w, lo, ym, hi, pl, ph = (f(np.clip(x, s.x0, s.x1)) for f in s.f)
        h, p = np.where(y >= ym, hi - ym, ym - lo), np.where(y >= ym, ph, pl)
        b = np.clip((y - ym) / h, -1, 1)
        a = (1 - np.abs(b) ** p) ** (1 / p)
        d = np.degrees(np.arctan2(b, a))
        return d if side > 0 else 180 - d

    def at(s, x, y, side=1, off=0.0):
        """the point of the skin at x and height y on one side"""
        return s.pt(x, s.deg(x, y, side), off)

    def out(s, x, deg):
        """the way out of the skin at a point"""
        e = 1e-3
        a, b = s.pt(np.asarray(x) + e, deg) - s.pt(np.asarray(x) - e, deg), s.pt(x, np.asarray(deg) + .1) - s.pt(x, np.asarray(deg) - .1)
        n = np.cross(a, b)
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)

    def mesh(s, xs, a0=-90, a1=270, n=73, off=0.0):
        """the skin between two angles as a smooth sheet with the uv of the body's picture"""
        A = np.linspace(a0, a1, n)
        P = s.pt(np.asarray(xs)[:, None], A[None], off)
        U = np.stack(np.broadcast_arrays((np.asarray(xs)[:, None] - XA) / (XB - XA), (A[None] + 90) / 360), -1)
        mid = np.stack([np.asarray(xs), s.f[2](np.asarray(xs)), 0 * np.asarray(xs)], 1)[:, None]
        return grid(P, U, wrap=a1 - a0 >= 359.9, out=mid)


def grid(P, uv=None, wrap=False, out=None, to=None):
    """a smooth sheet through rows x columns of points; out = a point (or points) it faces away from, to = a direction it faces"""
    P = np.asarray(P, float)
    a = np.gradient(P, axis=0)
    if wrap:
        Q = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1)
        b = Q[:, 2:] - Q[:, :-2]
    else:
        b = np.gradient(P, axis=1)
    m = sheet(P)
    n = np.cross(b, a).reshape(-1, 3)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    s = 1.0 if np.sum(np.einsum("ij,ij->i", f, n[m.i[:, 0]])) >= 0 else -1.0
    m.n = np.where(L > 1e-9, s * n / (L + 1e-15), m.n)
    if uv is not None:
        m.uv = np.asarray(uv, float).reshape(-1, 2).copy()
    if out is not None or to is not None:
        d = (P - np.asarray(out, float)).reshape(-1, 3) if out is not None else np.broadcast_to(np.asarray(to, float), m.v.shape)
        if np.sum(m.n * d * L) < 0:
            m = back(m)
    return m


def back(m):
    """the same sheet facing the other way"""
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def cutm(m, g):
    """cuts a sheet along g(points) = 0 and keeps normals and picture: (where g > 0, where g < 0)"""
    d = g(m.v)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t, pos = m.i, d[m.i] > 0
    k = pos.sum(1)
    A = np.hstack([m.v, m.n, m.uv])
    out = {1: [t[k == 3]], -1: [t[k == 0]]}
    mix = t[(k > 0) & (k < 3)]
    if len(mix):
        pm = d[mix] > 0
        odd = np.where(pm.sum(1) == 1, np.argmax(pm, 1), np.argmin(pm, 1))
        r = np.stack([mix[np.arange(len(mix)), (odd + j) % 3] for j in range(3)], 1)
        u, inv = np.unique(np.sort(np.vstack([r[:, [0, 1]], r[:, [0, 2]]]), 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        a, b, lo, hi = A[u[:, 0]], A[u[:, 1]], np.zeros(len(u)), np.ones(len(u))
        up = d[u[:, 0]] > 0
        for _ in range(14):
            q = (lo + hi) / 2
            s = (g(a[:, :3] + (b - a)[:, :3] * q[:, None]) > 0) == up
            lo, hi = np.where(s, q, lo), np.where(s, hi, q)
        ni, n = len(A), len(mix)
        A = np.vstack([A, a + (b - a) * ((lo + hi) / 2)[:, None]])
        e1, e2 = ni + inv[:n], ni + inv[n:]
        sg = np.where(d[r[:, 0]] > 0, 1, -1)
        one = np.stack([r[:, 0], e1, e2], 1)
        two = np.vstack([np.stack([e1, r[:, 1], r[:, 2]], 1), np.stack([e1, r[:, 2], e2], 1)])
        for w in (1, -1):
            out[w] += [one[sg == w], two[np.r_[sg, sg] == -w]]
    res = []
    for w in (1, -1):
        i = np.vstack(out[w])
        if not len(i):
            res.append(None)
            continue
        u, iv = np.unique(i, return_inverse=True)
        n = A[u, 3:6]
        res.append(Mesh(A[u, :3], iv.reshape(-1, 3), n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12), A[u, 6:8]))
    return res


def polyd(P, poly):
    """signed distance of points (n x 2) to a closed outline, inside is positive"""
    P, q = np.asarray(P, float), np.asarray(poly, float)
    a, b = q, np.roll(q, -1, 0)
    best, ins = np.full(len(P), 1e9), np.zeros(len(P), bool)
    for u, v in zip(a, b):
        e = v - u
        t = np.clip(((P - u) @ e) / (e @ e + 1e-15), 0, 1)
        best = np.minimum(best, np.hypot(*(P - u - t[:, None] * e).T))
        c = (u[1] > P[:, 1]) != (v[1] > P[:, 1])
        x = u[0] + (P[:, 1] - u[1]) * e[0] / (e[1] if abs(e[1]) > 1e-12 else 1e-12)
        ins ^= c & (P[:, 0] < x)
    return np.where(ins, best, -best)


class Foil:
    """a wing or tail surface: le, te, y, th are functions of the distance q from the middle; vert = a fin (q runs up)"""

    def __init__(s, b, le, te, y, th, camber=.02, vert=False, uv=None):
        s.b, s.le, s.te, s.y, s.th, s.k, s.vert, s.uv = b, le, te, y, th, camber, vert, uv

    def p(s, q, f, sg, side=1):
        """points at the span q and the part f of the chord; sg = 1 upper (or right), -1 lower (or left)"""
        q, f = np.broadcast_arrays(np.asarray(q, float), np.asarray(f, float))
        a, c = s.le(q), s.le(q) - s.te(q)
        t = 5 * s.th(q) * (.2969 * np.sqrt(np.clip(f, 0, 1)) - .126 * f - .3516 * f ** 2 + .2843 * f ** 3 - .1036 * f ** 4) * c
        x, h = a - f * c, 4 * s.k * f * (1 - f) * c + sg * t
        return np.stack([x, q, h] if s.vert else [x, s.y(q) + h, side * q], -1)

    def sheet(s, q, f, sg, side=1):
        P = s.p(q, f, sg, side)
        return grid(P, s.uv(P, sg), to=(0, 0, sg) if s.vert else (0, sg, 0))

    def frac(s, q, x):
        """the part of the chord that lies at x"""
        return (s.le(q) - x) / np.maximum(s.le(q) - s.te(q), 1e-4)


FA, FB = (1 - np.cos(np.linspace(0, PI, 15))) / 2, np.linspace(0, 1, 7)      # points along the chord: before and behind the hinge


def lift(R, s, q, side=1, hinge=None, spans=(), top="TOP", low="LOW", dark="wb_gap", inner=0.0, fine=1.0, edge="wb_gap"):
    """adds a surface; behind hinge(q) (a part of the chord) the spans [(from, to, part name)] become hinged parts. inner = slant of the parts' inner ends"""
    fa, fb = FA, FB
    if fine < 1:
        fa, fb = (1 - np.cos(np.linspace(0, PI, 6))) / 2, np.linspace(0, 1, 3)
    hinge = hinge or (lambda q: np.full_like(q, .78))
    for a, b, part in _spans(q, spans):
        Q = np.unique(np.r_[a, q[(q > a) & (q < b)], b])[:, None]
        H = hinge(Q)
        for sg, mt in ((1, top), (-1, low)):
            f = fa[None] * H if part else np.hstack([fa[None] * H, H + (1 - H) * fb[None, 1:]])
            R.add(s.sheet(Q, f, sg, side), mt)
        if not part:
            continue
        U, D = s.p(Q[:, 0], H[:, 0], 1, side), s.p(Q[:, 0], H[:, 0], -1, side)
        M = (U + D) / 2 + (s.p(Q[:, 0], H[:, 0] - .03, 1, side) - U) * [1, 0, 1 if s.vert else 0]
        ax = (-1, 0, 0)
        R.add(grid(np.stack([U, M, D], 1), to=ax), dark)            # the hollow in which the part's round nose lies
        for e, k in ((0, 1), (-1, -1)):                            # the ends of the cut-out
            g = H[e, 0] + (1 - H[e, 0]) * fb
            u, d = s.p(np.full(len(g), Q[e, 0]), g, 1, side), s.p(np.full(len(g), Q[e, 0]), g, -1, side)
            R.add(grid(np.stack([u, d], 1), to=(0, k, 0) if s.vert else (0, 0, k * side)), dark)
        gap = .007
        p0, p1 = (s.p(v, float(hinge(np.array(v))), 1, side) / 2 + s.p(v, float(hinge(np.array(v))), -1, side) / 2 for v in (a, b))
        name = R.hinge(part, (p0 + p1) / 2, (p1 - p0) * (1 if side > 0 or s.vert else -1), s.vert) if part not in R.n else part
        k = np.linspace(0, 1, 9 if fine == 1 else 4)[None]
        u = np.unique(np.r_[0, (Q[1:-1, 0] - a) / (b - a), 1])[:, None]
        G = gap / np.maximum(s.le(Q.mean()) - s.te(Q.mean()), .2) * 1.6
        qa = a + gap + inner * k
        QQ = qa + (b - gap * (0 if b >= s.b - 1e-6 else 1) - qa) * u
        HH = hinge(QQ) + G
        FF = HH + (1 - HH) * k
        for sg, mt in ((1, top), (-1, low)):
            R.add(s.sheet(QQ, FF, sg, side), mt, part=name)
        U, D = s.p(QQ[:, 0], FF[:, 0], 1, side), s.p(QQ[:, 0], FF[:, 0], -1, side)
        nose = [(U + D) / 2 + (U - D) / 2 * math.cos(v) + np.array([.55, 0, 0]) * np.linalg.norm(U - D, axis=1, keepdims=True) * math.sin(v) * .8 for v in np.linspace(0, PI, 6)]
        R.add(grid(np.stack(nose, 1), to=(1, 0, 0)), edge, part=name)
        for e, w in ((0, -1), (-1, 1)):
            u_, d_ = s.p(QQ[e], FF[e], 1, side), s.p(QQ[e], FF[e], -1, side)
            R.add(grid(np.stack([u_, d_], 1), to=(0, w, 0) if s.vert else (0, 0, w * side)), edge, part=name)


def _spans(q, spans):
    e = sorted({q[0], q[-1], *[v for c in spans for v in c[:2]]})
    return [(a, b, next((c[2] for c in spans if c[0] <= a + 1e-6 and c[1] >= b - 1e-6), None)) for a, b in zip(e[:-1], e[1:])]


def slab(M, s0, s1, t0, t1, Lt, off=.03, r=.04, n=(12, 12), e=.010, foot=.004):
    """a real plate standing `off` proud of a surface, corners round (r), edge rolled over (e).
    M(s, t) -> (points, ways out, uv); s in metres, t anything; Lt(s) = metres per unit of t; t0, t1 may be functions of s. Returns (face, edge)"""
    f0, f1 = (q if callable(q) else (lambda s, q=q: np.full(np.shape(s), float(q))) for q in (t0, t1))
    sg = 1 if s1 > s0 else -1
    a, b, k = s0 + sg * e, s1 - sg * e, sg
    c = r * (1 - np.cos(np.linspace(0, PI / 2, 6)))
    S_ = np.r_[a + k * c, np.linspace(a + k * r, b - k * r, max(2, n[0]))[1:-1], (b - k * c)[::-1]]
    d = np.minimum(np.abs(S_ - a), np.abs(b - S_)).clip(0, r)
    ins = (r - np.sqrt(np.clip(r * r - (r - d) ** 2, 0, None)) + e) / Lt(S_)
    A0, A1 = f0(S_) + ins, f1(S_) - ins
    u = np.linspace(0, 1, n[1])[None]
    SS, TT_ = np.broadcast_arrays(S_[:, None], A0[:, None] * (1 - u) + A1[:, None] * u)
    P, N, U = M(SS, TT_)
    top = P + N * off
    face = grid(top, U, out=P - N * .2)
    loop = lambda Q: np.concatenate([Q[0, :-1], Q[:-1, -1], Q[-1, :0:-1], Q[:0:-1, 0]])
    B, Nb, Ub = loop(top), loop(N), loop(U)
    T_ = np.roll(B, -1, 0) - np.roll(B, 1, 0)
    O = np.cross(T_, Nb)
    O /= np.linalg.norm(O, axis=1, keepdims=True) + 1e-12
    j = n[1] // 2
    if np.sum(O[j] * (top[0, j] - top[1, j])) < 0:
        O = -O
    w = np.radians([0, 30, 60, 90])
    rows = [B + O * e * math.sin(v) - Nb * e * (1 - math.cos(v)) for v in w] + [B + O * e - Nb * (off + foot)]
    G = np.array([np.vstack([q, q[:1]]) for q in rows])
    U_ = np.broadcast_to(np.vstack([Ub, Ub[:1]])[None], G.shape[:2] + (2,))
    ref = B - O * .2 - Nb * .2
    return face, grid(G, U_, True, np.vstack([ref, ref[:1]])[None])


def on_hull(H, side=1, base=0.0):
    """for slab(): s = x, t = height y on one side of a body"""
    def M(x, y):
        d = H.deg(x, y, side)
        return H.pt(x, d, base), H.out(x, d), np.stack([(x - XA) / (XB - XA), ((d + 90) % 360) / 360], -1)
    return M


def round_hull(H, base=0.0):
    """for slab(): s = x, t = degrees round a body (-90 .. 270)"""
    return lambda x, d: (H.pt(x, d, base), H.out(x, d), np.stack([(x - XA) / (XB - XA), (d + 90) / 360], -1))


def on_wing(f, sd, sg):
    """for slab(): s = distance from the middle, t = part of the chord"""
    def M(q, c):
        P = f.p(q, c, sg, sd)
        a, b = f.p(q, c + 1e-3, sg, sd) - f.p(q, c - 1e-3, sg, sd), f.p(q + 1e-3, c, sg, sd) - f.p(q - 1e-3, c, sg, sd)
        n = np.cross(a, b)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        return P, n * np.where(n[..., 1:2] * sg < 0, -1, 1), _uvwing(P, sg)
    return M


def pillow(m, u, v, eu, ev, k):
    """a sheet between its joints is a little hollowed like beaten metal: only the light on it changes. u, v = -1..1 across each sheet, eu, ev = their directions"""
    m.n = m.n + k * ((u ** 3)[:, None] * eu + (v ** 3)[:, None] * ev)
    m.n /= np.linalg.norm(m.n, axis=1, keepdims=True) + 1e-12
    return m


def _cell(x, edges):
    """-1..1 across the interval of `edges` in which x lies"""
    e = np.sort(np.asarray(edges, float))
    i = np.clip(np.searchsorted(e, x), 1, len(e) - 1)
    return np.clip((x - e[i - 1]) / (e[i] - e[i - 1]), 0, 1) * 2 - 1


# ---------------------------------------------------------------- recorder: a plane is built once in its own metres and can be set down many times
class Rec:
    def __init__(s):
        s.p, s.sc, s.n, s.pose, s.lite = [], [], {}, {}, False

    def part(s, name, at, mount=None, parent=None):
        """a moving part turning about `at`; mount = fixed degrees that lay its own axes along a real hinge"""
        s.n[name] = (tuple(float(v) for v in at), mount, parent)
        return name

    def hinge(s, name, at, along, vert=False):
        """a part whose own z axis (vert: y axis) lies along a hinge line"""
        d = np.asarray(along, float) / np.linalg.norm(along)
        if vert:                                                  # lean of the upright axis: only in the plane of the body
            return s.part(name, at, (0, 0, math.degrees(math.atan2(-d[0], d[1]))))
        return s.part(name, at, (math.degrees(math.asin(-d[1])), math.degrees(math.atan2(d[0], d[2])), 0))

    def world(s, name):
        M = np.eye(4)
        while name:
            a, mt, pa = s.n[name]
            K = trs((0, 0, 0), mt or (0, 0, 0))
            K[:3, 3] = a                                          # places are plane metres, so only the last mount counts
            return K
        return M

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        if m is None or not len(m.i):
            return
        if any(np.ravel(at)) or any(np.ravel(rot)) or np.any(np.asarray(scale) != 1.0):
            m = m.move(at, rot, scale)
        s.p.append((m, mat, part, shadow))

    def dots(s, at, up, r=.006, mat="wb_rivet", color=None, part=None, mesh=None, spin=None):
        """many small heads on a surface"""
        at = np.asarray(at, float).reshape(-1, 3)
        if len(at) and not s.lite:
            s.sc.append((mesh or RIVET, mat, at, np.broadcast_to(np.asarray(up, float), at.shape), r, color, part, spin))

    def put(s, S, at, rot, node, paints, skip=()):
        S.node(node, at, rot)
        S.node(node + "_roll", parent=node)
        inv = {}
        for k, (a, mt, pa) in s.n.items():
            if k in skip:
                continue
            K = s.world(k)
            pk = np.linalg.inv(s.world(pa)) @ K if pa else K
            po = s.pose.get(k, {})
            root = f"{node}_{pa}" if pa else node + "_roll"
            if mt:
                S.node(f"{node}_{k}_m", pk[:3, 3], mt, parent=root)
                S.node(f"{node}_{k}", po.get("p", (0, 0, 0)), po.get("r", (0, 0, 0)), parent=f"{node}_{k}_m", scale=po.get("s", 1.0))
            else:
                S.node(f"{node}_{k}", pk[:3, 3] + np.asarray(po.get("p", (0, 0, 0)), float), po.get("r", (0, 0, 0)), parent=root, scale=po.get("s", 1.0))
            inv[k] = np.linalg.inv(K)
        for m, mat, part, sh in s.p:
            if part in skip:
                continue
            if part in inv:
                M = inv[part]
                m = Mesh(m.v @ M[:3, :3].T + M[:3, 3], m.i, m.n @ M[:3, :3].T, m.uv)
            S.add(m, paints.get(mat, mat), node=f"{node}_{part}" if part else node + "_roll", shadow=sh)
        for m, mat, at_, up, r, col, part, spin in s.sc:
            M = inv.get(part, np.eye(4))
            S.scatter(m, paints.get(mat, mat), at_ @ M[:3, :3].T + M[:3, 3], up=up @ M[:3, :3].T, scale=r, color=col, node=f"{node}_{part}" if part else node + "_roll", shadow=False, spin=spin)


RIVET = lathe([(1.0, 0), (.86, .34), (.5, .56), (1e-4, .62)], 7)
SCREW = lathe([(1.25, 0), (1.2, .22), (.85, .30), (.72, .16), (1e-4, .16)], 9)      # a round fastener with a sunk middle


DISK = lathe([(1.0, .02), (1e-4, .06)], 9)


# ---------------------------------------------------------------- painting
def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _fbm(h, w, cy, cx, seed, oct=4):
    """smooth noise 0..1 on h x w dots with cy x cx cells: long cells make streaks"""
    r = np.random.default_rng(seed)
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for k in range(oct):
        g = r.random((max(2, int(cy * 2 ** k)) + 1, max(2, int(cx * 2 ** k)) + 1)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= .5
    return np.clip((out / tot - .5) * 1.55 + .5, 0, 1)


GLYPH = {"R": [[(0, 0), (0, 1), (.72, 1), (1, .84), (1, .66), (.72, .48), (0, .48)], [(.45, .48), (1, 0)]], "C": [[(1, .74), (.74, 1), (.26, 1), (0, .74), (0, .26), (.26, 0), (.74, 0), (1, .26)]],
         "S": [[(1, .78), (.76, 1), (.24, 1), (0, .80), (0, .66), (.22, .52), (.78, .48), (1, .34), (1, .20), (.76, 0), (.24, 0), (0, .22)]], "1": [[(.15, .75), (.5, 1), (.5, 0)]], "9": [[(1, .55), (.24, .45), (0, .62), (0, .84), (.24, 1), (.76, 1), (1, .80), (1, .3), (.7, 0), (.1, 0)]],
         "4": [[(.72, 0), (.72, 1), (0, .3), (1, .3)]], "0": [[(.24, 0), (0, .24), (0, .76), (.24, 1), (.76, 1), (1, .76), (1, .24), (.76, 0), (.24, 0)]], "7": [[(0, 1), (1, 1), (.38, 0)]], "2": [[(0, .76), (.24, 1), (.76, 1), (1, .78), (1, .62), (0, 0), (1, 0)]], "3": [[(0, .84), (.24, 1), (.76, 1), (1, .80), (1, .66), (.72, .52), (.4, .52)], [(.72, .52), (1, .36), (1, .20), (.76, 0), (.24, 0), (0, .16)]],
         "5": [[(1, 1), (.06, 1), (0, .52), (.72, .60), (1, .40), (1, .20), (.74, 0), (.2, 0), (0, .16)]], "6": [[(.9, 1), (.35, 1), (0, .62), (0, .2), (.24, 0), (.76, 0), (1, .2), (1, .42), (.76, .58), (.1, .52)]], "8": [[(.24, .52), (0, .74), (.22, 1), (.78, 1), (1, .74), (.76, .52), (.24, .52), (0, .28), (.22, 0), (.78, 0), (1, .28), (.76, .52)]],
         "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .5), (.8, .5)]], "N": [[(0, 0), (0, 1), (1, 0), (1, 1)]], "G": [[(1, .76), (.74, 1), (.26, 1), (0, .74), (0, .26), (.26, 0), (.74, 0), (1, .24), (1, .46), (.6, .46)]], "I": [[(.5, 0), (.5, 1)]], "F": [[(0, 0), (0, 1), (1, 1)], [(0, .52), (.8, .52)]], "U": [[(0, 1), (0, .22), (.24, 0), (.76, 0), (1, .22), (1, 1)]],
         "L": [[(0, 1), (0, 0), (1, 0)]], "P": [[(0, 0), (0, 1), (.74, 1), (1, .82), (1, .62), (.74, .44), (0, .44)]], "D": [[(0, 0), (0, 1), (.68, 1), (1, .7), (1, .3), (.68, 0), (0, 0)]], "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, .5), (1, .5)]], "T": [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]], "M": [[(0, 0), (0, 1), (.5, .4), (1, 1), (1, 0)]],
         "O": [[(.24, 0), (0, .24), (0, .76), (.24, 1), (.76, 1), (1, .76), (1, .24), (.76, 0), (.24, 0)]], "W": [[(0, 1), (.25, 0), (.5, .6), (.75, 0), (1, 1)]], "A": [[(0, 0), (.5, 1), (1, 0)], [(.2, .36), (.8, .36)]], "B": [[(0, 0), (0, 1), (.7, 1), (.95, .84), (.95, .66), (.7, .52), (0, .52)], [(.7, .52), (1, .36), (1, .18), (.74, 0), (0, 0)]], "V": [[(0, 1), (.5, 0), (1, 1)]], "K": [[(0, 0), (0, 1)], [(1, 1), (.05, .45)], [(.35, .62), (1, 0)]], "X": [[(0, 0), (1, 1)], [(0, 1), (1, 0)]], "Y": [[(0, 1), (.5, .5), (1, 1)], [(.5, .5), (.5, 0)]], "/": [[(0, 0), (1, 1)]], "-": [[(.1, .5), (.9, .5)]]}


def glyphs(text, h, w, t, gap):
    """block letters drawn with straight bars: (mask 0..1 at 2 mm per dot, width in metres, margin)"""
    k, mg = 500, t
    L = len(text) * w + (len(text) - 1) * gap
    im = np.zeros((int((h + 2 * mg) * k), int((L + 2 * mg) * k)), np.uint8)
    for j, ch in enumerate(text):
        for line in GLYPH.get(ch, []):
            q = np.array([((mg + j * (w + gap) + t / 2 + a * (w - t)) * k, (mg + h - t / 2 - b * (h - t)) * k) for a, b in line])
            ring = len(q) > 2 and np.allclose(q[0], q[-1])
            d = np.diff(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            if not ring:                                          # square ends reach half a bar further
                q = np.vstack([q[0] - d[0] * t * k / 2, q[1:-1], q[-1] + d[-1] * t * k / 2])
            e = np.vstack([d[-1:] if ring else d[:1], d, d[:1] if ring else d[-1:]])
            o = np.stack([-e[:, 1], e[:, 0]], 1)
            b = o[:-1] + o[1:]
            b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
            b *= (t * k / 2 / np.clip(np.sum(b * o[1:], 1), .45, 1))[:, None]
            for i in range(len(q) - 1):
                cv2.fillConvexPoly(im, np.int32(np.array([q[i] + b[i], q[i + 1] + b[i + 1], q[i + 1] - b[i + 1], q[i] - b[i]]) * 16), 255, cv2.LINE_AA, 4)
                cv2.polylines(im, [np.int32(np.array([q[i], q[i + 1]]) * 16)], False, 255, max(1, int(t * k * .3)), cv2.LINE_AA, 4)
    return im.astype(np.float32) / 255, L, mg


class Pad:
    """a picture that is painted by the place of every dot on the aeroplane"""

    def __init__(s, w, h, base):
        s.im = np.empty((h, w, 3), np.float32)
        s.im[:] = T.rgb(base)
        s.w, s.h, s.along = w, h, 1                               # along: 1 = the air runs across the picture (bodies), 0 = down it (wings, tails)
        s.dark, s.light, s.bolt = (np.zeros((h, w), np.uint8) for _ in range(3))

    def lay(s, m, col, box_=None):
        """colour where the mask m (0..1) is; box_ = rows and columns the mask covers"""
        q = s.im if box_ is None else s.im[box_]
        a, b = np.nonzero(m.max(1) > .002)[0], np.nonzero(m.max(0) > .002)[0]
        if not len(a):
            return
        q, m = q[a[0]:a[-1] + 1, b[0]:b[-1] + 1], m[a[0]:a[-1] + 1, b[0]:b[-1] + 1, None].astype(np.float32)
        q *= 1 - m
        q += m * (T.rgb(col) if isinstance(col, str) else col)

    def seam(s, px, w=2, v=255):
        """a joint between two sheets"""
        cv2.polylines(s.dark, [np.int32(np.asarray(px) * 8)], False, int(v), w + 2, cv2.LINE_AA, 3)

    def sheets(s, i, j, seed, amt=.075, box_=None):
        """every sheet of metal has its own tone: i and j count the sheets both ways"""
        q = np.random.default_rng(seed).uniform(1 - amt, 1 + amt, (64, 64)).astype(np.float32)
        v = s.im if box_ is None else s.im[box_]
        v *= q[np.asarray(i) % 64, np.asarray(j) % 64][..., None]

    def heads(s, px, r=2.2):
        for x, y in np.asarray(px):
            cv2.circle(s.bolt, (int(x * 8), int(y * 8)), int(r * 8), 255, -1, cv2.LINE_AA, 3)

    def finish(s, seed, streak=.10, soft=.10):
        """joints, rivets, weather: returns the picture"""
        h, w = s.h, s.w
        im = s.im
        n = _fbm(h, w, 9, 14, seed, 5) - .5
        im *= (1 + soft * 1.5 * n)[..., None]
        n = (_fbm(h, w, h / 14, w / 520, seed + 1, 3) if s.along else _fbm(h, w, h / 520, w / 14, seed + 1, 3)) - .5
        im *= (1 + streak * 1.6 * n)[..., None]
        d = s.dark.astype(np.float32) / 255
        im *= (1 - .72 * d)[..., None]
        g = np.roll(d, (2, 2), (0, 1)) * (1 - d)
        im += (60 * g)[..., None]
        soot = cv2.GaussianBlur(d, (0, 0), 8) * 1.7                    # dirt gathers along the joints
        im *= (1 - .34 * np.clip(soot, 0, 1))[..., None]
        k = np.exp(-np.arange(230) / 70.0).astype(np.float32) / 9  # and the air smears it backwards, thinner and thinner
        if s.along:
            run = cv2.filter2D(d, -1, k[None], anchor=(0, 0)) * _ss(.44, .80, _fbm(h, w, 96, 3, seed + 2, 2))
        else:
            run = cv2.filter2D(d, -1, k[::-1, None].copy(), anchor=(0, 229)) * _ss(.44, .80, _fbm(h, w, 3, 130, seed + 2, 2))
        im *= (1 - .10 * np.clip(cv2.GaussianBlur(run, (0, 0), 3), 0, 1))[..., None]
        b = s.bolt.astype(np.float32) / 255
        im *= (1 - .30 * b)[..., None]
        k = np.roll(s.bolt, (-1, -1), (0, 1)).astype(np.float32) / 255 * b
        k = np.clip(k - np.roll(b, (1, 1), (0, 1)) * .75, 0, 1)
        im += (55 * k)[..., None]
        return T.done(im)


def _chips(p, mask, seed, col="#c9bda4", cells=300, k=.945):
    """bare metal where boots, hands and tools go"""
    n = _fbm(p.h, p.w, cells * p.h / p.w, cells, seed, 3)
    n += .35 * (_fbm(p.h, p.w, 7, 14, seed + 1, 2) - .5)
    n = n * .75 + mask.astype(np.float32) * .25
    on = _ss(.05, .3, mask)
    p.lay(_ss(k - .035, k, n) * on * .5, "#4a4438")
    p.lay(_ss(k, k + .035, n) * on * .92, col)


def _waves(x, t, seed, n1, tilt=.22, long=.30, ph=0.0):
    """the soft bands of the home pattern: a signed number, positive = brown"""
    r = np.random.default_rng(seed)
    q = 0
    for k in range(3):
        a, b, c = r.uniform(.25, .62), r.uniform(.2, .55), r.uniform(0, 6.28)
        q = q + np.sin(2 * PI * (a * x * (1 if k % 2 else -1) + b * t) + c) * (.55 / (1 + .4 * k))
    return np.sin(2 * PI * (long * x + tilt * t) + ph + n1 * q)


def camo_gf(x, z):
    """green and brown seen from above, over the wings"""
    return _waves(x, z, 5, 1.05, .27, .20, .9)


def camo_body(x, y, z):
    """the same pattern running up the sides of the body and over its back"""
    return _waves(x, z * (1.25 - .55 * np.clip(y, -1, 1)), 8, .95, .20, .36, 2.9)


def splinter(x, z):
    """the raider's pattern seen from above: straight-edged slabs; positive = the darker green"""
    s = np.where(z >= 0, 1.0, -1.0)
    a, k = np.abs(z), np.where(z >= 0, 0, .55)
    zig = lambda x0, amp, per: amp * (np.abs(((x - x0) / per) % 2 - 1) * 2 - 1)
    e = [1.05 + k * .9 + zig(.4 * s, .34, 1.1), 2.15 + k * .6 + zig(-.3 * s, .40, 1.25) - .16 * x, 3.05 + k + zig(.2, .30, .95) + .18 * x, 4.25 + k * .3 + zig(-.1 * s, .36, 1.3)]
    d = np.stack([a - q for q in e])
    j = np.argmin(np.abs(d), 0)
    n = (d > 0).sum(0) + (z < 0)
    return np.where(n % 2 == 0, 1, -1) * np.abs(np.take_along_axis(d, j[None], 0)[0])


GF = dict(g="#3b6839", b="#92714e", low="#c0e2da", red="#d02a26", white="#f6f2e6", blue="#1f4496", yellow="#f7bd22", code="#e2e5de")
RF = dict(g="#41604a", b="#8fa088", low="#9fd0ee", yellow="#fbc01c", black="#1f2023", white="#f6f4ea")
CW, CL = .42, .60                                                 # width and height of the squadron letters
RND = (-2.93, .10, .41)                                           # roundel on the body: x, y, radius
CROSS = (-2.95, .12, .42)


def _xyz(H, w, h):
    """x, y, z and the angle for every dot of a body's picture (worked out at half size)"""
    x = XA + (np.arange(w // 2) + .5) / (w // 2) * (XB - XA)
    a = (1 - (np.arange(h // 2) + .5) / (h // 2)) * 360 - 90
    P = np.empty((h // 2, w // 2, 3), np.float32)
    for r0 in range(0, h // 2, 128):
        P[r0:r0 + 128] = H.pt(x[None], a[r0:r0 + 128, None])
    return [cv2.resize(P[..., k], (w, h), interpolation=cv2.INTER_LINEAR) for k in range(3)]


def _bodypx(w, h):
    return lambda x, deg: np.stack(np.broadcast_arrays((np.asarray(x, float) - XA) / (XB - XA) * w, (1 - ((np.asarray(deg, float) + 90) % 360) / 360) * h), -1)


def _bodyseams(p, H, px, rings, longs, r=2.2):
    """joints round the body [(x, deg from, deg to)] and along it [(x from, x to, y, side)], each with two rows of rivets"""
    for x, a, b in rings:
        A = np.linspace(a, b, 60)
        L = np.linalg.norm(np.diff(H.pt(x, A), axis=0), axis=1).sum()
        for a0, a1 in _split(a, b):
            p.seam(px(np.full(40, x), np.linspace(a0, a1, 40)), 3)
        B = np.linspace(a, b, max(3, int(L / .045)))
        for d in (-.022, .022):
            p.heads(px(np.full(len(B), x + d), B), r)
    for x0, x1, y, side in longs:
        X = np.linspace(x0, x1, 40)
        dg = H.deg(X, y, side)
        p.seam(px(X, dg), 3)
        X = np.linspace(x0, x1, max(3, int(abs(x1 - x0) / .045)))
        for d in (-.022, .022):
            p.heads(px(X, H.deg(X, y + d, side)), r)


def _bodysheets(p, X, joints, seed):
    """a slightly different tone for every sheet between the joints of a body"""
    a = (1 - (np.arange(p.h) + .5) / p.h)[:, None] * 360 - 90
    p.sheets(np.digitize(X, sorted(j[0] for j in joints[0])), np.digitize(a + 0 * X, (-52, 0, 32, 90, 148, 180, 232)), seed)


def _split(a, b):
    """an angle range cut where the picture's edge lies (270 degrees)"""
    c = [q for q in (-90, 270) if a < q < b]
    e = [a, *c, b]
    return [(u + (1e-3 if u in c else 0), v - (1e-3 if v in c else 0)) for u, v in zip(e[:-1], e[1:])]


def _panel(p, px, H, x0, x1, y0, y1, side, screws=True):
    """a small hatch with rounded corners on the side of the body"""
    q = W.rpoly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], .03, 5)
    q = np.vstack([q, q[:1]])
    p.seam(px(q[:, 0], H.deg(q[:, 0], q[:, 1], side)), 3)
    if screws:
        i = .022
        e = W.dense([(x0 + i, y0 + i), (x1 - i, y0 + i), (x1 - i, y1 - i), (x0 + i, y1 - i)], .06, True)
        p.heads(px(e[:, 0], H.deg(e[:, 0], e[:, 1], side)), 2.0)


def _sidemask(p, X, Y, Z, side, x0, y0, m, L, mg, h):
    """lays a letter mask on one side of the body, readable from outside; x0 = the middle"""
    a = (X - x0 if side > 0 else x0 - X) + L / 2 + mg
    b = h + mg - (Y - y0) - h / 2
    k = cv2.remap(m, a * 500 - .5, b * 500 - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return k * ((Z > 0) if side > 0 else (Z < 0))


def _exhaust_stain(p, X, Y, Z, ye, x0, L, drop, seed):
    """soot blown back from the exhausts along both sides"""
    d = np.clip(x0 - X, 0, None)
    yc = ye - drop * d - .05 * d * d * .3
    n = _fbm(p.h, p.w, 170, 9, seed, 3)
    k = np.exp(-((Y - yc) / (.055 + .075 * d)) ** 2) * np.exp(-d / L) * (X < x0 + .02) * (.45 + 1.0 * n)
    p.lay(np.clip(k * .95, 0, .86), "#3b3029")
    k = np.exp(-((Y - yc) / (.022 + .030 * d)) ** 2) * np.exp(-d / (L * .8)) * (d > .05) * (.3 + .9 * n)
    p.lay(np.clip(k * .55, 0, .5), "#a59a88")


GF_JOINTS = ([(.145, -90, 270), (-2.46, -90, 270), (-3.56, -90, 270), (-4.20, -90, 270), (-.52, -80, 32), (-.52, 148, 260), (-1.98, -60, 24), (-1.98, 156, 240), (-1.44, -62, 24)],
               [(-2.9, .14, y, s) for y in (-.36,) for s in (1, -1)] + [(-4.7, -2.46, .40, s) for s in (1, -1)] + [(-1.98, -.52, .14, 1)])


# hatches that stand proud of the body: x, x, y, y, side
GF_HATCH = ((-1.30, -1.04, .20, .35, 1), (-1.46, -.72, -.02, .43, -1), (-4.12, -3.88, -.10, .06, 1), (-.36, .02, -.02, .26, 1), (-.36, .02, .04, .24, -1), (-4.60, -4.32, .00, .11, 1), (-4.60, -4.32, .00, .11, -1), (.42, .72, -.24, -.08, 1), (1.20, 1.50, -.24, -.08, -1))
RF_HATCH = ((-3.95, -3.66, .06, .26, 1), (-3.95, -3.66, .06, .26, -1), (-1.72, -1.42, -.30, -.04, -1), (-.36, .02, -.05, .20, 1), (1.30, 1.62, .02, .13, 1), (1.30, 1.62, .02, .13, -1))
CV = .032                                                         # the engine covers stand so far off the skin


def tex_gf_body(main="#5f6b41", w=4096, h=2048, sig=""):
    """the fighter's body: camouflage, roundels, code letters, joints, rivets, soot"""
    H, C = GF_HULL, GF
    X, Y, Z = _xyz(H, w, h)
    p = Pad(w, h, C["g"])
    f = camo_body(X, Y, Z)
    p.lay(_ss(-.05, .05, f), C["b"])
    p.im *= (1 + .05 * np.clip(Y + .1, -.5, 1))[..., None]          # the sun has bleached the back
    a = (1 - (np.arange(h) + .5) / h)[:, None] * 360 - 90            # pale belly
    dg = np.abs(((a + 90 + 180) % 360) - 180) + 2.2 * np.sin(X * 2.1) + 1.4 * np.sin(X * 5.3 + 1)
    p.lay(1 - _ss(55, 56.2, dg), C["low"])
    del dg, f
    _bodysheets(p, X, GF_JOINTS, 61)
    col = lambda a, b: np.s_[:, int((a - XA) / (XB - XA) * w):int((b - XA) / (XB - XA) * w)]
    for s in (1, -1):
        x0, y0, R = RND
        c_ = col(x0 - R - .05, x0 + R + .05)
        on = (Z[c_] > 0) if s > 0 else (Z[c_] < 0)
        d = np.hypot(X[c_] - x0, Y[c_] - y0)
        for r, c in ((1.0, "yellow"), (.80, "blue"), (.52, "white"), (.26, "red")):
            p.lay((1 - _ss(R * r - .0016, R * r + .0016, d)) * on, C[c], c_)
        for text, xc_ in (("RC", x0 + R + .05 + CW + .03), ("S", x0 - R - .06 - CW / 2)):
            m, L, mg = glyphs(text, CL, CW, .082, .06)
            c_ = col(xc_ - .56, xc_ + .56)
            p.lay(_sidemask(p, X[c_], Y[c_], Z[c_], s, xc_, .11, m, L, mg, CL) * .97, C["code"], c_)
        m, L, mg = glyphs("R1940", .105, .062, .015, .018)
        c_ = col(-4.65, -3.9)
        p.lay(_sidemask(p, X[c_], Y[c_], Z[c_], s, -4.28, .23, m, L, mg, .105), "#26262a", c_)
    px = _bodypx(w, h)
    _bodyseams(p, H, px, *GF_JOINTS)
    for x0, x1, y0, y1, s in GF_HATCH:
        _panel(p, px, H, x0, x1, y0, y1, s, False)
    _exhaust_stain(p, X, Y, Z, .125, 1.66, 1.55, .035, 71)
    for x, y, s in ((-.17, .30, 1), (-1.1, -.10, -1), (-.17, .28, -1)):        # small stencil lines
        for j, n_ in enumerate((.12, .09, .11)):
            X_ = np.linspace(x - n_ / 2, x + n_ / 2, 14)
            q = px(X_, H.deg(X_, y - j * .018, s))
            for a_, b_ in zip(q[::2], q[1::2]):
                cv2.line(p.im, tuple(int(v) for v in a_), tuple(int(v) for v in b_), tuple(T.rgb("#d8d4c0").tolist()), 2, cv2.LINE_AA)
    k = np.exp(-((X + .9) / .75) ** 2) * np.exp(-((Y - .33) / .16) ** 2) * (Z < 0) + .55 * np.exp(-((X + 1.9) / .5) ** 2) * np.exp(-((Y + .30) / .2) ** 2) + .5 * np.exp(-((X - 2.03) / .05) ** 2) + .45 * np.exp(-((np.abs(Y - .285)) / .03) ** 2) * (X > .1)
    _chips(p, np.clip(k, 0, 1), 21)
    oil = np.exp(-((Y + .52) / .13) ** 2) * _ss(1.9, .6, X) * _ss(-3.2, -.4, X) * _fbm(h, w, 120, 6, 33, 3)      # oil along the belly
    p.lay(np.clip(oil * .75, 0, .6), "#4b4033")
    return p.finish(41, .020)


def _plan(w, h, x0, x1, z0, z1):
    """x and z for every dot of a surface seen from above, nose up"""
    x = x1 - (np.arange(h) + .5) / h * (x1 - x0)
    z = z0 + (np.arange(w) + .5) / w * (z1 - z0)
    return np.meshgrid(z.astype(np.float32), x.astype(np.float32))[::-1]


def _wingseams(p, s, off, fr, qs, spans=(), up=True, hatch=(), r=2.0):
    """joints of a wing: along the span at parts of the chord, across it at distances q, with rivets; hatch = (q0, q1, f0, f1)"""
    px = lambda x, z: np.stack([(np.asarray(z) + WZ) / (2 * WZ) * p.w, off + (WX[1] - np.asarray(x)) / (WX[1] - WX[0]) * (p.h / 2)], -1)
    X = lambda q, f: s.le(q) - f * (s.le(q) - s.te(q))
    for side in (1, -1):
        for f, a, b in fr:
            q = np.linspace(a, b, 60)
            p.seam(px(X(q, f), side * q), 2)
            q = np.arange(a, b, .05)
            for d in (-.022, .022):
                p.heads(px(X(q, f) + d, side * q), r)
        for q in qs:
            f = np.linspace(.0, 1, 40)
            p.seam(px(X(np.full(40, q), f), np.full(40, side * q)), 2)
            c = float(s.le(np.array(q)) - s.te(np.array(q)))
            f = np.arange(.03, .97, .05 / c)
            for d in (-.022, .022):
                p.heads(px(X(np.full(len(f), q), f), side * np.full(len(f), q + d)), r)
        for q0, q1, f0, f1 in hatch:
            x0, x1 = float(X(np.array((q0 + q1) / 2), f1)), float(X(np.array((q0 + q1) / 2), f0))
            e = W.rpoly([(x0, q0), (x1, q0), (x1, q1), (x0, q1)], .035, 5)
            p.seam(px(*np.vstack([e, e[:1]]).T * np.array([[1], [side]])), 3)
            e = W.dense([(x0 + .02, q0 + .02), (x1 - .02, q0 + .02), (x1 - .02, q1 - .02), (x0 + .02, q1 - .02)], .06, True)
            p.heads(px(e[:, 0], side * e[:, 1]), 2.3)
    return px


def _wingsheets(p, s, X, Z, fr, qs, seed):
    """a slightly different tone for every sheet of a wing, above and below"""
    p.along = 0
    q = np.clip(np.abs(Z), .3, s.b - .05)
    i, j = np.digitize(np.abs(Z), qs) + 8 * (Z > 0), np.digitize(s.frac(q, X), [f[0] for f in fr])
    for k in (0, 1):
        p.sheets(i, j, seed + k, .07, np.s_[p.h // 2 * k:p.h // 2 * (k + 1), :])


def _win(X, Z, x0, z0, r, rz=None):
    """rows and columns of a seen-from-above picture round a place"""
    a, b = np.nonzero(np.abs(X[:, 0] - x0) < r)[0], np.nonzero(np.abs(Z[0] - z0) < (rz or r))[0]
    return slice(a[0], a[-1] + 1), slice(b[0], b[-1] + 1)


def _ring(p, X, Z, x0, z0, rs, bx_):
    """round markings: rs = [(radius, colour)] from the outside in"""
    a, b = _win(X, Z, x0, z0, rs[0][0] + .02)
    d = np.hypot(X[a, b] - x0, Z[a, b] - z0)
    for r, c in rs:
        p.lay(1 - _ss(r - .002, r + .002, d), c, np.s_[bx_[0].start + a.start:bx_[0].start + a.stop, b])


def _smoke(p, X, Z, n, x0, z0, w, L, off):
    """powder smoke blown back over and under the wing behind a gun"""
    a, b = _win(X, Z, x0 - 1.0, z0, 1.05, .32)
    d = np.clip(x0 - X[a, b], 0, None)
    k = np.exp(-((Z[a, b] - z0) / (w + .05 * d)) ** 2) * np.exp(-d / L) * (.3 + n[a, b])
    p.lay(np.clip(k * .28, 0, .3), "#3d3833", np.s_[a, b])
    p.lay(np.clip(k * .55, 0, .5), "#3d3833", np.s_[off + a.start:off + a.stop, b])


def _cross(a, b, L, t, e):
    """masks of a plain straight-armed cross: (white edge along the arms, black)"""
    s = lambda v, k: 1 - _ss(k - .0016, k + .0016, np.abs(v))
    return np.maximum(s(a, t + e) * s(b, L), s(b, t + e) * s(a, L)), np.maximum(s(a, t) * s(b, L), s(b, t) * s(a, L))


GUNS = (2.05, 2.55, 3.12, 3.92)                                   # the four guns of each wing: distance from the middle
GF_Q, GF_FR = (1.12, 1.90, 2.72, 3.55, 4.30), ((.13, .6, 4.95), (.40, .6, 4.6), (.66, .6, 4.5))
RF_Q, RF_FR = (1.10, 1.85, 2.70, 3.45, 4.35), ((.16, .6, 4.65), (.42, .6, 4.6), (.68, .6, 4.6))


def tex_gf_wing(main="#5f6b41", w=4096, h=2048, sig=""):
    """both wings of the fighter, upper side in the upper half of the picture, underside below"""
    C, s = GF, GF_WING
    p = Pad(w, h, C["g"])
    X, Z = _plan(w, h // 2, WX[0], WX[1], -WZ, WZ)
    a, b = np.s_[0:h // 2, :], np.s_[h // 2:h, :]
    p.lay(_ss(-.05, .05, camo_gf(X, Z)), C["b"], a)
    p.lay(np.ones_like(X), C["low"], b)
    for sd in (1, -1):
        _ring(p, X, Z, -.42, sd * 3.42, ((.60, C["blue"]), (.255, C["red"])), a)
        _ring(p, X, Z, -.40, sd * 3.62, ((.54, C["blue"]), (.36, C["white"]), (.18, C["red"])), b)
    q = np.abs(Z)
    _wingsheets(p, s, X, Z, GF_FR, GF_Q, 65)
    for sd in (0, 1):                                              # where nobody may step: thin dark lines
        r = np.s_[h // 2 * sd:h // 2 * (sd + 1), :]
        p.lay((np.abs(q - 1.36) < .005) * (X < .30) * (X > -1.42) * .85 * (sd == 0), "#26241f", r)
    _wingseams(p, s, 0, GF_FR, GF_Q, hatch=((2.0, 2.6, .17, .37), (2.85, 3.42, .43, .63), (3.66, 4.18, .17, .37), (1.42, 1.72, .45, .62)))
    px = _wingseams(p, s, h // 2, ((.13, .6, 4.95), (.44, .6, 4.6)), (1.12, 2.72, 3.3, 4.30), hatch=((1.98, 2.62, .17, .37), (2.8, 3.24, .50, .68), (3.66, 4.18, .17, .37)))
    for sd in (1, -1):                                             # split flaps under the wing
        Q = np.linspace(.62, 2.88, 40)
        p.seam(px(s.le(Q) - .80 * (s.le(Q) - s.te(Q)), sd * Q), 4)
        for q_ in (.62, 2.88):
            p.seam(px(np.linspace(float(s.te(np.array(q_))), float(s.le(np.array(q_)) - .8 * (s.le(np.array(q_)) - s.te(np.array(q_)))), 5), np.full(5, sd * q_)), 4)
    n = _fbm(h // 2, w, 6, 420, 55, 3)
    for qs in GUNS:                                                # powder smoke behind the guns
        for sd in (1, -1):
            _smoke(p, X, Z, n, float(s.le(np.array(qs))), sd * qs, .030, .55, h // 2)
    d = np.clip(-.9 - X, 0, None) * (X < -.9)
    p.lay(np.clip(np.exp(-((Z - 2.3) / .30) ** 2) * (X < -.95) * .35 * (.4 + n), 0, .4), "#54483a", b)
    top = np.zeros((h, w), np.float32)
    top[a] = np.clip(1.15 * np.exp(-((q - .95) / .30) ** 2) * _ss(-1.75, -1.1, X) * np.where(Z < 0, 1, .62) + .9 * np.exp(-((s.le(np.clip(q, 0, 5.08)) - X) / .035) ** 2) * (q > .7) + .22 * np.exp(-((q - 2.3) / .35) ** 2) * np.exp(-((X + .05) / .22) ** 2), 0, 1)
    top[b] = np.clip(.6 * np.exp(-((s.le(np.clip(q, 0, 5.08)) - X) / .03) ** 2) + .4 * np.exp(-((q - 1.5) / .3) ** 2), 0, 1)
    _chips(p, top, 23)
    mud = np.exp(-((q - .95) / .35) ** 2) * (X < .1) * (Z < 0) * _fbm(h // 2, w, 30, 100, 61, 3)
    p.lay(np.clip(mud * .75 - .15, 0, .5), "#6b5a42", a)
    return p.finish(43, .018)


def _tailpads(p, w):
    k = int(round(3.6 / TS)), int(round(1.32 / TS))
    X, Z = _plan(k[0], k[1], TT[1], TT[1] + 1.32, -1.8, 1.8)
    up, lo = np.s_[0:k[1], 0:k[0]], np.s_[k[1] + 10:2 * k[1] + 10, 0:k[0]]
    f = int(round(1.8 / TS))
    fx = TF[0] + (np.arange(f) + .5) * TS
    fy = TF[1] + (f - np.arange(f) - .5) * TS
    FX, FY = np.meshgrid(fx.astype(np.float32), fy.astype(np.float32))
    return X, Z, FX, FY, up, lo, np.s_[2 * k[1] + 20:2 * k[1] + 20 + f, 0:f]


def _uvtail(P, sg):
    """uv of the tailplane in the tail picture"""
    r = 600 if sg > 0 else 1210
    return np.stack([(P[..., 2] + 1.8) / TS / 2048, 1 - (r - (P[..., 0] - TT[1]) / TS) / 2048], -1)


def _uvfin(P, sg):
    f = int(round(1.8 / TS))
    return np.stack([(P[..., 0] - TF[0]) / TS / 2048, 1 - (1220 + f - (P[..., 1] - TF[1]) / TS) / 2048], -1)


def _uvwing(P, sg):
    v = (P[..., 0] - WX[0]) / (WX[1] - WX[0])
    return np.stack([(P[..., 2] + WZ) / (2 * WZ), (.5 if sg > 0 else 0) + .5 * v], -1)


def _tailseams(p, tp, fin, fr, qs, ys):
    for off in (0, 610):
        px = lambda x, z: np.stack([(np.asarray(z) + 1.8) / TS, off + 600 - (np.asarray(x) - TT[1]) / TS], -1)
        for sd in (1, -1):
            for f in fr:
                q = np.linspace(.1, tp.b * .96, 40)
                p.seam(px(tp.le(q) - f * (tp.le(q) - tp.te(q)), sd * q), 2)
                q = np.arange(.12, tp.b * .95, .05)
                p.heads(px(tp.le(q) - f * (tp.le(q) - tp.te(q)) + .02, sd * q), 2)
            for q in qs:
                f = np.linspace(0, 1, 26)
                p.seam(px(tp.le(np.full(26, q)) - f * (tp.le(np.full(26, q)) - tp.te(np.full(26, q))), np.full(26, sd * q)), 2)
                p.heads(px(tp.le(np.full(26, q)) - f * (tp.le(np.full(26, q)) - tp.te(np.full(26, q))), np.full(26, sd * q + .02)), 2)
    f0 = int(round(1.8 / TS))
    px = lambda x, y: np.stack([(np.asarray(x) - TF[0]) / TS, 1220 + f0 - (np.asarray(y) - TF[1]) / TS], -1)
    for y in ys:
        f = np.linspace(0, 1, 30)
        x = fin.le(np.full(30, y)) - f * (fin.le(np.full(30, y)) - fin.te(np.full(30, y)))
        p.seam(px(x, np.full(30, y)), 2)
        p.heads(px(x, np.full(30, y + .02)), 2)
    return px


def tex_gf_tail(main="#5f6b41", n=2048, sig=""):
    """tailplane above and below, fin and rudder with the red, white and blue flash"""
    C = GF
    p = Pad(n, n, C["g"])
    X, Z, FX, FY, up, lo, fi = _tailpads(p, n)
    p.lay(_ss(-.05, .05, _waves(X, Z, 12, .9, .42, .5, 1.0)), C["b"], up)
    p.lay(np.ones_like(X), C["low"], lo)
    p.lay(_ss(-.05, .05, _waves(FX, FY, 15, .9, .55, .45, 1.2)), C["b"], fi)
    b = lambda a, c: _ss(a - .0015, a + .0015, FX) * (1 - _ss(c - .0015, c + .0015, FX)) * (FY > .30)
    for k, c in enumerate(("blue", "white", "red")):
        p.lay(b(-4.70 + .17 * k, -4.70 + .17 * (k + 1)), C[c], fi)
    px = _tailseams(p, GF_TP, GF_FIN, (.16, .40), (.45, .95, 1.35), (.62, .86, 1.10, 1.28))
    p.seam(px([-4.98, -4.98], [.25, .95]), 3)                     # trim tab
    p.seam(px([-4.98, -5.4], [.95, .95]), 3)
    k = np.zeros((n, n), np.float32)
    k[up] = np.exp(-((GF_TP.le(np.clip(np.abs(Z), 0, 1.74)) - X) / .03) ** 2)
    _chips(p, k, 27)
    return p.finish(47, .018)


RF_JOINTS = ([(.147, -90, 270), (-2.42, -90, 270), (-3.52, -90, 270), (-4.16, -90, 270), (-1.86, -70, 22), (-1.86, 158, 250), (-1.18, -70, 22), (-1.18, 158, 250), (-.5, -80, 28), (-.5, 152, 260)],
               [(-2.9, .147, y, s) for y in (-.34,) for s in (1, -1)] + [(-4.7, -2.42, .30, s) for s in (1, -1)])


def tex_rf_body(main="#a6cbe2", w=4096, h=2048, sig=""):
    """the raider's body: green back, pale blue sides, yellow nose, black crosses, a yellow number"""
    H, C = RF_HULL, RF
    X, Y, Z = _xyz(H, w, h)
    p = Pad(w, h, C["low"])
    edge = .375 + .035 * np.sin(X * 3.1) + .02 * np.sin(X * 7.7 + 1) - .05 * _ss(-3.2, -4.7, X) + .05 * (_fbm(h, w, 26, 52, 81, 3) - .5)
    k = _ss(-.012, .012, Y - edge)
    p.lay(k, C["g"])
    p.lay(k * _ss(-.012, .012, splinter(X * 1.25 + .3, Z * 2.6 + 1.7)), C["b"])
    m = _fbm(h, w, 30, 60, 83, 3)                                 # soft clouds of green on the sides
    p.lay(_ss(.60, .74, m) * _ss(-.18, .30, Y) * (1 - k) * .55 * (X < .1), "#6f8478")
    p.lay(_ss(.145, .149, X), C["yellow"])
    _bodysheets(p, X, RF_JOINTS, 63)
    col = lambda a, b: np.s_[:, int((a - XA) / (XB - XA) * w):int((b - XA) / (XB - XA) * w)]
    for s in (1, -1):
        x0, y0, L = CROSS
        c_ = col(x0 - L - .1, x0 + L + .1)
        on = (Z[c_] > 0) if s > 0 else (Z[c_] < 0)
        a, b = _cross(X[c_] - x0, Y[c_] - y0, L, .088, .040)
        p.lay(a * on, C["white"], c_)
        p.lay(b * on, C["black"], c_)
        c_ = col(-2.6, -1.7)
        for t, c_c in ((.110, C["black"]), (.074, C["yellow"])):
            q, L_, mg = glyphs("7", .52 + (t - .074), .36 + (t - .074), t, .05)
            p.lay(_sidemask(p, X[c_], Y[c_], Z[c_], s, -2.16, .09, q, L_, mg, .52 + (t - .074)), c_c, c_)
    px = _bodypx(w, h)
    _bodyseams(p, H, px, *RF_JOINTS)
    for x0, x1, y0, y1, s in RF_HATCH:
        _panel(p, px, H, x0, x1, y0, y1, s, False)
    _exhaust_stain(p, X, Y, Z, -.16, 1.62, 1.55, .02, 73)
    k = np.exp(-((X + .9) / .75) ** 2) * np.exp(-((Y - .33) / .16) ** 2) * (Z < 0) + .7 * np.exp(-((X - 1.97) / .06) ** 2) + .7 * np.exp(-((Y - .17) / .035) ** 2) * (X > .1) + .6 * np.exp(-((X - .15) / .03) ** 2)
    _chips(p, np.clip(k, 0, 1), 25)
    oil = np.exp(-((Y + .47) / .13) ** 2) * _ss(1.9, .6, X) * _ss(-3.2, -.4, X) * _fbm(h, w, 120, 6, 35, 3)
    p.lay(np.clip(oil * .75, 0, .6), "#4b4033")
    return p.finish(51, .022)


def tex_rf_wing(main="#4c5d47", w=4096, h=2048, sig=""):
    """both wings of the enemy: splinter pattern and crosses above, pale blue with bigger crosses below"""
    C, s = RF, RF_WING
    p = Pad(w, h, C["g"])
    X, Z = _plan(w, h // 2, WX[0], WX[1], -WZ, WZ)
    a, b = np.s_[0:h // 2, :], np.s_[h // 2:h, :]
    p.lay(_ss(-.012, .012, splinter(X, Z)), C["b"], a)
    p.lay(np.ones_like(X), C["low"], b)
    for sd in (1, -1):
        for bx_, L, t, e in ((a, .40, .10, .028), (b, .46, .115, .050)):
            i, j = _win(X, Z, -.36, sd * 3.55, L + .05)
            u, v = _cross(X[i, j] + .36, Z[i, j] - sd * 3.55, L, t, e)
            p.lay(u, C["white"], np.s_[bx_[0].start + i.start:bx_[0].start + i.stop, j])
            p.lay(v, C["black"], np.s_[bx_[0].start + i.start:bx_[0].start + i.stop, j])
    q = np.abs(Z)
    _wingsheets(p, s, X, Z, RF_FR, RF_Q, 67)
    p.lay((np.abs(q - 1.30) < .005) * (X < .30) * (X > -1.2) * .85, "#26241f", a)
    px = _wingseams(p, s, 0, RF_FR, RF_Q, hatch=((2.0, 2.5, .22, .50), (1.35, 1.65, .5, .66)))
    for sd in (1, -1):                                             # the slat along the outer nose
        Q = np.linspace(2.72, 4.42, 30)
        p.seam(px(s.le(Q) - .155 * (s.le(Q) - s.te(Q)), sd * Q), 5)
        for q_ in (2.72, 4.42):
            p.seam(px(np.array([float(s.le(np.array(q_))), float(s.le(np.array(q_)) - .155 * (s.le(np.array(q_)) - s.te(np.array(q_))))]), np.full(2, sd * q_)), 5)
    px = _wingseams(p, s, h // 2, ((.16, .6, 4.65), (.45, .6, 4.6)), (1.10, 2.70, 3.45, 4.35), hatch=((2.0, 2.5, .22, .50), (3.0, 3.35, .5, .66)))
    for sd in (1, -1):
        Q = np.linspace(.62, 2.84, 40)
        p.seam(px(s.le(Q) - .76 * (s.le(Q) - s.te(Q)), sd * Q), 4)
    n = _fbm(h // 2, w, 6, 420, 57, 3)
    x0 = float(s.le(np.array(2.25)))
    for sd in (1, -1):
        _smoke(p, X, Z, n, x0, sd * 2.25, .04, .7, h // 2)
    top = np.zeros((h, w), np.float32)
    top[a] = np.clip(1.1 * np.exp(-((q - .95) / .28) ** 2) * _ss(-1.6, -1.0, X) * np.where(Z < 0, 1, .6) + .9 * np.exp(-((s.le(np.clip(q, 0, 4.78)) - X) / .035) ** 2) * (q > .7), 0, 1)
    top[b] = np.clip(.6 * np.exp(-((s.le(np.clip(q, 0, 4.78)) - X) / .03) ** 2), 0, 1)
    _chips(p, top, 29)
    return p.finish(53, .020)


def tex_rf_tail(main="#a6cbe2", n=2048, sig=""):
    """the raider's tail: green tailplane, pale fin, yellow rudder; no other sign"""
    C = RF
    p = Pad(n, n, C["low"])
    X, Z, FX, FY, up, lo, fi = _tailpads(p, n)
    p.lay(np.ones_like(X), C["g"], up)
    p.lay(_ss(-.012, .012, splinter(X * 1.3 + 5.0, Z * 1.9)), C["b"], up)
    m = _fbm(*FX.shape, 9, 9, 85, 4)
    p.lay(_ss(.52, .66, m + .30 * (FY - .8)) * .75 * (FX > -4.70), "#657a68", fi)
    p.lay(1 - _ss(-4.7205, -4.7195, FX), C["yellow"], fi)
    px = _tailseams(p, RF_TP, RF_FIN, (.18, .42), (.45, .95, 1.30), (.60, .84, 1.06))
    p.seam(px([-5.06, -5.06], [.10, .78]), 3)
    k = np.zeros((n, n), np.float32)
    k[up] = np.exp(-((RF_TP.le(np.clip(np.abs(Z), 0, 1.58)) - X) / .03) ** 2)
    _chips(p, k, 31)
    return p.finish(49, .020)


# ---------------------------------------------------------------- the two airframes as numbers
GF_HULL = Hull([(2.10, .385, -.385, 0, .385, 2, 2), (1.95, .403, -.435, 0, .400, 2.05, 2.05), (1.7, .435, -.520, 0, .428, 2.2, 2.2), (1.2, .485, -.610, -.01, .470, 2.3, 2.3), (.6, .528, -.680, -.02, .512, 2.4, 2.5), (.1, .565, -.705, -.03, .545, 2.4, 2.9), (-.45, .605, -.71, -.04, .57, 2.4, 3.6),
                  (-1.1, .625, -.71, -.04, .62, 2.4, 3.4), (-1.8, .61, -.69, -.03, .80, 2.35, 2.6), (-2.4, .565, -.63, .0, .81, 2.3, 2.3), (-3.0, .475, -.50, .04, .735, 2.2, 2.15), (-3.7, .35, -.33, .09, .62, 2.1, 2.1), (-4.3, .215, -.16, .14, .53, 2.1, 2.0), (-4.75, .085, -.03, .19, .47, 2, 2)])
RF_HULL = Hull([(2.06, .372, -.405, -.01, .365, 2.2, 2.2), (1.85, .415, -.525, -.02, .398, 2.4, 2.4), (1.55, .450, -.595, -.03, .425, 2.7, 2.6), (1.0, .505, -.650, -.04, .462, 3.0, 2.8), (.3, .558, -.670, -.05, .490, 3.1, 3.0), (-.3, .595, -.665, -.05, .53, 3.0, 3.6),
                  (-1.1, .625, -.67, -.05, .62, 3.0, 3.4), (-1.75, .605, -.65, -.04, .75, 2.9, 2.8), (-2.3, .55, -.58, -.01, .77, 2.7, 2.5), (-3.0, .455, -.44, .04, .70, 2.5, 2.3), (-3.8, .315, -.25, .12, .59, 2.3, 2.2), (-4.35, .20, -.10, .17, .52, 2.2, 2.1), (-4.75, .08, .0, .2, .46, 2, 2)])
_el = lambda q, b: np.sqrt(np.clip(1 - (np.asarray(q, float) / b) ** 2, 0, 1))
_ip = lambda *p: PchipInterpolator(*np.array(p, float).T)
GF_WING = Foil(5.10, lambda q: .26 * 2.34 * _el(q, 5.10), lambda q: -.74 * 2.34 * _el(q, 5.10), lambda q: -.555 + np.maximum(0, np.asarray(q, float) - .75) * .112, lambda q: .130 - .012 * np.asarray(q, float), uv=_uvwing)
_tp = lambda q, b, r: np.sqrt(np.clip(1 - np.clip((np.asarray(q, float) - (b - r)) / r, 0, 1) ** 2, 0, 1))      # rounding of a square tip: 1 inside, 0 at the end
RF_WING = Foil(4.80, lambda q: .60 - .066 * np.asarray(q, float) - .20 * (1 - _tp(q, 4.80, .26)), lambda q: -1.55 + .170 * np.asarray(q, float) + .24 * (1 - _tp(q, 4.80, .26)), lambda q: -.52 + np.maximum(0, np.asarray(q, float) - .7) * .118, lambda q: (.135 - .009 * np.asarray(q, float)) * (.10 + .90 * _tp(q, 4.80, .26)), uv=_uvwing)
XR = -4.72                                                        # where rudder and elevators turn
GF_TP = Foil(1.76, lambda q: -4.62 + .62 * _el(q, 1.76), lambda q: -4.62 - .52 * _el(q, 1.76), lambda q: .33 + 0 * np.asarray(q, float), lambda q: .10 - .01 * np.asarray(q, float), 0.0, uv=_uvtail)
RF_TP = Foil(1.60, lambda q: -4.06 - .13 * np.asarray(q, float) - .16 * (1 - _tp(q, 1.6, .22)), lambda q: -5.12 + .06 * np.asarray(q, float) + .16 * (1 - _tp(q, 1.6, .22)), lambda q: .60 + 0 * np.asarray(q, float), lambda q: (.095 - .008 * np.asarray(q, float)) * (.1 + .9 * _tp(q, 1.6, .22)), 0.0, uv=_uvtail)
_fl = lambda f: (lambda q: f(np.clip(np.asarray(q, float), f.x[0], f.x[-1])))
GF_FIN = Foil(1.44, _fl(_ip((-.04, -4.55), (.30, -3.64), (.5, -3.86), (.7, -4.02), (.9, -4.14), (1.1, -4.27), (1.24, -4.39), (1.34, -4.51), (1.41, -4.65), (1.44, -4.80))),
                _fl(_ip((-.04, -4.92), (.08, -5.16), (.3, -5.32), (.55, -5.37), (.8, -5.34), (1.0, -5.27), (1.16, -5.17), (1.28, -5.07), (1.37, -4.96), (1.42, -4.87), (1.44, -4.81))), lambda q: 0 * np.asarray(q, float), lambda q: .080 + 0 * np.asarray(q, float), 0.0, True, _uvfin)
RF_FIN = Foil(1.32, _fl(_ip((-.02, -4.55), (.30, -3.66), (.5, -3.88), (.8, -4.10), (1.05, -4.28), (1.20, -4.40), (1.28, -4.50), (1.32, -4.64))),
                _fl(_ip((-.02, -4.96), (.06, -5.16), (.25, -5.31), (.6, -5.34), (.95, -5.28), (1.15, -5.20), (1.25, -5.10), (1.30, -4.98), (1.32, -4.86))), lambda q: 0 * np.asarray(q, float), lambda q: .085 + 0 * np.asarray(q, float), 0.0, True, _uvfin)


def _sill(x, end, top):
    """the lower edge of the cockpit's opening: level, then rising to the back `top` at `end`"""
    a, b = end
    t = np.clip((a - np.asarray(x, float)) / (a - b), 0, 1.6)
    return SILL + (top - SILL) * t ** 1.5


GF_SILL, RF_SILL = lambda x: _sill(x, (-1.82, -2.44), .80), lambda x: _sill(x, (-1.74, -2.30), .755)
XO = -.50                                                         # front end of the opening


# ---------------------------------------------------------------- materials
def _sig(*f):
    """changes when the painters or the shapes they paint on change"""
    src = "".join(inspect.getsource(q) for q in (Hull.pt, Hull.deg, Foil.p, Pad, _ss, _fbm, glyphs, _chips, _waves, camo_gf, camo_body, splinter, _xyz, _bodypx, _bodyseams, _split, _panel, _sidemask, _exhaust_stain, _plan, _wingseams, _win, _ring, _smoke, _cross, _tailpads, _tailseams, _bodysheets, _wingsheets))
    H = [np.round([q(x) for q in h.f for x in np.linspace(-4.7, 2.0, 12)], 5).tolist() for h in (GF_HULL, RF_HULL)]
    s = [np.round([q(np.linspace(.3, w.b * .99, 9)) for q in (w.le, w.te)], 5).tolist() for w in (GF_WING, RF_WING, GF_TP, RF_TP, GF_FIN, RF_FIN)]
    return hashlib.md5((src + repr((H, s, GF, RF, GLYPH, RND, CROSS, CW, CL, GF_JOINTS, RF_JOINTS, GF_Q, GF_FR, RF_Q, RF_FR, GUNS, GF_HATCH, RF_HATCH))).encode()).hexdigest()[:10]


def tex_inner(base="#7f9168", n=1024, seed=91):
    """the inside of the body: primer paint, small ribs, rivets, scuffs"""
    im = T.rgb(base) * (.86 + .22 * T.noise(n, 6, seed, 5) + .05 * T.strokes(n, 500, 120, 5, .2, 1.0, seed + 1))[..., None]
    for k in range(4):
        y = k * n // 4 + 6
        im[y:y + 5] *= .62
        im[y + 5:y + 8] *= 1.22
        for x in range(10, n, 32):
            cv2.circle(im, (x, y + 20), 5, T.hx(base, .55), -1, cv2.LINE_AA)
            cv2.circle(im, (x - 1, y + 18), 2, T.hx(base, 1.5), -1, cv2.LINE_AA)
    k = np.clip((T.noise(n, 14, seed + 2, 5) - .78) * 9, 0, 1)[..., None]
    return T.done(im * (1 - .8 * k) + T.rgb("#b7bbb4") * .8 * k)


def tex_board(base="#2b2c31", n=512, seed=93):
    """black crackle paint of the instrument board"""
    im = T.rgb(base) * (.80 + .34 * T.noise(n, 60, seed, 3) + .20 * T.noise(n, 7, seed + 1, 3))[..., None]
    return T.done(im)


def tex_burnt(base="#7b5a48", n=512, seed=95, dark="#3c3134", light="#a98a70", blue=.6):
    """exhaust metal that has been red hot: brown, blue and grey patches"""
    f = T.noise(n, 5, seed, 5)
    im = T.paint(base, dark, light, f)
    k = np.clip((T.noise(n, 6, seed + 1, 4) - .58) * 5, 0, 1)[..., None] * blue
    return T.done(im * (1 - k) + T.rgb("#5f6f8c") * k)


def tex_comb(base="#4b4c50", n=512, k=16):
    """honeycomb of a radiator"""
    im = np.zeros((n, n, 3), np.float32)
    im[:] = T.rgb("#17161a")
    s = n / k
    for a in range(-1, k + 1):
        for b in range(-1, k + 1):
            cv2.circle(im, (int((b + .5 * (a % 2) + .5) * s), int((a + .5) * s)), int(s * .52), T.hx(base, 1.0), 3, cv2.LINE_AA)
    return T.done(im)


def _tick(im, c, r0, r1, a, col, w):
    s, k = math.sin(math.radians(a)), math.cos(math.radians(a))
    cv2.line(im, (int((c[0] + s * r0) * 8), int((c[1] - k * r0) * 8)), (int((c[0] + s * r1) * 8), int((c[1] - k * r1) * 8)), col, int(w), cv2.LINE_AA, 3)


def _word(im, text, x, y, h, w, t, col):
    """block letters on a dial, x = middle"""
    m, L, mg = glyphs(text, h, w, t, w * .28)
    k = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    a, b = int(x - k.shape[1] / 2), int(y - k.shape[0] / 2)
    q = im[b:b + k.shape[0], a:a + k.shape[1]]
    q *= 1 - k[..., None]
    q += k[..., None] * T.rgb(col)


DIAL = dict(engine=((512, 512), 500), fuel=((1280, 256), 248), speed=((1792, 256), 248), height=((1280, 768), 248), clock=((1792, 768), 248))
A0, AF, AR0, AR1 = -130, 60, 74, 130                              # degrees of the big gauge: zero, full power, start and end of the red zone


def tex_dials(base="#17181c", sig=""):
    """the faces of the instruments: a big engine gauge with a green and a red zone, a fuel gauge that is red when empty, speed, height, clock"""
    im = np.zeros((1024, 2048, 3), np.float32)
    im[:] = T.rgb(base)
    cream, green, red = [tuple(T.rgb(c).tolist()) for c in ("#fbf3da", "#3fbf5a", "#e8372a")]
    arc = lambda c, r, a, b, col, w: cv2.ellipse(im, c, (r, r), 0, a - 90, b - 90, col, w, cv2.LINE_AA)
    c, R = DIAL["engine"]
    arc(c, 448, A0 + 95, AF + 6, green, 38)
    arc(c, 448, AR0, AR1, red, 44)
    for k in range(27):
        a = A0 + (AF - A0) / 20 * k
        if a <= AR1 + 1:
            _tick(im, c, 372 if k % 5 == 0 else 408, 470, a, cream, 15 if k % 5 == 0 else 7)
    for k in range(6):
        a = math.radians(A0 + (AF - A0) / 4 * k)
        if k < 6 and math.degrees(a) <= AR1:
            _word(im, str(k), c[0] + math.sin(a) * 296, c[1] - math.cos(a) * 296, .125, .085, .021, "#fbf3da")
    _word(im, "ENGINE", c[0], c[1] + 304, .062, .038, .0112, "#fbf3da")      # low, clear of the red hub and of the 0 and the 5
    _word(im, "POWER", c[0], c[1] + 384, .050, .034, .009, "#d8cda8")
    c, R = DIAL["fuel"]
    arc(c, 214, -120, -62, red, 30)
    arc(c, 214, -10, 120, green, 22)
    for k in range(9):
        _tick(im, c, 176 if k % 2 == 0 else 196, 228, -120 + 30 * k, cream, 9 if k % 2 == 0 else 5)
    _word(im, "0", c[0] - 124, c[1] + 56, .062, .042, .011, "#fbf3da")
    _word(im, "4", c[0] + 124, c[1] + 56, .062, .042, .011, "#fbf3da")
    _word(im, "FUEL", c[0], c[1] + 164, .050, .033, .009, "#fbf3da")
    c, R = DIAL["speed"]
    for k in range(25):
        _tick(im, c, 172 if k % 3 == 0 else 200, 228, 14 * k, cream, 9 if k % 3 == 0 else 4)
    for k, t in enumerate(("0", "1", "2", "3", "4", "5", "6", "7")):
        a = math.radians(42 * k)
        _word(im, t, c[0] + math.sin(a) * 138, c[1] - math.cos(a) * 138, .056, .038, .010, "#fbf3da")
    c, R = DIAL["height"]
    for k in range(50):
        _tick(im, c, 180 if k % 5 == 0 else 204, 228, 7.2 * k, cream, 9 if k % 5 == 0 else 4)
    for k in range(10):
        a = math.radians(36 * k)
        _word(im, str(k), c[0] + math.sin(a) * 146, c[1] - math.cos(a) * 146, .052, .036, .0095, "#fbf3da")
    c, R = DIAL["clock"]
    cv2.ellipse(im, c, (150, 150), 0, 0, 180, tuple(T.rgb("#8a5a34").tolist()), -1, cv2.LINE_AA)      # a little horizon: earth below, sky above
    cv2.ellipse(im, c, (150, 150), 0, 180, 360, tuple(T.rgb("#5f9fd0").tolist()), -1, cv2.LINE_AA)
    cv2.line(im, (c[0] - 160, c[1]), (c[0] + 160, c[1]), cream, 9, cv2.LINE_AA)
    for k in range(12):
        _tick(im, c, 186, 226, 30 * k, cream, 9 if k % 3 == 0 else 5)
    return T.done(im)


def tex_glow(c="#ff3a24", n=256):
    """soft round light on black, for adding"""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    k = np.clip(1 - np.hypot(x, y), 0, 1) ** 2.2
    return np.clip(k[..., None] * T.rgb(c), 0, 255).astype(np.uint8)


def tex_disc(tip="#f3bd2c", n=1024, seed=97):
    """a running propeller: a thin veil with three blade ghosts (clear front edge, long soft wake); the yellow shows only at the ends of the ghosts, never as a ring. Near the hub the steel cuffs smear into a denser grey"""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    r, a = np.hypot(x, y), np.degrees(np.arctan2(x, -y))         # degrees from the top the way the blades turn
    d = (a + 60) % 120 - 60
    f = np.exp(-np.abs(d / np.where(d > 0, 9.0, 30.0)) ** 1.7)
    q = np.random.default_rng(seed).uniform(-1, 1, 64)
    q = np.convolve(np.r_[q[-3:], q, q[:3]], [.1, .2, .4, .2, .1], "same")[3:-3]
    brush = 1 + .10 * np.interp(r * 63, np.arange(64), q)         # fine rings
    body = _ss(.14, .30, r) * (1 - _ss(.965, .995, r))
    root = _ss(.24, .27, r) * (1 - _ss(.31, .42, r))
    al = ((.09 + .37 * f) * (1 - .35 * _ss(.70, .97, r)) + .17 * root) * brush * body
    m = (_ss(.875, .90, r) * _ss(.25, .75, f) * .35)[..., None]
    c = T.rgb("#373d4a") + (T.rgb("#7d858f") - T.rgb("#373d4a")) * root[..., None]
    c = c * (1 - m) + T.rgb(tip) * m
    return np.dstack([np.clip(c, 0, 255), np.clip(al, 0, 1) * 255]).astype(np.uint8)


def tex_smear(front=8.0, wake=26.0, alpha=.62, tip="#f3bd2c", n=1024):
    """a propeller that runs down: three blades that can be told apart, each with a soft wake behind it"""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    r, a = np.hypot(x, y), np.degrees(np.arctan2(x, -y))
    d = (a + 60) % 120 - 60
    own = np.degrees(np.arctan2(.082, np.maximum(r, .05))) * np.interp(r, [.15, .3, .6, .9, 1], [.55, .9, 1, .9, .6])      # half a blade, seen from the middle
    e = np.maximum(np.abs(d) - own, 0) / np.where(d > 0, front, wake)
    f = np.exp(-e ** 1.5)
    al = alpha * f * _ss(.14, .20, r) * (1 - _ss(.975, .998, r)) * (1 - _ss(34, 56, np.abs(d)))
    m = (_ss(.885, .905, r) * _ss(.15, .6, f))[..., None]
    c = T.rgb("#26272d") * (1 - m) + T.rgb(tip) * m
    return np.dstack([np.clip(c, 0, 255), np.clip(al, 0, 1) * 255]).astype(np.uint8)


def tex_fire(n=256, seed=131):
    """exhaust flame from its root (bottom) to its tip (top): blue, pale, yellow, orange, with licks that reach up unevenly"""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n
    v, a = 1 - y, 2 * PI * x
    g = np.random.default_rng(seed)
    ph = g.uniform(0, 2 * PI, 4)
    lick = .5 * np.sin(2 * a + ph[0] + 2.2 * v) + .3 * np.sin(3 * a + ph[1] - 3.0 * v) + .2 * np.sin(5 * a + ph[2] + 4.0 * v)
    t = np.clip(v + .085 * lick * _ss(.02, .30, v), 0, 1)
    at = [0, .12, .20, .28, .46, .68, .92]                        # a little blue deep in the pipe, then yellow and orange
    c = np.array([T.rgb(q) for q in ("#3a55d6", "#6f7fe0", "#f0c9a0", "#ffe08a", "#ffb930", "#ff8416", "#e8480c")], float)
    return np.stack([np.interp(t, at, c[:, k]) for k in range(3)], 2).clip(0, 255).astype(np.uint8)


def tex_lens(edge="#0f4a33", mid="#2b8560", light="#9fdcbc", n=128):
    """coloured glass of a wing-tip lamp: dark round the foot, a soft light spot on its crown"""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    r = np.hypot(x, y)
    c = T.rgb(edge) + (T.rgb(mid) - T.rgb(edge)) * (1 - _ss(.35, .98, r))[..., None]
    c = c + (T.rgb(light) - c) * (.75 * np.exp(-(np.hypot(x - .10, y + .12) / .26) ** 2))[..., None]
    return np.clip(c, 0, 255).astype(np.uint8)


def _skins(S, who, g, k):
    """the painted skins of one plane"""
    body, wing, tail = (tex_gf_body, tex_gf_wing, tex_gf_tail) if who == "gf" else (tex_rf_body, tex_rf_wing, tex_rf_tail)
    c = GF if who == "gf" else RF
    S.mat(f"wb_{who}_body", "#ffffff", g(who + "_body", body, "#6b6a44" if who == "gf" else c["low"], 4096, 2048, k), 1.0, .68, .02, bump=.72)
    S.mat(f"wb_{who}_wing", "#ffffff", g(who + "_wing", wing, "#6b6a44" if who == "gf" else "#66745c", 4096, 2048, k), 1.0, .68, .02, bump=.72)
    S.mat(f"wb_{who}_tail", "#ffffff", g(who + "_tail", tail, "#6b6a44" if who == "gf" else c["low"], 2048, k), 1.0, .68, .02, bump=.72)
    S.mat(f"wb_{who}_low", "#ffffff", g(who + "_low", F.tex_skin, c["low"], 1024, 91, True, .35, 3), 1.6, .68, .02, bump=.55)
    S.mat(f"wb_{who}_top", "#ffffff", g(who + "_top", F.tex_skin, c["g"], 1024, 92, True, .35, 3), 1.6, .68, .02, bump=.55)


def mats(S, who="gf"):
    """the materials of one plane (gf or rf) and the shared ones; safe to call more than once"""
    g, k = lambda n, fn, *a: T.get(S.texdir, "wb_" + n, fn, *a), _sig()
    if f"wb_{who}_body" not in S.mats:
        _skins(S, who, g, k)
    if "wb_black" in S.mats:
        return
    S.mat("wb_yellow", "#ffffff", g("yellow", F.tex_skin, RF["yellow"], 1024, 93, True, .4, 3), 1.6, .30, .05, bump=.55)
    S.mat("wb_inner", "#ffffff", g("inner", tex_inner, "#7f9168"), .9, .72, bump=.40)
    S.mat("wb_innerg", "#ffffff", g("innerg", tex_inner, "#7d8a8c", 1024, 92), .9, .72, bump=.40)
    S.mat("wb_board", "#ffffff", g("board", tex_board, "#2b2c31"), .30, .7, bump=.35)
    S.mat("wb_dials", "#ffffff", g("dials", tex_dials, "#17181c", k + hashlib.md5(inspect.getsource(_word).encode()).hexdigest()[:6]), 1.0, .92)
    S.mat("wb_burnt", "#ffffff", g("burnt", tex_burnt, "#7b5a48"), .35, .48, .45, bump=.25)
    S.mat("wb_comb", "#ffffff", g("comb", tex_comb, "#6d6a62"), .30, .6, .3, bump=.5)
    S.mat("wb_disc", "#ffffff", g("disc9", tex_disc, "#efcb66"), 1.0, .7, alpha=.995)
    S.mat("wb_blur1", "#ffffff", g("blur1b", tex_smear, 7.0, 24.0, .60), 1.0, .7, alpha=.995)
    S.mat("wb_blur2", "#ffffff", g("blur2b", tex_smear, 3.5, 13.0, .88), 1.0, .7, alpha=.995)
    for n, c, r, m in (("black", "#232328", .42, .05), ("hole", "#0f0e12", .95, 0), ("gap", "#2a2c28", .9, 0), ("tip", "#f3b92c", .45, 0), ("steel", "#9aa2aa", .32, .7), ("alu", "#c6ccd1", .34, .6), ("iron", "#4d5057", .45, .5), ("rivet", "#ffffff", .42, .25), ("rubber", "#26252a", .9, 0), ("hub", "#aeb7bc", .4, .4),
                       ("leather", "#7c4a2c", .62, 0), ("cream", "#e9dfc2", .88, 0), ("cushion", "#4c5a3c", .92, 0), ("brass", "#d8a645", .26, .8), ("red", "#c62f28", .5, 0), ("knobr", "#d8372c", .3, 0), ("map", "#e8dcb4", .9, 0), ("mapb", "#7fa7a0", .9, 0), ("needle", "#fffaf0", .4, 0), ("rim", "#6d737a", .35, .6), ("hose", "#7a6a50", .8, 0),
                       ("dkgreen", "#33402f", .4, .05), ("white", "#efece2", .5, 0), ("copper", "#c4703f", .3, .7), ("frame", "#46583b", .5, .05), ("frameg", "#4a5a47", .5, .05), ("wood", "#8c5a30", .6, 0), ("seat", "#6a4a34", .75, 0), ("mirror", "#c4d6e4", .05, .9)):
        S.mat("wb_" + n, c, rough=r, metal=m)
    S.mat("wb_head", "#ffffff", rough=.26, metal=.10)
    S.mat("wb_glass", "#dff2fa", rough=.05, metal=0, alpha=.10)
    S.mat("wb_glassb", "#cfe6ee", rough=.05, metal=0, alpha=.17)
    S.mat("wb_spin", "#2f313c", rough=.52, metal=.30)
    S.mat("wb_spinb", "#454853", rough=.52, metal=.30)
    S.mat("wb_ring", "#e6dcb8", rough=.36)
    S.mat("wb_back", "#7f868e", rough=.36, metal=.45)
    S.mat("wb_sping", "#34462f", rough=.52, metal=.30)
    S.mat("wb_blade", "#2a2b32", rough=.30, metal=.10)
    S.mat("wb_plate", "#3d4047", rough=.40, metal=.45)
    S.mat("wb_trough", "#a87a12", rough=.6)
    S.mat("wb_roll", "#5a3a28", rough=.55)
    S.mat("wb_stub", "#ffffff", g("stub3", tex_burnt, "#625d59", 512, 95, "#46403c", "#7d736a", .35), .35, .66, .30, bump=.25)
    S.mat("wb_soot", "#ffffff", g("soot2", tex_burnt, "#302c2b", 512, 96, "#221f1f", "#463d38", .15), .35, .75, .15, bump=.25)
    S.mat("wb_shine", "#ffffff", rough=.1, alpha=.34, kind="flat")
    S.mat("wb_reflect", "#c8f4e4", rough=.05, alpha=.30)
    S.mat("wb_lampoff", "#5e1512", rough=.18)
    S.mat("wb_lampon", "#ff3524", rough=.2, emit=2.2)
    S.mat("wb_lampglow", "#ffffff", g("lampglow", tex_glow, "#ff3a24"), 1.0, kind="glow", emit=1.0, alpha=.85)
    S.mat("wb_navr", "#ff4030", rough=.15, emit=.5)
    S.mat("wb_navg", "#35e080", rough=.15, emit=.5)
    S.mat("wb_navw", "#fff6e0", rough=.2, emit=.6)
    S.mat("wb_lensg", "#ffffff", g("lensg", tex_lens, "#0f4a33", "#2b8560", "#9fdcbc"), 1.0, .10)
    S.mat("wb_lensr", "#ffffff", g("lensr", tex_lens, "#5a1410", "#b8372a", "#ffc0ae"), 1.0, .10)
    S.mat("wb_fire", "#ffffff", g("fire2", tex_fire), 1.0, kind="flat", emit=1.15)
    S.mat("wb_wire", "#3a3a40", rough=.5, metal=.4)


# ---------------------------------------------------------------- building blocks
def _disc(r, seg=20):
    """a flat round plate facing +x"""
    a = np.linspace(0, 2 * PI, seg, endpoint=False)
    V = np.vstack([[0, 0, 0], np.stack([0 * a, np.cos(a) * r, np.sin(a) * r], 1)])
    k = np.arange(seg)
    return Mesh(V, np.stack([0 * k, 1 + k, 1 + (k + 1) % seg], 1), np.tile([1., 0, 0], (seg + 1, 1)))


def _xt(prof, seg=22):
    """(radius, x) pairs turned round the x axis, in any order: always outward"""
    p = np.asarray(prof, float)
    a = np.linspace(0, 2 * PI, seg + 1)
    P = np.stack([np.repeat(p[:, 1:2], seg + 1, 1), np.outer(p[:, 0], np.cos(a)), np.outer(p[:, 0], np.sin(a))], 2)
    mid = np.stack([np.full(len(p), p[:, 1].mean()), 0 * p[:, 0], 0 * p[:, 0]], 1)[:, None]
    m = grid(P, wrap=True, out=mid)
    m.uv = np.stack([np.repeat(p[:, 1:2], seg + 1, 1), np.outer(np.full(len(p), p[:, 0].max()), a)], 2).reshape(-1, 2)
    return m


def _bar(R, pts, w=.02, h=.02, mat="wb_frame", part=None):
    """square bars along a chain of points"""
    for a, b in zip(pts[:-1], pts[1:]):
        R.add(strut(a, b, w, h, .003), mat, part=part)


def _band(path, w, th=.005, side=(0, 0, 1)):
    """a flat strap along a path; side = the way its width runs"""
    p, s = np.asarray(path, float), np.asarray(side, float)
    t = np.gradient(p, axis=0)
    n = np.cross(t, s)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    P = np.stack([p - s * w / 2 - n * th / 2, p + s * w / 2 - n * th / 2, p + s * w / 2 + n * th / 2, p - s * w / 2 + n * th / 2, p - s * w / 2 - n * th / 2], 1)
    return sheet(P).flat().outward(p.mean(0)) if len(p) < 3 else grid(P, out=p[:, None])


def _strap(R, path, w, th, side, mat, part=None, out=None):
    """a flat bar with crisp edges along a path: w wide along `side`, th thick; out = a point it bends round"""
    p, s = np.asarray(path, float), np.asarray(side, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    s = np.broadcast_to(s, p.shape)
    s = s - t * np.sum(s * t, 1, keepdims=True)
    s = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-12)
    n = np.cross(t, s)
    a, b = s * w / 2, n * th / 2
    c = min(w, th) * .22                                          # small broken edges that catch the light
    q = [(-w / 2 + c, th / 2), (w / 2 - c, th / 2), (w / 2, th / 2 - c), (w / 2, -th / 2 + c), (w / 2 - c, -th / 2), (-w / 2 + c, -th / 2), (-w / 2, -th / 2 + c), (-w / 2, th / 2 - c)]
    ring = np.array([p + s * u + n * v for u, v in q])            # 8 x points
    for k in range(8):
        R.add(grid(np.stack([ring[k], ring[(k + 1) % 8]], 1), out=p[:, None]), mat, part=part)
    for i, sg in ((0, -1), (-1, 1)):
        c_ = ring[:, i]
        m = Mesh(np.vstack([c_.mean(0), c_]), [[0, 1 + j, 1 + (j + 1) % 8] for j in range(8)])
        R.add(m if m.n[0] @ t[i] * sg > 0 else back(m), mat, part=part)


def _plate(poly, th, up, uv=None):
    """a flat piece from an outline of 3D points (nearly flat), th thick, `up` = its outer side"""
    q, up = np.asarray(poly, float), np.asarray(up, float) / np.linalg.norm(up)
    a = np.cross(up, [1, 0, 0] if abs(up[0]) < .8 else [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    p2 = np.stack([q @ a, q @ b], 1)
    if np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]) < 0:
        q, p2 = q[::-1], p2[::-1]
    t = np.array(kit.earclip(p2))
    f = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
    if np.sum(f @ up) < 0:
        t = t[:, ::-1]
    n = len(q)
    m = Mesh(q + up * th, t, np.tile(up, (n, 1))) + Mesh(q, t[:, ::-1], np.tile(-up, (n, 1)))
    k = np.arange(n)
    j = (k + 1) % n
    V = np.stack([q[k], q[j], q[j] + up * th, q[k] + up * th], 1).reshape(-1, 3)
    o = k[:, None] * 4
    return m + Mesh(V, np.vstack([o + [0, 1, 2], o + [0, 2, 3]])).outward(q.mean(0) + up * th / 2)


def _open(sill, end):
    """how far a point lies inside the cockpit's opening (corner rounded)"""
    r = .07

    def g(v):
        a, b = v[:, 1] - sill(v[:, 0]), XO - v[:, 0]
        d = np.minimum(a, b)
        c = (a < r) & (b < r)
        return np.where(c, r - np.hypot(r - a, r - b), d)
    return g


def _back_end(H, sill, end):
    """where the rising edge of the opening meets the back of the body"""
    x = np.linspace(end - .06, end + .10, 641)
    return float(x[np.argmax(H.f[3](x) - sill(x) > 0)])


def _rimline(H, sill, end, off=0.0, away=0.0):
    """the edge of the opening: from the back on the right side round the front to the back on the left; away = so far outside the opening"""
    r = .07
    xe = _back_end(H, sill, end)
    x = np.r_[xe + .0008, xe + .006, xe + .016, np.linspace(xe + .032, XO - r, 34)]
    a = np.r_[0 * x, np.linspace(0, PI / 2, 7)[1:-1]]
    X, Y = np.r_[x, XO - r + r * np.sin(a[len(x):])], np.r_[sill(x), SILL + r - r * np.cos(a[len(x):])]
    X, Y = X + away * np.sin(a), Y - away * np.cos(a)
    d0 = float(H.deg(XO, SILL + r))
    f = H.pt(XO + away, np.linspace(d0, 180 - d0, 21), off)
    return np.vstack([H.at(X, Y, 1, off), f, H.at(X, Y, -1, off)[::-1]])


def _arch(x, w, yb, yt, a, p=2.6):
    """point of a round hood: a = 0 right foot, 90 top, 180 left foot"""
    t = np.radians(np.asarray(a, float))
    c, q = np.cos(t), np.sin(t)
    r = (np.abs(c) ** p + np.abs(q) ** p + 1e-12) ** (-1 / p)
    return np.stack(np.broadcast_arrays(x, yb + (np.asarray(yt) - yb) * r * q, w * r * c), -1)


# ---------------------------------------------------------------- cockpit
def _dial(R, z, y, r, face, needle=None, ang=0):
    """an instrument: thick rim, painted face set back, hand"""
    c, k = DIAL[face]
    x = XP - .012
    P = lambda m, mt, part=None: R.add(m, mt, (x, y, z), part=part)
    big = r > .06
    n, t, c_ = 96 if big else 48, r * .10 + .003, r * 1.06          # everything round in the same n steps, so that no edge saws through another
    v, u = np.radians(np.linspace(-8, 180, 8 if big else 6)), np.linspace(0, 2 * PI, n + 1)
    ring = lambda q, x_: np.stack([np.broadcast_to(np.asarray(x_, float)[:, None], (len(q), n + 1)), np.outer(q, np.cos(u)), np.outer(q, np.sin(u))], 2)
    G = ring(c_ + t * np.cos(v), -t * np.sin(v))                  # the round front half of the rim, standing on the board
    m = grid(G, None, True, ring([c_], [0]))
    m.uv = np.stack(np.broadcast_arrays(v[:, None] * t, u[None] * c_), -1).reshape(-1, 2)
    P(m, "wb_rim")
    m = back(_disc(r * 1.02, n))
    m.uv = np.stack([(c[0] + m.v[:, 2] / r * k) / 2048, 1 - (c[1] - m.v[:, 1] / r * k) / 1024], 1)
    P(m.move((-.004, 0, 0)), "wb_dials")
    if needle:
        R.add(_hand(r * .80), "wb_needle", (x - .012, y, z), (ang, 0, 0))
        R.add(_xt([(r * .13, .004), (r * .13, -.006), (1e-4, -.008)], 20), "wb_steel", (x - .012, y, z))


def _hand(L, w=.11):
    """a dial hand pointing up"""
    p = np.array([(-w * .30, -.22), (w * .30, -.22), (w * .42, .0), (w * .30, .72), (0, 1.0), (-w * .30, .72), (-w * .42, .0)]) * L
    return _plate(np.stack([0 * p[:, 0], p[:, 1], p[:, 0]], 1), .004, (-1, 0, 0))


def _cockpit(R, H, sill, end, who):
    """seat, belts, walls with levers, board with dials, stick, pedals"""
    A = R.add
    g = _open(sill, end)
    inner = "wb_inner" if who == "gf" else "wb_innerg"
    lite = R.lite
    xs = np.linspace(-2.06, -.30, 8 if lite else 26)
    ang = np.linspace(-90, 270, 25 if lite else 61)
    P = H.pt(xs[:, None], ang[None], -.035)
    wall = back(grid(P, np.stack(np.broadcast_arrays(xs[:, None], np.radians(ang)[None] * .6), -1), True, np.stack([xs, H.f[2](xs), 0 * xs], 1)[:, None]))
    A(cutm(wall, lambda v: -g(v) - .02)[0], inner, shadow=False)
    for x in (-.32, -1.94):                                       # closed in front and behind
        q = H.pt(x, np.linspace(0, 360, 41)[:-1], -.03)
        q[:, 1] = np.minimum(q[:, 1], .50 if x < -1 else .53)
        m = Mesh(np.vstack([[x, -.05, 0], q]), [[0, 1 + k, 1 + (k + 1) % 40] for k in range(40)])
        A(m if (m.n[0, 0] > 0) == (x < -1) else back(m), inner, shadow=False)
    hx = SEAT[0]
    A(bx(-1.93, -.34, -.545, -.50, -.45, .45, .006), inner)
    # deck behind the pilot, under the rear glass
    X = np.linspace(-1.92, _back_end(H, sill, end) + .004, 12)
    zs = np.abs(H.at(X, sill(X) - .036, 1, -.03)[:, 2])
    A(grid(np.stack([np.stack([X, sill(X) - .036, zs * k], 1) for k in (1, .5, 0, -.5, -1)], 1), None, to=(0, 1, 0)), "wb_black")
    # seat
    red = "wb_leather" if who == "rf" else "wb_seat"
    A(bx(hx - .25, hx + .22, -.15, -.11, -.23, .23, .015), red)
    A(pebble(.44, .10, .42, 5, 14 if lite else 20, 6 if lite else 10), "wb_cushion", (hx, -.07, 0))
    back_ = W.rpoly([(-.24, 0), (.24, 0), (.23, .52), (.13, .66), (-.13, .66), (-.23, .52)], .08, 4)
    t = lambda q, x0: np.stack([x0 - q[:, 1] * .10, q[:, 1] - .15, q[:, 0]], 1)
    A(_plate(t(back_, hx - .27), .025, (-1, -.10, 0)), red)
    A(pebble(.07, .50, .36, 5, 14 if lite else 20, 6 if lite else 10), "wb_cushion", (hx - .275, .15, 0), (0, 0, 5.5))
    if lite:
        A(pebble(.10, .17, .24, 4, 10, 6), "wb_leather", (-1.76, .74, 0))
        A(bx(XP, XP + .03, -.02, .52, -.44, .44, .01), "wb_board")
        return
    for s in (-1, 1):
        w_ = W.rpoly([(hx - .28, -.14), (hx + .20, -.14), (hx + .20, -.02), (hx - .06, .06), (hx - .30, .22)], .05, 4)
        A(_plate(np.c_[w_, np.full(len(w_), s * .225)], .016, (0, 0, s)), red)
        A(tube([(hx - .33, .30, s * .17), (-1.90, -.10 + .2, s * .22)], .012, 6), "wb_steel")
        A(tube([(hx - .10, -.13, s * .20), (hx - .14, -.50, s * .24)], .014, 6), "wb_steel")
        A(_band(W.crv([(-1.70, .62, s * .06), (-1.60, .56, s * .085), (hx - .245, .30, s * .10), (hx - .23, .06, s * .13), (hx - .10, .0, s * .17)], 6), .042), "wb_cream")
        A(_band(W.crv([(hx - .20, -.03, s * .235), (hx - .06, .0, s * .20), (hx + .08, .005, s * .10)], 5), .042, side=(.45, 0, .9 * s)), "wb_cream")
        for q in ((hx - .245, .24, s * .105), (hx - .02, .005, s * .17)):
            A(box(.018, .055, .055, .006, False), "wb_brass", q)
    A(_plate(np.array([(-1.82, y, z) for z, y in W.rpoly([(-.20, .30), (.20, .30), (.19, .62), (.10, .82), (-.10, .82), (-.19, .62)], .07, 5)]), .02, (-1, 0, 0)), "wb_iron")      # armour behind the head
    A(pebble(.10, .17, .25, 4, 18, 9), "wb_leather", (-1.745, .73, 0))
    A(studs_x([(-1.796, .73 + a, b) for a in (-.05, .05) for b in (-.10, .10)], .010, 1), "wb_brass")
    # radio and a strapped map case on the deck
    y0 = float(sill(-2.05)) - .03
    A(box(.20, .11, .30, .015), "wb_iron", (-2.05, y0 - .02, .04), (0, 0, -14))
    for k in range(3):
        A(xc(.020, .02, 10), "wb_cream", (-1.945, y0 + .06, -.04 + k * .08))
    # ribs and long bars of the shell
    for x in (-.74, -1.02, -1.62):
        d = float(H.deg(x, min(SILL, float(sill(x))) - .03))
        q = H.pt(x, np.linspace(d, -180 - d, 41), -.048)
        A(tube(q, .013, 5, caps=False), inner)
    for s in (1, -1):
        for y in (.31, .08, -.20):
            x = np.linspace(-1.92, -.36, 14)
            A(tube(H.at(x, np.full(14, y), s, -.046), .009, 5, caps=False), inner)
    q = W.crv(H.at(np.linspace(-1.85, -.40, 8), np.array([.20, .21, .20, .22, .21, .20, .21, .21]), 1, -.055), 4)      # pipes and wires on the walls
    A(tube(q, .008, 5), "wb_copper")
    A(tube(q + [0, -.030, 0], .007, 5), "wb_brass")
    A(tube(W.crv(H.at(np.linspace(-1.80, -.42, 6), np.array([-.05, -.03, -.06, -.02, -.04, .0]), -1, -.056), 4), .008, 5), "wb_hose")
    for x in (-.55, -.9, -1.5):
        A(bx(x - .008, x + .008, .155, .225, .50, .565, .003), "wb_steel")
    # left wall: throttle box, trim wheel, a rack of signal cartridges
    A(_plate(np.array([(-.82 + math.cos(a) * r, .13 + math.sin(a) * r, -.505) for a, r in [(v, .125) for v in np.linspace(.35, PI - .35, 12)]] + [(-.94, .05, -.505), (-.70, .05, -.505)]), .03, (0, 0, 1)), "wb_black")
    A(tube([(-.82 + math.cos(a) * .10, .13 + math.sin(a) * .10, -.472) for a in np.linspace(.5, PI - .5, 12)], .004, 4), "wb_brass")
    R.part("throttle", (-.82, .13, -.462))
    A(tube([(-.82, .13, -.462), (-.815, .22, -.462), (-.80, .30, -.450)], .009, 7), "wb_steel", part="throttle")
    A(zc(.022, .07, 12), "wb_knobr", (-.80, .305, -.435), part="throttle")
    A(zc(.020, .022, 12), "wb_brass", (-.82, .13, -.462), part="throttle")
    A(tube([(-.86, .13, -.470), (-.90, .21, -.466)], .007, 6), "wb_steel")
    A(sphere(.016, 10, 7), "wb_yellow", (-.902, .22, -.466))
    A(W.torus(.085, .011, 26, 7), "wb_black", (-1.12, .0, -.485))
    for k in range(3):
        a = k * PI / 3
        A(rod((-1.12 - math.cos(a) * .08, -math.sin(a) * .08, -.485), (-1.12 + math.cos(a) * .08, math.sin(a) * .08, -.485), .006, 5), "wb_steel")
    A(zc(.02, .06, 10), "wb_brass", (-1.12, 0, -.50))
    A(bx(-1.60, -1.32, .17, .215, -.545, -.50, .006), "wb_iron")
    for k in range(6):
        A(cyl(.016, .055, None, 9), ("wb_knobr", "wb_navg", "wb_yellow")[k % 3], (-1.58 + k * .048, .20, -.505))
        A(cyl(.017, .012, None, 9), "wb_brass", (-1.58 + k * .048, .255, -.505))
    # right wall: wheel lever in its gate, map pocket with maps, bottle
    A(bx(-.98, -.72, .02, .13, .470, .535, .012), "wb_black")
    A(bx(-.95, -.75, .055, .085, .464, .471, .002), "wb_steel")
    A(tube([(-.90, .07, .475), (-.90, .10, .43), (-.905, .17, .42)], .009, 6), "wb_steel")
    A(sphere(.022, 10, 7), "wb_knobr", (-.905, .185, .42))
    A(cyl(.045, .24, None, 14) + sphere(.045, 14, 6).move((0, .24, 0)), "wb_brass", (-.62, -.40, .42), (0, 0, 0))
    A(_plate(np.array([(-1.42, -.26, .505), (-1.06, -.26, .505), (-1.04, .06, .515), (-1.44, .06, .515)]), .035, (0, 0, -1)), "wb_leather")
    for k, (x, a, m) in enumerate(((-1.33, 4, "wb_map"), (-1.24, -5, "wb_mapb"), (-1.15, 7, "wb_map"))):
        A(box(.10, .22, .008, .002), m, (x, -.08, .492 - .006 * k), (0, 0, a))
    A(tube([(-1.44, .05, .468), (-1.04, .05, .466)], .006, 5), "wb_brass")
    # floor: heel plates, pedals, control chain
    for s in (-1, 1):
        A(bx(-.98, -.44, -.50, -.488, s * .15 - .045, s * .15 + .045, .003), "wb_rim")
        A(box(.03, .17, .12, .012), "wb_iron", (-.46, -.44, s * .15), (0, 0, 22))
        A(rod((-.45, -.44, s * .15), (-.38, -.50, s * .15), .012, 6), "wb_steel")
        A(tube([(-.475, -.34, s * .15 - .06), (-.51, -.30, s * .15 - .02), (-.51, -.30, s * .15 + .02), (-.475, -.34, s * .15 + .06)], .008, 5), "wb_leather")
    # the board
    o = W.rpoly([(-.485, -.04), (.485, -.04), (.495, .30), (.40, .505), (-.40, .505), (-.495, .30)], .07, 6)
    A(_plate(np.stack([0 * o[:, 0] + XP + .014, o[:, 1], o[:, 0]], 1), .024, (-1, 0, 0)), "wb_board")
    e = W.dense(W.rpoly([(-.465, -.02), (.465, -.02), (.475, .30), (.385, .485), (-.385, .485), (-.475, .30)], .06, 5), .115, True)
    R.dots(np.c_[np.full(len(e), XP - .010), e[:, 1], e[:, 0]], (-1, 0, 0), .0075, "wb_steel", mesh=SCREW)
    big, fuel, sp = (0, .272, .128), (.262, .315, .086), (-.262, .315, .086)
    _dial(R, *big, "engine")
    _dial(R, *fuel, "fuel")
    _dial(R, *sp, "speed", True, 200)
    for z, y, r, f, a in ((-.405, .185, .047, "height", 40), (-.285, .145, .047, "clock", None), (-.17, .10, .040, "height", 300), (.17, .10, .040, "speed", 90), (.285, .145, .047, "height", 160), (.405, .185, .047, "speed", 250)):
        _dial(R, z, y, r, f, a is not None, a or 0)
    A(bx(XP - .022, XP - .008, .135 + .008, .147, -.33, -.24, .001), "wb_needle")
    for n, (z, y, r), L, a in (("needle", big, .104, AF - 15), ("needle2", fuel, .070, 30)):
        R.part(n, (XP - .028, y, z))
        R.pose[n] = dict(r=(a, 0, 0))
        A(_hand(L, .15), "wb_needle", (XP - .028, y, z), part=n)
        A(_xt([(L * .15, .006), (L * .15, -.007), (L * .10, -.010), (1e-4, -.010)], 40), "wb_red", (XP - .028, y, z), part=n)
    # the red warning lamp, off and lit
    z, y = .148, .452
    A(W.torus(.030, .007, 22, 7).move(rot=(0, 90, 0)), "wb_brass", (XP - .013, y, z))
    A(_dome(.026, .022), "wb_lampoff", (XP - .012, y, z))
    R.part("lamp", (XP - .012, y, z))
    R.pose["lamp"] = dict(s=(.001,) * 3)
    A(_dome(.0285, .026), "wb_lampon", (XP - .012, y, z), part="lamp", shadow=False)
    q = np.array([[(XP - .040, y + a, z + b) for b in (-.13, .13)] for a in (-.13, .13)])      # soft light round the lit lamp
    A(grid(q, np.array([[(0, 0), (1, 0)], [(0, 1), (1, 1)]]), to=(-1, 0, 0)), "wb_lampglow", part="lamp", shadow=False)
    A(bx(XP - .015, XP - .009, y - .012, y + .012, -.19, -.11, .001), "wb_brass")
    for k in range(4):                                            # switches and pull knobs
        q = -.43 + k * .062
        A(_xt([(.014, 0), (.014, -.008), (.008, -.012)], 10), "wb_steel", (XP - .010, .035, q))
        A(rod((XP - .018, .035, q), (XP - .045, .035 + (.018 if k % 2 else -.018), q), .0055, 6), "wb_alu")
    for k, m in enumerate(("wb_brass", "wb_knobr", "wb_yellow", "wb_black")):
        q = .43 - k * .066
        A(rod((XP - .01, .035, q), (XP - .05, .035, q), .005, 6), "wb_steel")
        A(sphere(.016, 10, 7), m, (XP - .055, .035, q))
    A(tube(_rimline(H, sill, end, -.02)[len(_rimline(H, sill, end)) // 2 - 13: len(_rimline(H, sill, end)) // 2 + 14] + [-.012, -.020, 0], .022, 8), "wb_leather")      # leather roll over the board
    # stick
    R.part("stick", (-.86, -.48, 0))
    A(lathe([(.075, -.50), (.07, -.47), (.05, -.45), (.045, -.43), (.022, -.40)], 16), "wb_leather", (-.86, 0, 0))
    if who == "gf":
        A(tube(W.crv([(-.86, -.48, 0), (-.86, -.10, 0), (-.875, .10, 0), (-.88, .195, 0)], 5), .015, 8), "wb_iron", part="stick")
        A(_xt([(.030, .02), (.030, -.02)], 12), "wb_iron", (-.88, .205, 0), part="stick")
        A(W.torus(.072, .0135, 26, 8).move(rot=(0, 90, 0)), "wb_black", (-.88, .285, 0), part="stick")
        A(rod((-.88, .285, -.07), (-.88, .285, .07), .007, 6), "wb_steel", part="stick")
        A(_xt([(.017, 0), (.017, -.020), (1e-4, -.022)], 12), "wb_red", (-.893, .318, -.045), part="stick")
        A(tube(W.crv([(-.90, .22, .02), (-.905, .29, .05), (-.90, .34, .07)], 5), .005, 5), "wb_alu", part="stick")
    else:
        A(tube(W.crv([(-.86, -.48, 0), (-.86, -.08, 0), (-.88, .08, 0), (-.885, .16, 0)], 5), .015, 8), "wb_iron", part="stick")
        A(tube([(-.885, .15, 0), (-.885, .20, 0), (-.88, .27, 0), (-.872, .345, 0)], [.024, .021, .023, .026], 10), "wb_black", part="stick")
        A(cyl(.012, .02, None, 10), "wb_red", (-.872, .345, 0), part="stick")
        A(tube([(-.86, .20, 0), (-.835, .25, 0), (-.84, .31, 0)], .006, 5), "wb_steel", part="stick")
    A(tube(W.crv([(-.87, .12, 0), (-.80, .0, .03), (-.78, -.25, .03), (-.80, -.49, .02)], 5), .006, 5), "wb_hose")
    # gunsight on the board's top
    x = XP + .02
    A(bx(x - .05, x + .07, .535, .60, -.045, .045, .012), "wb_black")
    A(cyl(.036, .028, .040, 16), "wb_black", (x + .015, .60, 0))
    A(sphere(.032, 14, 6, .35), "wb_reflect", (x + .015, .628, 0), shadow=False)
    A(_plate(np.array([(x - .03, .632, -.045), (x - .03, .632, .045), (x + .05, .735, .045), (x + .05, .735, -.045)]), .004, (-.8, .6, 0)), "wb_reflect", shadow=False)
    for s in (-1, 1):
        A(rod((x - .032, .60, s * .048), (x + .052, .738, s * .048), .004, 5), "wb_steel")


def studs_x(pts, r, sg=1):
    """round heads whose axis is x"""
    return many(_xt([(1.0, 0), (.9, .5), (1e-3, .8)], 8), [(p, (0, 0 if sg > 0 else 180, 0), r) for p in pts])


def _dome(r, h):
    """a small lens bulging towards the pilot (-x)"""
    t = np.linspace(0, PI / 2, 6)
    return _xt([(max(r * math.cos(v), 1e-4), -h * math.sin(v)) for v in t], 18)


# ---------------------------------------------------------------- glass
def _skin_y(H, x, z):
    """height of the body's upper skin at x and z"""
    q = H.pt(x, np.linspace(0, 90, 1500))
    return float(np.interp(-abs(z), -q[:, 2], q[:, 1]))


def _hood_gf(R, H, sill, end, hood):
    """round windscreen with a flat armoured pane, sliding hood, fixed glass behind"""
    A = R.add
    lite = R.lite
    f = _ip((-1.80, 1.150), (-1.45, 1.200), (-1.1, 1.215), (-.8, 1.190), (-.55, 1.130))
    n = 13 if lite else 37
    fw = lambda x: float(np.abs(H.at(x, .440, 1)[2]))                # half width of the body at the sill
    arch = lambda x, a, d=0.0: _arch(x, fw(x) + .012 + d, .432, f(x) + d, a)
    R.part("hood", (0, 0, 0))
    X, Ag = np.linspace(-1.80, -.552, 5 if lite else 16), np.linspace(0, 180, n)
    A(grid(np.array([arch(x, Ag) for x in X]), out=(-1.2, .6, 0)), "wb_glass", part="hood", shadow=False)
    fr = "wb_frame"
    for x, r, w in ((-.570, .012, .030), (-1.782, .014, .036)):
        if lite:
            A(tube(arch(x, Ag), r, 4, caps=False), fr, part="hood")
        else:
            _strap(R, arch(x, Ag, .003), w, .024, (1, 0, 0), fr, "hood")
            for a in np.linspace(9, 171, 15):
                R.dots(arch(x, a, .015), (0, math.sin(math.radians(a)), math.cos(math.radians(a))), .0052, "wb_steel", part="hood")
    for a in (0, 180):
        q = np.array([arch(x, a) for x in X])
        if lite:
            A(tube(q, .015, 4), fr, part="hood")
        else:
            _strap(R, q + [0, .010, 0], .050, .020, (0, 1, 0), fr, "hood")
    if not lite:
        for a0, a1, x0, x1 in ((60, 68, -1.66, -.74), (71, 73.5, -1.60, -.84), (112, 120, -1.66, -.74), (106.5, 109, -1.60, -.84)):
            x = np.linspace(x0, x1, 9)[:, None]
            k = np.linspace(0, 1, 9)[:, None]
            a = a0 + (a1 - a0) * np.linspace(0, 1, 4)[None] * np.sin(np.clip(k * 1.0 + .0, .06, .94) * PI) ** .4
            q = np.array([arch(float(u), v, .003) for u, v in zip(x[:, 0], a)])
            A(grid(q, out=(-1.2, .6, 0)), "wb_shine", part="hood", shadow=False)
        A(tube(W.crv([(-.60, 1.135, -.05), (-.59, 1.095, -.04), (-.59, 1.095, .04), (-.60, 1.135, .05)], 4), .006, 5), "wb_steel", part="hood")
        for s in (0, 180):                                        # runner screws
            q = np.array([arch(x, s) for x in np.linspace(-1.74, -.62, 11)])
            R.dots(q + [0, .010, .010 * (1 if s == 0 else -1)], (0, 0, 1 if s == 0 else -1), .0075, "wb_steel", part="hood")
    if hood == "open":
        R.pose["hood"] = dict(p=(-.74, .012, 0))
    # fixed glass behind
    X = np.linspace(-1.815, end + .015, 4 if lite else 11)
    top = _ip((end, float(H.f[3](end)) + .012), (-2.28, .90), (-2.05, 1.03), (-1.80, 1.125))
    base = H.at(X, sill(X) + .004, 1, .002)
    G = np.array([_arch(x, b[2], b[1], max(float(top(x)), b[1] + .012), Ag, 2.4) for x, b in zip(X, base)])
    A(grid(G, out=(-2.0, .6, 0)), "wb_glassb", shadow=False)
    if lite:
        A(tube(G[0], .012, 4, caps=False), fr)
    elif hood != "open":                                          # with the hood pushed back its own frame lies there: no second hoop
        _strap(R, G[0], .040, .014, (1, 0, 0), fr)
    if not lite:
        A(grid(G[1:8, 24:26] + [0, .003, 0], out=(-2.0, .6, 0)), "wb_shine", shadow=False)
    # windscreen
    ax = lambda a: _arch(-.545, fw(-.545) + .006, .436, 1.120, a)
    P0, P1 = np.array([.035, _skin_y(H, .035, .235) + .006, .235]), np.array([-.470, 1.092, .200])
    a1 = float(np.interp(-.200, -np.array([ax(v)[2] for v in np.linspace(20, 90, 200)]), np.linspace(20, 90, 200)))
    t, u = np.linspace(0, 1, 5 if lite else 12), np.linspace(0, 1, 4 if lite else 10)
    for s in (1, -1):
        m = [1, 1, s]
        a = P0 + (P1 - P0) * t[:, None]
        b = np.array([ax(v * a1) for v in t])
        bx_ = P0[0] + (-.545 - P0[0]) * u
        bz = P0[2] + (b[0, 2] - P0[2]) * u ** .82
        w, lo, ym, hi, pl, ph = (g(bx_) for g in H.f)
        by = ym + (hi - ym) * np.clip(1 - np.clip(bz / w, 0, 1) ** ph, 0, 1) ** (1 / ph)
        by = np.where(u > .75, by + (b[0, 1] - by) * (u - .75) / .25, by) + .004
        base = np.stack([bx_, by, bz], 1)
        tp = P1 + (b[-1] - P1) * u[:, None]
        L = lambda p, q, k: p + (q - p) * k
        S_ = np.array([[L(a[i], b[i], u[j]) + L(base[j] - L(a[0], b[0], u[j]), tp[j] - L(a[-1], b[-1], u[j]), t[i]) + np.array([.3, .25, .9]) * .055 * 4 * u[j] * (1 - u[j]) * math.sin(PI * min(1, t[i] * 1.0)) for j in range(len(u))] for i in range(len(t))])
        A(grid(S_ * m, out=(-.7, .6, 0)), "wb_glass", shadow=False)
        if lite:
            A(tube(a * m, .010, 4), fr)
        else:
            _strap(R, a * m, .024, .016, np.array([.12, .10, 1.0]) * m, fr)
        A(tube((base + [0, -.002, 0]) * m, .014 if lite else .019, 4 if lite else 9), fr)
        if not lite:
            A(grid((S_[2:-2, 3:5] + [.002, .002, .003]) * m, out=(-.7, .6, 0)), "wb_shine", shadow=False)
    q = np.array([[P0 + (P1 - P0) * v * 1.0 + np.array([.004 * (1 - k * k), 0, 0]) - [0, 0, P0[2] + (P1[2] - P0[2]) * v] + [0, 0, (P0[2] + (P1[2] - P0[2]) * v) * k] for k in np.linspace(-1, 1, 5)] for v in t])
    A(grid(q, to=(.7, .5, 0)), "wb_glass", shadow=False)
    if not lite:
        d = np.array([.002, .003, 0])
        for z0, z1 in ((-.212, -.180), (-.168, -.158)):
            g_ = np.array([[P0 + (P1 - P0) * v - [0, 0, P0[2] + (P1[2] - P0[2]) * v] + [0, 0, z + .02 * v] + d for z in (z0, z1)] for v in (.12, .5, .9)])
            A(grid(g_, to=(.7, .5, 0)), "wb_shine", shadow=False)
    d0 = float(H.deg(P0[0], _skin_y(H, P0[0], P0[2])))
    A(tube(H.pt(P0[0] + .004, np.linspace(d0, 180 - d0, 5 if lite else 11), .004), .013, 4 if lite else 7), fr)
    A(tube([P1, P1 * [1, 1, -1]], .010, 4 if lite else 7), fr)
    k = np.linspace(a1, 180 - a1, 9)
    A(grid(np.stack([np.stack([np.full(9, P1[0]), np.full(9, P1[1]), np.linspace(P1[2], -P1[2], 9)], 1), ax(k)]), to=(0, 1, 0)), fr)
    if lite:
        A(tube(ax(np.linspace(0, 180, n)), .013, 4, caps=False), fr)
    else:
        _strap(R, ax(np.linspace(0, 180, n)), .030, .020, (1, 0, 0), fr)
    if not lite:                                                  # mirror on the bow
        R.part("mirror", (-.51, 1.12, 0))                         # a part of its own: a shot in which it slides over his face can hide it
        A(rod((-.51, 1.12, 0), (-.496, 1.226, 0), .0045, 6), "wb_steel", part="mirror")
        A(pebble(.035, .0385, .112, 3, 18, 8), fr, (-.495, 1.24, 0), part="mirror")
        A(back(_disc(1, 20)).move(scale=(1, .0154, .049)), "wb_mirror", (-.5135, 1.24, 0), part="mirror")
        for s in (1, -1):
            v = np.linspace(.08, .92, 9)
            R.dots((P0 + (P1 - P0) * v[:, None]) * [1, 1, s] + [.006, .008, 0], (.72, .69, 0), .0052, "wb_steel")


MSEC = lambda k=1.0: np.array([(.548, .438), (.492, 1.030), (.275, 1.190)])


def _hood_rf(R, H, sill, end, hood):
    """the angular framed canopy: windscreen, a middle part that swings to the right, sloping back"""
    A = R.add
    lite = R.lite
    fr = "wb_frameg"
    sec = MSEC()
    foot = lambda x: (float(np.abs(H.at(x, .440, 1)[2])) + .006, .438)        # the frames stand on the skin
    ring = lambda x, s=None: np.array([(x, y, z) for z, y in (s if s is not None else [foot(x), *sec[1:]])] + [(x, y, -z) for z, y in (s if s is not None else [foot(x), *sec[1:]])[::-1]])
    pane = lambda P, part=None, to=None: A(Mesh(P, [[0, k, k + 1] for k in range(1, len(P) - 1)]).outward((-1.1, .55, 0)).flat(), "wb_glass", part=part, shadow=False)
    bar = lambda P, w=.022, part=None: _bar(R, P, w * (1.0 if lite else 1.45), w * (1.0 if lite else 1.45), fr, part)
    x0, x1, xm = -.548, -1.735, -.90
    R.part("hood", (0, .438, .548))
    a, b, m = ring(x0), ring(x1), ring(xm)
    for k in range(5):
        for u, v in ((a, m), (m, b)) if k in (0, 4) else ((a, b),):
            pane(np.array([u[k], v[k], v[k + 1], u[k + 1]]), "hood")
    for q in (a, b):
        bar(q, .026, "hood")
    for k in range(6):
        bar([a[k], b[k]], .022, "hood")
    for k in (0, 4):
        bar([m[k], m[k + 1]], .018, "hood")
    if not lite:
        for z0, z1, (xa, xb) in ((.10, .16, (-.66, -1.5)), (.04, .06, (-.74, -1.4))):      # light on the panes
            for s in (1, -1):
                A(grid(np.array([[(x, 1.1925, s * z + (.10 * (x + 1.1))) for z in (z0, z1)] for x in (xa, xb)]), to=(0, 1, 0)), "wb_shine", part="hood", shadow=False)
        for s in (1, -1):
            P = lambda x, k: (np.array([x, *(sec[0] + (sec[1] - sec[0]) * k)[::-1]]) + [0, 0, .003]) * [1, 1, s]
            A(grid(np.array([[P(-.62 - d, .10), P(-.70 - d, .92)] for d in (0, .055)]), out=(-1.1, .55, 0)), "wb_shine", part="hood", shadow=False)
            A(grid(np.array([[P(-.72 - d, .10), P(-.80 - d, .92)] for d in (0, .016)]), out=(-1.1, .55, 0)), "wb_shine", part="hood", shadow=False)
        for x in (-.70, -1.14, -1.58):
            A(xc(.016, .09, 10), "wb_steel", (x, .438, foot(x)[0] + .016), part="hood")
        A(tube([(-.60, .50, -.53), (-.63, .50, -.50), (-.70, .50, -.50), (-.73, .50, -.53)], .007, 5), "wb_steel", part="hood")
    if hood == "open":
        R.pose["hood"] = dict(r=(100, 0, 0))
    # windscreen
    F0, F1 = np.array([.045, _skin_y(H, .045, .245) + .008, .245]), np.array([-.455, 1.180, .262])
    B = ring(x0 + .024)
    for s in (1, -1):
        k = lambda p: p * [1, 1, s]
        P = [F0, B[0], B[1], B[2], F1]
        pane(np.array([k(P[0]), k(P[1]), k(P[2])]))
        pane(np.array([k(P[0]), k(P[2]), k(P[3]), k(P[4])]))
        bar([k(F0), k(F1)], .022)
        n = 7
        bz = np.linspace(F0[2], B[0][2], n)
        bx_ = np.linspace(F0[0], B[0][0], n)
        w, lo, ym, hi, pl, ph = (g(bx_) for g in H.f)
        by = ym + (hi - ym) * np.clip(1 - np.clip(bz / w, 0, 1) ** ph, 0, 1) ** (1 / ph)
        q = np.stack([bx_, np.minimum(by, F0[1] + (B[0][1] - F0[1]) * np.linspace(0, 1, n) + .03), bz], 1)
        A(tube(q * [1, 1, s], .015, 4 if lite else 7), fr)
        bar([k(F1), k(B[2])], .018)
    pane(np.array([F0, F1, F1 * [1, 1, -1], F0 * [1, 1, -1]]))
    pane(np.array([F1, B[2], B[3], F1 * [1, 1, -1]]))
    d0 = float(H.deg(F0[0], _skin_y(H, F0[0], F0[2])))
    A(tube(H.pt(F0[0] + .004, np.linspace(d0, 180 - d0, 5 if lite else 11), .004), .014, 4 if lite else 7), fr)
    bar([F1, F1 * [1, 1, -1]], .020)
    bar(B, .022)
    if not lite:
        d = (F1 - F0) * [1, 1, 0]
        for z0, z1 in ((-.232, -.198), (-.186, -.176)):
            A(grid(np.array([[F0 * [1, 1, 0] + d * v + [.003, .003, z + .02 * v] for z in (z0, z1)] for v in (.12, .9)]), to=(.7, .5, 0)), "wb_shine", shadow=False)
    # sloping back
    C = ring(x1 - .024)
    X = np.array([x1 - .024, -1.98, end + .02])
    rows = []
    for j, x in enumerate(X):
        p = H.at(x, float(sill(x)) + .004, 1, .004)
        t = j / 2
        yt = 1.182 + (float(H.f[3](end)) + .014 - 1.182) * (t ** 1.15)
        s1 = np.array([(p[2], p[1]), (p[2] * (.492 / .548) * (1 - .08 * t), p[1] + (yt - p[1]) * (.796 - .09 * t)), (.275 * (1 - t) + p[2] * .45 * t, yt)])
        rows.append(ring(x, s1))
    for u, v in zip(rows[:-1], rows[1:]):
        for k in range(5):
            pane(np.array([u[k], v[k], v[k + 1], u[k + 1]]))
        for k in range(1, 5):
            bar([u[k], v[k]], .018)
    bar(rows[0], .022)
    bar(rows[1], .018)
    # aerial mast on the back
    if not lite:
        for s in (1, -1):
            for x in np.linspace(-.62, -1.66, 8):
                R.dots([(x, 1.030, .503 * s)], (0, .3, s), .005, "wb_steel", part="hood")


# ---------------------------------------------------------------- wings, wheels, tail
WELL = dict(gf=dict(p=(.10, .70), w=(.10, 1.50), r=.335, h=.090), rf=dict(p=(.16, .72), w=(.10, 1.46), r=.335, h=.085))


def _keyhole(w, grow=0.0):
    """outline (x, z) of the wheel's well with its slot for the leg"""
    p, c = np.array(w["p"]), np.array(w["w"])
    d = (c - p) / np.linalg.norm(c - p)
    n = np.array([-d[1], d[0]])
    L, r, h = np.linalg.norm(c - p), w["r"] + grow, w["h"] + grow
    a0 = PI - math.asin(h / r)
    a = np.linspace(-a0, a0, 34)
    q = [(-grow - .04, -h)] + [(L + r * math.cos(v), r * math.sin(v)) for v in a] + [(-grow - .04, h)]
    return np.array([p + d * s + n * t for s, t in q])


def _melt(H, sd, x1, x2, P, m):
    """towards the rear point x1 of a fairing its light becomes that of the body, so that no fold shows there"""
    v = m.v
    k = np.clip((x2 - v[:, 0]) / (x2 - x1), 0, 1)[:, None] ** 1.2
    m.n = m.n * (1 - k) + k * H.out(v[:, 0], H.deg(v[:, 0], v[:, 1], sd))
    m.n /= np.linalg.norm(m.n, axis=1, keepdims=True) + 1e-12
    return m


def _wing(R, s, who, fine):
    """both wings with ailerons, wells, lights, guns, coolers and the fairings to the body"""
    A = R.add
    mt = f"wb_{who}_wing"
    lite = R.lite
    a0, a1 = (2.95, 4.52) if who == "gf" else (2.88, 4.52)
    xh = lambda q: float(s.le(np.array(a0)) - .77 * (s.le(np.array(a0)) - s.te(np.array(a0)))) + (np.asarray(q, float) - a0) / (a1 - a0) * (float(s.le(np.array(a1)) - .74 * (s.le(np.array(a1)) - s.te(np.array(a1)))) - float(s.le(np.array(a0)) - .77 * (s.le(np.array(a0)) - s.te(np.array(a0)))))
    hinge = lambda q: np.clip(s.frac(q, xh(q)), .3, .97)
    if who == "gf":
        q = np.r_[np.linspace(.30, 4.4, 9 if lite else 30), s.b * np.sin(np.linspace(math.asin(4.5 / s.b), PI / 2 - .02, 5 if lite else 12))]
    else:
        q = np.r_[np.linspace(.30, 4.54, 8 if lite else 30), s.b - .26 + .26 * np.sin(np.linspace(.15, PI / 2, 4 if lite else 9))]
    w = WELL[who]
    key = _keyhole(w)
    low = lambda x, z: s.p(np.abs(z), np.clip(s.frac(np.abs(z), x), .002, .998), -1)[..., 1]
    B = Rec()
    for sd in (1, -1):
        n0 = len(R.p)
        lift(R, s, np.unique(q), sd, hinge, () if lite else [(a0, a1, "ailR" if sd > 0 else "ailL")], mt, mt, fine=.5 if lite else 1)
        if not lite:                                              # real holes for the wheels
            for i in range(n0, len(R.p)):
                m, a, part, sh = R.p[i]
                if part is None and m.n[:, 1].mean() < -.5 and np.abs(m.v[:, 2]).min() < 1.0:
                    R.p[i] = (cutm(m, lambda v: -np.where(v[:, 2] * sd > 0, polyd(np.c_[v[:, 0], np.abs(v[:, 2])], key), -1))[0], a, part, sh)
            k = np.vstack([key, key[:1]])
            y = low(k[:, 0], k[:, 1])
            top = np.minimum(y + .125, s.p(k[:, 1], np.clip(s.frac(k[:, 1], k[:, 0]), .002, .998), 1)[..., 1] - .022)
            m = grid(np.stack([np.c_[k[:, 0], y, sd * k[:, 1]], np.c_[k[:, 0], top, sd * k[:, 1]]]), out=(w["w"][0], -.5, sd * w["w"][1]))
            A(back(m), "wb_innerg", shadow=False)
            A(_plate(np.c_[key[:, 0], top[:-1], sd * key[:, 1]], .01, (0, -1, 0)), "wb_innerg", shadow=False)
            A(tube(np.c_[k[:, 0], y - .001, sd * k[:, 1]], .008, 5, caps=False), f"wb_{who}_low")
            k2 = _keyhole(w, .035)
            k2 = np.vstack([k2, k2[:1]])                          # a flat ring round the hole
            A(grid(np.stack([np.c_[k[:, 0], y - .003, sd * k[:, 1]], np.c_[k2[:, 0], low(k2[:, 0], k2[:, 1]) - .003, sd * k2[:, 1]]]), to=(0, -1, 0)), f"wb_{who}_low")
        # fairing between wing and body: grows out of nothing round the wing's nose and closes to a point on the body behind the wing
        H = GF_HULL if who == "gf" else RF_HULL
        big, qr = who == "gf", .78
        x0, x1 = float(s.le(np.array(qr))) - .015, (-2.72 if big else -2.05)
        tev = float(s.te(np.array(qr)))
        n_ = 12 if lite else 48
        X = np.unique(np.r_[x0 - (x0 - x1) * np.linspace(0, 1, n_) ** 1.25, tev, x1])[::-1]
        G, lowr = [], []
        nz = lambda x: _ss(0, .55, x0 - x) ** .75
        yt = lambda z, x, sg=1: float(s.p(min(max(z, .3), 4), np.clip(s.frac(np.array(max(z, .3)), x), .003, .999), sg)[1])
        ye = yt(qr, tev + .02)
        for x in X:
            t = (x0 - x) / (x0 - tev)
            b_ = float(np.clip((tev - x) / (tev - x1), 0, 1))
            en = float(nz(x)) * (1 - b_) ** (1.15 if big else .9)
            d = (.09 + (.26 if big else .10) * min(t, 1) ** 1.3) * en + .0005
            h = (.11 + (.20 if big else .09) * min(t, 1)) * float(nz(x)) * (1 - b_) ** .8 + .001
            base = ye + (.13 if big else .10) * b_ ** 1.2 if x < tev else yt(qr, x)      # behind the wing its line climbs along the body
            zh = float(H.at(x, base + .03, 1)[2])
            zo = zh + d
            yw = (yt(zo, x) if x >= tev else base) + .002
            up_ = CV * 1.12 * float(_ss(.06, .20, x)) * (0 if lite else 1)      # over the engine covers
            p1 = H.at(x, yw + h, 1, .002 + up_)
            p0 = np.array([x, yw, zo])
            c = np.array([x, yw + .10 * h, p1[2] + .10 * d])
            v = np.linspace(0, 1, 4 if lite else 11)[:, None]
            G.append(((1 - v) ** 2 * p0 + 2 * v * (1 - v) * c + v * v * p1) * [1, 1, sd])
            yl = (yt(zo, x, -1) if x >= tev + .04 else yw - .02 * (1 - b_)) - .002
            yl = min(yl, yw - .001)
            lowr.append([p0 * [1, 1, sd], np.array([x, yl, zo]) * [1, 1, sd], H.at(x, yl - .02 * (1 - b_), 1, -.012) * [1, 1, sd]])
        G = np.array(G)
        U = _uvwing(np.minimum(np.abs(G) * [0, 0, 1] + G * [1, 1, 0], 9) * [1, 1, sd] + [0, 0, .12 * sd], 1)
        L = np.array(lowr)
        if big and not lite:
            xj = -1.80 if sd > 0 else tev                          # here the patterns of wing and body agree best
            i1 = int((X > xj - 1e-6).sum())
            melt = lambda Q, m: _melt(H, sd, x1, tev, Q, m)
            Gb, Lb = G[i1 - 1:], L[i1 - 1:]
            top_ = np.maximum(H.deg(Gb[:, -1, 0], Gb[:, -1, 1], 1), -32.0)[:, None]
            dg = -33 + (top_ + 33) * np.linspace(0, 1, G.shape[1])[None]
            k_ = _ss(.30, .95, (tev - Gb[:, :1, 0]) / (tev - x1))      # at the tip its paint is the body's, pale belly included
            dg = dg * (1 - k_) + H.deg(Gb[..., 0], Gb[..., 1], 1) * k_
            bu = lambda Q, d: np.stack(np.broadcast_arrays((Q[..., 0] - XA) / (XB - XA), ((d if sd > 0 else 180 - d) + 90) / 360), -1)
            A(melt(Gb, grid(Gb, bu(Gb, dg), to=(0, 1, sd * .6))), f"wb_{who}_body")
            A(melt(Lb[:, :2], grid(Lb[:, :2], bu(Lb[:, :2], np.repeat(dg[:, :1], 2, 1)), to=(-.3, 0, sd))), f"wb_{who}_body")
            A(melt(Lb[:, 1:], grid(Lb[:, 1:], bu(Lb[:, 1:], np.minimum(H.deg(Lb[:, 1:, 0], Lb[:, 1:, 1], 1), -33)), to=(0, -1, 0))), f"wb_{who}_body")
            A(tube(G[i1 - 1] + [0, .001, 0], .0045, 5, caps=False), "wb_gap")
            G, U, L, X = G[:i1], U[:i1], L[:i1], X[:i1]
        A(grid(G, U, to=(0, 1, sd * .6)), mt)
        L = L[X < tev + .16]
        A(grid(L[:, :2], _uvwing(L[:, :2], 1), to=(-.3, 0, sd)), mt)
        A(grid(L[:, 1:], _uvwing(L[:, 1:], -1), to=(0, -1, 0)), mt)
        if lite:
            continue
        # tip light, handling hole
        c_ = s.b - (.10 if who == "gf" else .04)
        f = .10
        p = s.p(c_, f, 1, sd) / 2 + s.p(c_, f, -1, sd) / 2
        A(pebble(.122, .029, .062, 2.6, 24, 9), "wb_steel", p)      # a metal foot, the glass sits in it
        m = pebble(.098, .037, .058, 2.2, 26, 13)
        m.uv = m.v[:, [0, 2]] / [.098, .058] * [1, sd] + .5
        A(m, "wb_lensg" if sd > 0 else "wb_lensr", p + [0, .0, sd * .018])
    if lite:
        return
    fr_, qs_ = (GF_FR, GF_Q) if who == "gf" else (RF_FR, RF_Q)
    for i, (m, a, part, sh) in enumerate(R.p):
        if a == mt and len(m.v) > 150 and part is None:
            qv = np.clip(np.abs(m.v[:, 2]), .3, s.b - .05)
            pillow(m, _cell(qv, (.3, *qs_, s.b)), _cell(s.frac(qv, m.v[:, 0]), (0, *[f[0] for f in fr_], 1)), np.sign(m.v[:, 2:3]) * [0, 0, 1], np.array([[-1.0, 0, 0]]), .07)
    for sd in (1, -1):
        for q0, q1, f0, f1 in ((2.0, 2.6, .17, .37), (2.85, 3.42, .43, .63), (3.66, 4.18, .17, .37)) if who == "gf" else ((2.0, 2.5, .22, .50),):
            Lc = lambda q: s.le(q) - s.te(q)
            M = on_wing(s, sd, 1)
            for m in slab(M, q0 + .006, q1 - .006, lambda q: f0 + .004 + 0 * q, lambda q: f1 - .004 + 0 * q, Lc, .018, .035, (8, 7), .008):
                A(m, mt)
            for u in (.12, .5, .88):
                for f in (f0 + .035, f1 - .035):
                    p_, n_, _ = M(np.array(q0 + (q1 - q0) * u), np.array(f))
                    R.dots(p_ + n_ * .018, n_, .0125, "wb_steel", mesh=SCREW)
    # guns
    for sd in (1, -1):
        if who == "gf":
            for g in GUNS:
                f = np.linspace(0, 1, 7)[None] ** 2 * .035
                qq = np.linspace(g - .042, g + .042, 4)[:, None]
                for sg in (1, -1):
                    m = s.sheet(qq, f, sg, sd)
                    A(Mesh(m.v + m.n * .0035, m.i, m.n, m.uv * 0), "wb_red")
                p = s.p(g, 0, 1, sd)
                A(_xt([(.0225, -.02), (.0225, .008), (.016, .009)], 14), "wb_steel", p)
                A(_disc(.016, 12), "wb_hole", p + [.0095, 0, 0])
        else:
            p = s.p(2.25, 0, 1, sd)
            A(_xt([(.055, -.10), (.052, .02), (.040, .10), (.034, .12)], 18), "wb_rf_top", p)
            A(_xt([(.026, .10), (.026, .40), (.032, .405), (.032, .47), (.020, .475)], 14), "wb_iron", p)
            A(_disc(.0195, 12), "wb_hole", p + [.474, 0, 0])
            for sg in (1, -1):                                    # bulge over the ammunition drum
                c_ = s.p(2.25, .36, sg, sd)
                A(pebble(.42, .075, .24, 2.6, 22, 10), f"wb_rf_{'top' if sg > 0 else 'low'}", c_ + [0, -sg * .006, 0])
        # walk strip fasteners along the root
        x = np.linspace(.30, -1.35, 26)
        pt = s.p(np.full(26, 1.12), s.frac(np.full(26, 1.12), x), 1, sd)
        R.dots(pt, (0, 1, 0), .0065, "wb_steel")
        x = np.linspace(.20, -1.5, 30) if who == "gf" else np.linspace(.20, -1.3, 26)
    _coolers(R, s, who, low)
    # pitot under the left wing
    zp = -3.75
    y = float(low(np.array(-.05), np.array(zp)))
    A(rod((-.05, y + .01, zp), (.02, y - .16, zp), .010, 7), "wb_steel")
    A(tube([(-.02, y - .16, zp), (.30, y - .16, zp), (.42, y - .16, zp)], [.010, .010, .006], 8), "wb_steel")


def _duct(R, xs, sec, who, comb=True, rim=.012, flap=.20):
    """a cooler's box under the wing: sec(x) -> (middle z, half width, top y, bottom y, roundness); open in front, dark inside with a honeycomb"""
    n = 32
    ring = lambda x, d=0.0: (lambda c, w, t, b, p: np.stack([np.full(n + 1, x), (t + b) / 2 + ((t - b) / 2 - d) * np.sign(np.sin(TH)) * np.abs(np.sin(TH)) ** (2 / p), c + (w - d) * np.sign(np.cos(TH)) * np.abs(np.cos(TH)) ** (2 / p)], 1))(*sec(x))
    TH = np.linspace(0, 2 * PI, n + 1)
    P = np.array([ring(x) for x in xs])
    mid = np.array([[x, (sec(x)[2] + sec(x)[3]) / 2, sec(x)[0]] for x in xs])[:, None]
    m = grid(P, None, True, mid)
    m.uv = Mesh(m.v, m.i, m.n).uv
    R.add(m, f"wb_{who}_low")
    R.add(tube(ring(xs[0], rim * .6), rim, 6, caps=False), f"wb_{who}_low")
    q = [xs[0], xs[0] - .10]
    R.add(back(grid(np.array([ring(x, rim * 1.2) for x in q]), None, True, mid[:2])), "wb_hole", shadow=False)
    c = ring(q[1], rim)
    k = np.arange(n)
    g = Mesh(np.vstack([c.mean(0), c[:-1]]), np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1))
    g.uv = np.stack([g.v[:, 2], g.v[:, 1]], 1)
    R.add(g if g.n[0, 0] > 0 else back(g), "wb_comb", shadow=False)
    c = ring(xs[-1], .012)                                        # dark way out behind, half closed by a flap
    g = Mesh(np.vstack([c.mean(0), c[:-1]]) - [-.03, 0, 0], np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1))
    R.add(g if g.n[0, 0] < 0 else back(g), "wb_hole", shadow=False)
    z, w, t, b, _ = sec(xs[-1])
    R.add(box(flap, .012, w * 1.82, .004, False), f"wb_{who}_low", (xs[-1] + .025 - flap / 2, b + .012, z), (0, 0, 14))


def _coolers(R, s, who, low):
    y = lambda z: float(low(np.array(-.5), np.array(abs(z))))

    def top(x, z, w, d):                                          # the box ends inside the wing
        q = np.array([abs(z) - w, abs(z), abs(z) + w])
        return min(y(z) + d, float(s.p(q, np.clip(s.frac(q, x), .002, .998), 1)[..., 1].min()) - .022)
    if who == "gf":
        z, xs = 2.22, np.r_[-.12, -.20, np.linspace(-.35, -1.12, 8)]
        r = _ip((-1.2, .13), (-.8, .235), (-.35, .235), (-.10, .205))
        _duct(R, xs, lambda x: (z, .31, top(x, z, .31, .12), y(z) - float(r(x)), 6), who)
        z2 = -2.22
        r2 = _ip((-1.2, .08), (-.8, .175), (-.35, .175), (-.10, .155))
        _duct(R, xs, lambda x: (z2, .17, top(x, z2, .17, .12), y(z2) - float(r2(x)), 2.6), who)
        # air scoop of the carburettor under the nose
        _scoop(R, GF_HULL, .62, -.02, .085, .085, who)
    else:
        for z in (2.0, -2.0):
            r = _ip((-.96, .055), (-.76, .122), (-.55, .127), (-.42, .115))      # box and flap end 15 cm in front of the wing's rear edge: nothing shows from above
            _duct(R, np.r_[-.42, -.50, np.linspace(-.58, -.90, 7)], lambda x, z=z: (z, .36, top(x, z, .36, .08), y(z) - float(r(x)), 7), who, flap=.11)
        _duct2(R)


def _scoop(R, H, x0, x1, w, h, who):
    lo = lambda x: float(H.f[1](x))
    d = _ip((x1, .02), ((x0 + x1) / 2 - .1, h), (x0, h * .95))
    _duct(R, np.linspace(x0, x1, 7), lambda x: (0, w, lo(x) + .06, lo(x) - float(d(x)), 3.2), who, rim=.009)


def _duct2(R):
    """the oil cooler under the raider's chin"""
    H = RF_HULL
    d = _ip((.66, .01), (.95, .085), (1.30, .10), (1.52, .085))
    n = len(R.p)
    _duct(R, np.r_[1.52, 1.45, np.linspace(1.32, .68, 6)], lambda x: (0, .20 - .02 * (1.3 - x) ** 2, float(H.f[1](x)) + .10, float(H.f[1](x)) - float(d(x)), 3.6), "rf")
    R.p[n:] = [(m, "wb_yellow" if a == "wb_rf_low" else a, p, s) for m, a, p, s in R.p[n:]]


def _tyre(r, w, seg=30):
    return W.zlathe([(r * .60, -w * .40), (r * .72, -w * .50), (r * .88, -w * .44), (r * .97, -w * .24), (r * .985, -w * .10), (r, -w * .06), (r, w * .06), (r * .985, w * .10), (r * .97, w * .24), (r * .88, w * .44), (r * .72, w * .50), (r * .60, w * .40)], seg)


def _hub(r, w):
    """wheel cover with a raised ring, a cap and holes: for the side +z"""
    m = W.zlathe([(r * .61, w * .36), (r * .59, w * .43), (r * .50, w * .36), (r * .30, w * .30), (r * .22, w * .36), (r * .18, w * .46), (1e-4, w * .47)], 26)
    return m


def _wheel(A, at, r, w, rot=(0, 0, 0), part=None):
    A(_tyre(r, w), "wb_rubber", at, rot, part=part)
    for f in (0, 180):
        a = np.arange(6) * PI / 3
        for m, mt in ((_hub(r, w), "wb_hub"), (many(zc(1, 1, 10), [((math.cos(v) * r * .42, math.sin(v) * r * .42, w * .325), (0, 0, 0), (r * .055, r * .055, .012)) for v in a]), "wb_hole"), (nuts([(math.cos(v + .5) * r * .25, math.sin(v + .5) * r * .25, w * .32) for v in a], r * .035), "wb_steel")):
            A(m.move(rot=(0, f, 0)), mt, at, rot, part=part)


def _doorpoly(w, r):
    """outline (x, z) of the leg's cover with the inner half of the wheel"""
    p, c = np.array(w["p"]), np.array(w["w"])
    d = (c - p) / np.linalg.norm(c - p)
    n = np.array([-d[1], d[0]])
    L, h = np.linalg.norm(c - p), w["h"] - .008
    a0 = PI - math.asin(h / r)
    a = np.linspace(PI / 2 - .12, a0, 12)
    q = [(-.03, h)] + [(L + r * math.cos(v), r * math.sin(v)) for v in a[::-1]] + [(L + r * math.cos(v), -r * math.sin(v)) for v in a] + [(-.03, -h)]
    return np.array([p + d * s + n * t for s, t in q])


def _gear(R, s, who, gear):
    """main wheels: folded into their wells, or down on their legs as the part `gear`; the tail wheel stays out"""
    A = R.add
    w = WELL[who]
    low = lambda x, z: s.p(np.abs(z), np.clip(s.frac(np.abs(z), x), .002, .998), -1)[..., 1]
    r, ww = .305, .125
    H = GF_HULL if who == "gf" else RF_HULL
    tx = -4.36
    yb = float(H.f[1](tx))
    A(rod((tx + .02, yb + .05, 0), (tx - .03, yb - .13, 0), .026, 10), "wb_steel")
    for z in (-1, 1):
        A(strut((tx - .02, yb - .10, z * .045), (tx - .08, yb - .22, z * .045), .03, .012), "wb_steel")
    A(bx(tx - .05, tx, yb - .13, yb - .09, -.055, .055, .008), "wb_steel")
    _wheel(A, (tx - .08, yb - .22, 0), .115, .062)
    tail = (tx - .08, yb - .335, 0)
    foot = (.44, -1.75) if who == "gf" else (.52, -1.75)
    zf = .98
    poly = _doorpoly(w, r - .012)
    dih = math.degrees(math.atan(.112))
    if gear != "down":
        for sd in (1, -1):
            c = np.array([w["w"][0], float(low(np.array(w["w"][0]), np.array(w["w"][1]))) + .072, sd * w["w"][1]])
            _wheel(A, c, r - .02, .092, (90 - sd * dih, 0, 0))
            y = low(poly[:, 0], poly[:, 1])
            A(_plate(np.c_[poly[:, 0], y + .004, sd * poly[:, 1]], .012, (0, -1, 0)), f"wb_{who}_low")
            q = poly.mean(0) + (poly - poly.mean(0)) * .93
            q = W.dense(q, .07, True)
            R.dots(np.c_[q[:, 0], low(q[:, 0], q[:, 1]) - .008, sd * q[:, 1]], (0, -1, 0), .0055, "wb_steel")
        return None, tail
    xp, zp = w["p"]
    yp = float(low(np.array(xp), np.array(zp))) + .06
    R.part("gear", (xp, yp, 0))
    for i, sd in enumerate((-1, 1)):
        P = dict(part="gear")
        top, c = np.array([xp, yp, sd * zp]), np.array([foot[0], foot[1] + r, sd * zf])
        bot = c - [0, 0, sd * (ww / 2 + .05)]
        d = (bot - top) / np.linalg.norm(bot - top)
        mid = top + (bot - top) * .60
        A(rod(top, mid, .046, 14), "wb_alu", **P)
        A(rod(mid - d * .02, mid + d * .03, .054, 14), "wb_steel", **P)
        A(rod(mid, bot, .032, 12), "wb_alu", **P)
        A(sphere(.062, 14, 9), "wb_steel", tuple(top), **P)
        A(rod(bot + [0, 0, sd * -.03], c + [0, 0, sd * .03], .024, 10), "wb_steel", **P)
        e = mid + (bot - mid) * .45 + np.array([.13, 0, 0])
        for p in (mid + [.04, 0, 0], bot + [.03, .03, 0]):
            A(strut(p, e, .05, .018), "wb_steel", **P)
        A(tube(W.crv([top + [-.05, -.02, 0], mid + [-.055, 0, 0], bot + [-.05, .08, 0]], 5), .008, 5), "wb_black", **P)
        # cover plate on the outer side of the leg
        L = np.linalg.norm(bot - top)
        up = np.array([0, 0, sd]) - d * d[2] * sd
        up /= np.linalg.norm(up)
        side = np.cross(up, d)
        o = [(-.02, -.085), (L * .62, -.10)] + [(L + r * .95 * math.cos(v), r * .95 * math.sin(v)) for v in np.linspace(-PI + .7, -PI / 2 + .1, 6)] + [(L + r * .95 * math.cos(v), r * .95 * math.sin(v)) for v in np.linspace(PI / 2 - .1, PI - .7, 6)] + [(L * .62, .10), (-.02, .085)]
        q = np.array([top + d * a + side * b + up * (ww + .115) for a, b in o])
        A(_plate(q, .012, up), f"wb_{who}_low", **P)
        for v in (.22, .52):
            m = top + d * L * v
            A(rod(m, m + up * (ww + .12), .012, 6), "wb_steel", **P)
        nm = f"w{i}"
        R.part(nm, tuple(c), parent="gear")
        _wheel(lambda m, mt, at, rot, part: A(m, mt, at, rot, part=part), tuple(c), r, ww, part=nm)
    return (foot[0], foot[1], zf), tail


def _tail(R, who):
    """tailplane with the elevator, fin with the rudder (real hinges), struts of the enemy"""
    tp, fin = (GF_TP, GF_FIN) if who == "gf" else (RF_TP, RF_FIN)
    mt = f"wb_{who}_tail"
    lite = R.lite
    A = R.add
    xh = -4.62 if who == "gf" else XR
    if who == "gf":
        q = np.r_[np.linspace(.02, 1.45, 4 if lite else 11), 1.76 * .9995 * np.sin(np.linspace(1.0, PI / 2, 4 if lite else 9))]
    else:
        q = np.r_[np.linspace(.02, 1.36, 4 if lite else 11), 1.38 + .22 * np.sin(np.linspace(.15, PI / 2, 3 if lite else 7))]
    hinge = lambda q: np.clip(tp.frac(q, xh), .2, .96)
    if not lite:
        y = float(tp.y(0))
        R.part("elev", (xh - .006, y, 0))
    a = .13 if who == "gf" else .05
    for sd in (1, -1):
        lift(R, tp, np.unique(q), sd, hinge, () if lite else [(a, tp.b * .9995, "elev")], mt, mt, inner=.17 if who == "gf" else .20, fine=.5 if lite else 1)
    if who == "rf":
        for sd in (1, -1):
            a_, b_ = np.array([-4.32, .585, sd * .78]), RF_HULL.at(-4.18, .10, sd)
            if lite:
                A(rod(a_, b_, .018, 5), "wb_rf_low")
            else:
                m = loft([np.stack([p[0] + .035 * np.cos(v) + 0 * v, p[1] + .012 * np.sin(v), p[2] + 0 * v], 1) for p in (a_, b_) for v in [np.linspace(0, 2 * PI, 14, endpoint=False)]]).outward((a_ + b_) / 2)
                A(m, "wb_rf_low")
                for p in (a_, b_):
                    A(pebble(.10, .035, .045, 3, 12, 6), "wb_steel", p)
    # fin and rudder
    top = fin.b
    qf = np.r_[np.linspace(.40, top - .16, 5 if lite else 14), top - .16 + .16 * np.sin(np.linspace(.2, PI / 2 - .04, 3 if lite else 7))]
    hz = lambda q: np.clip(fin.frac(q, XR), .02, .985)
    f = FA if not lite else (1 - np.cos(np.linspace(0, PI, 6))) / 2
    q = np.unique(np.r_[.30, qf])[:, None]
    HH = hz(q)
    for sg in (1, -1):
        A(fin.sheet(q, f[None] * HH, sg), mt)
    U, D = fin.p(q[:, 0], HH[:, 0], 1), fin.p(q[:, 0], HH[:, 0], -1)
    A(grid(np.stack([U, (U + D) / 2 + [.02, 0, 0], D], 1), to=(-1, 0, 0)), "wb_gap")
    if not lite:
        R.part("rud", (XR, .5, 0))
    part = None if lite else "rud"
    q = np.unique(np.r_[np.linspace(-.02, .30, 3 if lite else 8), qf])[:, None]
    HH = np.clip(fin.frac(q, XR - .012), .02, .99)
    k = np.linspace(0, 1, 4 if lite else 9)[None]
    F_ = HH + (1 - HH) * k
    for sg in (1, -1):
        A(fin.sheet(q, F_, sg), mt, part=part)
    U, D = fin.p(q[:, 0], HH[:, 0], 1), fin.p(q[:, 0], HH[:, 0], -1)
    A(grid(np.stack([(U + D) / 2 + (U - D) / 2 * math.cos(v) + np.array([.9, 0, 0]) * np.linalg.norm(U - D, axis=1, keepdims=True) * .5 * math.sin(v) for v in np.linspace(0, PI, 6)], 1), to=(1, 0, 0)), "wb_gap", part=part)
    if lite:
        return
    for y in (.62, .98, 1.24):                                    # hinges and the horn with its cable
        A(bx(XR - .035, XR + .03, y - .02, y + .02, -.052, .052, .006), "wb_steel")
    for sd in (1, -1):
        A(rod((XR - .03, .16, sd * .05), (XR - .03, .16, sd * .115), .010, 6), "wb_steel", part="rud")
        A(tube([(XR - .03, .16, sd * .105), (-4.30, .17, sd * .215)], .004, 4), "wb_wire")
    A(pebble(.05, .045, .035, 2.5, 12, 6), "wb_navw", (-5.365 if who == "gf" else -5.335, .55, 0), part="rud")


# ---------------------------------------------------------------- nose
SPN = dict(gf=(.388, .70), rf=(.372, .46))                     # spinner: radius, length


def _spinner(who, k=1.0, seg=36):
    """profile (radius, x) of the spinner, base at x = 0: back ring, a groove, then the dome"""
    r, L = SPN[who]
    b = [(r * .96, -.035), (r * 1.012, -.032), (r * 1.020, -.026), (r * 1.020, .010), (r * 1.010, .016), (r * .962, .018), (r * .962, .028)]
    if who == "gf":
        f = lambda v: max(1e-4, r * (1 - v ** 2.0) ** .64)
        u = np.linspace(.031 / L, 1, 20)
        q = b + [(f(v), v * L) for v in u]
    else:
        u = np.linspace(.031 / L, 1, 15)
        q = b + [(r * math.sqrt(max(1 - (v * .93) ** 2.3, 0)), v * L) for v in u] + [(.092, L + .012), (.080, L + .012)]
    return [(a * k, x * k) for a, x in q]


XN, PR = dict(gf=2.115, rf=2.075), 1.48


def _airscrew(lite):
    """one blade standing on +y with a round tip, the shaft along x"""
    y1 = PR * .78
    y = np.r_[np.linspace(.22, y1, 6 if lite else 13), y1 + (PR - y1) * np.sin(np.linspace(0, PI / 2, 4 if lite else 11)[1:])]
    u = (y - .22) / (PR - .22)
    c = .275 * np.interp(u, [0, .10, .35, .62, .80, 1], [.36, .54, .94, 1.0, .97, .90]) * np.sqrt(np.clip(1 - np.clip((y - y1) / (PR - y1), 0, 1) ** 2.3, .0016, 1))
    t = .081 * np.interp(u, [0, .12, .4, 1], [1.0, .62, .30, .13]) * np.sqrt(c / c.max()).clip(.12, 1)
    a = np.radians(50 - 30 * u ** .6)[:, None]
    v = np.linspace(0, 2 * PI, 9 if lite else 23)[None]
    f0, f1 = c[:, None] * (.5 * np.cos(v) - .05), t[:, None] * .5 * np.sin(v) * (1 + .35 * np.cos(v))
    P = np.stack([f1 * np.cos(a) + f0 * np.sin(a), np.broadcast_to(y[:, None], f0.shape), -f0 * np.cos(a) + f1 * np.sin(a)], -1)
    U = np.stack([np.broadcast_to(y[:, None], f0.shape), np.broadcast_to(v * .05, f0.shape)], -1)
    return grid(P, U, True, P.mean(1, keepdims=True))


def _propeller(R, who):
    """blades and spinner on the part `prop`; the running blur on the part `disc`, which carries its own spinner"""
    x, lite = XN[who], R.lite
    A = R.add
    R.part("prop", (x + .10, 0, 0))
    R.part("disc", (x + .10, 0, 0))
    R.pose["disc"] = dict(s=(.001,) * 3)
    R.pose["prop"] = dict(r=(18, 0, 0))
    sp = "wb_spin" if who == "gf" else "wb_sping"
    r0, L0 = SPN[who]
    blurs = ("blur1", "blur2") if who == "gf" and not lite else ()      # the steps between the running disc and the standing blades
    for q in blurs:
        R.part(q, (x + .10, 0, 0))
        R.pose[q] = dict(s=(.001,) * 3)
    for part, k in (("prop", 1.0), ("disc", .992), *((q, .992) for q in blurs)):
        m = _xt(_spinner(who, k), 14 if lite else 40)
        for a_, b_, mt in ((-.040, .017, "wb_back"), (.292, .303, "wb_gap"), (.330, .368, "wb_ring"), *(((.048, .160, "wb_spinb"),) if part == "disc" else ()))[:3 if part != "disc" else 4] if who == "gf" else ((-.040, .017, "wb_back"),):
            w, m = cutm(m, lambda v: np.minimum(v[:, 0] - a_, b_ - v[:, 0]))      # steel back ring, groove, thin painted ring: the same at every angle. On the disc the blade openings smear into a paler band
            A(w, mt, (x, 0, 0), part=part)
        if who == "rf" and not lite:                             # a white band round the tip: it looks the same however far it has turned
            w, m = cutm(m, lambda v: np.minimum(v[:, 0] - .225, .367 - v[:, 0]))
            A(w, "wb_white", (x, 0, 0), part=part)
        A(m, sp, (x, 0, 0), part=part)
        if who == "rf":
            A(back(_xt([(.080, .47), (.075, .33)], 16)), "wb_hole", (x, 0, 0), part=part)
            A(_disc(.0795, 16), "wb_hole", (x + .33, 0, 0), part=part)
        if not lite:
            A(back(_disc((r0 - .015) * k, 30)), "wb_iron", (x - .034, 0, 0), part=part)
            prof = _spinner(who)[7:]
            rad = lambda q: np.interp(q, [v[1] for v in prof], [v[0] for v in prof])
            if part != "disc":
                for k3 in range(3):                                # screws of the dome between the blades
                    a = np.radians(k3 * 120 + np.array([-60, -30, 30, 60])) + 0
                    xs = .058
                    R.dots(np.c_[np.full(4, x + xs), np.cos(a) * rad(xs), np.sin(a) * rad(xs)], np.c_[0 * a + .25, np.cos(a), np.sin(a)], .0135, "wb_steel", part=part, mesh=SCREW)
                    u = np.linspace(0, 2 * PI, 33)                # the opening through which the blade comes, with a rolled lip
                    def spot(f, d=0.0):
                        ex, ez = .104 + .086 * f * np.cos(u), .132 * f * np.sin(u)
                        rr = rad(ex) + d
                        return np.stack([ex, np.sqrt(np.maximum(rr ** 2 - ez ** 2, 0)), ez], 1)
                    lip = tube(spot(1.0, .002), .011, 7, caps=False)
                    dark = grid(np.array([spot(f, .003) for f in (1.0, .66, .33, .02)]), None, True, (.1, 0, 0))
                    A(lip, sp, (x, 0, 0), (k3 * 120, 0, 0), part=part)
                    A(dark, "wb_hole", (x, 0, 0), (k3 * 120, 0, 0), part=part, shadow=False)
    b = _airscrew(lite)
    rest, tip = cutm(b, lambda v: PR * .88 - v[:, 1])
    for k in range(3):
        for m, mt in ((rest, "wb_blade"), (tip, "wb_tip")):
            A(m, mt, (x + .10, 0, 0), (k * 120, 0, 0), part="prop")
        for part in () if lite else ("prop", *blurs):                                               # steel cuff round the blade's foot
            A(lathe([(.090, 0), (.090, .055), (.096, .060), (.096, .080), (.088, .086), (.078, .125), (.066, .150), (.060, .152)], 22).move((0, r0 - .10, 0)), "wb_plate", (x + .10, 0, 0), (k * 120, 0, 0), part=part)
    n = 24 if lite else 60
    a = np.linspace(0, 2 * PI, n + 1)
    rr = np.array([.20, .7, 1.1, PR])
    P = np.stack([np.broadcast_to(.02 * (1 - rr / PR)[:, None], (4, n + 1)), np.outer(rr, np.cos(a)), np.outer(rr, np.sin(a))], 2)
    m = grid(P, np.stack([P[..., 2] / PR * .5 + .5, P[..., 1] / PR * .5 + .5], -1), to=(1, 0, 0))
    A(twin(m), "wb_disc", (x + .10, 0, 0), part="disc", shadow=False)
    for q in blurs:
        A(twin(m), "wb_" + q, (x + .10, 0, 0), part=q, shadow=False)


EXY = dict(gf=(.135, 1.60, .232), rf=(-.150, 1.56, .235))     # height, foremost x and spacing of the exhausts


def _t3(p):
    return tuple(round(float(v), 3) for v in p)


def _exhausts(R, H, who, eng=False, base=0.0):
    """six flattened stubs a side, open and dark inside; returns their 12 mouths"""
    y, x0, dx = EXY[who]
    out = []
    A = R.add
    for sd in (1, -1):
        if not R.lite and not eng:
            for m in slab(on_hull(H, sd, base), x0 - 5 * dx - .13, x0 + .115, y - .082, y + .082, lambda q: np.ones_like(q), .013, .035, (22, 7), .006):
                A(m, "wb_plate")                                   # dark steel plate
            for yy in (y - .064, y + .064):
                X = x0 - dx / 2 - np.arange(-1, 6) * dx
                X = np.clip(X, x0 - 5 * dx - .10, x0 + .085)
                R.dots(H.at(X, np.full(len(X), yy), sd, base + .013), (0, 0, sd), .0115, "wb_steel", mesh=SCREW)
        for k in range(6):
            x = x0 - k * dx
            p = H.at(x, y, sd, base)
            n = H.out(x, float(H.deg(x, y, sd)))
            path = W.crv([p - n * (.03 if not eng else .19) + [.035, 0, 0], p + n * .060 + [.018, 0, 0], p + n * .112 + [-.020, .003, 0], p + n * .158 + [-.092, .010, 0]], 2 if R.lite else 6)
            t = np.gradient(path, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            v = np.linspace(0, 2 * PI, 7 if R.lite else 15)
            rows, inn = [], []
            for i, (c, d) in enumerate(zip(path, t)):
                j = i / (len(path) - 1)
                a, b = .043 + .017 * j, .035 + .001 * j              # tall and narrow at the mouth
                u = np.cross(d, [0, 1, 0]) * sd
                u /= np.linalg.norm(u)
                w = np.cross(u, d) * (1 if sd > 0 else -1)
                rows.append(c + np.outer(np.sin(v), w) * a + np.outer(np.cos(v), u) * b)
                inn.append(c + (np.outer(np.sin(v), w) * a + np.outer(np.cos(v), u) * b) * .80)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            U = np.stack(np.broadcast_arrays(L[:, None] + .11 * k, v[None] * .05 + .07 * k), -1)
            j = len(rows) - (2 if R.lite else 4)                    # the end is black with soot
            A(grid(rows[:j + 1], U[:j + 1], True, path[:j + 1, None]), "wb_stub")
            A(grid(rows[j:], U[j:], True, path[j:, None]), "wb_soot")
            e = path[-1]
            if not R.lite:
                A(tube(rows[-1], .0075, 6, caps=False), "wb_soot")
                A(back(grid(inn[-4:], None, True, path[-4:, None])), "wb_hole", shadow=False)
            c = np.array(inn[-4 if not R.lite else -1])
            kk = np.arange(len(v) - 1)
            m = Mesh(np.vstack([c[:-1].mean(0), c[:-1]]), np.stack([0 * kk, 1 + kk, 1 + (kk + 1) % len(kk)], 1))
            A(m if m.n[0] @ t[-1] > 0 else back(m), "wb_hole", shadow=False)
            out.append((_t3(e), _t3(t[-1])))
    return out


# ---------------------------------------------------------------- engine of the open fighter, loose covers
COWLG = (.150, 2.0, -.30, .17)                                    # the same for the enemy
COWL = (.145, 2.035, -.30, .285)                                  # engine covers: x from, x to, lower edge of the side covers, joint of the top cover


def _fire(R, H, ex):
    """short flames at the 12 exhaust mouths, twice in different shapes, and once small for the first and last pictures: the hidden parts fire0, fire1, fire2; fire3 = one long burst, for a bang or a cough"""
    lite = R.lite
    for j in (0, 1, 2, 3):
        nm = R.part(f"fire{j}", (.90, 0, 0))
        R.pose[nm] = dict(s=(.001,) * 3)
        g = np.random.default_rng(131 + j)
        for i, (p, d) in enumerate(ex):
            p, sd = np.array(p, float), 1 if p[2] > 0 else -1
            n = np.array(H.out(p[0], float(H.deg(p[0], p[1], sd))), float).reshape(3) * [0, 1, 1]      # away from the body
            n /= np.linalg.norm(n)
            w = np.array([0, abs(n[2]), -n[1] * np.sign(n[2])])     # up along the body
            L = (.090 if j == 2 else .285 if (i + j) % 2 else .215) * g.uniform(.90, 1.10)
            thin = .72 if j == 2 else 1.0
            if j == 3:
                L, thin = (1.02, .74, .92, .66, .86, 1.10)[i % 6] * g.uniform(.94, 1.06), 1.45
            # (start up, out, up, length, half height, half width): one big tongue that washes over the next pipe, a small one above and one below it that part from it late
            for y0, o, up, l, a, b in ((0, .040, .010, L, .040, .024), (.012, .034, .034, L * g.uniform(.56, .74), .020, .016), (-.012, .034, -.028, L * g.uniform(.46, .64), .018, .015))[:1 if lite or j == 2 else 3]:
                big = a > .03
                u = np.array([0, .35, .7, 1.0]) if lite else np.array([0, .10, .24, .40, .57, .74, .89, 1.0]) if big else np.array([0, .20, .44, .70, .88, 1.0])
                f = g.uniform(0, 2 * PI, 2)
                sw = u ** 1.3 * (1.7 - .7 * u)
                x_ = .045 - (l + .045) * u                         # the root lies deep inside the pipe
                c = p + np.outer(x_, [1, 0, 0]) + np.outer(o * _ss(0, .62, u) + (.13 if j == 3 else .11) * l * u + .008 * sw * np.sin(5.0 * u + f[0]), n) + np.outer(y0 + up * (2.2 if j == 3 else 1) * u ** 1.6 + (.030 if j == 3 else .015) * sw * np.sin(6.0 * u + f[1]), w)
                r = np.interp(u, [0, .10, .24, .40, .57, .74, .89, 1], [.42, .66, .92, 1.0, .80, .50, .22, .02]) * thin
                v = np.linspace(0, 2 * PI, (6 if lite else 10 if big else 8))
                P = c[:, None] + r[:, None, None] * (a * np.sin(v)[None, :, None] * w + b * np.cos(v)[None, :, None] * n)
                uv = np.stack(np.broadcast_arrays(v[None] / (2 * PI) + g.random(), .985 * u[:, None] + .005), -1)
                R.add(grid(P, uv, True, c[:, None]), "wb_fire", part=nm, shadow=False)


def _engine(R):
    """a twelve-cylinder engine in its frame, with firewall, coolant tank, pipes, wires and carburettor"""
    A = R.add
    H = GF_HULL
    q = H.pt(.150, np.linspace(0, 360, 49)[:-1], -.022)            # firewall with its things
    m = Mesh(np.vstack([[.150, -.05, 0], q]), [[0, 1 + k, 1 + (k + 1) % 48] for k in range(48)])
    A(m if m.n[0, 0] > 0 else back(m), "wb_innerg")
    A(tube(np.vstack([q, q[:1]]) + [.004, 0, 0], .012, 6, caps=False), "wb_steel")
    e = H.pt(.158, np.arange(0, 360, 12), -.055)
    R.dots(e, (1, 0, 0), .010, "wb_steel", mesh=SCREW)
    A(box(.13, .24, .30, .03), "wb_dkgreen", (.23, .20, 0))
    A(_xt([(.030, 0), (.034, .02), (.034, .035), (1e-4, .04)], 12).move(rot=(0, 0, 90)), "wb_brass", (.23, .44, .08))
    for z in (-.10, .10):
        A(_band([(.16, .32, z), (.302, .33, z), (.302, .20, z)], .025, .004), "wb_steel")
    # case and sump
    sec = [(.36, .17), (.50, .20), (1.62, .20), (1.70, .16)]
    ring = lambda x, w, y0, y1: np.stack([np.full(8, x), *np.array([(y0, -w * .55), (y0, w * .55), (y0 + .10, w * .85), (y1 - .10, w), (y1, w * .62), (y1, -w * .62), (y1 - .10, -w), (y0 + .10, -w * .85)]).T], 1)
    A(loft([ring(x, w, -.50 + (.06 if x > 1.6 else 0), -.09) for x, w in sec]).flat().outward((1.0, -.3, 0)), "wb_iron")
    for x in np.linspace(.52, 1.60, 7):
        A(bx(x - .012, x + .012, -.44, -.12, -.212, .212, .006), "wb_iron")
    for s in (-1, 1):
        A(bx(.40, 1.68, -.235, -.205, min(s * .19, s * .235), max(s * .19, s * .235), .006), "wb_steel")
        A(nuts([(x, -.198, s * .222) for x in np.linspace(.44, 1.64, 16)], .012, (0, 0, 0)), "wb_brass")
    # two banks of six cylinders
    for s in (-1, 1):
        f = lambda m, mt, at=(0, 0, 0), rot=(0, 0, 0): A(m.move(at, rot).move((0, -.22, 0), (s * 26, 0, 0)), mt)
        f(box(1.36, .31, .140, .012), "wb_alu", (1.02, .15, 0))
        f(box(1.40, .026, .176, .006), "wb_steel", (1.02, .295, 0))
        f(box(1.40, .026, .172, .006), "wb_steel", (1.02, .445, 0))
        for k in range(6):
            x = 1.60 - .232 * k
            f(box(.150, .115, .010, .004), "wb_steel", (x, .325, s * .070))
            f(xc(1, 1, 10).move(rot=(0, 90, 0), scale=(.058, .046, .02)), "wb_hole", (x, .372, s * .078))
            f(nuts([(x + a, .372 + b, s * .078) for a in (-.062, .062) for b in (-.035, .035)], .010), "wb_brass")
            f(bx(-.006, .006, .165, .29, -.074, .074, .002), "wb_iron", (x - .116, 0, 0))
            f(cyl(.016, .035, None, 8), "wb_cream", (x + .03, .40, -s * .068), (-s * 90, 0, 0))
            f(tube(W.crv([(x + .03, .40, -s * .10), (x + .035, .45, -s * .125), (x + .02, .485, -s * .108)], 4), .006, 5), "wb_hose")
        f(box(1.38, .070, .150, .030), "wb_black", (1.02, .468, 0))
        for z in (-.035, .0, .035):
            f(box(1.20, .010, .012, .004), "wb_black", (1.02, .536, z))
        f(nuts([(x, .470, z) for x in np.linspace(.36, 1.68, 13) for z in (-.080, .080)], .011, (0, 0, 0)), "wb_brass")
        f(cyl(.028, .03, None, 14), "wb_brass", (.56, .535, 0))
        f(tube([(.34, .487, -s * .108), (1.70, .487, -s * .108)], .015, 8), "wb_brass")
        f(_xt([(.075, 0), (.075, .02), (.055, .03), (1e-4, .032)], 16), "wb_iron", (1.70, .42, 0))
    # inlet trunk between the banks
    A(tube([(.40, .10, 0), (1.62, .10, 0)], .062, 14), "wb_alu")
    for x in (.62, 1.02, 1.42):
        A(_xt([(.070, -.018), (.070, .018)], 16), "wb_steel", (x, .10, 0))
        for s in (-1, 1):
            A(tube(W.crv([(x + .10, .10, s * .04), (x + .10, .16, s * .075), (x + .10, .19, s * .11)], 4), .032, 9), "wb_alu")
    # blower, carburettor with its brass float chamber, magnetos
    A(_xt([(1e-4, .30), (.10, .30), (.17, .325), (.205, .36), (.205, .40), (.16, .43), (1e-4, .44)], 28), "wb_alu", (0, -.10, 0))
    A(nuts([(.30, -.10 + math.cos(a) * .185, math.sin(a) * .185) for a in np.arange(12) * PI / 6], .010, (0, 0, 90)), "wb_steel")
    A(tube(W.crv([(.34, -.14, 0), (.27, -.24, 0), (.27, -.34, 0)], 5), .060, 12), "wb_alu")
    for s in (-1, 1):
        A(cyl(.062, .12, None, 18), "wb_brass", (.30, -.47, s * .115))
        A(lathe([(.068, 0), (.068, .018), (.03, .03), (1e-4, .032)], 18), "wb_brass", (.30, -.35, s * .115))
        A(nuts([(.30 + math.cos(a) * .054, -.334, s * .115 + math.sin(a) * .054) for a in np.arange(5) * 2 * PI / 5], .008, (0, 0, 0)), "wb_steel")
        A(xc(.052, .15, 16), "wb_black", (.40, .13, s * .135))
        A(_xt([(.058, 0), (.050, .035), (1e-4, .04)], 16), "wb_brass", (.475, .13, s * .135))
        for k in range(4):
            A(tube(W.crv([(.50, .13 + .02 * (k - 1.5), s * .135), (.56, .20 + .01 * k, s * (.13 + .008 * k)), (.60, .205, s * .125)], 4), .006, 5), "wb_hose")
        # coolant pipes down the sides, generator, frame of the engine
        A(tube(W.crv([(.36, -.36, s * .12), (.46, -.34, s * .27), (.80, -.31, s * .285), (1.40, -.30, s * .265), (1.72, -.18, s * .20), (1.80, -.02, s * .19)], 6), .028, 10), "wb_dkgreen")
        for x, z in ((.62, .28), (1.20, .275)):
            A(_xt([(.034, -.02), (.034, .02)], 14), "wb_brass", (x, -.322 if x < 1 else -.305, s * z))
        A(tube([(.16, -.02, s * .43), (.72, -.10, s * .335), (1.70, -.24, s * .235)], .021, 10), "wb_inner")
        A(tube([(.16, -.46, s * .34), (.72, -.10, s * .335)], .018, 9), "wb_inner")
        A(tube([(.72, -.10, s * .335), (1.10, -.40, s * .22)], .015, 8), "wb_inner")
        for p in ((.72, -.10, s * .335), (1.70, -.24, s * .235), (.17, -.02, s * .43), (.17, -.46, s * .34)):
            A(sphere(.032, 12, 8), "wb_steel", p)
        A(_xt([(.05, .154), (.05, .165), (.032, .18)], 12), "wb_steel", (0, -.02, s * .43))
    A(xc(.060, .20, 16), "wb_iron", (.86, -.36, -.265))
    A(_xt([(.055, 0), (.045, .03), (1e-4, .032)], 14), "wb_brass", (.96, -.36, -.265))
    A(cyl(.045, .20, None, 14), "wb_red", (.235, -.16, .34))
    A(cyl(.022, .04, None, 10), "wb_brass", (.235, .04, .34))
    # gear case, shaft, header tank
    A(_xt([(.165, 1.66), (.190, 1.70), (.190, 1.80), (.150, 1.88), (.095, 1.92), (.085, 1.97), (.060, 1.97), (.060, 2.10)], 28), "wb_iron", (0, 0, 0))
    A(nuts([(1.80, math.cos(a) * .172, math.sin(a) * .172) for a in np.arange(14) * PI / 7], .011, (0, 0, -90)), "wb_steel")
    a = np.linspace(.30, PI - .30, 22)
    A(tube(np.stack([np.full(22, 1.80), np.sin(a) * .245 + .02, np.cos(a) * .245], 1), np.interp(np.linspace(0, 1, 22), [0, .08, .92, 1], [.045, .068, .068, .045]), 14), "wb_brass")
    A(cyl(.026, .045, None, 12), "wb_steel", (1.80, .315, 0))
    for v in (.9, PI - .9):
        A(W.torus(.072, .007, 20, 6).move(rot=(0, 0, 0)).move((0, 0, 0), (-90 + math.degrees(v) * -1 + 90, 0, 0)), "wb_steel", (1.80, math.sin(v) * .245 + .02, math.cos(v) * .245))
    A(tube(W.crv([(.24, .30, -.14), (.50, .30, -.30), (1.00, .14, -.33), (1.50, .03, -.30)], 6), .009, 6), "wb_copper")
    A(tube(W.crv([(.24, .05, .24), (.52, .02, .345), (1.00, .0, .335), (1.60, -.05, .28)], 6), .009, 6), "wb_copper")


SLOT = (.28, 1.715, .063, .207)                                   # opening for the exhausts in the side covers: x, x, y, y


def _covers():
    """the three loose engine covers in the plane's place: top, right, left"""
    x0, x1, lo, hi = COWL
    m = GF_HULL.mesh(np.linspace(-.02, 2.09, 44), n=97)
    top = cutm(m, lambda v: np.minimum(np.minimum(v[:, 0] - x0 - .004, x1 - .004 - v[:, 0]), v[:, 1] - hi - .002))[0]
    out = [top]
    for s in (1, -1):
        out.append(cutm(m, lambda v: np.minimum(np.minimum(np.minimum(v[:, 0] - x0 - .004, x1 - .004 - v[:, 0]), np.minimum(hi - .002 - v[:, 1], v[:, 1] - lo - .002)), v[:, 2] * s))[0])
        out[-1] = cutm(out[-1], lambda v: np.maximum(np.maximum(SLOT[0] - v[:, 0], v[:, 0] - SLOT[1]), np.maximum(SLOT[2] - v[:, 1], v[:, 1] - SLOT[3])))[0]
    return out


def cowling(S, at=(0, 0, 0), rot=(0, 0, 0)):
    """the engine covers taken off the fighter: the arched top cover and the two side covers lying on the ground (y = 0); about 2.0 m x 2.4 m. at = the middle"""
    mats(S)
    from haulers import skin
    top, rt, lf = _covers()
    H_ = GF_HULL
    M = trs(at, rot)

    def lay(m, G, shift):
        inn, edge = skin(m, .018)
        inn = Mesh(inn.v, inn.i, inn.n)
        ribs = []
        for x in (.24, .85, 1.45, 1.94):                          # ribs on the inside
            i = np.argsort(np.arctan2(m.v[:, 1], m.v[:, 2]))
            v = m.v[i]
            k = np.abs(v[:, 0] - x) < .03
            y0, y1 = m.v[:, 1].min(), m.v[:, 1].max()
            if m is top:
                d = float(GF_HULL.deg(x, COWL[3] + .02))
                p = GF_HULL.pt(x, np.linspace(d, 180 - d, 15), -.026)
            else:
                s = 1 if m is rt else -1
                p = GF_HULL.at(np.full(12, x), np.linspace(COWL[2] + .02, COWL[3] - .02, 12), s, -.026)
            ribs.append(tube(p, .010, 5))
        slot = []
        if m is not top:                                          # steel rim round the long slot for the exhausts
            s = 1 if m is rt else -1
            X = np.linspace(SLOT[1] + .004, SLOT[0] - .004, 40)
            q = np.vstack([H_.at(X, np.full(40, SLOT[2] - .004), s, .002), H_.at(X, np.full(40, SLOT[3] + .004), s, .002)[::-1]])
            slot.append((tube(np.vstack([q, q[:1]]), .012, 6, caps=False), "wb_steel"))
        parts = slot + [(m, "wb_gf_body"), (inn, "wb_inner"), (Mesh(edge.v, edge.i, edge.n), "wb_steel")] + [(r, "wb_inner") for r in ribs]
        v = np.vstack([q.v for q, _ in parts]) @ G[:3, :3].T
        c = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, v[:, 1].min() - .002, (v[:, 2].min() + v[:, 2].max()) / 2])
        K = np.eye(4)
        K[:3, 3] = np.asarray(shift, float) - c
        K = M @ K @ G
        for q, mt in parts:
            S.add(Mesh(q.v @ K[:3, :3].T + K[:3, 3], q.i, q.n @ K[:3, :3].T, q.uv), mt)
    lean = math.degrees(math.atan2(.19, 1.86))
    lay(top, trs((0, 0, 0), (0, 4, 0)), (0, 0, 0))
    lay(rt, trs((0, 0, 0), (-90, 0, 0)) @ trs((0, 0, 0), (0, -lean, 0)), (.10, 0, .86))
    lay(lf, trs((0, 0, 0), (0, -7, 0)) @ trs((0, 0, 0), (90, 0, 0)) @ trs((0, 0, 0), (0, lean, 0)), (-.12, 0, -.88))


# ---------------------------------------------------------------- the whole plane
_KEPT = {}


def _rivets(R, H, wing, who, sill, end, cowl):
    """solid rivet heads along the joints of the skin. Their colour is read from the painted skin when the plane is put into a place (see _heads)"""
    gf = who == "gf"
    rings, longs = GF_JOINTS if gf else RF_JOINTS
    x1 = (COWL if gf else COWLG)[0] - .05
    R.rv = []
    g = _open(sill, end)

    def body(x, d):
        P, n = H.pt(x, d), H.out(x, d)
        k = (g(P) < -.03) & (P[:, 0] < x1) & (P[:, 0] > -4.7)
        d = (np.asarray(d, float) + 90) % 360
        R.rv.append((P[k], n[k], np.stack([(x - XA) / (XB - XA), d / 360], 1)[k], "body"))
    for x, a, b in rings:
        L = np.linalg.norm(np.diff(H.pt(x, np.linspace(a, b, 80)), axis=0), axis=1).sum()
        d = np.linspace(a, b, max(3, int(L / .125)))
        for o in (-.034, .034):
            body(np.full(len(d), x + o), d)
    for x0, x2, y, sd in longs:
        x = np.arange(min(x0, x2) + .07, max(x0, x2) - .05, .125)
        for o in (-.034,):
            body(x, H.deg(x, y + o, sd))
    fr, qs = (GF_FR, GF_Q) if gf else (RF_FR, RF_Q)
    for sd in (1, -1):
        for sg in (1, -1):
            Q, F_ = [], []
            for f, a, b in fr:
                q = np.arange(max(a, .98), b, .135)
                c = wing.le(q) - wing.te(q)
                for o in (.032,):
                    Q.append(q), F_.append(f + o / c)
            for q0 in qs:
                f = np.arange(.05, .72 if q0 > 2.8 else .93, .135 / float(wing.le(np.array(q0)) - wing.te(np.array(q0))))
                for o in (-.032, .032):
                    Q.append(np.full(len(f), q0 + o)), F_.append(f)
            q, f = np.concatenate(Q), np.concatenate(F_)
            P = wing.p(q, f, sg, sd)
            e = 1e-3
            n = np.cross(wing.p(q, f + e, sg, sd) - wing.p(q, f - e, sg, sd), wing.p(q + e, f, sg, sd) - wing.p(q - e, f, sg, sd))
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            n *= np.where(n[:, 1] * sg < 0, -1, 1)[:, None]
            k = np.ones(len(P), bool)
            if sg < 0:                                            # not over the holes for the wheels
                k = polyd(np.c_[P[:, 0], np.abs(P[:, 2])], _keyhole(WELL[who])) < -.03
            R.rv.append((P[k], n[k], _uvwing(P, sg)[k], "wing"))


def _heads(S, R, who):
    """gives the solid rivets the colour of the paint they sit in, a little lighter, so that they catch the light"""
    import os
    if R.lite or getattr(R, "rv_done", False) or not getattr(R, "rv", None):
        return
    pic = {k: cv2.imread(os.path.join(S.texdir, S.mats[f"wb_{who}_{k}"]["tex"])) for k in ("body", "wing")}
    if any(v is None for v in pic.values()):                       # a rough preview paints no skins
        return
    pic = {k: v[:, :, ::-1].astype(np.float32) / 255 for k, v in pic.items()}
    for P, n, uv, k in R.rv:
        im = cv2.blur(pic[k], (9, 9)) if False else pic[k]
        h, w = im.shape[:2]
        c = im[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
        R.sc.append((RIVET, "wb_head", P, n, .0155, np.clip(c * 1.45 + .035, 0, 1.2), None, None))
    R.rv_done = True


def _perdeg(H, x, d):
    """metres of skin per degree at x"""
    x = np.asarray(x, float)
    return np.linalg.norm(H.pt(x, np.full(x.shape, d + 1.0)) - H.pt(x, np.full(x.shape, d - 1.0)), axis=-1) / 2


def _trough(H, off):
    """the raider's two gun troughs in the top cover: the line of a trough (x -> point, way out, sideways) and its half width"""
    xs, xe = .64, 2.0
    dg = lambda x: np.interp(x, [.62, 1.94], [66, 58])

    def line(x, s):
        d = dg(x) if s > 0 else 180 - dg(x)
        q, n = H.pt(x, d, off), H.out(x, d)
        t = H.pt(x + 1e-3, dg(x + 1e-3) if s > 0 else 180 - dg(x + 1e-3), off) - H.pt(x - 1e-3, dg(x - 1e-3) if s > 0 else 180 - dg(x - 1e-3), off)
        t /= np.linalg.norm(t, axis=-1, keepdims=True)
        return q, n, np.cross(t, n)
    half = lambda x: .056 * np.sqrt(np.clip(1 - np.clip((xs + .20 - x) / .20, 0, 1) ** 2, 0, 1))
    return line, half, xs, xe


def _cowlplates(R, H, who, cov, body):
    """engine covers as real plates over a dark frame: one over the top, one on each side"""
    A = R.add
    gf = who == "gf"
    x0, x1, lo, hi = COWL if gf else COWLG
    g_, n_ = .007, (34, 34)
    hid = [cov]
    top = slab(round_hull(H), x0 + g_, x1 - g_, lambda x: H.deg(x, np.full(np.shape(x), hi + g_)), lambda x: 180 - H.deg(x, np.full(np.shape(x), hi + g_)), lambda x: _perdeg(H, x, 90), CV, .04, n_ if gf else (70, 90))
    parts = [*top]
    for s in (1, -1):
        parts += [*slab(on_hull(H, s), x0 + g_, x1 - g_, lo + g_, hi - g_, lambda x: np.ones_like(x), CV, .04, (34, 14))]
    if not gf:                                                   # cut open where the guns lie
        line, half, xs, xe = _trough(H, CV)

        def inside(v):
            out = np.full(len(v), -9.0)
            for s in (1, -1):
                q, n, sd = line(np.clip(v[:, 0], xs, 2.05), s)
                d = half(v[:, 0]) - np.abs(np.sum((v - q) * sd, 1))
                d = np.where(np.sum((v - q) * n, 1) < -.12, -9, d)
                out = np.maximum(out, np.where(v[:, 0] < xs, -9, d))
            return out
        parts = [cutm(m, lambda v: -inside(v))[0] for m in parts]
        hid = [cutm(cov, lambda v: -inside(v))[0]]
    for m in hid:
        A(m, "wb_gap", part="cowl")
    for m in parts:
        A(m, body, part="cowl")


def _hatches(R, H, who, cowl):
    """the small doors of the body, each with a hinge and two latches"""
    A = R.add
    for x0, x1, y0, y1, s in GF_HATCH if who == "gf" else RF_HATCH:
        on = x0 > .1
        if on and cowl == "open" and who == "gf":
            continue
        b, part = (CV, "cowl") if on else (0.0, None)
        off = .022
        M = on_hull(H, s, b)
        for m in slab(M, x0 + .004, x1 - .004, y0 + .004, y1 - .004, lambda x: np.ones_like(x), off, .03, (7, 8), .008):
            A(m, f"wb_{who}_body", part=part)
        q = np.linspace(y0 + .045, y1 - .045, 5)                   # hinge in front
        p, n, _ = M(np.full(5, x1 + .002), q)
        A(tube(p + n * .012, .0095, 7), "wb_steel", part=part)
        for f in (.25, .75):
            p, n, _ = M(np.array(x0 + .045), np.array(y0 + (y1 - y0) * f))
            p1, _, _ = M(np.array(x0 + .085), np.array(y0 + (y1 - y0) * f))
            A(strut(p + n * (off + .004) - (p1 - p) * .3, p1 + n * (off + .004), .020, .012, .003), "wb_steel", part=part)


def _plane(who, gear="up", cowl="shut", hood="shut", far=False):
    key = (who, gear, cowl, hood, far)
    if key in _KEPT:
        return _KEPT[key]
    R = Rec()
    R.lite = far
    A = R.add
    gf = who == "gf"
    H, wing = (GF_HULL, GF_WING) if gf else (RF_HULL, RF_WING)
    sill, end = (GF_SILL, -2.44) if gf else (RF_SILL, -2.30)
    body, fr = f"wb_{who}_body", "wb_frame" if gf else "wb_frameg"
    xn = XN[who] - .035
    # skin of the body
    xs = np.unique(np.round(np.r_[np.linspace(-4.75, xn, 23 if far else 118), XO, end, .145, 2.035], 4))
    m = H.mesh(xs, n=25 if far else 81)
    g = _open(sill, end)
    if not far:
        J = GF_JOINTS if gf else RF_JOINTS
        a_ = m.uv[:, 1] * 360 - 90
        e_ = np.cross(m.n, [1.0, 0, 0])
        e_ *= np.where(np.sum(e_ * (H.pt(m.v[:, 0], a_ + 1) - H.pt(m.v[:, 0], a_ - 1)), 1) < 0, -1, 1)[:, None]
        pillow(m, _cell(m.v[:, 0], (XA, *sorted(j[0] for j in J[0]), XB)), _cell(a_, (-128, -52, 0, 32, 90, 148, 180, 232, 308)), np.array([[1.0, 0, 0]]), e_, .085)
    m = cutm(m, lambda v: -g(v))[0]
    if cowl == "open" and gf and not far:
        x0, x1, lo, hi = COWL
        m, _ = cutm(m, lambda v: -np.minimum(np.minimum(v[:, 0] - x0, x1 - v[:, 0]), v[:, 1] - lo))
        pan = H.mesh(np.linspace(x0, x1, 30), n=81, off=-.012)
        pan = back(cutm(pan, lambda v: lo - v[:, 1])[0])
        A(Mesh(pan.v, pan.i, pan.n), "wb_inner", shadow=False)
        for s in (1, -1):
            x = np.linspace(x0, x1, 26)
            A(tube(H.at(x, np.full(26, lo), s, -.006), .010, 6), "wb_inner")
        for x in (x0, x1):
            d = float(H.deg(x, lo))
            A(tube(H.pt(x, np.linspace(d, 180 - d, 33), -.006), .010, 6), "wb_inner")
        _engine(R)
    elif not far:                                                 # the engine covers as a part of their own
        x0, x1, lo, hi = COWL if gf else COWLG
        cov, m = cutm(m, lambda v: np.minimum(np.minimum(v[:, 0] - x0, x1 - v[:, 0]), v[:, 1] - lo))
        R.part("cowl", (0, 0, 0))
        _cowlplates(R, H, who, cov, body)
        if gf:                                                   # the belly of the nose
            low_, m = cutm(m, lambda v: np.minimum(np.minimum(v[:, 0] - x0, 1.80 - v[:, 0]), lo + 1e-4 - v[:, 1]))
            A(low_, "wb_gap")
            q = lambda x: H.deg(x, np.full(np.shape(x), lo - .007))
            for i in slab(round_hull(H), x0 + .007, 1.793, lambda x: -90 + 0 * x, lambda x: q(x), lambda x: _perdeg(H, x, -60), CV, .04, (26, 22)):
                A(i, body)
            for i in slab(round_hull(H), x0 + .007, 1.793, lambda x: 180 - q(x), lambda x: 270 + 0 * x, lambda x: _perdeg(H, x, -60), CV, .04, (26, 22)):
                A(i, body)
    A(m, body)
    q = H.pt(xn, np.linspace(0, 360, 17 if far else 41)[:-1])        # closed in front with the shape of the body
    m = Mesh(np.vstack([q.mean(0), q]) - [.002, 0, 0], [[0, 1 + k, 1 + (k + 1) % len(q)] for k in range(len(q))])
    A(m if m.n[0, 0] > 0 else back(m), "wb_iron")
    q = H.pt(-4.75, np.linspace(0, 360, 25)[:-1])
    m = Mesh(np.vstack([q.mean(0), q]), [[0, 1 + k, 1 + (k + 1) % 24] for k in range(24)])
    A(m if m.n[0, 0] < 0 else back(m), "wb_gap")
    rim = _rimline(H, sill, end)
    A(tube(np.vstack([rim, rim[:1]]), .015 if far else .021, 4 if far else 9, caps=False), fr if far else "wb_roll")
    if not far:                                                   # lip between the rim and the wall inside
        a_, b_ = rim, _rimline(H, sill, end, -.040, .034)
        A(grid(np.stack([a_, b_]), out=(_rimline(H, sill, end, .12, .10))[None]), "wb_inner" if gf else "wb_innerg", shadow=False)
    _cockpit(R, H, sill, end, who)
    (_hood_gf if gf else _hood_rf)(R, H, sill, end, hood)
    n0 = len(R.p)
    _wing(R, wing, who, not far)
    if not far:                                                   # nothing of the wing's skin inside the cockpit
        def free(v):
            hw = np.abs(H.at(v[:, 0], np.clip(v[:, 1], -.50, .4), 1)[:, 2])
            return np.maximum.reduce([np.abs(v[:, 2]) - hw + .022, v[:, 0] + .02, -2.25 - v[:, 0]])
        for i in range(n0, len(R.p)):
            m, mt, part, sh = R.p[i]
            if part is None and mt == f"wb_{who}_wing" and np.abs(m.v[:, 2]).min() < .6:
                R.p[i] = (cutm(m, free)[0], mt, part, sh)
    _tail(R, who)
    _propeller(R, who)
    ex = _exhausts(R, H, who, cowl == "open" and gf, 0.0 if far or (cowl == "open" and gf) else CV)
    _fire(R, H, ex)
    foot = tail = None
    if not far:
        _rivets(R, H, wing, who, sill, end, cowl)
        foot, tail = _gear(R, wing, who, gear)
        _small(R, H, who, cowl)
        _hatches(R, H, who, cowl)
    else:
        for z in ((2.22, -2.22) if gf else (2.0, -2.0)):
            y = float(wing.p(2.2, .5, -1)[1])
            A(bx(-1.1, -.15, y - (.20 if gf else .10), y + .025, z - (.30 if gf and z > 0 else .17 if gf else .34), z + (.30 if gf and z > 0 else .17 if gf else .34), .04), f"wb_{who}_low")
    gu = [_t3(wing.p(q, 0, 1, s)) for s in (1, -1) for q in (GUNS if gf else (2.25,))]
    tip = [_t3(wing.p(wing.b, .3, 1, s)) for s in (1, -1)]
    R.meta = dict(seat=SEAT, eyes=(SEAT[0] + .10, .84, 0.0), head=HEAD, stick=(-.88, .34, 0.0), stick_hands=[(-.88, .30, .07), (-.88, .30, -.07)], throttle=(-.80, .305, -.435), stick_local=(-.02, .82, 0.0), throttle_local=(.02, .175, .027), panel=(XP, .272, 0.0), lamp=_t3((XP - .02, .452, .148)), exhausts=ex, guns=gu, tail=(-5.36, .55, 0.0), wingtips=tip,
                  prop_r=PR, nose=_t3((XN[who] + SPN[who][1], 0, 0)), prop=_t3((XN[who] + .10, 0, 0)), sill=SILL, gun_barrels=None if gf else [_t3((p[0] + .47, p[1], p[2])) for p in gu], foot=foot, tailfoot=tail, span=wing.b * 2)
    _KEPT[key] = R
    return R


def _small(R, H, who, cowl):
    """fasteners, mast with its wire, handles, louvres, guns on the nose"""
    A = R.add
    gf = who == "gf"
    x0, x1, lo, hi = COWL if gf else COWLG
    if cowl != "open" or not gf:
        for s in (1, -1):                                         # round fasteners along the engine covers
            x = np.arange(x0 + .10, x1 - .07, .178)
            for y in (hi + .040, hi - .040, lo + .040):
                d = H.deg(x, np.full(len(x), y), s)
                R.dots(H.pt(x, d, CV), H.out(x, d), .0135, "wb_steel", part="cowl", mesh=SCREW)
        d = np.arange(-60, 241, 15.0)
        for x in (x0 + .045, x1 - .045):
            q, n = H.pt(np.full(len(d), x), d, CV), H.out(np.full(len(d), x), d)
            k = (q[:, 1] > lo + .06) & (np.abs(q[:, 1] - hi) > .06)
            if not gf and x > 1:                                 # not in the gun troughs
                k &= (np.abs(d - 58) > 12) & (np.abs(d - 122) > 12)
            R.dots(q[k], n[k], .0135, "wb_steel", part="cowl", mesh=SCREW)
    d = np.arange(-20, 201, 9.0)
    X = np.full(len(d), x0 - .030)
    k = np.abs(d - 90) < 200
    R.dots(H.pt(X, d)[k], H.out(X, d)[k], .0062, "wb_steel")
    xm, y0, y1 = (-2.66, .775, 1.30) if gf else (-2.46, .755, 1.22)
    mast = loft([np.stack([xm - .05 * u + (w_ * np.cos(v)), 0 * v + y0 + (y1 - y0) * u, .017 * (1 - .5 * u) * np.sin(v)], 1) for u, w_ in ((0, .055), (.5, .042), (1, .028)) for v in [np.linspace(0, 2 * PI, 14, endpoint=False)]]).outward((xm, (y0 + y1) / 2, 0))
    A(mast, "wb_frame" if gf else "wb_frameg")
    fin = GF_FIN if gf else RF_FIN
    e = np.array([float(fin.le(np.array(fin.b - .10))) + .0, fin.b - .10, 0]) - [.03, 0, 0]
    A(tube(kit.sag((xm - .06, y1 - .015, 0), e, .03, 9), .0045, 4), "wb_wire")
    A(sphere(.012, 8, 6), "wb_cream", tuple(e + [.16, -.002, 0]))
    if gf:
        A(_xt([(.030, 0), (.028, .012), (.015, .02), (1e-4, .022)], 14).move(rot=(0, 0, 90)), "wb_navw", (-3.05, float(H.f[3](-3.05)) - .006, 0))
        p = H.at(-1.05, -.33, -1, .01)
        A(tube(W.crv([p + [.09, .01, .02], p + [.08, -.03, -.05], p + [-.08, -.03, -.05], p + [-.09, .01, .02]], 5), .011, 6), "wb_steel")      # foot step
    else:
        line, half, xs, xe = _trough(H, CV)
        for s in (1, -1):                                         # two guns in real troughs, cut into the top cover
            x = np.r_[xs + .20 * (1 - np.cos(np.linspace(0, PI / 2, 8))), np.linspace(xs + .23, xe, 18)]
            q, n, sd = line(x, s)
            w = half(x)[:, None] + .0005
            v = np.linspace(0, PI, 13)
            P = np.stack([q + sd * w * math.cos(u) - n * np.minimum(w * 1.05, .052) * math.sin(u) for u in v], 1)
            m = grid(P, out=(q - n * .5)[:, None])
            A(m, "wb_trough", part="cowl")
            e_ = np.vstack([(q + sd * w)[::-1], q - sd * w])
            A(tube(e_, .0105, 7), "wb_yellow", part="cowl")
            f = lambda a_, b_, r_, mt, k=2: A(tube(line(np.linspace(a_, b_, k), s)[0] - line(np.linspace(a_, b_, k), s)[1] * .008, r_, 14), mt)
            f(xs + .12, 1.52, .021, "wb_iron", 5)
            f(1.46, 1.94, .030, "wb_plate", 3)                     # the cooling jacket with its holes
            f(1.44, 1.48, .035, "wb_steel")
            f(1.915, 1.945, .034, "wb_steel")
            for i in range(6):
                c, m_, z_ = line(np.array(1.53 + i * .066), s)
                for u in (-.9, 0, .9):
                    o = m_ * math.cos(u) + z_ * math.sin(u)
                    R.dots(c - m_ * .008 + o * .0285, o, .0085, "wb_hole", mesh=DISK)
            c, m_, z_ = line(np.array(1.946), s)
            A(_disc(.022, 14), "wb_hole", c - m_ * .008)
        p, n = H.at(.62, .16, -1), H.out(.62, float(H.deg(.62, .16, -1)))      # big air horn on the left side
        c = p + n * .115
        ring = lambda x, r, k: np.stack([np.full(25, x), c[1] + np.cos(np.linspace(0, 2 * PI, 25)) * r, c[2] + k + np.sin(np.linspace(0, 2 * PI, 25)) * r], 1)
        rows = [(.30, .030, .10), (.38, .072, .06), (.48, .096, .02), (.60, .104, 0), (.72, .112, 0), (.765, .122, 0), (.775, .117, 0), (.765, .108, 0)]
        mid = np.array([[x, c[1], c[2] + k] for x, _, k in rows])[:, None]
        A(grid([ring(x, r, k) for x, r, k in rows], None, True, mid), "wb_yellow")
        A(back(grid([ring(.768, .110, 0), ring(.60, .085, 0)], None, True, mid[4:6])), "wb_hole")
        A(_disc(.0855, 20), "wb_hole", (.602, c[1], c[2]))
        for k in range(5):                                        # cooling louvres
            for s in (1, -1):
                x = 1.20 - k * .10
                y_ = np.linspace(.225, .325, 6)
                q = H.at(np.full(6, x), y_, s, CV)
                n = H.out(np.full(6, x), H.deg(np.full(6, x), y_, s))
                h = .036 * np.sin(np.linspace(.10, .90, 6) * PI)[:, None] ** .5
                P = np.stack([q + [.040, 0, 0], q + n * h * .55 + [.018, 0, 0], q + n * h * .95 + [-.008, 0, 0], q + n * h + [-.030, 0, 0]], 1)
                A(grid(P, out=(q - n * .3)[:, None]), "wb_yellow", part="cowl")      # a scoop that opens backwards
                A(grid(np.stack([q + n * .001 + [-.031, 0, 0], q + n * h * .92 + [-.031, 0, 0]], 1), to=(-1, 0, 0)), "wb_hole", part="cowl", shadow=False)
                A(grid(np.stack([q + n * .003 + [-.030, 0, 0], q + n * .003 + [-.056, 0, 0]], 1), out=q[:, None] - n[:, None]), "wb_hole", part="cowl", shadow=False)


def fighter(S, at=(0, 0, 0), rot=(0, 0, 0), node="fighter", gear="up", cowl="shut", hood="shut", far=False):
    """the home fighter of the 1940s, span 10.2 m, length 8.1 m. Parts under <node>_roll: prop (x), disc (scale), hood (slides p x -.74), stick (z), throttle (z), needle, needle2 (x), lamp (scale), elev, ailL, ailR (z), rud (y), gear with w0, w1 (z)"""
    mats(S)
    R = _plane("gf", gear, cowl, hood, far)
    _heads(S, R, "gf")
    R.put(S, at, rot, node, {})
    return dict(R.meta)


def raider(S, at=(0, 0, 0), rot=(0, 0, 0), node="raider", gear="up", cowl="shut", hood="shut", far=False):
    """the enemy fighter of the 1940s, span 9.6 m, length 7.9 m; the same parts as the fighter, but the hood swings to its right (rot x 0..100). The engine covers stay shut"""
    mats(S, "rf")
    R = _plane("rf", gear, "shut", hood, far)
    _heads(S, R, "rf")
    R.put(S, at, rot, node, {})
    return dict(R.meta)


def demo(S):
    """both planes high in the air over hazy fields, several times, to look at them"""
    import looks
    S.room = [-300, 300, -120, 200, -300, 300]
    looks.dome(S, "day")
    S.mat("wb_land", "#ffffff", T.get(S.texdir, "wb_land", T.fields, 1024, 6, 100), 420, 1.0)
    S.add(kit.ground(1700, 1700, 8), "wb_land", (0, -230, 0), shadow=False)
    run = lambda n: S.nodes[n + "_disc"].update(scale=[1.0] * 3) or S.nodes[n + "_prop"].update(scale=[.001] * 3)
    fighter(S, (0, 0, 0), (0, 0, 0), "gf")                      # the chase, level
    raider(S, (13, 2.2, 5.0), (0, 0, 0), "me")
    fighter(S, (0, 0, -60), (0, 0, -45), "spit2")                 # diving
    fighter(S, (60, 0, 0), (0, 0, 0), "spit3")                    # rolling over
    S.nodes["spit3_roll"]["rot"] = [150, 0, 0]
    raider(S, (60, 0, -60), (0, 0, 0), "me2")
    S.nodes["me2_roll"]["rot"] = [-125, 0, 0]
    raider(S, (0, 0, 60), (0, 0, -30), "me3", hood="open")
    fighter(S, (60, 0, 60), (0, 0, 0), "spit4", hood="open", gear="down")
    fighter(S, (100, 6, 10), (0, 20, 0), "spit5", far=True)
    raider(S, (100, 8, -10), (0, 0, 0), "me5", far=True)
    for n in ("gf", "me", "spit3", "me2", "me3", "spit5", "me5"):
        run(n)


def _stance(R):
    """how the fighter stands: (degrees nose up, height of its origin over the ground)"""
    (xa, ya, _), (xb, yb, _) = R.meta["foot"], R.meta["tailfoot"]
    t = math.atan2(yb - ya, xa - xb)
    return math.degrees(t), -(xa * math.sin(t) + ya * math.cos(t)) - .008


def parked(S, at=(0, 0, 0), yaw=0, node="fighter", cowl="shut", hood="shut"):
    """the fighter standing tail down on its wheels on the ground y = at[1], with chocks and their rope. `at` = the ground under the main wheels, yaw turns the nose.
    Returns the plane's points plus `ground`: the same points in the place's metres, and heights over the ground"""
    mats(S)
    R = _plane("gf", "down", cowl, hood, False)
    deg, h = _stance(R)
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    xf = R.meta["foot"][0] * c - R.meta["foot"][1] * s_
    G = trs(at, (0, yaw, 0))
    o = (G @ np.array([-xf, h, 0, 1]))[:3]
    R.put(S, tuple(float(v) for v in o), (0, yaw, round(deg, 3)), node, {}, skip=("fire0", "fire1", "fire2", "fire3"))      # it never flies: no flames
    S.mat("wb_chock", "#ffffff", T.get(S.texdir, "wb_chock", T.planks, "#b98a4e", 1024, 4, 88, "#4a2f1c"), .5, .85, bump=.5)
    S.mat("wb_rope", "#cbb489", rough=.95)
    zf = R.meta["foot"][2]
    wedge = [(-.13, 0), (.13, 0), (.13, .045), (.0, .165), (-.045, .165), (-.13, .15)]
    for sd in (1, -1):
        for f in (1, -1):
            m = kit.extrude([(-x * f, y) for x, y in wedge], .26)
            S.add(m, "wb_chock", (G @ np.array([f * .345, 0, sd * zf, 1]))[:3], (0, yaw, 0))
            for q in (-.095, .095):
                S.add(bx(-.012, .012, .0, .012, -.012, .012, .003), "wb_steel", (G @ np.array([f * .365, .163, sd * zf + q, 1]))[:3], (0, yaw, 0))
        p = np.array([(.36, .17, sd * (zf + .10)), (.42, .12, sd * (zf + .17)), (.30, .012, sd * (zf + .26)), (.05, .012, sd * (zf + .30)), (-.22, .012, sd * (zf + .25)), (-.40, .10, sd * (zf + .17)), (-.36, .17, sd * (zf + .10))])
        q = W.crv(p, 6)
        q[:, 1] = np.maximum(q[:, 1], .012)
        S.add(tube(q, .011, 6), "wb_rope", at, (0, yaw, 0))
    M = trs(o, (0, yaw, deg))
    w = lambda p: tuple(round(float(v), 3) for v in (M @ np.array([*p, 1.0]))[:3])
    H = lambda p: round(w(p)[1] - at[1], 3)
    lip = GF_WING.p(.95, .5, 1)
    out = dict(R.meta)
    out.update(pitch=round(deg, 2), origin=tuple(round(float(v), 3) for v in o), sill_height=H((-1.2, SILL, 0)), wing_height=H(lip), engine_height=H((1.0, .0, 0)), cowl_top=H((1.0, .45, 0)), prop_height=H(R.meta["prop"]), prop_clear=round(H(R.meta["prop"]) - PR * c, 3),
               ground=dict(seat=w(SEAT), head=w(HEAD), engine=w((1.0, 0, .30)), prop=w(R.meta["prop"]), wing_root=w(lip), carb=w((.30, -.40, .12)), nose=w(R.meta["nose"]), tail=w(R.meta["tail"]), wingtips=[w(p) for p in R.meta["wingtips"]]))
    return out


def yard(S):
    """the parked fighter with open covers on a grass field, to look at it"""
    import looks
    S.room = [-60, 60, .1, 40, -60, 60]
    looks.dome(S, "day")
    S.mat("wb_turf", "#ffffff", T.get(S.texdir, "wb_turf", T.grass, "#7fae48", "#4f8434", "#bcd66a", 1024), 5.0, .95, bump=.5)
    S.add(kit.ground(300, 300, 10), "wb_turf")
    print(parked(S, (0, 0, 0), 0, "gf", cowl="open"))
    cowling(S, (.9, 0, 3.6), (0, 12, 0))


# ---------------------------------------------------------------- poses that belong together: {part: {"rot"/"pos"/"scale": ..}}
def steer(node, push=0.0, bank=0.0, kick=0.0):
    """stick, elevator, ailerons and rudder together. push 1 = stick right forward (nose goes down), -1 = pulled back; bank 1 = roll to the right; kick 1 = nose to the right"""
    return {node + "_stick": dict(rot=[10 * bank, 0, -13 * push]), node + "_elev": dict(rot=[0, 0, 16 * push]), node + "_ailR": dict(rot=[0, 0, -15 * bank]), node + "_ailL": dict(rot=[0, 0, 15 * bank]), node + "_rud": dict(rot=[0, 18 * kick, 0])}


def gauge(node, power, fuel=None):
    """the big engine needle: power 0 = dead, 1 = full power, 1.25 = deep in the red; fuel 0 empty (red) .. 1 full (green)"""
    out = {node + "_needle": dict(rot=[A0 + (AF - A0) * power, 0, 0])}
    if fuel is not None:
        out[node + "_needle2"] = dict(rot=[-120 + 240 * fuel, 0, 0])
    return out


def engine_on(node, on=True):
    """the soft disc for a running engine, the standing blades for a dead one"""
    return {node + "_disc": dict(scale=1 if on else .001), node + "_prop": dict(scale=.001 if on else 1)}


def _after(cue, s):
    """a cue, s seconds later"""
    m = re.match(r"(L\w+(?::\w+)?)([+-][\d.]+)?$", cue)
    return f"{m.group(1)}{float(m.group(2) or 0) + s:+.3f}"


def fire_keys(node, t0, t1, fps=15):
    """keys for `nodes` of a shot: exhaust flames from t0 to t1, changing between the two shapes fps times a second (15 = every second picture of the film), dark before and after.
    t0 and t1 are seconds of the shot; or t0 is a cue (\"L24:6-0.05\") and t1 the number of seconds from there"""
    word = isinstance(t0, str)
    if word:
        n = float(t1)
        at = lambda q: _after(t0, math.floor(q * 100 + 1e-6) / 100)
    else:
        n = float(t1) - float(t0)
        at = lambda q: round(float(t0) + q, 4)
    m = max(1, int(round(n * fps)))
    out = {f"{node}_fire{j}": [dict(at=-5, scale=.001)] for j in (0, 1)}
    for i in range(m):
        for j in (0, 1):
            on = i % 2 == j and 0 < i < m - 1
            if on or i:
                out[f"{node}_fire{j}"].append(dict(at=at(i / fps), scale=1 if on else .001))
    out[f"{node}_fire2"] = [dict(at=-5, scale=.001), dict(at=at(0), scale=1), dict(at=at(1 / fps), scale=.001), dict(at=at((m - 1) / fps), scale=1), dict(at=at(m / fps), scale=.001)]      # they grow out of the pipes and shrink back into them
    return out


def burst_keys(node, times):
    """keys for `nodes` of a shot: one long flame (fire3) at each time or cue, two pictures of it, then a short one and the last glow. Do not mix with fire_keys in one shot. The film uses flames() and bang() of mkplan.py instead"""
    out = {f"{node}_fire{j}": [dict(at=-5, scale=.001)] for j in range(4)}
    for t in times:
        if isinstance(t, str):
            at = lambda q, t=t: _after(t, math.floor(q * 100 + 1e-6) / 100)
        else:
            at = lambda q, t=t: round(float(t) + q, 4)
        for j, a, b in ((3, 0, .067), (0, .067, .10), (1, .10, .134), (2, .134, .167)):
            out[f"{node}_fire{j}"] += [dict(at=at(a), scale=1), dict(at=at(b), scale=.001)]
    return out


def hood_pose(node, open_=1.0, raider=False):
    """canopy 0 shut .. 1 open: the fighter's slides back, the raider's swings over to its right side"""
    return {node + "_hood": dict(rot=[100 * open_, 0, 0]) if raider else dict(pos=[-.74 * open_, .012 * min(1, open_ * 6), 0])}
