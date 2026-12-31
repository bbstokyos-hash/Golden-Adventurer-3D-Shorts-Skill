"""Wheeled vehicles: open cars, closed cars, a pickup, an old flat-bed lorry, a farm cart, a bicycle, a wheelbarrow and a handcart.

`at` is the ground point under the middle, `yaw` turns (degrees), the nose points to +x at yaw 0 and the driver sits on the left (-z).
The bodies are rounded solids (blended blobs, turned into a net of triangles and cut open for wheels, windows and seats),
so paint catches the light in long soft curves; chrome, lamps, seats and joints are separate pieces with real depth.
Number plates are blank and nothing carries lettering. A finished body is kept as wh_<kind>_<mark>.pkl next to the painted pictures,
so it is carved only once for each place.

blocks (each returns nothing unless said; with node=None the vehicle is one still object merged into the place, with a node name it is a moving part)
  car(S, at, yaw=0, kind="today", color=None, second=None, node=None)      any car by its kind (open, closed or pickup); returns SPEC[kind]
  open_car(S, at, yaw=0, node="car", style="today", color=None)            today, tourer15, tourer40; returns driver, passenger, rear, wheel, tilt, grips
  closed_car(S, at, yaw=0, node=None, style="sedan40", color=None, second=None)   sedan40, sedan30, coupe50, hatch, wagon; second = wings or roof and side flash
  pickup(S, at, yaw=0, node="pickup", color="#e8e4d8", load=True)          load = ladder, tools, cones and leaf bags in the bed
  log_truck(S, at, yaw=0, node="truck", color="#a63a2a", second="#26303c", load=True)   load = one huge chained log with cut branches
  cart(S, at, yaw=0, kind="farm", node=None, load=True, color=None)        farm, hand or barrow; returns its SPEC entry
  mule_cart(S, at, yaw=0, node="cart", load=True, color=None, second=None) load = hay, sacks, barrels; color = boards, second = wheels and shafts
  bicycle(S, at, yaw=0, node="bike", color="#2aa5a0")
  wheelbarrow(S, at, yaw=0, node="barrow", load="leaves", color="#2f8f5a") load: leaves, mulch, soil, stones or None
  handcart(S, at, yaw=0, node="handcart", load="stones", color="#3f6fa8")  load as for the wheelbarrow
  roll(node, kind, speed=3.0, at=-5)                                       the plan's node keys that turn the wheels at `speed` metres a second
  paintm(S, color), mattem(S, color)                                       glossy / flat paint material of any colour (wh_paint_<hex>, wh_matte_<hex>)

sizes (length x width x height in metres, r = wheel radius): the same numbers are in SPEC
  today        5.04 x 1.98 x 1.24   r 0.345  open two-door car of our time, four seats
  tourer15     3.66 x 1.76 x 1.51   r 0.405  early open motor car: tall wooden wheels, brass lamps, upright radiator
  tourer40     5.03 x 2.12 x 1.35   r 0.365  open tourer with a long bonnet, round wings, running boards
  sedan40      5.03 x 2.12 x 1.59   r 0.365  saloon with a long bonnet, round wings, running boards
  sedan30      4.37 x 1.84 x 1.84   r 0.4    tall upright saloon, wire wheels, spare wheels in the wings
  coupe50      5.19 x 1.97 x 1.49   r 0.36   low two-tone coupe with a side flash
  hatch        3.72 x 1.93 x 1.61   r 0.325  small hatchback of our time
  wagon        4.49 x 1.99 x 1.62   r 0.345  estate car of our time with roof rails
  pickup       5.54 x 2.15 x 1.93   r 0.405  work pickup with a lamp bar
  log_truck    7.56 x 2.63 x 2.51   r 0.47   old flat-bed lorry, twin rear wheels
  mule_cart    4.70 x 1.92 x 2.56   r 0.66   two-wheeled farm cart with shafts
  bicycle      1.75 x 0.58 x 1.06   r 0.345  upright bicycle with a basket
  wheelbarrow  1.67 x 0.78 x 0.91   r 0.2    wheelbarrow
  handcart     2.63 x 1.30 x 1.09   r 0.44   street handcart with a push bar

moving parts of a vehicle set down with node "car" (pivots at the wheel hubs)
  car                 the whole vehicle: give it "pos" and "rot" [0, yaw, 0] keys to drive it; 0.02 to 0.03 m over the road keeps the tyres out of it
  car_w0 .. car_w3    the wheels, left front, right front, left rear, right rear: "spin": [0, 0, -57.3 * speed / r] degrees a second rolls forwards (roll() writes this)
  car_fl, car_fr      the front wheels' steering: rot [0, a, 0], a = 14 turns them to the left, -16 to the right
  car_wheel           open cars only: the steering wheel, rot [-tilt, -90, a], a > 0 is to the left (tilt: today 28, tourer15 40, tourer40 30)
  car_spare           tourer15, tourer40 (spare wheel behind); sedan30 has car_spare_l, car_spare_r in the front wings
  cart_w0, cart_w1    farm cart and handcart; bike_w0, bike_w1, bike_crank (rot z), bike_steer (rot [0, a, 16]; a turns the fork); barrow_wheel
  barrow_load, handcart_load   what lies in them: scale [1, .001, 1] empties it, 1 fills it

a person in a vehicle (every vehicle seen close while it moves needs its driver)
  cast entry: {"who": ..., "at": SPEC[kind]["seat"], "pose": "steer", "ride": "car", "sit": 1, "scale": SPEC[kind]["scale"]}
  `at` is the driver's hips in the vehicle's own metres. Open cars and the lorry take a person at full size; in closed cars the person is drawn at about
  two thirds (scale .64 to .66), so that the head fits under the roof. The passenger sits at the same place with z turned round.
  Hands on the wheel of an open car: "grip": [["car_wheel", [-.208, .12, .02]], ["car_wheel", [.208, .12, .02]]] (the grips that open_car returns, second one first).
  Farm cart: the driver sits at seat; a drawn animal of the cast stands between the shafts at SPEC["mule_cart"]["animal"] with "ride": "cart", "flip": -1.
  Wheelbarrow and handcart: a walking person holds SPEC[...]["grips"] (the handle ends) with "grip": [["barrow", [x, y, z]], ...].
  A rider follows the place and turning of a part, not its tilt. From straight above, the driver of an open car looks as if lying down: stay below 50 degrees.
"""
import hashlib
import math
import os
import pickle
import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
import tex as T
from kit import Mesh, box, cyl, lathe, sphere, sheet, tube, extrude, many, lines, trs, sag

PI = math.pi


# ---------------------------------------------------------------- materials
def mats(S):
    """every material of this module; safe to call more than once"""
    STORE[0] = S.texdir
    if "wh_chrome" in S.mats:
        return
    for n, c, r, m in (("wh_chrome", "#e6ecf4", .10, .95), ("wh_tyre", "#2a272f", .80, 0), ("wh_cream", "#f6ecd2", .42, 0), ("wh_dark", "#1d1a22", .95, 0),
                       ("wh_iron", "#3a3841", .5, .4), ("wh_leather", "#f0d3a0", .48, 0), ("wh_leather_dk", "#7c3b23", .42, 0), ("wh_cloth", "#dcc291", .95, 0), ("wh_cloth_dk", "#4a4038", .95, 0),
                       ("wh_carpet", "#5b3a34", .98, 0), ("wh_ivory", "#fff3d6", .25, 0), ("wh_brass", "#eab24a", .20, .8), ("wh_silver", "#c9d0da", .30, .6), ("wh_steel", "#8d97a5", .45, .3),
                       ("wh_amber", "#ff9a2a", .16, 0), ("wh_tail", "#e8202a", .16, 0), ("wh_gold", "#e8bf5e", .3, .5), ("wh_straw", "#e7bd55", .95, 0), ("wh_mulch", "#7a4524", .95, 0),
                       ("wh_orange", "#ef7f22", .45, 0), ("wh_teal", "#2c8f8a", .5, 0), ("wh_yellow", "#f5b92c", .45, 0), ("wh_plastic", "#34343f", .6, 0), ("wh_varnish", "#c9843c", .28, 0)):
        S.mat(n, c, rough=r, metal=m)
    for n, c in (("wh_leaf_a", "#a85a26"), ("wh_leaf_b", "#d98a2e"), ("wh_leaf_c", "#6f8f35"), ("wh_leaf_d", "#c94f22"), ("wh_straw_a", "#f6dc86"), ("wh_straw_b", "#cf9b3a")):
        S.mat(n, c, rough=.85, leafy=True)
    for n, c in (("wh_cart_red", "#b8432c"), ("wh_cart_blue", "#5d8a94"), ("wh_cart_blue2", "#4e7882"), ("wh_soil", "#5a3b28"), ("wh_mulch_b", "#a0673a"), ("wh_stone_a", "#b9afa2"), ("wh_stone_b", "#958d8a")):
        S.mat(n, c, rough=.85)
    S.mat("wh_lens", "#fff4d4", rough=.12, emit=.30)
    S.mat("wh_glass", "#9fd2ea", rough=.05, metal=.1, alpha=.34)
    S.mat("wh_shine", "#ffffff", kind="flat", alpha=.42)
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    S.mat("wh_wood", "#ffffff", g("wh_wood1", T.planks, "#c08a4e", 1024, 4, 311), .9, .7, bump=.5)
    S.mat("wh_wood_old", "#ffffff", g("wh_woodold1", T.planks, "#a5794f", 1024, 4, 312, "#3b2a1e"), .9, .85, bump=.6)
    S.mat("wh_bark", "#ffffff", g("wh_bark2", _bark), .85, .95, bump=1.0)
    S.mat("wh_ends", "#ffffff", g("wh_ends1", _rings), 1.0, .85)
    S.mat("wh_sack", "#ffffff", g("wh_sack1", T.sacks), .8, .95, bump=.5)


def paintm(S, color):
    """glossy paint in any colour; the material is called wh_paint_<hex without #>"""
    k = "wh_paint_" + color[1:].lower()
    if k not in S.mats:
        S.mat(k, color, rough=.17, metal=.05)
    return k


# ---------------------------------------------------------------- curves
def crv(pts, n=10, closed=False):
    """smooth curve through points (any dimension)"""
    p = np.asarray(pts, float)
    if closed:
        q = np.vstack([p[-1:], p, p[:2]])
    else:
        q = np.vstack([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for k in range(1, len(q) - 2):
        a, b, c, d = q[k - 1], q[k], q[k + 1], q[k + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(b - a), 1e-6) ** .5
        t2 = t1 + max(np.linalg.norm(c - b), 1e-6) ** .5
        t3 = t2 + max(np.linalg.norm(d - c), 1e-6) ** .5
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        A1, A2, A3 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b, (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c, (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        B1, B2 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2, (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out = np.vstack(out)
    return out if closed else np.vstack([out, p[-1:]])


def rpoly(pts, r, n=6):
    """closed outline with rounded corners; r = one radius or one per corner"""
    p = np.asarray(pts, float)
    m = len(p)
    rr = np.broadcast_to(np.asarray(r, float), m)
    out = []
    for k in range(m):
        a, b, c = p[k - 1], p[k], p[(k + 1) % m]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        h = math.acos(max(-1, min(1, float(u @ v)))) / 2
        d = min(rr[k] / max(math.tan(h), .05), lu * .48, lv * .48)
        t = np.linspace(0, 1, n)[:, None]
        out.append((1 - t) ** 2 * (b + u * d) + 2 * t * (1 - t) * b + t * t * (b + v * d))
    return np.vstack(out)


def dense(p, step, closed=False):
    """the same line with points about step apart"""
    p = np.asarray(p, float)
    if closed:
        p = np.vstack([p, p[:1]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.linspace(0, L[-1], max(2, int(math.ceil(L[-1] / step)) + 1))
    r = np.stack([np.interp(q, L, p[:, k]) for k in range(p.shape[1])], 1)
    return r[:-1] if closed else r


def fine(p, step):
    """a closed outline with its corner points kept and only the long pieces divided"""
    p = np.asarray(p, float)
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    out = np.vstack(out)
    return out[np.linalg.norm(out - np.roll(out, 1, 0), axis=1) > .006]


class Prof:
    """signed distance to a closed outline (negative inside), looked up smoothly"""

    def __init__(s, pts, h=.0125, pad=.45):
        p = dense(pts, .006, True)
        s.p, s.h, s.o = p, h, p.min(0) - pad
        n = np.ceil((p.max(0) + pad - s.o) / h).astype(int) + 1
        g = np.stack(np.meshgrid(*(s.o[k] + h * np.arange(n[k]) for k in (0, 1)), indexing="ij"), -1).reshape(-1, 2)
        d = s.exact(g).reshape(n)
        m = np.zeros((n[1], n[0]), np.uint8)
        cv2.fillPoly(m, [np.round((p - s.o) / h * 16).astype(np.int32)], 1, shift=4)
        far = np.abs(d) > h * 1.6                                 # at sharp corners the nearest piece alone cannot tell inside from outside
        d = np.where(far, np.abs(d) * np.where(m.T > 0, -1, 1), d)
        s.c = ndimage.spline_filter(d, order=3)

    def exact(s, g):
        p = s.p
        _, i = cKDTree(p).query(g)
        best = np.full(len(g), 1e9)
        sg = np.ones(len(g))
        area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        for a in (i - 1, i):
            A, B = p[a % len(p)], p[(a + 1) % len(p)]
            d = B - A
            t = np.clip(np.sum((g - A) * d, 1) / (np.sum(d * d, 1) + 1e-15), 0, 1)[:, None]
            e = np.linalg.norm(g - A - d * t, axis=1)
            side = d[:, 0] * (g - A)[:, 1] - d[:, 1] * (g - A)[:, 0]
            k = e < best - 1e-12
            best, sg = np.where(k, e, best), np.where(k, np.where(side * area > 0, -1, 1), sg)
        return best * sg

    def __call__(s, a, b):
        a, b = np.broadcast_arrays(a, b)
        return ndimage.map_coordinates(s.c, [((a - s.o[0]) / s.h).ravel(), ((b - s.o[1]) / s.h).ravel()], order=3, prefilter=False, mode="nearest").reshape(a.shape)


# ---------------------------------------------------------------- solids: distance functions of x, y, z
def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def rmax(a, b, r):
    """both, with the edge between them rounded by r"""
    return np.minimum(np.maximum(a, b), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


def rbox(x, y, z, c, h, r):
    q = [np.abs(v - o) - (e - r) for v, o, e in zip((x, y, z), c, h)]
    return np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - r


def ell(x, y, z, c, r):
    a = np.sqrt(sum(((v - o) / e) ** 2 for v, o, e in zip((x, y, z), c, r)))
    b = np.sqrt(sum(((v - o) / (e * e)) ** 2 for v, o, e in zip((x, y, z), c, r)))
    return a * (a - 1) / (b + 1e-9)


def worm(x, y, z, pts, k=.05):
    """round body along points (x, y, z, radius)"""
    p, d = np.asarray(pts, float), None
    for a, b in zip(p[:-1], p[1:]):
        v = b[:3] - a[:3]
        t = np.clip(((x - a[0]) * v[0] + (y - a[1]) * v[1] + (z - a[2]) * v[2]) / (v @ v), 0, 1)
        e = np.sqrt((x - a[0] - v[0] * t) ** 2 + (y - a[1] - v[1] * t) ** 2 + (z - a[2] - v[2] * t) ** 2) - (a[3] + (b[3] - a[3]) * t)
        d = e if d is None else smin(d, e, k)
    return d


def flare(x, y, a, plan, c, R, r, foot=.36):
    """raised lip over a wheel that follows the body's plan outline; it fades out below the height foot"""
    return np.hypot(np.hypot(x - c[0], y - c[1]) - R, np.maximum(np.abs(plan(x, a) + .004), 0)) - r + np.maximum(foot - y, 0) * .8


class Solid:
    """a rounded body from a distance function; knows where its own surface is, so trim and joints can be laid on it"""

    def __init__(s, f, lo, hi):
        s.f, s.lo, s.hi = f, np.asarray(lo, float), np.asarray(hi, float)

    def at(s, p):
        return s.f(p[:, 0], p[:, 1], p[:, 2])

    def grad(s, p, e=.004):
        g = np.stack([s.at(p + d) - s.at(p - d) for d in np.eye(3) * e], 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)

    def net(s, h):
        """the surface as triangles about h wide"""
        h = np.broadcast_to(np.asarray(h, float), 3)
        n = np.ceil((s.hi - s.lo) / h).astype(int) + 1
        ax = [s.lo[k] + (np.arange(n[k]) - (n[k] - 1) / 2) * h[k] + (s.hi[k] - s.lo[k]) / 2 for k in range(3)]
        X = np.meshgrid(*ax, indexing="ij")
        v = s.f(*X)
        c = tuple(q - 1 for q in n)
        P, W = np.zeros((*c, 3)), np.zeros(c)
        off = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        sub = lambda o: v[o[0]:o[0] + c[0], o[1]:o[1] + c[1], o[2]:o[2] + c[2]]
        for a in off:
            for q in range(3):
                if a[q]:
                    continue
                b = a.copy()
                b[q] = 1
                va, vb = sub(a), sub(b)
                m = (va < 0) != (vb < 0)
                t = np.where(m, va / np.where(m, va - vb, 1), 0)
                for r_ in range(3):
                    P[..., r_] += m * (a[r_] + (t if r_ == q else 0))
                W += m
        on = W > 0
        idx = np.full(c, -1)
        idx[on] = np.arange(on.sum())
        o = np.stack(np.nonzero(on), 1)
        p = np.stack([ax[k][0] for k in range(3)]) + (o + P[on] / W[on][:, None]) * h
        Q = []
        for q in range(3):
            u, w = (q + 1) % 3, (q + 2) % 3
            sl = [slice(None)] * 3
            sl[q] = slice(0, n[q] - 1)
            sh = [slice(None)] * 3
            sh[q] = slice(1, n[q])
            a, b = v[tuple(sl)] < 0, v[tuple(sh)] < 0
            e = np.stack(np.nonzero(a != b), 1)
            k = (e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < n[u] - 1) & (e[:, w] < n[w] - 1)
            e = e[k]
            du, dw = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[w]
            g = [idx[tuple((e - i * du - j * dw).T)] for i, j in ((1, 1), (0, 1), (0, 0), (1, 0))]
            g = np.stack(g, 1)
            ins = a[tuple(e.T)]
            Q.append(np.where(ins[:, None], g, g[:, ::-1]))
        Q = np.vstack(Q)
        for k in range(5):                                       # onto the true surface; the net is evened out in between
            if k in (1, 2, 3):
                acc, cnt = np.zeros_like(p), np.zeros(len(p))
                for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
                    np.add.at(acc, Q[:, i], p[Q[:, j]])
                    np.add.at(acc, Q[:, j], p[Q[:, i]])
                    np.add.at(cnt, Q[:, i], 1)
                    np.add.at(cnt, Q[:, j], 1)
                p = p * .5 + acc / cnt[:, None] * .5
            for _ in range(2):
                p = p - s.grad(p) * np.clip(s.at(p), -.03, .03)[:, None]
        d1, d2 = np.linalg.norm(p[Q[:, 0]] - p[Q[:, 2]], axis=1), np.linalg.norm(p[Q[:, 1]] - p[Q[:, 3]], axis=1)
        a = d1 <= d2
        tri = np.vstack([Q[a][:, [0, 1, 2]], Q[a][:, [0, 2, 3]], Q[~a][:, [1, 2, 3]], Q[~a][:, [1, 3, 0]]])
        return Mesh(p, tri, s.grad(p, .014))                     # light sees a slightly softer shape: no ripples in the gloss

    def cast(s, p0, d):
        """where rays from p0 in direction d meet the surface (nan if they miss)"""
        p, d = np.array(p0, float).reshape(-1, 3), np.asarray(d, float)
        on = np.arange(len(p))
        for _ in range(70):
            v = s.at(p[on])
            p[on] += d * np.clip(v, -.05, .25)[:, None] * .85
            on = on[np.abs(v) > 2e-4]
            if not len(on):
                break
        p[np.abs(s.at(p)) > .004] = np.nan
        return p

    def _lay(s, p, off):
        p = p[~np.isnan(p[:, 0])]
        return p + s.grad(p) * off if len(p) else p

    def side(s, xy, z=1, off=.004, step=.075):
        q = dense(xy, step) if step else np.asarray(xy, float)
        return s._lay(s.cast(np.c_[q, np.full(len(q), 1.35 * z)], (0, 0, -z)), off)

    def top(s, xz, off=.004, step=.075, y=2.4):
        q = dense(xz, step) if step else np.asarray(xz, float)
        return s._lay(s.cast(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]], (0, -1, 0)), off)

    def front(s, yz, sg=1, off=.004, step=.05, x=2.9):
        """on the nose (sg=1) or on the tail (sg=-1)"""
        q = dense(yz, step) if step else np.asarray(yz, float)
        return s._lay(s.cast(np.c_[np.full(len(q), x * sg), q], (-sg, 0, 0)), off)


def clip(m, g, f=None):
    """keeps the part where g(points) > 0, cut exactly along the curve; f = the solid, so cut points stay on its surface. Returns (kept, cut away)"""
    v, t = m.v, m.i
    d = g(v)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    pos = d[t] > 0
    k = pos.sum(1)
    nv, ni = [v], len(v)
    out = {1: [t[k == 3]], -1: [t[k == 0]]}
    mix = t[(k > 0) & (k < 3)]
    if len(mix):
        pm = d[mix] > 0
        odd = np.where(pm.sum(1) == 1, np.argmax(pm, 1), np.argmin(pm, 1))
        r = np.stack([mix[np.arange(len(mix)), (odd + j) % 3] for j in range(3)], 1)
        a = np.vstack([r[:, [0, 1]], r[:, [0, 2]]])
        key = np.sort(a, 1)
        u, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        A, B = v[u[:, 0]], v[u[:, 1]]
        da = d[u[:, 0]]
        lo, hi = np.zeros(len(u)), np.ones(len(u))
        for _ in range(16):
            mid = (lo + hi) / 2
            s_ = (g(A + (B - A) * mid[:, None]) > 0) == (da > 0)
            lo, hi = np.where(s_, mid, lo), np.where(s_, hi, mid)
        c = A + (B - A) * ((lo + hi) / 2)[:, None]
        nv.append(c)
        n = len(mix)
        e1, e2 = ni + inv[:n], ni + inv[n:]
        sg = np.where(d[r[:, 0]] > 0, 1, -1)
        one = np.stack([r[:, 0], e1, e2], 1)
        two = np.vstack([np.stack([e1, r[:, 1], r[:, 2]], 1), np.stack([e1, r[:, 2], e2], 1)])
        for w in (1, -1):
            out[w] += [one[sg == w], two[np.r_[sg, sg] == -w]]
    V = np.vstack(nv)
    if f is not None and len(V) > ni:
        V[ni:] -= f.grad(V[ni:]) * np.clip(f.at(V[ni:]), -.02, .02)[:, None]
    N = f.grad(V, .014) if f is not None else None
    res = []
    for w in (1, -1):
        i = np.vstack(out[w])
        if not len(i):
            res.append(None)
            continue
        us, iv = np.unique(i, return_inverse=True)
        res.append(Mesh(V[us], iv.reshape(-1, 3), None if N is None else N[us]))
    return res


def shift(m, d):
    """moves a surface along its own normals (a pane set back in its frame)"""
    return Mesh(m.v + m.n * d, m.i, m.n, m.uv)


def inside(m, d=.0):
    """the same surface seen from within"""
    return Mesh(m.v - m.n * d, m.i[:, ::-1], -m.n, m.uv)


def mirror(m):
    """the other side (z to -z)"""
    return Mesh(m.v * [1, 1, -1], m.i[:, ::-1], m.n * [1, 1, -1], m.uv)


def loop(p):
    return np.vstack([p, p[:1]]) if len(p) else p


def sweep(path, sec, closed=False, caps=True, taper=0.0):
    """a bar with cross-section sec = [(out, up), ...] along a mostly level path; out is to the right of the walking direction. taper = metres over which the ends grow thin and round"""
    p, q = np.asarray(path, float), np.asarray(sec, float)
    if closed:
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    else:
        t = np.gradient(p, axis=0)
    o = np.cross(t, [0, 1, 0])
    o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12
    u = np.cross(o, t / np.linalg.norm(t, axis=1, keepdims=True))
    s = np.vstack([q, q[:1]])
    k = np.ones(len(p))
    if taper:
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        k = np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(L, L[-1] - L) / taper, 0, 1)) ** 2, .03, 1))
    k = k[:, None, None]
    V = p[:, None] + o[:, None] * s[None, :, :1] * k + u[:, None] * s[None, :, 1:] * k
    if closed:
        V = np.concatenate([V, V[:1]])
    area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    m = sheet(V, flip=area > 0)
    if caps and not closed:
        for k, w in ((0, 1), (-1, 0)):
            c = np.vstack([V[k][:-1].mean(0), V[k][:-1]])
            n = len(q)
            i = np.array([[0, 1 + j, 1 + (j + 1) % n] for j in range(n)])
            m = m + Mesh(c, i if (area > 0) == bool(w) else i[:, ::-1])
    return m


def torus(R, r, n=30, k=8, a0=0, a1=360):
    """ring round the z axis"""
    a = np.radians(np.linspace(a0, a1, n + 1))
    b = np.linspace(0, 2 * PI, k + 1)
    V = np.stack([(R + r * np.cos(b)[None]) * np.cos(a)[:, None], (R + r * np.cos(b)[None]) * np.sin(a)[:, None], np.broadcast_to(r * np.sin(b), (n + 1, k + 1))], 2)
    N = np.stack([np.cos(b)[None] * np.cos(a)[:, None], np.cos(b)[None] * np.sin(a)[:, None], np.broadcast_to(np.sin(b), (n + 1, k + 1))], 2).reshape(-1, 3)
    m = sheet(V)
    m.n = N
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    if np.sum(f * N[m.i[:, 0]]) < 0:
        m.i = m.i[:, ::-1]
    return m


def zlathe(prof, seg=28):
    """(radius, out) pairs turned round the z axis, out = +z"""
    return lathe(prof, seg).move(rot=(90, 0, 0))


def xlathe(prof, seg=22):
    """(radius, out) pairs turned round the x axis, out = +x"""
    return lathe(prof, seg).move(rot=(0, 0, -90))


# ---------------------------------------------------------------- recorder: a vehicle is built once in its own metres and can then be set down many times
class Rec:
    def __init__(s):
        s.p, s.l, s.n = [], [], {}
        s.lite = False                                             # True: slightly fewer sides on wheels and window trims

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        if m is None:
            return
        s.p.append((m.move(at, rot, scale) if any(np.ravel(at)) or any(np.ravel(rot)) or np.any(np.asarray(scale) != 1.0) else m, mat, part, shadow))

    def line(s, paths, w=.010, mat="ink", part=None):
        P = [np.asarray(q, float) for q in paths]
        P = [q for q in P if len(q) > 1]
        if P:
            s.l.append((P, w, mat, part))

    def part(s, name, at, rot=(0, 0, 0), parent=None):
        s.n[name] = (tuple(at), tuple(rot), parent)
        return name

    def world(s, name):
        M = np.eye(4)
        while name:
            a, r, name_ = s.n[name]
            M = trs(a, r) @ M
            name = name_
        return M


def put(S, R, at, yaw, node, paints=None):
    """sets a recorded vehicle down; node=None merges all of it into the place"""
    paints = paints or {}
    if node:
        S.node(node, at, (0, yaw, 0))
        for k, (a, r, pa) in R.n.items():
            S.node(f"{node}_{k}", a, r, parent=f"{node}_{pa}" if pa else node)
    base = trs(at, (0, yaw, 0))

    def go(v, n, M):
        return v @ M[:3, :3].T + M[:3, 3], n @ M[:3, :3].T
    for m, mat, part, sh in R.p:
        mat = paints.get(mat, mat)
        if node:
            S.add(m, mat, node=f"{node}_{part}" if part else node, shadow=sh)
        else:
            v, n = go(m.v, m.n, base @ R.world(part))
            S.add(Mesh(v, m.i, n, m.uv), mat, shadow=sh)
    for P, w, mat, part in R.l:
        mat = paints.get(mat, mat)
        if node:
            S.line(P, w, node=f"{node}_{part}" if part else node, mat=mat)
        else:
            M = base @ R.world(part)
            S.line([q @ M[:3, :3].T + M[:3, 3] for q in P], w, mat=mat)


_MADE = {}
STORE = [None]                                                    # folder for finished vehicles (next to the textures), so a car is not carved anew every time


def made(key, fn, *a, **k):
    if key not in _MADE:
        f = None
        if STORE[0] and key[0] != "seat":
            h = hashlib.md5(open(__file__, "rb").read() + repr(key).encode()).hexdigest()[:12]
            f = os.path.join(STORE[0], f"wh_{key[0]}_{key[1]}_{h}.pkl")
            if os.path.exists(f):
                try:
                    q = Rec()
                    p, q.l, q.n = pickle.load(open(f, "rb"))
                    q.p = [(Mesh(v, i, n, uv), *o) for v, i, n, uv, o in p]
                    _MADE[key] = q
                    return q
                except Exception:
                    pass
        _MADE[key] = fn(*a, **k)
        if f:
            t = f"{f}.{os.getpid()}"
            q = _MADE[key]
            with open(t, "wb") as w:
                pickle.dump(([(m.v.astype("f4"), m.i.astype("i4"), m.n.astype("f4"), m.uv.astype("f4"), o) for m, *o in q.p], q.l, q.n), w, protocol=4)
            os.replace(t, f)
    return _MADE[key]


# ---------------------------------------------------------------- shared pieces
def road_wheel(R, part, r, w, side, style="disc", paint="PAINT", white=True):
    """one wheel with its axle along z, turned about its own middle; side = +1 or -1 is the outer side"""
    A = lambda m, mat: R.add(m, mat, rot=(0, 0, 0) if side > 0 else (0, 180, 0), part=part)
    W = w
    N, lite = (24, True) if R.lite else (30, False)
    A(zlathe([(r * .62, -W * .44), (r * .88, -W * .50), (r * .975, -W * .40), (r, -W * .24), (r, -W * .09), (r * .972, -W * .07), (r * .972, W * .07), (r, W * .09), (r, W * .24), (r * .975, W * .40), (r * .88, W * .50), (r * .74, W * .52), (r * .66, W * .46)], N), "wh_tyre")
    if style == "alloy":
        A(zlathe([(r * .69, W * .44), (r * .67, W * .50), (r * .61, W * .47), (r * .60, W * .02), (.001, W * .02)], N), "wh_steel")
        q = []
        for k in range(5):
            for d in (-11, 11):
                a = math.radians(k * 72 + d)
                b = math.radians(k * 72 + d * .35)
                q.append(tube([(math.cos(b) * r * .13, math.sin(b) * r * .13, W * .40), (math.cos(a) * r * .38, math.sin(a) * r * .38, W * .40), (math.cos(a) * r * .63, math.sin(a) * r * .63, W * .42)], [r * .045, r * .040, r * .052], 6))
        for m in q:
            A(m, "wh_silver")
        A(zlathe([(r * .21, W * .30), (r * .20, W * .44), (r * .12, W * .49), (.001, W * .50)], 16), "wh_silver")
        A(zlathe([(r * .10, W * .48), (r * .09, W * .53), (.001, W * .54)], 12), paint)
        return
    if style in ("wood", "wire"):
        A(zlathe([(r * .70, W * .40), (r * .68, W * .50), (r * .60, W * .50), (r * .58, W * .38), (r * .58, -W * .38), (r * .64, -W * .44)] if style == "wire" else [(r * .84, W * .30), (r * .83, W * .46), (r * .75, W * .46), (r * .745, -W * .4), (r * .8, -W * .44)], N), paint)
        n = 12 if style == "wood" else 18
        R1 = r * (.60 if style == "wire" else .77)
        for k in range(n):
            a = 2 * PI * k / n
            b = a + (0 if style == "wood" else (.34 if k % 2 else -.34))
            z0 = 0 if style == "wood" else W * (.34 if k % 2 else -.1)
            A(tube([(math.cos(b) * r * .12, math.sin(b) * r * .12, W * .12 + z0), (math.cos(a) * R1, math.sin(a) * R1, W * .04)], [r * .058, r * .040] if style == "wood" else [r * .018, r * .014], 6 if style == "wood" else 4, caps=False), paint)
        A(zlathe([(r * .20, -W * .4), (r * .20, W * .34), (r * .165, W * .42), (r * .12, W * .46), (r * .11, W * .78), (r * .08, W * .86), (.001, W * .88)], 18), "wh_brass" if style == "wood" else "wh_chrome")
        if style == "wood":
            for k in range(6):
                a = 2 * PI * (k + .5) / 6
                A(cyl(r * .016, W * .06, seg=6).move((math.cos(a) * r * .155, math.sin(a) * r * .155, W * .38), (90, 0, 0)), "wh_iron")
        if style == "wire" and white:
            A(zlathe([(r * .90, W * .505), (r * .86, W * .535), (r * .76, W * .54), (r * .73, W * .515)], N), "wh_cream")
        return
    if white:
        A(zlathe([(r * .90, W * .505), (r * .87, W * .535), (r * .76, W * .54), (r * .73, W * .515)], N), "wh_cream")
    A(zlathe([(r * .69, W * .43), (r * .675, W * .50), (r * .63, W * .48), (r * .615, W * .36)], N), "wh_chrome")
    A(zlathe([(r * .62, W * .40), (r * .58, W * .26), (r * .50, W * .22), (r * .42, W * .30), (r * .37, W * .40), (r * .30, W * .40)], N), paint)
    A(many(sphere(1, 6, 3) if lite else sphere(1, 7, 5), [((math.cos(k * PI / 4) * r * .53, math.sin(k * PI / 4) * r * .53, W * .22), (0, 0, k * 45), (r * .030, r * .070, W * .07)) for k in range(8)]), "wh_dark")
    A(zlathe([(r * .37, W * .38), (r * .36, W * .47), (r * .31, W * .50), (r * .25, W * .49), (r * .20, W * .56), (.001, W * .62)], 24), "wh_chrome")
    A(zlathe([(r * .10, W * .57), (r * .09, W * .64), (.001, W * .66)], 12), paint)


def lamp_bed(R, B, y, z, r, x0, n=36, mat="PAINT"):
    """painted wall of the round hole cut into the body for a lamp, from its edge on the skin back to x0"""
    a = np.linspace(0, 2 * PI, n + 1)
    for s in (-1, 1):
        q = np.c_[y + np.sin(a) * r, s * (z + np.cos(a) * r)]
        e = B.front(q, 1, .0, None)
        if len(e) != len(q):
            continue
        g = np.stack([e, np.c_[np.full(n + 1, x0), e[:, 1:]]])
        m = sheet(g)
        c = np.array([0, y, s * z])
        k = m.v[m.i].mean(1) - c
        k[:, 0] = 0
        f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
        i = m.i[:, ::-1] if (f * k).sum() > 0 else m.i            # seen from inside the hole
        nn = -(m.v - c) * [0, 1, 1]
        R.add(Mesh(m.v, i, nn / np.linalg.norm(nn, axis=1)[:, None], m.uv), mat)


def cart_wheel(R, part, r, w, side, paint, n=12, hub="wh_wood_old"):
    """wooden wheel: a rim of joined felloes, an iron band round it, turned spokes and a long iron-bound hub"""
    A = lambda m, mat: R.add(m, mat, rot=(0, 0, 0) if side > 0 else (0, 180, 0), part=part)
    A(zlathe([(r * .975, -w * .50), (r, -w * .46), (r, w * .46), (r * .975, w * .50)], 36), "wh_iron")
    A(zlathe([(r * .860, -w * .40), (r * .875, -w * .46), (r * .976, -w * .46), (r * .976, w * .46), (r * .875, w * .46), (r * .860, w * .40), (r * .860, -w * .40)], 36), paint)
    for k in range(n):
        a = 2 * PI * k / n
        c, s = math.cos(a), math.sin(a)
        A(tube([(c * r * .13, s * r * .13, w * .30), (c * r * .30, s * r * .30, w * .22), (c * r * .62, s * r * .62, w * .08), (c * r * .87, s * r * .87, 0)], [r * .046, r * .052, r * .034, r * .042], 7, caps=False), paint)
    for k in range(n // 2):                                        # iron straps over the joints of the rim
        a = 2 * PI * (k + .25) / (n // 2)
        A(box(r * .125, r * .055, w * 1.0, .003, False).move((math.cos(a) * r * .918, math.sin(a) * r * .918, 0), (0, 0, math.degrees(a))), "wh_iron")
    A(zlathe([(r * .10, -w * 1.1), (r * .155, -w * .9), (r * .175, -w * .1), (r * .185, w * .3), (r * .165, w * .9), (r * .125, w * 1.5), (.001, w * 1.52)], 18), hub)
    for z, q in ((-.62, .172), (.78, .178), (1.32, .146)):
        A(zlathe([(r * q, w * (z - .13)), (r * (q + .012), w * (z - .11)), (r * (q + .010), w * (z + .11)), (r * (q - .004), w * (z + .13))], 18), "wh_iron")
    A(zlathe([(r * .070, w * 1.5), (r * .068, w * 1.75), (r * .04, w * 1.85), (.001, w * 1.87)], 12), "wh_iron")


def headlamp(R, at, r=.13, yaw=0, pitch=0, shell=None, bez="wh_chrome", part=None, barrel=0):
    """round lamp: bezel, bowl, bulb and a glass dome; shell = material of a separate housing behind it"""
    A = lambda m, mat, **k: R.add(m, mat, at, (0, yaw, pitch), part=part, **k)
    A(xlathe([(r * 1.02, -.05), (r * 1.17, -.01), (r * 1.18, .025), (r * 1.08, .052), (r * .96, .040), (r * .93, .004)], 26), bez)
    A(xlathe([(r * .95, .012), (r * .80, -.030), (r * .46, -.062), (.001, -.070)], 26), "wh_lens")
    A(sphere(r * .20, 10, 7).move((-.012, 0, 0)), "wh_chrome")
    A(xlathe([(r * .95, .016), (r * .78, .046), (r * .45, .066), (.001, .074)], 26), "wh_glass", shadow=False)
    if barrel:                                                    # short painted tube that closes the bed cut for the lamp
        A(xlathe([(r * 1.10, -barrel), (r * 1.10, -.012), (r * 1.0, -.008)], 26), "PAINT")
    if shell:
        A(xlathe([(.001, -r * 1.75), (r * .34, -r * 1.62), (r * .72, -r * 1.15), (r * .98, -r * .55), (r * 1.06, -.03)], 24), shell)


def tail_lamp(R, at, r=.05, sg=-1, mat="wh_tail"):
    A = lambda m, q: R.add(m, q, at, (0, 0 if sg > 0 else 180, 0))
    A(xlathe([(r * 1.05, -.05), (r * 1.25, 0), (r * 1.22, .022), (r * 1.02, .026), (r * .98, .01)], 16), "wh_chrome")
    A(xlathe([(r, .010), (r * .86, .034), (r * .5, .052), (.001, .058)], 16), mat)


def steering(R, at, tilt=28, r=.24, rim="wh_ivory", spokes="wh_chrome", hub="PAINT", bars=3, name="wheel", length=.42):
    """steering wheel as its own part. Its own z axis points along the column to the driver, so rot = [-tilt, -90, a] turns it by a degrees; a > 0 is to the left"""
    R.part(name, at, (-tilt, -90, 0))
    A = lambda m, mat: R.add(m, mat, part=name)
    A(torus(r, r * .078, 36, 8), rim)
    for a in ((-90, 22, 158) if bars == 3 else (0, 90, 180, 270) if bars == 4 else (-20, 200)):
        b = math.radians(a)
        c, s = math.cos(b), math.sin(b)
        A(tube([(c * .03, s * .03, -.022), (c * r * .5, s * r * .5, -.020), (c * r * .98, s * r * .98, 0)], [r * .062, r * .046, r * .040], 6), spokes)
    if bars == 3:
        A(torus(r * .52, r * .024, 24, 5), spokes)
    A(zlathe([(r * .15, -.06), (r * .25, -.04), (r * .26, -.010), (r * .21, .012), (.001, .020)], 20), spokes)
    A(zlathe([(r * .15, .010), (r * .13, .026), (.001, .032)], 16), hub)
    d = np.array([math.cos(math.radians(tilt)), -math.sin(math.radians(tilt)), 0])
    p = np.array(at, float)
    R.add(tube([p + d * .05, p + d * length], [.030, .036], 9), "wh_iron")
    for s, L in ((1, .15), (-1, .13)):
        q = p + d * .13
        R.add(tube([q, q + np.array([.0, .02, s * L * .6]), q + np.array([-.02, .035, s * L])], [.007, .006, .012], 6), "wh_ivory")


def seat(R, hip, half=.25, back=.47, lean=13, mat="wh_leather", pipe="PAINT", roll=.10, h=.036, dy=.0, solid=True):
    """upholstered seat with stitched rolls; hip = where a sitting person's hips are. half = half its width"""
    ca, sa = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    n = max(2, round(half * 2 / roll))
    pit = half * 1.80 / n

    def f(x, y, z):
        gro = .010 * np.cos(z / pit * 2 * PI + (PI if n % 2 else 0)) * np.clip((half * .95 - np.abs(z)) / .04, 0, 1)
        a = rbox(x, y + .06 * np.clip((.05 - x) / .3, -1, 1) * .5, z, (.045, -.105 + dy, 0), (.275, .10 - dy * .5, half), .065) - gro * (y > -.10)
        u, v = (x + .20) * ca + (y + .10) * sa, -(x + .20) * sa + (y + .10) * ca
        b = rbox(u, v, z, (-.055, back / 2 + .02, 0), (.070, back / 2 + .07, half), .062) - gro * (u > -.05)
        return smin(a, b, .03)
    key = ("seat", round(half, 3), back, lean, roll, h, dy)
    m = made(key, lambda: Solid(f, (-.62, -.32, -half - .1), (.42, back + .12, half + .1)).net((h * 1.2, h * 1.2, pit / 4)))
    R.add(m, mat, hip)
    K = Solid(f, (-.62, -.32, -half - .1), (.42, back + .12, half + .1))
    zs = [(k - n / 2) * pit for k in range(0, n + 1)]
    P = []
    for z in zs:
        yy = np.linspace(.03, back - .02, 8)
        p = K._lay(K.cast(np.stack([np.full(8, .5), yy, np.full(8, z)], 1), (-1, 0, 0)), .002)
        P.append(p)
        q = K._lay(K.cast(np.stack([np.linspace(-.12, .27, 7), np.full(7, .5), np.full(7, z)], 1), (0, -1, 0)), .002)
        P.append(q)
    R.line([p + np.array(hip) for p in P if len(p) > 1], .007, "wh_leather_dk" if mat == "wh_leather" else "ink")
    if pipe:                                                      # coloured piping round the back
        o = rpoly([(half * .93, .10), (half * .93, back + .060), (-half * .93, back + .060), (-half * .93, .10)], (0, .09, .09, 0), 6)
        o = dense(o[6:-5], .05)
        p = K._lay(K.cast(np.c_[np.full(len(o), .5), o[:, 1], o[:, 0]], (-1, 0, 0)), .003)
        R.add(tube(p + np.array(hip), .009, 5), pipe)


def plate(R, at, yaw=0, w=.34, h=.13, mat="wh_cream", pitch=0):
    """blank number plate with a raised rim"""
    R.add(box(w, h, .014, .005, False), mat, at, (pitch, yaw, 0))
    o = rpoly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], .02, 4)
    R.add(tube(loop(np.c_[o, np.full(len(o), .008)]), .006, 5, caps=False), "wh_chrome", at, (pitch, yaw, 0))


def well(R, B, ax, r, Ra, zi, side, zo=None, part=None):
    """dark lining of a wheel arch, from the body's skin inwards"""
    a = np.radians(np.linspace(-14, 194, 23))
    p = np.c_[ax + np.cos(a) * Ra, r + np.sin(a) * Ra]
    e = B.cast(np.c_[p, np.full(len(p), 1.35 * side)], (0, 0, -side)) if zo is None else np.c_[p, np.full(len(p), zo * side)]
    miss = np.isnan(e[:, 0])
    e[miss] = np.c_[p, np.full(len(p), np.nanmin(np.abs(e[:, 2])) * side)][miss]
    e[:, 2] -= side * .006
    i = e.copy()
    i[:, 2] = zi * side
    m = sheet(np.stack([e, (e + i) / 2, i])).outward((ax, r, 0))
    c = np.array([ax, r, side * (zi + .2)])
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    if np.sum(f * (c - m.v[m.i[:, 0]])) < 0:
        m = Mesh(m.v, m.i[:, ::-1])
    R.add(m, "wh_dark")
    d = Mesh(np.vstack([[ax, r, zi * side], i]), [[0, k + 1, k + 2] for k in range(len(i) - 1)])
    if (np.cross(d.v[1] - d.v[0], d.v[2] - d.v[0])[2] > 0) != (side > 0):
        d = Mesh(d.v, d.i[:, ::-1])
    R.add(d, "wh_dark")
    return e[~miss]


def rolling(R, ax, r, w, zw, style, paint="PAINT", white=True):
    """four wheels: steering parts fl, fr with rolling parts w0, w1 in them, w2 and w3 behind (left first)"""
    for k, (x, s) in enumerate(((ax[0], -1), (ax[0], 1), (ax[1], -1), (ax[1], 1))):
        n = f"w{k}"
        if k < 2:
            R.part("fl" if s < 0 else "fr", (x, r, s * zw))
            R.part(n, (0, 0, 0), parent="fl" if s < 0 else "fr")
        else:
            R.part(n, (x, r, s * zw))
        road_wheel(R, n, r, w, s, style, paint, white)
    for x in ax:                                                  # axles, so that nothing floats when seen from below
        R.add(tube([(x, r, -zw), (x, r, zw)], .035, 6), "wh_iron")


def crossbar(half, x0, x1, y, zc=.0, r=.35, n=9):
    """bumper line: straight in the middle, bent back at the ends; (x0 middle, x1 ends)"""
    sg = 1 if x0 > x1 else -1
    q = rpoly([(x1, -half), (x0, -half), (x0 + sg * .03, 0), (x0, half), (x1, half)], [.0, r, 2.0, r, .0], n)
    k = np.argmin(np.hypot(q[:, 0] - x1, q[:, 1] + half))
    q = np.roll(q, -k, 0)
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > .012]]
    return np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]


BLADE = [(-.022, -.050), (.004, -.056), (.022, -.040), (.030, -.012), (.022, .000), (.030, .012), (.022, .040), (.004, .056), (-.022, .050)]


# ---------------------------------------------------------------- body helpers
def outline(half):
    """closed outline from one half (x, z >= 0) that starts and ends on the middle line"""
    return list(half) + [(x, -z) for x, z in half[-2:0:-1]]


def hull(side, half, top=.17, low=.07, knee=.42, crown=.10, barrel=(.56, .33, .045), n=8):
    """main body: side outline and plan outline cut into one another, edges rounded (top, low), roofs crowned, sides bellied"""
    a_, b_ = Prof(crv(side, 10, True)), Prof(crv(outline(half), n, True))

    def f(x, y, z):
        a = np.abs(z)
        r = low + (top - low) * np.clip((y - knee) / .25, 0, 1)
        return rmax(a_(x, y + crown * z * z), b_(x, a + barrel[2] * ((y - barrel[0]) / barrel[1]) ** 2), r)
    f.plan = b_
    return f


def carve(m, B, ax, r, Ra, floor, cuts=(), zi=0.0):
    """opens a body for the wheels, takes its underside away and cuts further openings (functions of points, positive = stays). The last piece cut by each is returned too"""
    for x in ax:
        m = clip(m, lambda p: np.maximum(np.hypot(p[:, 0] - x, p[:, 1] - r) - Ra, zi - np.abs(p[:, 2])), B)[0]
    m = clip(m, lambda p: p[:, 1] - floor, B)[0]
    off = []
    for g in cuts:
        m, o = clip(m, g, B)
        off.append(o)
    return m, off


def under(R, half, y, k=.96):
    """dark underside; it faces down, so it only stops the sun from shining through the car"""
    p = np.array(outline(half)[:-1]) * [k, k]
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    n = len(p)
    v = np.vstack([[[0, y, 0]], np.c_[p[:, 0], np.full(n, y), p[:, 1]]])
    i = np.array([[0, 1 + k_, 1 + (k_ + 1) % n] for k_ in range(n)])
    m = Mesh(v, i)
    f = np.cross(m.v[i[:, 1]] - m.v[i[:, 0]], m.v[i[:, 2]] - m.v[i[:, 0]])
    R.add(m if f[:, 1].sum() < 0 else Mesh(v, i[:, ::-1]), "wh_dark")


def facing(m, c):
    """turns a surface towards the point c"""
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    return m if np.sum(f * (np.asarray(c, float) - m.v[m.i[:, 0]])) > 0 else Mesh(m.v, m.i[:, ::-1], None, m.uv)


def tub(R, B, hole, floor, wall="wh_leather", rim="wh_leather", rr=.034, carpet="wh_carpet", tuck=.965, lift=.010):
    """lines an opening: padded rim on the body's edge, walls and a floor. Returns the rim line"""
    top = B.top(np.vstack([hole, hole[:1]]), .0, .05)
    if rim:
        R.add(tube(np.vstack([top, top[:1]]) + [0, lift, 0], rr, 8, caps=False), rim)
    c = np.array([hole[:, 0].mean(), 0, 0])
    k = np.array([.985, 1, tuck])
    lowr = (top - c) * [1, 0, 1] * k + c * [1, 0, 1] + [0, floor, 0]
    mid = (top * [1, 0, 1] + lowr * [1, 0, 1]) / 2 + [0, floor + .33, 0]
    R.add(facing(sheet(np.stack([top, mid, lowr])), c + [0, floor + .3, 0]), wall)
    n = len(lowr)
    R.add(facing(Mesh(np.vstack([[lowr.mean(0)], lowr]) - [0, .0, 0], [[0, 1 + j, 1 + (j + 1) % n] for j in range(n)]), c + [0, 3, 0]), carpet)
    return top


def dials(R, x, y, zs, face="wh_ivory", ringm="wh_chrome"):
    """round instruments on the dashboard: zs = [(z, radius), ...]"""
    for z, q in zs:
        R.add(xlathe([(q * 1.12, -.02), (q * 1.14, .012), (q * .96, .018), (q * .92, .006)], 18), ringm, (x, y, z), (0, 180, 0))
        R.add(xlathe([(q * .95, .006), (.001, .006)], 18), face, (x, y, z), (0, 180, 0))
        a = np.radians(np.linspace(-40, 220, 9))
        R.line([[(x - .0085, y + math.sin(u) * q * .70, z + math.cos(u) * q * .70), (x - .0085, y + math.sin(u) * q * .88, z + math.cos(u) * q * .88)] for u in a], .006)
        R.line([[(x - .011, y, z), (x - .011, y + q * .6, z + q * .42)]], .009, "wh_tail")


def soft_top(R, x, y, half, mat="wh_cloth", strap="wh_leather_dk", big=1.0, n=3):
    """folded cloth top: soft rolls lying behind the rear seat, held by two straps"""
    z = np.linspace(-half, half, 15)
    for k, (dx, dy, q) in enumerate(((.0, .0, .070), (-.115, .025, .062), (-.21, .0, .050))[:n]):
        u = z / half
        p = np.stack([x + (dx - .02 * u ** 2 + .11 * np.abs(u) ** 4) * big, y + (dy - .03 * np.abs(u) ** 3 + .006 * np.sin(z * 9 + k)) * big, z], 1)
        R.add(tube(p, q * big * (1 - .25 * np.abs(u) ** 6), 9), mat)
    for s in (-.64, .64):
        R.add(tube([(x + a * big, y + b * big, s * half) for a, b in ((.06, .045), (-.01, .077), (-.12, .093), (-.24, .05), (-.27, -.01))], .011, 5), strap)


def handle(R, B, xy, s, L=.17, mat="wh_chrome"):
    h = B.side([(xy[0] - L / 2, xy[1]), (xy[0] + L / 2, xy[1])], s, 0)
    a, b = h[0], h[-1]
    R.add(tube([a, a + [0, .004, s * .035], b + [0, .004, s * .035], b], .012, 7), mat)
    R.add(xlathe([(.034, 0), (.030, .012), (.001, .016)], 14), mat, tuple(a + [0, 0, s * .004]), (0, -90 * s, 0))


def door_mirror(R, q, s, mat="wh_chrome", k=1.0):
    q = np.asarray(q, float)
    R.add(tube([q, q + [.02 * k, .075 * k, s * .055 * k], q + [.02 * k, .11 * k, s * .10 * k]], [.014, .010, .012], 7), mat)
    c, y = tuple(q + np.array([.065, .135, s * .125]) * k), (0, 180 - s * 12, 0)
    R.add(xlathe([(.001, .0), (.045 * k, .012 * k), (.072 * k, .040 * k), (.078 * k, .066 * k), (.070 * k, .072 * k)], 18), mat, c, y)
    R.add(xlathe([(.071 * k, .060 * k), (.001, .060 * k)], 18), "wh_silver", c, y, shadow=False)
    R.add(xlathe([(.071 * k, .070 * k), (.001, .072 * k)], 18), "wh_glass", c, y, shadow=False)


def bumper(R, half, x0, x1, y, k=1.0, r=.42, guards=(.36,), mat="wh_chrome"):
    """chrome bumper with two upright guards; x0 = middle, x1 = ends (x0 > x1 in front, x0 < x1 behind)"""
    sg = 1 if x0 > x1 else -1
    p = crossbar(half, x0, x1, y, r=r)
    R.add(sweep(p, [(a * sg * k, b * k) for a, b in BLADE], taper=.10), mat)
    for z in guards:
        for s in (-1, 1):
            R.add(tube(np.array(crv([(0, -.075, 0), (.028, -.05, 0), (.034, .02, 0), (.020, .085, 0), (0, .10, 0)], 3)) * k, np.array([.018, .030, .030, .030, .031, .031, .030, .030, .028, .026, .024, .020, .014]) * k, 8), mat, (x0 + sg * .02, y, s * z), (0, 0 if sg > 0 else 180, 0))


def arch(R, B, ax, r, Ra, zi, floor, lip="PAINT", w=.013, out=.010):
    for x in ax:
        for s in (-1, 1):
            e = well(R, B, x, r, Ra, zi, s)
            R.add(tube(e[e[:, 1] > floor] + [0, 0, s * out], w, 6), lip)


def screen_frame(R, ws, r=.0165, mat="wh_chrome", top=.20, base=True, posts=True):
    """thin windscreen frame on a surface ws(u -1..1, v 0..1); there is no pane, so nothing hides a face"""
    uv = rpoly([(-1, .02), (1, .02), (1, 1), (-1, 1)], [.05, .05, top, top], 7)
    R.add(tube(loop(ws(*fine(uv, .12).T)), r, 7, caps=False), mat)
    if base:
        R.add(tube(ws(np.linspace(-.98, .98, 21), np.full(21, .03)) - [0, .012, 0], .026, 7), "wh_plastic")
    if posts:
        for s in (-1, 1):
            R.add(tube([ws(s * 1.0, -.10), ws(s * 1.0, .28)], [r * 1.9, r * 1.1], 8), mat)


def wipers(R, ws, spans=((.20, .72), (-.62, -.10))):
    for a, b in spans:
        R.add(tube([ws(a, -.03) + [.03, 0, 0], ws((a + b) / 2, .10) + [.022, 0, 0]], .008, 5), "wh_chrome")
        R.add(tube(ws(np.linspace(a - .02, b, 6), np.linspace(.075, .125, 6)) + [.016, 0, 0], .0085, 5), "wh_plastic")


# ---------------------------------------------------------------- open car of our time
def _today():
    R = Rec()
    r, ax, g = .345, (1.46, -1.40), .20
    half = [(2.36, 0), (2.33, .36), (2.21, .64), (1.88, .82), (1.30, .875), (.60, .885), (-.30, .895), (-1.00, .915), (-1.60, .90), (-2.05, .80), (-2.29, .54), (-2.36, .22), (-2.37, 0)]
    base = hull([(-2.24, .30), (-2.36, .48), (-2.35, .66), (-2.20, .79), (-1.80, .865), (-1.30, .885), (-.60, .868), (.10, .868), (.70, .905), (1.20, .885), (1.70, .81), (2.12, .70), (2.33, .57), (2.36, .42), (2.22, .28), (1.70, .205), (0, .20), (-1.70, .205)], half)

    def f(x, y, z):
        a, d = np.abs(z), base(x, y, z)
        d = smin(d, worm(x, y, a, [(2.02, .595, .655, .165), (1.75, .635, .685, .215), (1.42, .665, .70, .245), (1.0, .655, .700, .222), (.55, .630, .700, .175), (.15, .60, .690, .130)], .10), .07)
        d = smin(d, worm(x, y, a, [(-.55, .60, .700, .145), (-.95, .650, .708, .200), (-1.38, .690, .705, .245), (-1.80, .665, .670, .215), (-2.14, .625, .60, .150)], .10), .09)
        for q in ax:
            d = smin(d, flare(x, y, a, base.plan, (q, r), r * 1.235, .032), .07)
        return d
    B = Solid(f, (-2.6, .05, -1.12), (2.6, 1.1, 1.12))
    Ra = r * 1.17
    hole = rpoly([(.585, -.715), (.585, .715), (-1.40, .70), (-1.40, -.70)], (.22, .22, .30, .30), 8)
    cut = Prof(hole)
    m, _ = carve(B.net((.050, .042, .044)), B, ax, r, Ra, g + .022, (
        lambda p: np.where(p[:, 0] > 1.9, np.hypot((p[:, 1] - .485) / .092, p[:, 2] / .445) - 1, 1),               # the mouth
        lambda p: np.where(p[:, 0] > 1.9, np.hypot(p[:, 1] - .625, np.abs(p[:, 2]) - .655) - .126, 1),            # beds of the lamps
        lambda p: np.where(p[:, 1] > .62, cut(p[:, 0], p[:, 2]), 1)))
    A = R.add
    A(m, "PAINT")
    A(box(4.0, .05, 1.0), "wh_dark", (0, .20, 0))
    under(R, half, g + .03)
    arch(R, B, ax, r, Ra, .52, g + .03)
    rolling(R, ax, r, .205, .815, "disc")
    tub(R, B, hole, .27)
    # ---- inside
    A(box(.95, .13, .20, .05), "wh_carpet", (.05, .275, 0))        # tunnel with the gear stick
    A(tube([(.10, .39, 0), (.07, .52, 0), (.03, .60, 0)], .010, 6), "wh_chrome")
    A(sphere(.030, 12, 8), "wh_ivory", (.03, .62, 0))
    for s in (-1, 1):                                              # door cards: stitched panel, handle, arm rest
        A(box(.80, .32, .03, .012), "PAINT", (-.02, .42, s * .688))
        A(box(.42, .07, .07, .03), "wh_leather", (-.10, .60, s * .665))
        A(tube([(.18, .66, s * .665), (.27, .66, s * .640), (.30, .64, s * .640)], .010, 6), "wh_chrome")
        R.line([[(x, y, s * .670) for x, y in ((-.38, .46), (.34, .46), (.34, .70), (-.38, .70), (-.38, .46))]], .006, "wh_leather")
    A(Solid(lambda x, y, z: rbox(x, y, z, (.545, .775, 0), (.085, .085, .690), .05), (.40, .62, -.8), (.70, .92, .8)).net((.04, .035, .07)), "PAINT")
    A(tube([(.455, .855, -.66), (.455, .855, .66)], .022, 7), "wh_leather")
    dials(R, .452, .775, ((-.52, .060), (-.36, .060), (-.20, .036), (-.10, .036)))
    A(box(.012, .085, .30, .004), "wh_chrome", (.457, .735, .36))  # glove box lid
    A(box(.012, .070, .285, .004), "PAINT", (.452, .7425, .36))
    A(box(.012, .055, .17, .004), "wh_ivory", (.456, .750, .07))   # radio
    for z in (0, .14):
        A(xlathe([(.016, 0), (.014, .02), (.001, .022)], 10), "wh_chrome", (.450, .777, z), (0, 180, 0))
    for s in (-1, 1):
        seat(R, (-.24, .60, s * .385), .255, .46)
    seat(R, (-.985, .62, 0), .60, .36, 16, roll=.12, h=.042)
    steering(R, (.205, .985, -.385), 28)
    soft_top(R, -1.46, .925, .66)
    # ---- windscreen: a thin chrome frame, no pane, so faces stay clear

    def ws(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return np.stack([.735 - .13 * u * u - .285 * v, .885 + .335 * v - .015 * u * u * (1 - v), u * (.735 - .065 * v)], -1)
    screen_frame(R, ws)
    wipers(R, ws)
    A(tube([(.60, .90, 0), (.575, .985, 0)], .009, 6), "wh_chrome")   # mirror on the dashboard
    A(box(.026, .062, .19, .013, False), "wh_chrome", (.570, 1.005, 0))
    # ---- joints and trim
    for s in (-1, 1):
        R.line([B.side(crv([(.50, .875), (.56, .80), (.585, .60), (.575, .42), (.50, .33), (.3, .315), (-.4, .315), (-.60, .34), (-.655, .45), (-.66, .62), (-.62, .875)], 5), s)], .013)
        e = B.side([(-.82, .555), (.86, .565)], s, .006)
        A(tube(e, np.r_[.004, np.full(len(e) - 2, .0125), .004], 6), "wh_chrome")
        A(tube(B.side([(-.93, .262), (.99, .262)], s, .006), .020, 6), "wh_chrome")   # sill strip
        handle(R, B, (-.40, .737), s, .20)
        door_mirror(R, B.side([(.42, .845), (.421, .845)], s, 0)[0] - [0, 0, s * .06], s)
    R.line([loop(B.top(dense(rpoly([(.87, -.63), (.92, 0), (.87, .63), (1.45, .52), (2.14, .33), (2.19, 0), (2.14, -.33), (1.45, -.52)], (.07, .8, .07, 1.5, .10, .5, .10, 1.5), 7), .05, True), step=None))], .013)
    R.line([B.top(crv([(-2.16, -.47), (-1.86, -.52), (-1.79, -.45), (-1.78, 0), (-1.79, .45), (-1.86, .52), (-2.16, .47)], 6)), B.front([(.66, -.42), (.655, 0), (.66, .42)], -1)], .013)
    A(tube(B.top([(.98, 0), (2.12, 0)], .004), .010, 6), "wh_chrome")            # middle line of the bonnet
    q = tuple(B.front([(.655, 0), (.6551, 0)], 1, -.004)[0])
    A(xlathe([(.045, 0), (.042, .012), (.028, .018), (.001, .020)], 18), "wh_chrome", q, (0, 0, 32))
    A(xlathe([(.028, .016), (.001, .026)], 14), "wh_tail", q, (0, 0, 32))
    for s in (-1, 1):                                              # air slots on the cowl
        R.line([B.top([(.80, s * (.20 + k * .055)), (.845, s * (.20 + k * .055))]) for k in range(5)], .016)
    # ---- front
    o = np.linspace(0, 2 * PI, 41)[:-1]
    e = B.front(np.c_[.485 + np.sin(o) * .092, np.cos(o) * .440], 1, .004, None)
    e[:, 0] += .016 * np.clip((np.abs(e[:, 2]) - .36) / .08, 0, 1)      # its two ends stand a little proud of the curved nose
    A(tube(loop(e), .019, 7, caps=False), "wh_chrome")
    for k in range(17):
        z = (k - 8) * .050
        h_ = .088 * math.sqrt(max(0, 1 - (z / .445) ** 2))
        A(tube([(2.285 - .16 * z * z, .485 - h_, z), (2.305 - .16 * z * z, .485, z), (2.285 - .16 * z * z, .485 + h_, z)], .009, 5, caps=False), "wh_chrome")
    for y in (.455, .515):
        zz = np.linspace(-.415, .415, 11)
        A(tube(np.c_[2.312 - .16 * zz * zz, np.full(11, y), zz], .011, 5), "wh_chrome")
    A(facing(sheet(np.array([[(2.17 - .10 * z * z, y, z) for z in np.linspace(-.47, .47, 7)] for y in (.37, .60)])), (4, .485, 0)), "wh_dark")
    lamp_bed(R, B, .625, .655, .126, 2.02)
    for s in (-1, 1):
        headlamp(R, (2.132, .627, s * .655), .128, -s * 9, 4, barrel=.17)
        p = B.front([(.425, s * .66), (.4251, s * .66)], 1, -.012)[0]
        A(xlathe([(.052, 0), (.056, .014), (.046, .022)], 18), "wh_chrome", tuple(p), (0, -s * 22, 0))
        A(xlathe([(.046, .014), (.034, .036), (.001, .044)], 16), "wh_amber", tuple(p), (0, -s * 22, 0))
    bumper(R, .93, 2.43, 1.99, .335)
    bumper(R, .93, -2.44, -2.02, .345)
    plate(R, (2.486, .330, 0), 90)
    plate(R, (-2.385, .52, 0), -90, .36, .14)
    # ---- back
    for s in (-1, 1):
        for y, q, mt in ((.655, .056, "wh_tail"), (.525, .044, "wh_amber")):
            tail_lamp(R, tuple(B.front([(y, s * .60), (y + .0001, s * .60)], -1, -.018)[0]), q, -1, mt)
        A(xlathe([(.030, -.12), (.034, .03), (.028, .035), (.026, -.02)], 14), "wh_chrome", (-2.40, .235, s * .42), (0, 180, 0))
        A(xlathe([(.027, .02), (.001, .02)], 12), "wh_dark", (-2.40, .235, s * .42), (0, 180, 0))
    A(tube(B.front([(.605, -.16), (.605, .16)], -1, .014), .012, 6), "wh_chrome")
    return R


# ---------------------------------------------------------------- long bonnet, separate round wings, running boards
FAT = dict(r=.365, ax=(1.42, -1.42), g=.25, zw=.80,
           half=[(2.11, 0), (2.07, .19), (1.92, .33), (1.50, .44), (1.00, .58), (.60, .70), (.10, .775), (-.60, .79), (-1.20, .775), (-1.75, .66), (-2.06, .42), (-2.17, .15), (-2.18, 0)],
           side=[(-2.05, .32), (-2.17, .48), (-2.10, .72), (-1.78, .93), (-1.25, 1.00), (-.60, .995), (0, .995), (.42, 1.02), (.75, 1.065), (1.30, 1.055), (1.75, 1.03), (1.98, .965), (2.09, .82), (2.12, .60), (2.06, .38), (1.60, .27), (0, .26), (-1.50, .27)],
           front=[(2.12, .60, .70, .165), (1.88, .675, .715, .225), (1.47, .72, .725, .250), (1.06, .64, .745, .225), (.74, .505, .765, .165), (.50, .415, .775, .105)],
           rear=[(-.74, .43, .775, .110), (-1.00, .575, .765, .190), (-1.42, .685, .755, .245), (-1.80, .625, .735, .215), (-2.10, .465, .70, .145)])


def _fat_body(R, hole=None, k=1.0):
    """bonnet, tub, wings, running boards, grille, lamps and bumpers shared by the long-bonnet tourer and saloon"""
    C, A = FAT, R.add
    r, ax, g = C["r"], C["ax"], C["g"]
    f = hull(C["side"], C["half"], .17, .06, .45, .12, (.62, .36, .05))

    def fb(x, y, z):
        a = np.abs(z)
        d = smin(f(x, y, z), worm(x, y, a * 1.6, [(2.02, .955, 0, .035), (1.3, 1.045, 0, .035), (.80, 1.055, 0, .02)], .02), .06)       # rib of the bonnet
        return smin(d, worm(x, y * .8, a, [(1.86, .60 * .8, .20, .165), (1.80, .60 * .8, .62, .170)]), .09)          # apron between the nose and the wings
    B = Solid(fb, (-2.35, .1, -1.0), (2.3, 1.25, 1.0))
    Ra = r * 1.15
    gr = Prof(rpoly([(.42, -.13), (.42, .13), (.72, .235), (.94, .15), (.94, -.15), (.72, -.235)], (.05, .05, .3, .09, .09, .3), 7))
    cuts = [lambda p: np.where(p[:, 0] > 1.75, gr(p[:, 1], p[:, 2]), 1)]
    if hole is not None:
        cut = Prof(hole)
        cuts.append(lambda p: np.where(p[:, 1] > .80, cut(p[:, 0], p[:, 2]), 1))
    m, off = carve(B.net(np.array((.055, .044, .046)) * k), B, ax, r, Ra * .98, g + .025, cuts, .49)
    A(m, "PAINT")
    A(off[0], "wh_dark")
    under(R, C["half"], g + .035)
    A(box(3.9, .06, .9), "wh_dark", (0, .22, 0))
    # wings: their own rounded shells, so a deep crease runs where they meet the body

    def fw(x, y, z):
        a = (np.abs(z) - .70) * .88 + .70
        return np.minimum(worm(x, y, a, C["front"], .10), worm(x, y, a, C["rear"], .10))
    Wg = Solid(fw, (-2.45, .15, -1.15), (2.45, 1.1, 1.15))
    w = Wg.net(np.array((.050, .046, .050)) * k)
    w, bed = carve(w, Wg, ax, r, Ra, .365, (lambda p: np.where(p[:, 0] > 1.9, np.hypot(p[:, 1] - .640, np.abs(p[:, 2]) - .70) - .118, 1),))
    A(w, "PAINT")
    arch(R, Wg, ax, r, Ra, .50, .37, "PAINT", .015, .004)
    for s in (-1, 1):

        # running board: rubber tread with ribs, chrome edge
        A(box(1.36, .045, .27, .016), "wh_plastic", (-.13, .335, s * .855))
        A(many(box(1.22, .010, .014, .004), [((0, 0, k * .036), (0, 0, 0), 1) for k in range(-2, 3)]), "wh_tyre", (-.13, .379, s * .855))
        A(tube([(-.83, .358, s * .995), (.57, .358, s * .995)], .015, 6), "wh_chrome")
        A(box(1.30, .10, .03, .01), "PAINT", (-.13, .30, s * .725))
    rolling(R, ax, r, .20, C["zw"], "disc")
    # grille: upright bars that follow the bow
    for k in range(-5, 6):
        z = k * .040
        y = np.linspace(.405, .955, 12)
        y = y[gr(y, np.full(12, z)) < .004]
        A(tube(B.front(np.c_[y, np.full(len(y), z)], 1, .008, None), .0125, 5, caps=False), "wh_chrome")
    A(tube(loop(B.front(dense(rpoly([(.41, -.135), (.41, .135), (.72, .245), (.955, .155), (.955, -.155), (.72, -.245)], (.05, .05, .3, .09, .09, .3), 7), .05, True), 1, .004, None)), .017, 7, caps=False), "wh_chrome")
    q = B.front([(.985, 0), (.9851, 0)], 1, 0)[0]                  # small winged mascot and the rib of the bonnet
    A(tube(crv([(q[0] - .10, q[1] + .015, 0), (q[0] - .02, q[1] + .05, 0), (q[0] + .06, q[1] + .055, 0)], 4), [.010, .013, .018, .022, .024, .022, .018, .012, .006], 8), "wh_chrome")
    A(tube(B.top([(.84, 0), (1.90, 0)], .005), .011, 6), "wh_chrome")
    for s in (-1, 1):
        R.line([B.side([(.80, .52), (.80, .98)], s), B.side([(.80, .985), (1.95, .93)], s)], .013)       # bonnet joints
        for k in range(4):                                         # air slots in the bonnet's side, trimmed
            e = B.side([(.93 + k * .012, .80 + k * .045), (1.42 - k * .03, .795 + k * .045)], s, .006)
            A(tube(e, np.r_[.004, np.full(len(e) - 2, .010), .004], 6), "wh_chrome")
        headlamp(R, (2.225, .640, s * .70), .118, -s * 7, 9)
        p = Wg.front([(.495, s * .70), (.4951, s * .70)], 1, -.006)[0]
        A(xlathe([(.036, 0), (.040, .014), (.032, .022)], 16), "wh_chrome", tuple(p), (0, -s * 12, -14))
        A(xlathe([(.032, .014), (.024, .032), (.001, .038)], 14), "wh_amber", tuple(p), (0, -s * 12, -14))
        tail_lamp(R, (-2.155, .61, s * .72), .046)
    bumper(R, .95, 2.43, 2.10, .40, 1.05, guards=(.33,))
    bumper(R, .95, -2.42, -2.10, .41, 1.05, guards=(.40,))
    plate(R, (2.49, .41, 0), 90)
    return B, Wg


def _tourer40():
    R = Rec()
    A = R.add
    hole = rpoly([(.55, -.60), (.55, .60), (-.40, .645), (-1.42, .59), (-1.42, -.59), (-.40, -.645)], (.18, .18, 2, .28, .28, 2), 8)
    B, Wg = _fat_body(R, hole, 1.20)
    tub(R, B, hole, .34, rr=.036)
    A(box(1.0, .10, .20, .04), "wh_carpet", (.05, .345, 0))
    A(tube([(.16, .42, 0), (.12, .60, 0), (.05, .74, 0)], .010, 6), "wh_chrome")
    A(sphere(.030, 12, 8), "wh_ivory", (.05, .76, 0))
    for s in (-1, 1):
        A(box(.74, .34, .03, .012), "PAINT", (-.02, .53, s * .620))
        A(tube([(.16, .82, s * .625), (.25, .82, s * .595), (.29, .80, s * .595)], .010, 6), "wh_chrome")
    A(Solid(lambda x, y, z: rbox(x, y, z, (.53, .905, 0), (.075, .090, .600), .045), (.40, .75, -.7), (.66, 1.05, .7)).net((.04, .035, .07)), "wh_wood")
    A(tube([(.45, .990, -.57), (.45, .990, .57)], .024, 7), "wh_leather")
    dials(R, .452, .905, ((-.36, .064), (-.20, .040), (.0, .055), (.13, .036)))
    A(box(.012, .09, .27, .004), "wh_chrome", (.460, .86, .36))
    A(box(.012, .075, .255, .004), "wh_wood", (.455, .8675, .36))
    for s in (-1, 1):
        seat(R, (-.27, .74, s * .325), .275, .44)
    seat(R, (-1.02, .76, 0), .54, .34, 16, roll=.12, h=.042)
    steering(R, (.185, 1.125, -.325), 30, hub="wh_chrome", bars=3)
    soft_top(R, -1.48, 1.03, .60, big=1.12)

    def ws(u, v):                                                 # two flat halves with a bar between them
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return np.stack([.735 - .10 * np.abs(u) - .235 * v, 1.045 + .285 * v - .02 * np.abs(u), u * (.625 - .03 * v)], -1)
    screen_frame(R, ws, .017, top=.12)
    A(tube([ws(0, .0), ws(0, 1)], .012, 7), "wh_chrome")
    wipers(R, ws, ((.14, .60), (-.60, -.14)))
    for s in (-1, 1):
        R.line([B.side([(.50, 1.0), (.545, .84), (.53, .56), (.48, .47)], s), B.side([(-.56, .985), (-.60, .80), (-.58, .56), (-.52, .47)], s), B.side([(-.55, .445), (.50, .445)], s)], .013)
        e = B.side([(-1.0, .885), (.70, .905)], s, .006)           # waist strip
        A(tube(e, np.r_[.004, np.full(len(e) - 2, .012), .004], 6), "wh_chrome")
        handle(R, B, (-.38, .84), s, .17)
        door_mirror(R, B.side([(.40, .975), (.4001, .975)], s, 0)[0] - [0, 0, s * .05], s, k=.9)
    R.line([B.top(crv([(-2.02, -.40), (-1.78, -.46), (-1.70, 0), (-1.78, .46), (-2.02, .40)], 6))], .013)
    # spare wheel on the tail, leaning with it
    R.part("spare", (-2.215, .815, 0), (-20, -90, 0))
    road_wheel(R, "spare", .335, .16, 1, "disc")
    A(tube([(-1.95, .74, 0), (-2.18, .80, 0)], .05, 8), "wh_iron")
    plate(R, (-2.36, .47, -.36), -90, .32, .13)
    return R


def cabin(R, side, half, belt, roof, windows, front, back, h=.064, r=.13, bow=.035, xc=-.4, paint="PAINT", trim="wh_chrome", tw=.013, lining="wh_cloth", crown=.10, pw=1.35, bars=(False, False)):
    """closed top of a car. side = its outline (x, y); half = half width at belt and at roof; windows = side windows [(points, corner radius)], front / back = panes seen from ahead (y, z)"""
    P = Prof(crv(side, 9, True))

    def f(x, y, z):
        a = np.abs(z)
        t = np.clip((y - belt) / (roof - belt), -.4, 1.2)
        w = half[0] - (half[0] - half[1]) * np.sign(t) * np.abs(t) ** pw - bow * ((x - xc) / .9) ** 2
        return rmax(P(x, y + crown * z * z), (a - w) * .94, r)
    lo = np.array([min(p[0] for p in side) - .15, min(p[1] for p in side) - .1, -half[0] - .15])
    hi = np.array([max(p[0] for p in side) + .15, roof + .15, half[0] + .15])
    B = Solid(f, lo, hi)
    Ws = [(rpoly(p, q, 7)) for p, q in windows]
    sd = [Prof(p) for p in Ws]
    Fr, Bk = (Prof(rpoly(p, q, 7)) if p is not None else None for p, q in (front, back))

    def g(p):
        d = np.min([k(p[:, 0], p[:, 1]) for k in sd], 0) if sd else np.full(len(p), 1.0)
        inn = np.abs(p[:, 2]) > half[1] * .55
        d = np.where(inn, d, 1.0)
        if Fr is not None:
            d = np.where(p[:, 0] > xc + .2, np.minimum(d, Fr(p[:, 1], p[:, 2])), d)
        if Bk is not None:
            d = np.where(p[:, 0] < xc - .2, np.minimum(d, Bk(p[:, 1], p[:, 2])), d)
        return d
    keep = lambda p: p[:, 1] - belt + .05
    m, pane = clip(clip(B.net(h), keep, B)[0], g, B)
    R.add(m, paint)
    R.add(shift(pane, -.014), "wh_glass", shadow=False)
    c = clip(clip(B.net(h * 1.5), keep, B)[0], g, B)[0]
    R.add(inside(c, .028), lining)
    for p, q in windows:
        for s in (-1, 1):
            R.add(tube(loop(B.side(fine(rpoly(p, q, 5), .12), s, .002, None)), tw, 5, caps=False), trim)
    for (p, q), sg in ((front, 1), (back, -1)):
        if p is not None:
            e = B.front(fine(rpoly(p, q, 5), .10), sg, .002, None)
            R.add(tube(loop(e), tw * 1.15, 6, caps=False), trim)
    for (p, q), sg, on in ((front, 1, bars[0]), (back, -1, bars[1])):
        if p is not None and on:
            y = np.array(p)[:, 0]
            R.add(tube(B.front([(y.min(), 0), (y.max(), 0)], sg, .002), tw, 6), trim)
    return B


def insides(R, hip, zs, rear, wheel, tilt=28, mat="wh_leather", dash=None, half=.25, back=.46, rh=.56, rim="wh_ivory", floor=.30):
    """seats, steering wheel and dashboard of a closed car, seen through its windows (coarser than in the open cars)"""
    for z in zs:
        seat(R, (hip[0], hip[1], z), half, back, mat=mat, pipe=None, roll=.17, h=.055)
    if rear is not None:
        seat(R, (rear, hip[1] + .02, 0), rh, back - .02, 16, mat=mat, pipe=None, roll=.28, h=.070)
    if dash:
        x, y, w = dash
        R.add(box(.24, .20, w * 2, .05, False), "wh_plastic", (x, y, 0))
    # the steering wheel is part of the body here
    r = .20
    M = lambda m, q: R.add(m, q, wheel, (-tilt, -90, 0))
    M(torus(r, .017, 24, 6), rim)
    for a in (-90, 22, 158):
        b = math.radians(a)
        M(tube([(0, 0, -.02), (math.cos(b) * r, math.sin(b) * r, 0)], .011, 5), "wh_silver")
    M(zlathe([(.045, -.03), (.05, -.005), (.001, .012)], 12), "wh_silver")
    d = np.array([math.cos(math.radians(tilt)), -math.sin(math.radians(tilt)), 0])
    R.add(tube([np.array(wheel) + d * .03, np.array(wheel) + d * .35], .026, 7), "wh_iron")


def _sedan40():
    R = Rec()
    R.lite = True
    A = R.add
    hole = rpoly([(.60, -.58), (.60, .58), (-.40, .635), (-1.55, .54), (-1.55, -.54), (-.40, -.635)], (.10, .10, 2, .2, .2, 2), 6)
    B, Wg = _fat_body(R, hole, 1.32)
    tub(R, B, hole, .34, wall="wh_leather_dk", rim=None)
    K = cabin(R, [(.80, .86), (.82, 1.03), (.60, 1.26), (.40, 1.46), (.12, 1.555), (-.35, 1.585), (-.85, 1.545), (-1.30, 1.40), (-1.68, 1.17), (-1.98, .90), (-1.9, .80), (-.6, .80)], (.755, .585), .99, 1.585,
              [([(.56, 1.055), (.33, 1.415), (.02, 1.455), (-.10, 1.455), (-.10, 1.055)], (.05, .06, .3, .05, .05)), ([(-.19, 1.055), (-.19, 1.455), (-.62, 1.445), (-.80, 1.40), (-.86, 1.055)], (.05, .05, .3, .10, .05)), ([(-.95, 1.055), (-.91, 1.36), (-1.10, 1.31), (-1.34, 1.13), (-1.36, 1.055)], (.04, .08, .1, .10, .05))],
              ([(1.085, -.62), (1.085, .62), (1.46, .47), (1.46, -.47)], (.06, .06, .09, .09)), ([(1.17, -.36), (1.17, .36), (1.38, .30), (1.38, -.30)], (.09,) * 4), r=.16, bars=(True, True))
    insides(R, (-.22, .70), (-.32, .32), -1.0, (.24, 1.10, -.32), 30, dash=(.60, .97, .58))
    A(tube(K.top([(.40, 0), (-1.2, 0)], .002), .006, 5), "PAINT")
    for s in (-1, 1):
        D = []
        for x in (.60, -.145, -.90):
            D.append(B.side([(x, .985), (x, .47)], s))
        R.line(D + [B.side([(-.90, .455), (.60, .455)], s), K.side([(-.145, 1.0), (-.145, 1.48)], s), K.side(crv([(-.90, 1.0), (-.875, 1.38), (-.80, 1.47), (-.62, 1.50), (.02, 1.51), (.30, 1.475), (.42, 1.40)], 5), s)], .012)
        e = B.side([(-1.35, .92), (.76, .925)], s, .006)
        A(tube(e, np.r_[.004, np.full(len(e) - 2, .012), .004], 6), "wh_chrome")
        for x in (.02, -.32):
            handle(R, B, (x, .845), s, .15)
        door_mirror(R, B.side([(.56, .97), (.5601, .97)], s, 0)[0] - [0, 0, s * .05], s, k=.85)
    R.line([K.front(crv([(1.12, -.50), (1.05, -.50)], 2), -1), B.front(crv([(.93, -.42), (.60, -.44)], 5), -1), B.front(crv([(.93, .42), (.60, .44)], 5), -1), B.front([(.60, -.44), (.58, 0), (.60, .44)], -1)], .012)
    A(tube(B.front([(.76, -.10), (.76, .10)], -1, .02), .011, 6), "wh_chrome")
    plate(R, (-2.23, .60, 0), -90, .34, .13)
    return R


# ---------------------------------------------------------------- early motor car: tall wheels, brass, upright radiator
def strip(path, half, crown=.02, th=.012, edge=.010):
    """bent sheet-metal wing: a band along path (x, y) with a crowned section, rolled edges, seen from both sides"""
    p = dense(np.asarray(path, float), .05)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.c_[-t[:, 1], t[:, 0]]
    n *= np.sign(n[len(n) // 2, 1])
    z = np.linspace(-1, 1, 7)
    S = lambda o: np.stack([p[:, :1] + n[:, :1] * (o + crown * (1 - z * z)), p[:, 1:] + n[:, 1:] * (o + crown * (1 - z * z)), np.broadcast_to(z * half, (len(p), 7))], 2)
    c = p[len(p) // 2]
    a, b = S(0), S(-th)
    up = np.r_[c + n[len(p) // 2] * 9, 0]
    m = facing(sheet(a), up)
    q = facing(sheet(b), np.r_[c - n[len(p) // 2] * .3, 0])
    rims = [np.c_[p - n * th / 2, np.full(len(p), s * half)] for s in (-1, 1)] + [a[0] - np.r_[n[0], 0] * th / 2, a[-1] - np.r_[n[-1], 0] * th / 2]
    return [m, q] + [tube(r, edge, 6) for r in rims]


def _tourer15():
    R = Rec()
    A = R.add
    r, ax, zw = .405, (1.38, -1.22), .70
    half = [(.66, 0), (.645, .33), (.52, .46), (.05, .545), (-.70, .57), (-1.20, .54), (-1.36, .38), (-1.38, 0)]
    f = hull([(.60, .55), (.66, .75), (.655, 1.02), (.60, 1.13), (.42, 1.155), (.15, 1.115), (-.28, 1.105), (-.62, 1.150), (-1.12, 1.235), (-1.31, 1.225), (-1.40, 1.02), (-1.36, .70), (-1.24, .54), (-.5, .53)], half, .07, .05, .60, .10, (.85, .45, .03))
    B = Solid(f, (-1.7, .3, -.8), (.95, 1.45, .8))
    hole = rpoly([(.44, -.405), (.44, .405), (-.35, .475), (-1.27, .43), (-1.27, -.43), (-.35, -.475)], (.12, .12, 2, .16, .16, 2), 7)
    cut = Prof(hole)
    m, _ = carve(B.net((.046, .042, .042)), B, (), 0, 1, .545, (lambda p: np.where(p[:, 1] > .90, cut(p[:, 0], p[:, 2]), 1),))
    A(m, "PAINT")
    under(R, half, .56)
    tub(R, B, hole, .62, wall="wh_leather_dk", rim="wh_leather_dk", rr=.030)
    # frame, springs, axles
    for s in (-1, 1):
        A(box(3.35, .10, .055, .012), "wh_dark", (.05, .455, s * .36))
        for x in ax:
            for k in range(3):
                A(tube(crv([(x - .40 + k * .09, .44 - k * .012, s * .40), (x, .395 - k * .022, s * .40), (x + .40 - k * .09, .44 - k * .012, s * .40)], 5), .011, 5), "wh_iron")
    for k, (x, s) in enumerate(((ax[0], -1), (ax[0], 1), (ax[1], -1), (ax[1], 1))):
        n = f"w{k}"
        if k < 2:
            R.part("fl" if s < 0 else "fr", (x, r, s * zw))
            R.part(n, (0, 0, 0), parent="fl" if s < 0 else "fr")
        else:
            R.part(n, (x, r, s * zw))
        road_wheel(R, n, r, .105, s, "wood", "wh_varnish")
    for x in ax:
        A(tube([(x, r - .02, -zw), (x, r - .02, zw)], .032, 8), "wh_iron")
    A(sphere(.12, 14, 9), "wh_iron", (ax[1], r - .02, 0))
    # wings and running boards
    c, s_ = lambda a: math.cos(math.radians(a)), lambda a: math.sin(math.radians(a))
    fr = [(ax[0] + c(a) * .515, r + s_(a) * .515) for a in (12, 40, 70, 100, 128, 150)] + [(.78, .52), (.66, .445), (.56, .425)]
    rr_ = [(-.56, .425), (-.63, .45), (-.70, .56)] + [(ax[1] + c(a) * .515, r + s_(a) * .515) for a in (38, 62, 90, 118, 145, 166)]
    for s in (-1, 1):
        for q in (fr, rr_):
            for m in strip(crv(q, 6), .150, .026):
                A(m, "PAINT", (0, 0, s * .715))
        A(box(1.24, .035, .29, .012), "wh_wood", (0, .405, s * .715))
        A(tube([(-.62, .423, s * .865), (.62, .423, s * .865)], .015, 6), "wh_brass")
        for x in (-.4, 0, .4):
            A(box(.05, .04, .34, .01), "wh_iron", (x, .37, s * .55))
        for x in (ax[0], ax[1]):                                   # stays that carry the wings
            A(tube([(x - .05, .47, s * .37), (x - .05, .80, s * .56), (x - .05, .915, s * .70)], .012, 6), "wh_iron")
    # bonnet with slots and a brass hinge
    X = np.linspace(.63, 1.44, 8)
    V = []
    for x in X:
        k = (x - .63) / .81
        w, h = .335 - .075 * k, 1.12 - .045 * k
        V.append([(x, y, z) for z, y in crv([(w, .575), (w, .80), (w * .985, .93), (w * .86, 1.02), (w * .50, h - .025), (0, h), (-w * .50, h - .025), (-w * .86, 1.02), (-w * .985, .93), (-w, .80), (-w, .575)], 2)])
    A(sheet(np.array(V)).outward((1.03, .8, 0)), "PAINT")
    A(tube([(.65, 1.123, 0), (1.43, 1.078, 0)], .011, 6), "wh_brass")
    for s in (-1, 1):
        for k in range(7):
            x = .80 + k * .080
            w = .335 - .075 * (x - .63) / .81
            A(box(.020, .20, .022, .008), "PAINT", (x, .70, s * (w + .004)), (0, s * -12, 0))
            R.line([[(x + .014, .71, s * (w + .006)), (x + .014, .89, s * (w + .004))]], .012)
        R.line([[(x, .955, s * ((.335 - .075 * (x - .63) / .81) * .965 + .006)) for x in np.linspace(.65, 1.42, 6)]], .010, "wh_brass")
        A(tube([(1.00, .62, s * .315), (1.00, .66, s * .325), (1.00, .70, s * .325)], .014, 6), "wh_brass")
    # radiator: brass shell, dark core with a net of tubes, cap
    o = rpoly([(-.285, .56), (.285, .56), (.285, .98), (.16, 1.105), (-.16, 1.105), (-.285, .98)], (.05, .05, .12, .16, .16, .12), 5)
    A(extrude(o, .13), "wh_brass", (1.495, 0, 0), (0, 90, 0))
    q = rpoly([(-.225, .62), (.225, .62), (.225, .95), (.13, 1.04), (-.13, 1.04), (-.225, .95)], (.03, .03, .09, .13, .13, .09), 5)
    A(extrude(q, .145), "wh_dark", (1.495, 0, 0), (0, 90, 0))
    A(tube(np.c_[np.full(len(q) + 1, 1.572), loop(q)[:, 1], loop(q)[:, 0]], .010, 5, caps=False), "wh_brass")
    for z in np.linspace(-.20, .20, 11):
        t = 1.03 - max(0, abs(z) - .12) * .9
        A(tube([(1.571, .625, z), (1.571, t, z)], .0045, 4, caps=False), "wh_brass")
    for y in np.linspace(.65, .98, 9):
        A(tube([(1.571, y, -.215), (1.571, y, .215)], .0035, 4, caps=False), "wh_brass")
    A(lathe([(.050, 0), (.050, .03), (.036, .045), (.034, .075), (.056, .085), (.056, .110), (.020, .125), (.012, .165), (.030, .180), (.001, .205)], 16), "wh_brass", (1.495, 1.095, 0))
    A(tube(crv([(1.52, .47, 0), (1.66, .47, 0), (1.68, .44, 0), (1.68, .33, 0), (1.70, .30, 0), (1.80, .30, 0)], 4), .013, 7), "wh_iron")       # starting handle
    A(tube([(1.72, .30, 0), (1.82, .30, 0)], .020, 8), "wh_varnish")
    for s in (-1, 1):                                              # big gas lamps with chimneys, small lamps on the cowl
        at = (1.60, .90, s * .43)
        A(tube([(1.50, .47, s * .36), (1.56, .60, s * .42), (1.58, .77, s * .43)], .016, 7), "wh_brass")
        A(lathe([(.050, 0), (.055, .015), (.03, .03)], 12), "wh_brass", (1.575, .765, s * .43))
        headlamp(R, at, .128, -s * 4, 0, shell="wh_brass", bez="wh_brass")
        A(lathe([(.045, 0), (.045, .06), (.062, .065), (.058, .085), (.030, .10), (.001, .105)], 14), "wh_brass", (1.53, 1.02, s * .43))
        headlamp(R, (.66, 1.02, s * .565), .056, -s * 6, 0, shell="wh_brass", bez="wh_brass")
        A(lathe([(.020, 0), (.022, .035), (.030, .04), (.001, .055)], 10), "wh_brass", (.63, 1.075, s * .565))
        A(tube([(.60, .93, s * .44), (.62, .955, s * .55)], .012, 6), "wh_brass")
        # brass coach line, doors
        e = B.side(crv([(.55, .985), (.10, .985), (-.40, .985), (-1.0, 1.05), (-1.25, 1.06)], 5), s, .003)
        A(tube(e, .0085, 5), "wh_brass")
        R.line([B.side(crv([(-.44, 1.10), (-.46, .80), (-.44, .66), (-.50, .63), (-.88, .63), (-.95, .67), (-.97, .85), (-.95, 1.16)], 5), s)], .012, "ink")
        R.line([B.side(crv([(.36, 1.12), (.37, .80), (.35, .66), (.29, .63), (-.16, .63), (-.22, .67), (-.24, .85), (-.23, 1.09)], 5), s)], .012, "ink")
        handle(R, B, (-.86, .93), s, .09, "wh_brass")
        handle(R, B, (-.13, .93), s, .09, "wh_brass")
    # inside: varnished board, buttoned seats, tall steering column, levers, bulb horn
    A(box(.045, .16, .76, .015), "wh_varnish", (.415, .960, 0))
    dials(R, .388, 1.045, ((-.05, .050), (.10, .038)), "wh_ivory", "wh_brass")
    seat(R, (-.27, .925, 0), .415, .43, 11, "wh_leather_dk", None, .12, .040)
    seat(R, (-.98, .945, 0), .400, .42, 12, "wh_leather_dk", None, .12, .042)
    for x0, y0 in ((-.27, .925), (-.98, .945)):                    # brass buttons
        A(many(sphere(.011, 6, 4), [((x0 - .155 - (.055 if j else 0) * 1.0 + .0, y0 + .13 + j * .15, z * .113), (0, 0, 0), 1) for j in range(2) for z in range(-3, 4)]), "wh_brass")
    steering(R, (.165, 1.275, -.235), 40, .225, "wh_varnish", "wh_brass", "wh_brass", 4, length=.62)
    A(tube([(.10, .60, -.60), (.04, .95, -.625), (.0, 1.24, -.63)], .013, 7), "wh_iron")       # brake lever outside
    A(tube([(.0, 1.23, -.63), (-.012, 1.33, -.63)], .019, 8), "wh_brass")
    h = np.array([.42, 1.16, -.52])                                # bulb horn
    A(tube(crv([h + [-.22, .02, 0], h + [-.10, .03, 0], h + [.05, .02, 0]], 4), .012, 7), "wh_brass")
    A(xlathe([(.012, 0), (.016, .05), (.032, .10), (.066, .135), (.070, .14), (.060, .137), (.020, .09)], 16), "wh_brass", tuple(h + [.04, .02, 0]))
    A(sphere(.046, 12, 9).move(scale=(1.35, 1, 1)), "wh_tyre", tuple(h + [-.26, .02, 0]))

    def ws(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return np.stack([.555 - .055 * v, 1.145 + .345 * v, u * .445], -1)
    screen_frame(R, ws, .0155, "wh_brass", .05, base=False, posts=False)
    for s in (-1, 1):
        A(tube([ws(s, -.12), ws(s, .10)], [.024, .018], 8), "wh_brass")
        A(tube([ws(s, .93), (1.02, 1.0, s * .30)], .0085, 6), "wh_brass")
        A(sphere(.022, 8, 6), "wh_brass", tuple(ws(s, .5)))
    soft_top(R, -1.33, 1.27, .50, big=1.05)
    for s in (-1, 1):                                              # wooden bows of the folded top
        A(tube([(-1.02, 1.17, s * .555), (-1.30, 1.245, s * .56), (-1.62, 1.30, s * .54)], .014, 6), "wh_varnish")
        A(tube([(-1.02, 1.17, s * .555), (-1.32, 1.30, s * .57), (-1.60, 1.36, s * .53)], .014, 6), "wh_varnish")
    # behind: petrol tank, spare tyre, lamp
    R.part("spare", (-1.585, .86, 0), (-6, -90, 0))
    A(zlathe([(r * .78, -.045), (r * .92, -.052), (r, -.03), (r, .03), (r * .92, .052), (r * .78, .045), (r * .76, 0), (r * .78, -.045)], 30), "wh_tyre", part="spare")
    for a in (90, 210, 330):
        b = math.radians(a)
        A(box(.05, .09, .13, .012, False), "wh_leather_dk", (math.cos(b) * r * .89, math.sin(b) * r * .89, 0), (0, 0, a - 90), part="spare")
    A(tube([(-1.36, .62, 0), (-1.55, .62, 0), (-1.57, .86, 0)], .03, 7), "wh_iron")
    tail_lamp(R, (-1.52, .72, -.44), .038)
    A(tube([(-1.38, .70, -.44), (-1.52, .72, -.44)], .012, 6), "wh_brass")
    plate(R, (1.60, .50, 0), 90, .30, .10)
    # luggage on the running board: brass-bound box and a red can
    A(box(.38, .20, .17, .015), "wh_varnish", (-.22, .425, .725))
    for x in (-.36, -.08):
        A(box(.03, .206, .176, .006), "wh_brass", (x, .423, .725))
    A(box(.17, .27, .14, .03), "wh_tail", (.22, .425, .725))
    A(lathe([(.025, 0), (.025, .03), (.001, .035)], 10), "wh_brass", (.27, .695, .725))
    return R


# ---------------------------------------------------------------- closed cars
def _sedan30():
    R = Rec()
    R.lite = True
    A = R.add
    r, ax, g, zw = .40, (1.47, -1.28), .34, .715
    half = [(1.72, 0), (1.71, .22), (1.58, .275), (1.05, .39), (.70, .52), (.35, .615), (-.50, .65), (-1.20, .63), (-1.58, .50), (-1.70, .22), (-1.71, 0)]
    f = hull([(1.66, .44), (1.70, .70), (1.71, .98), (1.65, 1.115), (1.30, 1.15), (.85, 1.17), (.40, 1.15), (-.50, 1.12), (-1.30, 1.11), (-1.60, 1.04), (-1.71, .82), (-1.66, .54), (-1.50, .42), (0, .40)], half, .10, .05, .55, .10, (.75, .5, .035))
    B = Solid(f, (-2.0, .2, -.95), (2.0, 1.4, .95))
    hole = rpoly([(.60, -.50), (.60, .50), (-1.45, .50), (-1.45, -.50)], (.08, .08, .15, .15), 5)
    cut = Prof(hole)
    go = rpoly([(.47, -.20), (.47, .20), (1.03, .22), (1.08, 0), (1.03, -.22)], (.04, .04, .09, .5, .09), 6)
    gr = Prof(go)
    m, off = carve(B.net((.070, .056, .056)), B, (), 0, 1, .42, (lambda p: np.where(p[:, 0] > 1.55, gr(p[:, 1], p[:, 2]), 1), lambda p: np.where(p[:, 1] > .90, cut(p[:, 0], p[:, 2]), 1)))
    A(m, "PAINT")
    A(off[0], "wh_dark")
    under(R, half, .43)
    tub(R, B, hole, .44, wall="wh_leather_dk", rim=None)
    F = [(1.98, .60, .71, .095), (1.85, .80, .71, .135), (1.50, .895, .715, .160), (1.12, .80, .72, .150), (.80, .60, .73, .115), (.55, .46, .74, .085)]
    H = [(-.62, .46, .74, .085), (-.88, .66, .73, .120), (-1.27, .885, .72, .160), (-1.62, .80, .715, .140), (-1.90, .58, .71, .090)]
    Wg = Solid(lambda x, y, z: np.minimum(worm(x, y, np.abs(z), F, .10), worm(x, y, np.abs(z), H, .10)), (-2.2, .2, -1.05), (2.25, 1.2, 1.05))
    w, _ = carve(Wg.net((.060, .054, .054)), Wg, ax, r, .475, .43)
    A(w, "PAINT2")
    arch(R, Wg, ax, r, .475, .50, .44, "PAINT2", .014, .003)
    rolling(R, ax, r, .15, zw, "wire", "wh_cream")
    for s in (-1, 1):
        A(box(1.20, .04, .27, .014), "wh_plastic", (-.03, .405, s * .735))
        A(tube([(-.63, .428, s * .872), (.57, .428, s * .872)], .014, 6), "wh_chrome")
        A(box(3.2, .10, .05, .01), "wh_dark", (.05, .36, s * .42))
    A(tube(loop(B.front(fine(go, .08), 1, .002, None)), .030, 8, caps=False), "wh_chrome")
    for k in range(-5, 6):
        y = np.linspace(.48, 1.04, 6)
        A(tube(B.front(np.c_[y, np.full(6, k * .036)], 1, .006, None), .008, 4, caps=False), "wh_chrome")
    A(lathe([(.035, 0), (.036, .03), (.022, .045), (.030, .06), (.001, .10)], 14), "wh_chrome", (1.62, 1.12, 0))
    A(tube([(1.80, .86, -.66), (1.80, .84, -.3), (1.80, .84, .3), (1.80, .86, .66)], .016, 7), "wh_chrome")
    for s in (-1, 1):
        headlamp(R, (1.89, .945, s * .345), .125, -s * 3, 0, shell="wh_chrome")
        A(tube([(1.80, .84, s * .345), (1.82, .88, s * .345)], .022, 7), "wh_chrome")
        A(xlathe([(.022, .05), (.030, .02), (.034, -.02), (.018, -.07), (.001, -.08)], 12), "wh_chrome", (1.55, 1.085, s * .715))
        A(sphere(.022, 9, 6), "wh_amber", (1.595, 1.085, s * .715))
        tail_lamp(R, (-1.95, .74, s * .70), .042)
    bumper(R, .90, 2.17, 1.98, .50, .85, r=.3, guards=())
    bumper(R, .90, 2.17, 1.98, .60, .62, r=.3, guards=())
    bumper(R, .90, -2.10, -1.95, .52, .85, r=.3, guards=())
    for z in (-.36, .36):
        A(tube([(1.60, .42, z), (2.15, .52, z)], .025, 6), "wh_iron")
        A(tube([(-1.60, .42, z), (-2.08, .52, z)], .025, 6), "wh_iron")
        A(box(.05, .20, .06, .015, False), "wh_chrome", (2.19, .55, z))
    plate(R, (2.20, .42, 0), 90, .32, .11)
    K = cabin(R, [(.70, 1.0), (.71, 1.20), (.66, 1.52), (.60, 1.70), (.42, 1.79), (-.35, 1.835), (-1.05, 1.80), (-1.42, 1.70), (-1.58, 1.46), (-1.63, 1.15), (-1.56, 1.0), (-.5, .98)], (.64, .585), 1.11, 1.83,
              [([(.56, 1.19), (.52, 1.63), (.02, 1.655), (.02, 1.19)], .05), ([(-.08, 1.19), (-.08, 1.655), (-.66, 1.64), (-.70, 1.19)], .05), ([(-.80, 1.19), (-.78, 1.63), (-1.16, 1.60), (-1.24, 1.19)], (.05, .05, .10, .08))],
              ([(1.22, -.49), (1.22, .49), (1.62, .465), (1.62, -.465)], .06), ([(1.30, -.30), (1.30, .30), (1.56, .28), (1.56, -.28)], .08), r=.11, bow=.02, pw=1.0, tw=.011, crown=.12)
    vz = np.array([[(.53 + a, 1.752 - a * .36, z) for z in np.linspace(-.50, .50, 5)] for a in (0, .15, .29)])       # sun peak over the windscreen
    A(sheet(vz).outward((.6, 0, 0)), "PAINT2")
    A(sheet(vz - [0, .010, 0]).outward((.6, 9, 0)), "wh_dark")
    A(tube([(.60, 1.722, -.50), (.82, 1.642, -.50), (.82, 1.642, .50), (.60, 1.722, .50)], .012, 6), "PAINT2")
    plate(R, (-2.12, .66, -.50), -90, .30, .11)
    insides(R, (-.20, .86), (-.29, .29), -.98, (.24, 1.22, -.29), 32, mat="wh_leather", dash=(.58, 1.08, .48), rh=.50)
    for s in (-1, 1):
        R.line([np.vstack([K.side([(x, 1.68), (x, 1.13)], s), B.side([(x, 1.08), (x, .50)], s)]) for x in (.62, -.03, -.75)] + [B.side([(-.75, .485), (.62, .485)], s), B.side([(.72, .50), (.72, 1.08)], s), B.side([(.72, 1.02), (1.62, .99)], s)], .012)
        for k in range(8):
            R.line([B.side([(.86 + k * .075, .66), (.875 + k * .075, .92)], s)], .015)
        e = B.side([(-1.50, 1.055), (.70, 1.075)], s, .006)
        A(tube(e, .011, 6), "PAINT2")
        for x in (.06, -.66):
            handle(R, B, (x + .06, .97), s, .10)
        R.part("spare_l" if s < 0 else "spare_r", (.90, .80, s * .765))   # spare wheels let into the front wings
        road_wheel(R, "spare_l" if s < 0 else "spare_r", .345, .13, s, "wire", "wh_cream", False)
    A(tube(K.top([(.35, -.50), (-1.2, -.50)], .0), .010, 5), "PAINT2")
    A(tube(K.top([(.35, .50), (-1.2, .50)], .0), .010, 5), "PAINT2")
    A(box(.36, .42, .92, .05), "wh_leather_dk", (-1.92, .70, 0))   # trunk on the rack
    for z in (-.28, .28):
        A(box(.375, .43, .05, .012), "wh_leather", (-1.92, .698, z))
        A(box(.02, .06, .07, .008), "wh_brass", (-2.105, .92, z))
    A(box(.42, .03, .96, .01), "wh_iron", (-1.90, .66, 0))
    R.line([[(-2.103, 1.0, -.44), (-2.103, 1.0, .44)]], .012)
    return R


def _coupe50():
    R = Rec()
    R.lite = True
    A = R.add
    r, ax, g = .36, (1.46, -1.46), .23
    half = [(2.37, 0), (2.36, .45), (2.27, .74), (1.95, .885), (1.35, .925), (.40, .925), (-.60, .925), (-1.50, .92), (-2.05, .87), (-2.36, .70), (-2.44, .40), (-2.45, 0)]
    base = hull([(2.22, .30), (2.36, .46), (2.37, .66), (2.26, .82), (1.85, .915), (1.30, .965), (.80, .995), (.20, .985), (-.60, .985), (-1.30, .975), (-1.95, .93), (-2.30, .86), (-2.45, .68), (-2.44, .48), (-2.30, .30), (-1.5, .24), (0, .23), (1.5, .24)], half, .15, .07, .50, .08, (.60, .38, .05))

    def f(x, y, z):
        a, d = np.abs(z), base(x, y, z)
        d = smin(d, worm(x, y, a, [(2.14, .73, .72, .150), (1.75, .775, .755, .175), (1.2, .795, .77, .160), (.4, .79, .775, .125), (-.1, .77, .76, .09)], .10), .07)
        d = smin(d, worm(x, y, a, [(-.55, .78, .77, .10), (-1.20, .845, .775, .135), (-1.80, .895, .765, .130), (-2.32, .905, .735, .105)], .08), .06)
        for q in ax:
            d = smin(d, flare(x, y, a, base.plan, (q, r), r * 1.20, .024), .06)
        return d
    B = Solid(f, (-2.7, .1, -1.12), (2.6, 1.2, 1.12))
    Ra = r * 1.15
    hole = rpoly([(.72, -.62), (.72, .62), (-1.30, .62), (-1.30, -.62)], (.10, .10, .2, .2), 5)
    cut = Prof(hole)
    go = rpoly([(.40, -.52), (.40, .52), (.60, .58), (.70, .40), (.70, -.40), (.60, -.58)], (.07, .07, .10, .12, .12, .10), 6)
    gr = Prof(go)
    sweepc = crv([(-.10, .78), (-.55, .72), (-.95, .56), (-1.02, .40), (-.98, .29)], 8)   # the pale side flash lies behind this line
    flash = Prof(np.vstack([sweepc, [(-2.60, .24), (-2.60, .80), (-1.4, .795)]]))
    m, off = carve(B.net((.068, .054, .056)), B, ax, r, Ra, g + .022, (
        lambda p: np.where(p[:, 0] > 1.9, gr(p[:, 1], p[:, 2]), 1),
        lambda p: np.where(p[:, 0] > 1.9, np.hypot(p[:, 1] - .735, np.abs(p[:, 2]) - .72) - .118, 1),
        lambda p: np.where(p[:, 1] > .80, cut(p[:, 0], p[:, 2]), 1),
        lambda p: np.where(np.abs(p[:, 2]) > .60, flash(p[:, 0], p[:, 1]), 1)))
    A(m, "PAINT")
    A(off[3], "PAINT2")
    A(facing(sheet(np.array([[(2.20 - .12 * z * z, y, z) for z in np.linspace(-.62, .62, 7)] for y in (.36, .74)])), (5, .5, 0)), "wh_dark")
    under(R, half, g + .035)
    arch(R, B, ax, r, Ra, .52, g + .03, "PAINT", .012)
    rolling(R, ax, r, .20, .80, "disc")
    tub(R, B, hole, .30, wall="wh_leather_dk", rim=None)
    # grille teeth, bezel, lamps
    A(tube(loop(B.front(fine(go, .08), 1, .003, None)), .022, 7, caps=False), "wh_chrome")
    for k in range(-5, 6):
        z = k * .096
        A(tube(crv([(2.27 - .10 * z * z, .425, z), (2.345 - .10 * z * z, .50, z), (2.345 - .10 * z * z, .60, z), (2.27 - .10 * z * z, .675, z)], 3), [.014, .018, .024, .026, .027, .027, .026, .024, .018, .014], 7), "wh_chrome")
    A(tube(np.c_[2.30 - .10 * np.linspace(-.55, .55, 9) ** 2, np.full(9, .55), np.linspace(-.55, .55, 9)], .018, 6), "wh_chrome")
    lamp_bed(R, B, .735, .72, .118, 2.10)
    for s in (-1, 1):
        headlamp(R, (2.240, .735, s * .72), .116, -s * 5, 3, barrel=.15)
        p = B.front([(.50, s * .73), (.5001, s * .73)], 1, -.012)[0]
        A(xlathe([(.044, 0), (.050, .014), (.040, .022)], 16), "wh_chrome", tuple(p), (0, -s * 14, 0))
        A(xlathe([(.040, .014), (.028, .034), (.001, .042)], 14), "wh_amber", tuple(p), (0, -s * 14, 0))
        # tail: round lamps in the fins
        A(xlathe([(.110, -.10), (.113, .01), (.104, .035), (.084, .038), (.080, .018)], 22), "wh_chrome", (-2.425, .900, s * .735), (0, 180, 0))
        A(xlathe([(.082, .018), (.070, .055), (.040, .090), (.001, .105)], 18), "wh_tail", (-2.425, .900, s * .735), (0, 180, 0))
        A(xlathe([(.055, -.02), (.058, .012), (.048, .018), (.046, .006)], 16), "wh_chrome", tuple(B.front([(.60, s * .70), (.6001, s * .70)], -1, -.004)[0]), (0, 180 + s * 10, 0))
        A(xlathe([(.047, .006), (.030, .022), (.001, .028)], 14), "wh_lens", tuple(B.front([(.60, s * .70), (.6001, s * .70)], -1, -.004)[0]), (0, 180 + s * 10, 0))
        e = B.side(dense(np.vstack([[(1.86, .70), (1.0, .765)], sweepc]), .06), s, .006)
        A(tube(e, np.r_[.004, np.full(len(e) - 2, .0145), .008], 6), "wh_chrome")
        e = B.side([(-.10, .782), (-1.4, .797), (-2.28, .805)], s, .006)
        A(tube(e, np.r_[.010, np.full(len(e) - 2, .0115), .004], 6), "wh_chrome")
        A(tube(B.side([(-1.0, .285), (1.0, .285)], s, .004), .019, 6), "wh_chrome")
        R.line([B.side([(.66, .97), (.70, .75), (.68, .45), (.62, .355)], s), B.side([(-.52, .97), (-.56, .75), (-.55, .45), (-.50, .355)], s), B.side([(-.50, .345), (.62, .345)], s)], .013)
        handle(R, B, (-.36, .885), s, .17)
        door_mirror(R, B.side([(.56, .94), (.5601, .94)], s, 0)[0] - [0, 0, s * .06], s, k=.95)
        for k in range(3):                                         # three little air vents, a sign of the time
            A(xlathe([(.030, 0), (.034, .010), (.024, .014), (.020, .004), (.001, .004)], 14), "wh_chrome", tuple(B.side([(1.02 - k * .095, .68), (1.0201 - k * .095, .68)], s, 0)[0]), (0, -90 * s, 0))
    R.line([B.top(crv([(.98, -.60), (1.04, 0), (.98, .60), (1.6, .56), (2.12, .44), (2.20, 0), (2.12, -.44), (1.6, -.56), (.98, -.60)], 5)), B.top(crv([(-2.30, -.50), (-1.75, -.58), (-1.62, 0), (-1.75, .58), (-2.30, .50)], 6)), B.front([(.79, -.5), (.785, 0), (.79, .5)], -1)], .013)
    A(tube(B.top([(1.12, 0), (2.16, 0)], .004), .012, 6), "wh_chrome")
    A(tube(crv([(1.92, .925, 0), (2.06, .955, 0), (2.20, .965, 0)], 4), [.006, .010, .014, .018, .020, .020, .018, .012, .005], 8), "wh_chrome")
    bumper(R, .94, 2.46, 2.02, .37, 1.15, guards=(.40,))
    bumper(R, .94, -2.54, -2.10, .39, 1.15, guards=(.40,))
    plate(R, (2.525, .37, 0), 90)
    plate(R, (-2.47, .60, 0), -90, .36, .14)
    K = cabin(R, [(1.02, .88), (1.02, 1.00), (.74, 1.22), (.46, 1.40), (.16, 1.475), (-.30, 1.485), (-.72, 1.42), (-1.06, 1.24), (-1.36, 1.02), (-1.32, .90), (-.3, .88)], (.775, .600), .985, 1.485,
              [([(.72, 1.045), (.36, 1.345), (.02, 1.385), (-.22, 1.385), (-.26, 1.045)], (.05, .10, .3, .05, .05)), ([(-.33, 1.045), (-.30, 1.383), (-.62, 1.34), (-.90, 1.16), (-.98, 1.045)], (.05, .06, .15, .14, .05))],
              ([(1.05, -.68), (1.05, .68), (1.385, .53), (1.385, -.53)], (.07, .07, .12, .12)), ([(1.08, -.58), (1.08, .58), (1.36, .48), (1.36, -.48)], (.09,) * 4), r=.15, paint="PAINT2", tw=.015)
    insides(R, (-.10, .62), (-.35, .35), -.92, (.36, 1.02, -.35), 30, dash=(.74, .90, .62))
    return R


def _patch(R, B, m, out, sg=1, mat="wh_lens", back=.018, rim="wh_plastic", rw=.014, eyes=(), zmin=.25):
    """lamp set into the skin: the piece of the body inside the outline (y, z) becomes glass over a bright bowl, with round eyes in it. Returns the body without it"""
    q = Prof(out)
    g = lambda p: np.where(p[:, 0] * sg > .9, q(p[:, 1], np.abs(p[:, 2])), 1)
    m, o = clip(m, g, B)
    if o is not None:
        R.add(shift(o, -back * 2.0), mat)
        R.add(shift(o, -.004), "wh_glass", shadow=False)
    for s in (-1, 1):
        R.add(tube(loop(B.front(fine(out, .06) * [1, s], sg, .0, None)), rw, 6, caps=False), rim)
        for y, z, k in eyes:
            p = B.front([(y, s * z), (y + .0001, s * z)], sg, -back * 1.6)
            if len(p):
                R.add(xlathe([(k, -.02), (k, .012), (k * .84, .016), (k * .80, .0), (k * .45, -.006), (.001, -.008)], 16), "wh_chrome", tuple(p[0]), (0, (0 if sg > 0 else 180) - s * sg * 14, 0))
                R.add(sphere(k * .42, 10, 7), "wh_ivory" if sg > 0 else mat, tuple(p[0]))
    return m


def _modern(C):
    """the small cars and the pickup of our time"""
    R = Rec()
    R.lite = True
    A = R.add
    r, ax, g, L = C["r"], C["ax"], C["g"], C["half"][0][0]
    T_ = C["half"][-1][0]
    W2 = max(z for _, z in C["half"])
    base = hull(C["side"], C["half"], C.get("top", .13), .07, C.get("knee", .5), .09, C.get("barrel", (.62, .42, .06)))

    def f(x, y, z):
        a, d = np.abs(z), base(x, y, z)
        for w in C.get("worms", ()):
            d = smin(d, worm(x, y, a, w, .10), .08)
        for q in ax:
            d = smin(d, flare(x, y, a, base.plan, (q, r), r * 1.24, .034, g + .16), .07)
        return d
    B = Solid(f, (T_ - .25, g - .12, -W2 - .2), (L + .25, C["belt"] + .35, W2 + .2))
    Ra = r * 1.17
    m = B.net(C.get("h", (.052, .046, .046)))
    cuts = [lambda p: np.where((np.abs(p[:, 2]) > W2 * .55) | (np.abs(p[:, 0]) > 1.2), p[:, 1] - C["clad"] - .0 * p[:, 0], 1)]
    holes = [C["hole"]] + ([C["bed"]] if "bed" in C else [])
    for q in holes:
        cuts.append((lambda k: lambda p: np.where(p[:, 1] > C["belt"] - .22, k(p[:, 0], p[:, 2]), 1))(Prof(q)))
    go = C["grille"]
    cuts.append((lambda k: lambda p: np.where(p[:, 0] > .9, k(p[:, 1], p[:, 2]), 1))(Prof(go)))
    m, off = carve(m, B, ax, r, Ra, g + .022, cuts)
    A(off[0], "wh_plastic")
    A(shift(off[-1], -.03), "wh_dark")
    A(tube(loop(B.front(fine(go, .08), 1, .0, None)), .015, 6, caps=False), C.get("bezel", "wh_plastic"))
    y0, y1 = go[:, 0].min(), go[:, 0].max()
    q = Prof(go)
    for y in np.linspace(y0, y1, C.get("bars", 5))[1:-1]:          # slats of the mouth
        z = np.linspace(-1, 1, 25) * np.abs(go[:, 1]).max()
        z = z[q(np.full(25, y), z) < .0]
        A(tube(B.front(np.c_[np.full(len(z), y), z], 1, -.012, None), .012, 5), C.get("slat", "wh_plastic"))
    m = _patch(R, B, m, C["lamp"], 1, eyes=C["eyes"])
    m = _patch(R, B, m, C["tail"], -1, "wh_tail", eyes=C.get("teyes", ()))
    A(m, "PAINT")
    under(R, C["half"], g + .035)
    for x in ax:                                                  # dark guards round the wheel openings
        for s in (-1, 1):
            e = well(R, B, x, r, Ra, W2 - .36, s)
            A(tube(e[e[:, 1] > g + .03] + [0, 0, s * .006], C.get("guard", .022), 7), "wh_plastic")
    rolling(R, ax, r, C["tyre"], W2 - .10, "alloy")
    tub(R, B, C["hole"], g + .08, wall="wh_plastic", rim=None)
    cb = C["cab"]
    K = cabin(R, cb["side"], cb["half"], C["belt"], cb["roof"], cb["win"], cb["front"], cb["back"], r=cb.get("r", .12), xc=cb.get("xc", -.4), trim="wh_plastic", tw=.013, lining="wh_silver", crown=.10, bow=.045, pw=1.3)
    insides(R, C["hip"], (-C["sz"], C["sz"]), C.get("rearx"), C["wheel"], 26, mat=C.get("seatm", "wh_steel"), dash=C["dash"], rim="wh_plastic", rh=W2 - .33)
    # joints
    for s in (-1, 1):
        D = []
        for x, lean in C["doors"]:
            D.append(B.side(crv([(x + lean, C["belt"] - .025), (x + lean * .3, (C["belt"] + C["clad"]) / 2), (x, C["clad"] + .02)], 5), s))
        D.append(B.side([(C["doors"][-1][0], C["clad"] + .012), (C["doors"][0][0], C["clad"] + .012)], s))
        D.append(B.side(crv(C["crease"], 6), s))
        E = []
        for q in D:                                               # no joint crosses the opening of a wheel
            on = np.min([np.hypot(q[:, 0] - x, q[:, 1] - r) for x in ax], 0) > Ra + .025
            for k in np.split(np.arange(len(q)), np.nonzero(np.diff(on.astype(int)))[0] + 1):
                if on[k[0]] and len(k) > 1:
                    E.append(q[k])
        R.line(E, .012)
        for x, lean in C["doors"][1:]:
            handle(R, B, (x + .16, C["belt"] - .13), s, .15, C.get("hand", "PAINT"))
        q = B.side([(C["doors"][0][0] + C["doors"][0][1] - .10, C["belt"] - .035), (C["doors"][0][0] + C["doors"][0][1] - .1001, C["belt"] - .035)], s, 0)[0]
        A(tube([q - [0, 0, s * .03], q + [.0, .05, s * .06]], [.030, .024], 8), "wh_plastic")
        A(sphere(1, 14, 9), "PAINT", tuple(q + [.01, .10, s * .13]), (0, 0, 0), (.062, .070, .115))
        A(sphere(1, 12, 8), "wh_silver", tuple(q + [-.022, .10, s * .13]), (0, 0, 0), (.040, .056, .096))
    R.line([B.top(crv(C["bonnet"], 6))], .013)
    for q in C.get("extra", ()):
        R.line([q(B, K)], .012)
    if C["plate"][0]:
        plate(R, tuple(B.front([(C["plate"][0], 0), (C["plate"][0] + .0001, 0)], 1, .012)[0]), 90, .36, .11)
    p = B.front([(C["plate"][1], 0), (C["plate"][1] + .0001, 0)], -1, .012)[0]
    plate(R, tuple(p), -90, .36, .11)
    p = B.front([(C["badge"], 0), (C["badge"] + .0001, 0)], 1, .0)[0]
    A(xlathe([(.052, 0), (.050, .012), (.036, .016), (.034, .008), (.001, .010)], 18), "wh_chrome", tuple(p), (0, 0, 14))
    z = np.array(cb["front"][0])
    for a, b in ((-.52, .02), (.06, .56)):                         # wipers
        e = K.front(np.c_[np.linspace(z[:, 0].min() + .035, z[:, 0].min() + .085, 6), np.linspace(a, b, 6) * np.abs(z[:, 1]).max()], 1, .016, None)
        A(tube(e, .009, 5), "wh_plastic")
    return R, B, K


def _hatch():
    R, B, K = _modern(dict(r=.325, ax=(1.17, -1.17), g=.18, tyre=.20, belt=.965, clad=.315, sz=.33, h=(.058, .050, .050),
        half=[(1.84, 0), (1.81, .40), (1.70, .67), (1.42, .80), (.90, .830), (0, .835), (-.95, .84), (-1.45, .80), (-1.76, .62), (-1.86, .32), (-1.87, 0)],
        side=[(1.70, .24), (1.83, .38), (1.84, .56), (1.70, .72), (1.40, .83), (1.05, .925), (.70, .985), (.20, .975), (-.60, .985), (-1.35, 1.01), (-1.74, 1.00), (-1.87, .82), (-1.88, .50), (-1.78, .28), (-1.2, .19), (0, .18), (1.2, .19)],
        worms=([(1.45, .60, .60, .20), (1.10, .66, .62, .215), (.60, .66, .62, .20)], [(-.60, .68, .62, .20), (-1.15, .74, .615, .235), (-1.55, .74, .57, .20)]),
        hole=rpoly([(.72, -.56), (.72, .56), (-1.55, .56), (-1.55, -.56)], .12, 5),
        grille=rpoly([(.33, -.40), (.33, .40), (.45, .46), (.505, .30), (.505, -.30), (.45, -.46)], (.05, .05, .06, .05, .05, .06), 5), bars=5,
        lamp=rpoly([(.60, .41), (.585, .60), (.68, .735), (.765, .70), (.735, .50)], (.05, .05, .05, .05, .06), 6), eyes=((.665, .525, .052), (.690, .635, .040)),
        tail=rpoly([(.62, .56), (.62, .735), (.86, .735), (.88, .60)], .05, 5), teyes=((.690, .65, .038), (.805, .66, .038)),
        cab=dict(side=[(1.02, .86), (1.02, .97), (.74, 1.17), (.38, 1.40), (.02, 1.515), (-.50, 1.545), (-1.05, 1.52), (-1.46, 1.42), (-1.66, 1.20), (-1.80, .98), (-1.70, .86), (-.4, .85)], half=(.765, .605), roof=1.545,
                 win=[([(.70, 1.03), (.28, 1.355), (-.02, 1.425), (-.24, 1.435), (-.27, 1.02)], (.05, .12, .3, .05, .05)), ([(-.36, 1.02), (-.33, 1.435), (-.80, 1.42), (-1.10, 1.34), (-1.28, 1.03)], (.05, .05, .2, .12, .06))],
                 front=([(1.045, -.655), (1.045, .655), (1.425, .515), (1.425, -.515)], (.07, .07, .11, .11)), back=([(1.09, -.56), (1.09, .56), (1.40, .47), (1.40, -.47)], .09)),
        hip=(-.16, .56), wheel=(.27, .97, -.33), rearx=-.98, dash=(.66, .90, .62), doors=((.78, -.05), (-.31, .0), (-1.10, -.12)),
        crease=[(1.0, .70), (.2, .735), (-.6, .745), (-1.2, .78)], bonnet=[(.95, .64), (1.15, .62), (1.40, .56), (1.62, .36), (1.68, 0), (1.62, -.36), (1.40, -.56), (1.15, -.62), (.95, -.64)],
        plate=(.545, .56), badge=.665, extra=(lambda B, K: B.front(crv([(.95, -.55), (.60, -.60), (.44, -.52), (.42, 0), (.44, .52), (.60, .60), (.95, .55)], 6), -1),)))
    A = R.add
    A(tube(crv([(-1.40, 1.495, 0), (-1.50, 1.56, 0), (-1.62, 1.60, 0)], 4), .008, 5), "wh_plastic")
    A(sheet(np.array([[(-1.36 - a, 1.485 - a * .12, z) for z in np.linspace(-.50, .50, 7)] for a in (0, .10, .20)])).outward((-1.4, 0, 0)), "PAINT")   # small roof lip
    A(tube([(-1.56, 1.461, -.50), (-1.56, 1.461, .50)], .014, 6), "PAINT")
    A(tube(K.front([(1.055, .02), (1.12, .22)], -1, .02), .009, 5), "wh_plastic")
    return R


def _wagon():
    R, B, K = _modern(dict(r=.345, ax=(1.42, -1.36), g=.20, tyre=.21, belt=1.00, clad=.335, sz=.36, h=(.070, .057, .057), guard=.026,
        half=[(2.24, 0), (2.21, .46), (2.09, .75), (1.76, .870), (1.10, .900), (0, .905), (-1.20, .905), (-1.80, .865), (-2.14, .68), (-2.24, .36), (-2.25, 0)],
        side=[(2.10, .27), (2.23, .42), (2.25, .64), (2.14, .80), (1.75, .90), (1.25, .965), (.82, 1.015), (.20, 1.005), (-.80, 1.015), (-1.70, 1.03), (-2.12, 1.02), (-2.25, .84), (-2.26, .54), (-2.16, .31), (-1.4, .21), (0, .20), (1.4, .21)],
        worms=([(1.80, .66, .66, .20), (1.40, .70, .68, .225), (.80, .69, .68, .20)], [(-.75, .70, .68, .20), (-1.36, .76, .68, .235), (-1.90, .76, .64, .20)]),
        hole=rpoly([(.84, -.62), (.84, .62), (-1.98, .60), (-1.98, -.60)], .12, 5),
        grille=rpoly([(.50, -.34), (.50, .34), (.70, .42), (.76, .30), (.76, -.30), (.70, -.42)], (.05, .05, .05, .05, .05, .05), 5), bars=6, bezel="wh_chrome", slat="wh_silver",
        lamp=rpoly([(.66, .46), (.645, .66), (.73, .815), (.825, .78), (.80, .50)], (.04, .05, .05, .05, .05), 6), eyes=((.735, .555, .056), (.745, .675, .048)),
        tail=rpoly([(.62, .62), (.62, .80), (.90, .80), (.91, .68)], .04, 5), teyes=((.695, .715, .040), (.825, .735, .040)),
        cab=dict(side=[(1.14, .88), (1.14, 1.01), (.86, 1.20), (.50, 1.42), (.14, 1.535), (-.50, 1.575), (-1.20, 1.57), (-1.75, 1.52), (-2.00, 1.38), (-2.12, 1.15), (-2.17, .98), (-2.0, .88), (-.4, .86)], half=(.825, .660), roof=1.575, xc=-.6,
                 win=[([(.80, 1.07), (.38, 1.375), (.08, 1.45), (-.14, 1.46), (-.17, 1.055)], (.05, .12, .3, .05, .05)), ([(-.26, 1.055), (-.23, 1.46), (-.95, 1.465), (-1.05, 1.055)], (.05,) * 4), ([(-1.14, 1.055), (-1.04, 1.465), (-1.60, 1.44), (-1.82, 1.29), (-1.90, 1.07)], (.05, .05, .12, .10, .06))],
                 front=([(1.085, -.71), (1.085, .71), (1.445, .565), (1.445, -.565)], (.07, .07, .11, .11)), back=([(1.14, -.62), (1.14, .62), (1.43, .53), (1.43, -.53)], .08)),
        hip=(-.10, .60), wheel=(.35, 1.00, -.36), rearx=-1.00, dash=(.78, .94, .68), doors=((.90, -.05), (-.21, .0), (-1.14, .04)),
        crease=[(1.75, .80), (.8, .80), (-.6, .80), (-1.7, .83)], bonnet=[(1.06, .69), (1.35, .67), (1.65, .62), (1.98, .44), (2.06, 0), (1.98, -.44), (1.65, -.62), (1.35, -.67), (1.06, -.69)],
        plate=(.45, .72), badge=.80, extra=(lambda B, K: B.front(crv([(.98, -.60), (.60, -.66), (.47, -.58), (.45, 0), (.47, .58), (.60, .66), (.98, .60)], 6), -1),)))
    A = R.add
    for s in (-1, 1):                                              # roof rails that follow the roof
        z = s * .555
        e = K.top([(-.02, z), (-.10, z), (-.35, z), (-.8, z), (-1.25, z), (-1.50, z), (-1.58, z)], 0, None)
        e[:, 1] += [-.01, .035, .055, .055, .055, .035, -.01]
        A(tube(crv(e, 6), .017, 7), "wh_silver")
    return R


def _pickup(load=True):
    bed = rpoly([(-.80, -.775), (-.80, .775), (-2.47, .765), (-2.47, -.765)], .06, 5)
    R, B, K = _modern(dict(r=.405, ax=(1.70, -1.62), g=.33, tyre=.26, belt=1.17, clad=.50, sz=.40, h=(.072, .060, .060), guard=.030, top=.10, knee=.7, barrel=(.80, .45, .045),
        half=[(2.60, 0), (2.57, .50), (2.44, .80), (2.10, .905), (1.40, .935), (0, .94), (-1.40, .94), (-2.30, .925), (-2.55, .86), (-2.60, .60), (-2.61, 0)],
        side=[(2.46, .42), (2.60, .58), (2.62, .90), (2.52, 1.07), (2.10, 1.145), (1.50, 1.175), (1.05, 1.20), (.30, 1.18), (-.60, 1.18), (-1.60, 1.185), (-2.50, 1.19), (-2.61, 1.12), (-2.62, .80), (-2.58, .52), (-2.40, .38), (-1.6, .34), (0, .33), (1.6, .34)],
        worms=([(2.10, .82, .70, .20), (1.70, .86, .71, .235), (1.10, .86, .71, .21)],),
        hole=rpoly([(1.02, -.66), (1.02, .66), (-.56, .66), (-.56, -.66)], .10, 5), bed=bed,
        grille=rpoly([(.66, -.50), (.66, .50), (.92, .54), (1.00, .46), (1.00, -.46), (.92, -.54)], .05, 5), bars=5, bezel="wh_chrome", slat="wh_silver",
        lamp=rpoly([(.74, .60), (.74, .80), (.99, .80), (1.01, .60)], .045, 5), eyes=((.82, .69, .055), (.935, .69, .040)),
        tail=rpoly([(.72, .74), (.72, .90), (1.08, .90), (1.08, .76)], .03, 5), teyes=((.80, .82, .036), (.99, .82, .036)),
        cab=dict(side=[(1.26, 1.05), (1.26, 1.18), (1.02, 1.37), (.70, 1.60), (.40, 1.73), (0, 1.775), (-.36, 1.77), (-.58, 1.70), (-.66, 1.50), (-.70, 1.20), (-.66, 1.05), (.3, 1.04)], half=(.845, .690), roof=1.775, r=.11, xc=.25,
                 win=[([(.94, 1.25), (.60, 1.545), (.32, 1.635), (.12, 1.65), (.10, 1.235)], (.05, .10, .3, .05, .05)), ([(.02, 1.235), (.04, 1.655), (-.40, 1.65), (-.50, 1.55), (-.52, 1.235)], (.05, .05, .09, .09, .05))],
                 front=([(1.265, -.73), (1.265, .73), (1.635, .60), (1.635, -.60)], (.07, .07, .11, .11)), back=([(1.27, -.56), (1.27, .56), (1.60, .52), (1.60, -.52)], .07)),
        hip=(.10, .80), wheel=(.55, 1.19, -.40), rearx=None, dash=(.95, 1.12, .70), doors=((1.02, -.03), (.06, .0), (-.55, .0)),
        crease=[(2.2, .98), (1.0, 1.0), (-.6, 1.0), (-2.4, 1.0)], bonnet=[(1.20, .77), (1.6, .765), (2.0, .74), (2.33, .62), (2.43, 0), (2.33, -.62), (2.0, -.74), (1.6, -.765), (1.20, -.77)],
        plate=(None, .70), badge=.955, extra=(lambda B, K: B.side([(-.72, 1.16), (-.72, .52)], 1), lambda B, K: B.side([(-.72, 1.16), (-.72, .52)], -1), lambda B, K: B.front([(1.12, -.70), (.62, -.70), (.62, .70), (1.12, .70)], -1))))
    A = R.add
    tub(R, B, bed, .72, wall="wh_plastic", rim="wh_plastic", rr=.026, carpet="wh_plastic", tuck=.94)
    for k in range(-6, 7):
        A(box(1.58, .018, .045, .006), "wh_dark", (-1.635, .722, k * .105))
    for x in (-1.62,):
        for s in (-1, 1):
            A(box(.90, .22, .20, .05), "wh_plastic", (x, .715, s * .62))
    A(tube([(-2.635, .99, -.15), (-2.665, .99, -.13), (-2.665, .99, .13), (-2.635, .99, .15)], .014, 6), "wh_chrome")
    for z in (-.6, -.2, .2, .6):
        A(box(.05, .10, .28, .03, False), "wh_steel" if abs(z) < .3 else "wh_plastic", (-2.62, .50, z * 1.0))
    # ---- headboard, then a work crew's tools: ladder, shovels, rake, broom, cones, leaf bags, water can, tool chest
    for z in (-.70, -.23, .23, .70):
        A(tube([(-.86, .74, z), (-.86, 1.70, z)], .019, 7), "wh_iron")
    for y in (1.35, 1.68):
        A(tube([(-.86, y, -.72), (-.86, y, .72)], .019, 7), "wh_iron")
    if load:
        lz = (.40, .66)
        for z in lz:
            A(box(2.35, .075, .032, .008, False), "wh_orange", (-1.55, 1.50, z), (0, 0, 14))
        for k in range(8):
            x = -2.58 + k * .29
            A(tube([(x, 1.50 + (x + 1.55) * math.tan(math.radians(14)), lz[0]), (x, 1.50 + (x + 1.55) * math.tan(math.radians(14)), lz[1])], .015, 6), "wh_silver")
        for k, (z, a) in enumerate(((-.60, 13), (-.50, 15), (-.38, 12))):   # handles lean on the headboard, heads over the tailgate
            d = np.array([-math.cos(math.radians(a)), -math.sin(math.radians(a)), 0])
            p = np.array([-.78, 1.72, z])
            q = p + d * 1.78
            A(tube([p, q], .017, 7), "wh_varnish")
            if k == 0:
                A(sheet(np.array([[q + d * t + np.array([math.sin(math.radians(a)) * -1, math.cos(math.radians(a)), 0]) * (.03 * (u * u)) + np.array([0, 0, u * w]) for u in np.linspace(-1, 1, 5)] for t, w in ((-.02, .06), (.03, .115), (.18, .115), (.27, .02))])).outward((q + np.array([0, -9, 0]))), "wh_steel")
                A(sheet(np.array([[q + d * t + np.array([0, .004, u * w]) for u in np.linspace(-1, 1, 5)] for t, w in ((-.02, .06), (.03, .115), (.18, .115), (.27, .02))])).outward((q + np.array([0, -9, 0]))), "wh_steel")
            elif k == 1:
                A(tube([q + [0, 0, -.20], q + [0, 0, .20]], .012, 6), "wh_teal")
                for j in range(9):
                    A(tube([q + [0, 0, -.19 + j * .0475], q + d * .05 + [0, -.075, -.19 + j * .0475]], .0065, 4), "wh_teal")
            else:
                A(box(.06, .06, .34, .012, False), "wh_varnish", tuple(q))
                A(box(.09, .11, .33, .03, False), "wh_straw", tuple(q + d * .07 + [0, -.03, 0]), (0, 0, 0))
        for k in range(3):                                             # stacked cones
            A(lathe([(.15, 0), (.15, .02), (.105, .022), (.075, .16), (.045, .33), (.018, .42), (.001, .425)], 16), "wh_orange", (-1.20, .742 + k * .075, .16))
        A(lathe([(.079, .15), (.052, .29)], 16), "wh_ivory", (-1.197, .895, .16), scale=(1.03, 1, 1.03))
        for x, z, h_, w in ((-1.95, .20, .44, .25), (-2.18, -.08, .38, .22), (-1.62, -.10, .42, .24)):      # paper bags full of leaves
            A(lathe([(w * .80, 0), (w * .98, .06), (w, h_ * .6), (w * .88, h_ * .9), (w * .72, h_), (w * .66, h_ * .97), (w * .60, h_ * .92)], 12, smooth=False), "wh_sack", (x, .742, z), (0, x * 90, 3))
            A(sphere(w * .72, 12, 7, .55), "wh_leaf_a", (x, .742 + h_ * .92, z))
            rg = np.random.default_rng(int(-x * 100))
            P = [((x + math.cos(t) * q, .742 + h_ * .95 + rg.uniform(.02, .10), z + math.sin(t) * q), (rg.uniform(-50, 50), rg.uniform(0, 360), rg.uniform(-40, 40)), rg.uniform(.8, 1.3)) for t, q in zip(rg.uniform(0, 6.28, 26), rg.uniform(0, w * .7, 26))]
            R.add(many(leaf(), P), "wh_leaf_b")
        A(box(.34, .27, .62, .02), "wh_silver", (-1.02, .742, -.36))    # tool chest
        A(box(.36, .05, .64, .012), "wh_silver", (-1.02, 1.005, -.36))
        A(box(.03, .05, .10, .008), "wh_iron", (-1.21, .93, -.36))
        A(lathe([(.13, 0), (.14, .02), (.14, .24), (.12, .27), (.05, .28)], 16), "wh_teal", (-2.30, .742, .50))
        A(tube(crv([(-2.30, 1.0, .50), (-2.30, 1.10, .50), (-2.22, 1.13, .50), (-2.16, 1.04, .50), (-2.16, .90, .50)], 4), .013, 6), "wh_teal")
    # lamp bar for work, on the roof
    A(box(.20, .05, .90, .02), "wh_plastic", (.05, 1.765, 0))
    for s in (-1, 1):
        A(lathe([(.075, 0), (.075, .06), (.060, .10), (.001, .115)], 14), "wh_amber", (.05, 1.812, s * .33))
    bumper(R, .93, 2.69, 2.36, .545, 1.35, r=.3, guards=())
    plate(R, (2.742, .545, 0), 90, .36, .11)
    for s in (-1, 1):
        A(box(.03, .07, .10, .012, False), "wh_plastic", (2.728, .545, s * .55))
        A(box(1.5, .05, .12, .02), "wh_plastic", (.25, .40, s * .93))
    bumper(R, .90, -2.72, -2.46, .50, 1.25, r=.2, guards=())
    return R


def leaf(L=.085):
    """one broad curled leaf"""
    v = [(0, 0, 0), (.30, .06, .30), (.30, .06, -.30), (.62, .05, .36), (.62, .05, -.36), (1.0, -.08, 0), (.35, .0, 0), (.65, -.01, 0)]
    return Mesh(np.array(v) * L, [[0, 1, 6], [0, 6, 2], [1, 3, 7], [1, 7, 6], [2, 6, 7], [2, 7, 4], [3, 5, 7], [4, 7, 5]], np.tile([0, 1., 0], (8, 1)))


# ---------------------------------------------------------------- timber, carts and small things
def _bark(n=1024, seed=5):
    """deep ridged bark: long plates that split and join, running up the picture"""
    r = np.random.default_rng(seed)

    def cloud(sy, sx):
        q = ndimage.gaussian_filter(r.standard_normal((n, n)), (sy, sx), mode="wrap")
        return q / q.std()
    w = np.abs(cloud(80, 12) + .20 * cloud(20, 6))                # 0 along the furrows, which wander and meet
    fur = np.clip((w - .15) / .42, 0, 1)
    fur = fur * fur * (3 - 2 * fur)
    crack = np.clip(cloud(7, 16) - 1.5, 0, 1)                     # short soft breaks across some plates
    grain = cloud(16, 1.6) * .050 + cloud(3, 3) * .030
    v = np.clip(.06 + .76 * fur + .13 * cloud(70, 20) * fur + grain - .55 * crack, 0, 1)[..., None]
    a, b, c = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for h in ("#33221c", "#86664b", "#c9aa84"))
    o = np.where(v < .55, a + (b - a) * (v / .55), b + (c - b) * ((v - .55) / .45))
    return np.clip(o, 0, 255).astype(np.uint8)


def _rings(n=1024, seed=6):
    """a fresh cut: pale wood with year rings, darker heart, bark at the edge, a few cracks"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / (n / 2) - 1
    a, d = np.arctan2(y + .05, x - .04), np.hypot(x - .04 * (1 - np.hypot(x, y)), y + .05 * (1 - np.hypot(x, y)))
    wob = 1 + .020 * np.sin(3 * a + .6) + .014 * np.sin(5 * a + 2) + .006 * np.sin(11 * a)
    q = d * wob
    t = np.cumsum(r.uniform(.6, 1.4, 60))
    t = t / t[-1]
    k = np.interp(q, t, np.arange(60))
    ln = np.exp(-(((k % 1) - .5) / .17) ** 2) * (.55 + .45 * np.sin(k.astype(int) * 2.4) ** 2)
    base = np.array([238, 200, 142.]) * (1 - .0 * q[..., None])
    heart = np.array([188, 120, 70.])
    m = np.clip((.60 - q) / .22, 0, 1)[..., None]
    c = base * (1 - m * .62) + heart * m * .62
    c = c * (1 - .30 * ln[..., None])
    ray = np.clip((np.sin(a * 46 + np.sin(q * 9)) - .93) / .07, 0, 1) * (q > .12) * (q < .86)
    c = c * (1 - .10 * ray[..., None])
    for _ in range(7):                                             # drying cracks from the heart
        a0, L = r.uniform(-PI, PI), r.uniform(.25, .75)
        e = np.abs(np.angle(np.exp(1j * (a - a0 - .06 * np.sin(q * 14))))) * q
        c = np.where(((e < .008 * (1 - q / L)) & (q < L))[..., None], np.array([96, 56, 34.]), c)
    s = np.clip((q - .915) / .02, 0, 1)[..., None]
    c = c * (1 - s) + np.array([74, 48, 36.]) * s
    return np.clip(c, 0, 255).astype(np.uint8)


def turn(m, p, x, y):
    """places a mesh at p with its x axis along x and its y axis near y"""
    x = np.asarray(x, float) / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z) + 1e-12
    Q = np.stack([x, np.cross(z, x), z], 1)
    return Mesh(m.v @ Q.T + p, m.i, m.n @ Q.T, m.uv)


def join(ms):
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + q for m, q in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def chain(path, L=.085, r=.012, seg=8, k=4):
    """real links along a line of points, every second one turned"""
    p = dense(np.asarray(path, float), L * .74)
    a = np.linspace(0, 2 * PI, seg + 1)
    q = np.c_[np.cos(a) * L * .5 + np.sign(np.cos(a)) * 0, np.sin(a) * L * .32, a * 0]
    link = tube(q, r, k, caps=False)
    out = []
    for j in range(len(p) - 1):
        d = p[j + 1] - p[j]
        up = np.array([0, 1, 0]) if abs(d[1]) < .9 * np.linalg.norm(d) else np.array([0, 0, 1])
        s = np.cross(d, up)
        out.append(turn(link, (p[j] + p[j + 1]) / 2, d, up * (1 if j % 2 else 0) + s / np.linalg.norm(s) * (0 if j % 2 else 1)))
    return join(out)


def log(L=3.5, R=.70, seed=3, n=168, m=15):
    """a felled trunk lying along x round y = 0: (bark, front end, back end)"""
    r = np.random.default_rng(seed)
    a = np.linspace(0, 2 * PI, n + 1)
    X = np.linspace(-L / 2, L / 2, m)
    f = np.abs(((a[None] / (2 * PI) * 28 + .55 * np.sin(X[:, None] * 2.1 + 3 * np.sin(a[None] * 2)) + .3 * np.sin(X[:, None] * 4.7 + a[None] * 3)) % 1) - .5) * 2
    rr = R * (1 + .030 * np.sin(2 * a + .4) + .022 * np.sin(3 * a + 1.9) + .05 * (X[:, None] / L) * -1 + .012 * np.sin(X[:, None] * 3 + a * 2)) - .050 * np.clip((f - .45) / .5, 0, 1) ** 1.2
    rr[:, -1] = rr[:, 0]
    V = np.stack([np.broadcast_to(X[:, None], rr.shape), np.sin(a) * rr, np.cos(a) * rr], 2)
    b = sheet(V).outward((0, 0, 0))
    b.uv = np.stack([np.broadcast_to(a * R, rr.shape), np.broadcast_to(X[:, None], rr.shape)], 2).reshape(-1, 2)
    ends = []
    for k, s in ((-1, 1), (0, -1)):
        q = V[k][:-1]
        o = [q, q * [1, .965, .965] + [s * .010, 0, 0]] + [q * [1, t, t] + [s * (.012 + r.uniform(-.004, .004)), 0, 0] for t in (.7, .35)]
        g = np.array([np.vstack([w, w[:1]]) for w in o])
        e = facing(sheet(g), (s * 99, 0, 0))
        c = np.array([[g[-1][:, 0].mean(), 0, 0]])
        e2 = facing(Mesh(np.vstack([c, o[-1]]), [[0, 1 + j, 1 + (j + 1) % n] for j in range(n)]), (s * 99, 0, 0))
        e = e + e2
        e.uv = np.c_[.5 + e.v[:, 2] / (2 * R * 1.07), .5 + e.v[:, 1] / (2 * R * 1.07)]
        ends.append(e)
    return b, ends[0], ends[1]


def limb(A, pts, r0, r1, leaves=0, seed=1, cut=True, twigs=5):
    """a sawn-off branch with side twigs and some leaves still on it"""
    rg = np.random.default_rng(seed)
    p = crv(pts, 6)
    q = np.linspace(r0, r1, len(p))
    q = q * (1 + .06 * np.sin(np.arange(len(p)) * 2.1))
    A(tube(p, q, 9), "wh_bark")
    if cut:
        d = (p[0] - p[1]) / np.linalg.norm(p[0] - p[1])
        e = turn(xlathe([(r0 * 1.0, 0), (r0 * .93, .006), (.001, .008)], 14), p[0], d, (0, 1, .1))
        e.uv = .5 + np.c_[(e.v - p[0]) @ np.array([0, 0, 1.]), (e.v - p[0]) @ np.array([0, 1., 0])] / (r0 * 2.1)
        A(e, "wh_ends")
    L = []
    for k in range(twigs):
        j = int(len(p) * (.35 + .6 * k / twigs))
        j = min(j, len(p) - 2)
        d = (p[j + 1] - p[j]) / np.linalg.norm(p[j + 1] - p[j]) + rg.normal(0, .55, 3) + [0, .35, 0]
        d /= np.linalg.norm(d)
        t = rg.uniform(.35, .65)
        g = crv([p[j], p[j] + d * t * .5 + [0, .03, 0], p[j] + d * t + [0, -.04, 0]], 3)
        A(tube(g, np.linspace(q[j] * .45, .007, len(g)), 5), "wh_bark")
        L += [g[-1], g[-2], g[-3]]
    L += [p[-1], p[-2]]
    if leaves:
        L = np.array(L)
        k = rg.integers(0, len(L), leaves)
        P = [(L[j] + rg.normal(0, .075, 3), (rg.uniform(-60, 60), rg.uniform(0, 360), rg.uniform(-60, 60)), rg.uniform(1.0, 1.9)) for j in k]
        h = leaves // 3
        A(many(leaf(), P[:h]), "wh_leaf_b")
        A(many(leaf(), P[h:]), "wh_leaf_c")


def _log_truck(load=True):
    R = Rec()
    A = R.add
    r, ax, zw = .47, (2.28, -1.85), .87
    half = [(2.97, 0), (2.93, .23), (2.76, .34), (2.30, .43), (1.86, .56), (1.52, .755), (1.05, .815), (.48, .815), (.35, .74), (.34, 0)]
    f = hull([(2.84, .66), (2.95, .92), (2.94, 1.28), (2.83, 1.44), (2.35, 1.51), (1.74, 1.565), (1.2, 1.57), (.42, 1.57), (.33, 1.35), (.33, .85), (.42, .66), (1.2, .62), (2.2, .62)], half, .13, .05, .85, .10, (1.05, .6, .04))

    def fb(x, y, z):
        a = np.abs(z)
        d = smin(f(x, y, z), worm(x, y, a * 1.5, [(2.86, 1.40, 0, .045), (1.9, 1.515, 0, .045), (1.62, 1.53, 0, .02)], .02), .06)
        return smin(d, worm(x, y * .8, a, [(2.62, .92 * .8, .2, .19), (2.55, .92 * .8, .64, .19)]), .10)
    B = Solid(fb, (.1, .4, -1.05), (3.2, 1.8, 1.05))
    hole = rpoly([(1.46, -.62), (1.46, .62), (.44, .62), (.44, -.62)], .10, 5)
    cut = Prof(hole)
    go = rpoly([(.74, -.17), (.74, .17), (1.10, .245), (1.40, .17), (1.40, -.17), (1.10, -.245)], (.06, .06, .3, .09, .09, .3), 6)
    gr = Prof(go)
    m, off = carve(B.net((.066, .060, .058)), B, (ax[0],), r, .54, .66, (lambda p: np.where(p[:, 0] > 2.6, gr(p[:, 1], p[:, 2]), 1), lambda p: np.where(p[:, 1] > 1.35, cut(p[:, 0], p[:, 2]), 1)), .52)
    A(m, "PAINT")
    A(off[0], "wh_dark")
    tub(R, B, hole, .74, wall="wh_leather_dk", rim=None)
    F = [(2.98, .80, .80, .135), (2.72, 1.00, .815, .195), (2.30, 1.08, .82, .225), (1.90, .96, .83, .195), (1.58, .78, .84, .140), (1.36, .69, .85, .095)]
    Wg = Solid(lambda x, y, z: worm(x, y, (np.abs(z) - .8) * .86 + .8, F, .10), (1.1, .35, -1.2), (3.3, 1.5, 1.2))
    w, _ = carve(Wg.net((.060, .055, .058)), Wg, (ax[0],), r, .545, .60)
    A(w, "PAINT2")
    arch(R, Wg, (ax[0],), r, .545, .52, .61, "PAINT2", .017, .004)
    for k in range(-4, 5):
        z = k * .050
        y = np.linspace(.76, 1.38, 9)
        y = y[gr(y, np.full(9, z)) < .003]
        A(tube(B.front(np.c_[y, np.full(len(y), z)], 1, .008, None), .014, 5, caps=False), "wh_chrome")
    A(tube(loop(B.front(fine(go, .08), 1, .003, None)), .020, 6, caps=False), "wh_chrome")
    A(tube(B.top([(1.75, 0), (2.80, 0)], .005), .012, 6), "wh_chrome")
    for s in (-1, 1):
        headlamp(R, (3.02, 1.16, s * .60), .135, -s * 4, 0, shell="PAINT2")
        A(tube([(2.86, .98, s * .66), (2.92, 1.06, s * .62)], .032, 7), "wh_iron")
        A(xlathe([(.030, .03), (.034, 0), (.028, -.04), (.001, -.06)], 12), "wh_chrome", (2.62, 1.225, s * .82))
        A(sphere(.027, 9, 6), "wh_amber", (2.655, 1.225, s * .82))
        R.line([B.side([(1.72, .74), (1.72, 1.52)], s), B.side([(1.72, 1.36), (2.80, 1.30)], s), B.side([(1.40, 1.50), (1.44, 1.20), (1.42, .74)], s), B.side([(.46, 1.50), (.46, .74)], s), B.side([(.46, .73), (1.42, .73)], s)], .014)
        for k in range(5):
            R.line([B.side([(1.86 + k * .10, 1.06), (1.89 + k * .10, 1.27)], s)], .018)
        handle(R, B, (.64, 1.30), s, .17)
        A(box(.95, .05, .26, .014), "wh_plastic", (.92, .60, s * .90))
        A(box(.80, .04, .20, .01), "wh_iron", (.92, .36, s * .92))
        for x in (.56, 1.28):
            A(box(.05, .28, .03, .006), "wh_iron", (x, .37, s * .92))
        q = np.array([1.50, 1.62, s * .80])                        # big mirrors on arms
        A(tube([q, q + [.10, .16, s * .20], q + [.10, .34, s * .22]], .012, 6), "wh_iron")
        A(box(.035, .25, .17, .014, False), "wh_plastic", tuple(q + [.09, .38, s * .22]), (0, s * 10, 0))
        A(box(.010, .21, .13, .004, False), "wh_silver", tuple(q + [.070, .38, s * .22]), (0, s * 10, 0))
    K = cabin(R, [(1.60, 1.45), (1.61, 1.60), (1.54, 1.86), (1.42, 2.10), (1.20, 2.235), (.82, 2.285), (.52, 2.24), (.36, 2.06), (.33, 1.70), (.36, 1.46), (1.0, 1.44)], (.795, .665), 1.555, 2.285,
              [([(1.40, 1.635), (1.23, 2.06), (.66, 2.09), (.58, 1.64)], (.05, .10, .12, .06))], ([(1.645, -.64), (1.645, .64), (2.055, .54), (2.055, -.54)], (.06, .06, .10, .10)), ([(1.74, -.36), (1.74, .36), (2.02, .33), (2.02, -.33)], .08), xc=.95, r=.17, bow=.03, bars=(True, False), h=.075)
    A(sheet(np.array([[(1.44 + a, 2.12 - a * .25, z) for z in np.linspace(-.58, .58, 5)] for a in (0, .10, .20)])).outward((1.4, 0, 0)), "PAINT2")
    A(tube([(1.64, 2.07, -.58), (1.64, 2.07, .58)], .013, 6), "PAINT2")
    seat(R, (.80, 1.20, 0), .60, .42, 8, mat="wh_leather_dk", pipe=None, roll=.24, h=.08)
    steer = (1.16, 1.60, -.36)
    A(torus(.23, .017, 24, 6), "wh_plastic", steer, (-46, -90, 0))
    A(tube([steer, (1.44, 1.32, -.36)], .024, 7), "wh_iron")
    # frame, tank, bumper
    for s in (-1, 1):
        A(box(6.0, .20, .09, .015), "wh_iron", (.02, .56, s * .42))
        A(box(.06, .22, .40, .012), "wh_iron", (.12, .60, s * .60))
    A(cyl(.21, .72, seg=18).move((0, 0, 0), (0, 0, 90)), "wh_iron", (.10, .62, -.74))
    A(box(.10, .20, 2.10, .035, False), "wh_iron", (3.18, .62, 0))
    for s in (-1, 1):
        A(box(.30, .10, .07, .01, False), "wh_iron", (3.02, .62, s * .42))
        A(tube(crv([(3.22, .74, s * .42), (3.30, .80, s * .42), (3.27, .88, s * .42), (3.20, .84, s * .42)], 4), .017, 6), "wh_iron")
    plate(R, (3.24, .60, -.72), 90, .32, .11)
    # wheels: single in front, twins behind
    for k, (x, s) in enumerate(((ax[0], -1), (ax[0], 1), (ax[1], -1), (ax[1], 1))):
        n = f"w{k}"
        if k < 2:
            R.part("fl" if s < 0 else "fr", (x, r, s * zw))
            R.part(n, (0, 0, 0), parent="fl" if s < 0 else "fr")
        else:
            R.part(n, (x, r, s * .83))
        road_wheel(R, n, r, .22, s, "disc", "wh_cream", False)
        if k > 1:
            A(zlathe([(r * .62, -.10), (r * .9, -.115), (r, -.08), (r, .08), (r * .9, .115), (r * .62, .10)], 26), "wh_tyre", (0, 0, -s * .25), part=n)
    for x in ax:
        A(tube([(x, r, -.8), (x, r, .8)], .055, 8), "wh_iron")
    A(sphere(.18, 14, 9), "wh_iron", (ax[1], r, 0))
    for s in (-1, 1):
        for k in range(4):
            A(box(1.15 - k * .24, .022, .075, .004), "wh_iron", (ax[1], .56 - .024 * k + .02, s * .50))
    # bed: cross beams, boards, iron edge with stake pockets, headboard
    by = .985
    for x in np.linspace(-3.15, -.05, 6):
        A(box(.12, .14, 2.06, .012), "wh_wood_old", (x, by - .22, 0))
    for k in range(9):
        A(box(3.62, .075, .222, .010), "wh_wood_old", (-1.60, by - .075 + (k * 37 % 5) * .0022, (k - 4) * .2305), (0, 0, 0))
    for s in (-1, 1):
        A(box(3.66, .15, .035, .010), "wh_iron", (-1.60, by - .125, s * 1.058))
        for x in np.linspace(-3.2, 0, 6):
            A(box(.11, .17, .05, .010), "wh_iron", (x, by - .135, s * 1.085))
        for x in (-2.95, -1.60, -.28):                             # short stakes
            A(box(.075, .50, .065, .012), "wh_wood_old", (x, by - .08, s * 1.055), (s * 1.5, 0, 0))
    A(box(.04, .15, 2.13, .01), "wh_iron", (-3.42, by - .125, 0))
    for z in (-.98, -.5, 0, .5, .98):
        A(box(.075, 1.36, .075, .012), "wh_iron", (.155, by - .02, z))
    for k in range(4):
        A(box(.045, .25, 2.04, .012), "wh_wood_old", (.095, by + .06 + k * .30, 0))
    for s in (-1, 1):
        tail_lamp(R, (-3.44, by - .05, s * .86), .05)
        A(box(.03, .34, .42, .008), "wh_tyre", (-2.52, .36, s * .84))
    plate(R, (-3.46, by - .05, -.45), -90, .32, .11)
    if load:
        # one big log on two hollowed beams, wedged and chained
        cy, R_, L_ = by + .75, .70, 3.55
        b, e1, e2 = log(L_, R_)
        A(b, "wh_bark", (-1.80, cy, 0))
        A(e1, "wh_ends", (-1.80, cy, 0))
        A(e2, "wh_ends", (-1.80, cy, 0))
        for x in (-2.75, -.55):
            a = np.radians(np.linspace(-132, -48, 9))
            q = [(math.cos(t) * .715, math.sin(t) * .715 + .75) for t in a] + [(.62, .0), (-.62, .0)]
            A(extrude(q, .20), "wh_wood_old", (x, by + .003, 0), (0, 90, 0))
            for s in (-1, 1):
                A(extrude([(0, 0), (.30, 0), (0, .24)], .16), "wh_varnish", (x + .26, by + .003, s * .44), (0, -90 * s, 0))
        for x in (-2.35, -.95):
            t0 = math.radians(24)
            a = np.linspace(t0, PI - t0, 15)
            q = [(x, by - .02, 1.075), (x, by + .10, 1.03)] + [(x + .03 * math.sin(t * 2), cy + math.sin(t) * .735, math.cos(t) * .735) for t in a] + [(x, by + .10, -1.03), (x, by - .02, -1.075)]
            A(chain(q, .105, .0145), "wh_iron")
            A(tube([(x + .03, by + .16, 1.06), (x + .05, by + .60, .93)], .020, 6), "wh_iron")    # binder lever
        # what was cut from the crown lies beside it
        limb(A, [(-.30, by + .07, .90), (-1.4, by + .08, .92), (-2.6, by + .10, .90), (-3.75, by + .22, .97)], .072, .035, 40, 4)
        limb(A, [(-.55, by + .16, .84), (-1.6, by + .19, .86), (-2.9, by + .24, .86), (-3.95, by + .50, .80)], .050, .022, 46, 5)
        limb(A, [(-.40, by + .07, -.90), (-1.7, by + .08, -.92), (-2.9, by + .12, -.90), (-3.80, by + .30, -.98)], .066, .030, 46, 7)
        limb(A, [(-1.2, by + .17, -.86), (-2.2, by + .20, -.85), (-3.2, by + .34, -.86), (-4.0, by + .62, -.70)], .045, .018, 40, 9)
    return R


def _sackm():
    def f(x, y, z):
        d = rbox(x, y - .02 * np.cos(x * 7), z, (0, .20, 0), (.27, .165 - .0 * x, .185), .145)
        return smin(smin(d, worm(x, y, z, [(.26, .23, 0, .075), (.33, .25, 0, .035)], .03), .06), worm(x, y, z, [(.35, .25, 0, .03), (.42, .27, 0, .065)], .02), .02) + .006 * np.sin(x * 22 + z * 9) * np.sin(z * 17)
    return Solid(f, (-.4, -.05, -.3), (.55, .5, .3)).net(.046)


def _barrel(A, at, h=.62, r=.23, rot=(0, 0, 0), mat="wh_wood"):
    t = np.linspace(0, 1, 9)
    k = 1 + .17 * (1 - (2 * t - 1) ** 2)
    m = lathe(np.c_[r * k, t * h], 18, smooth=False)
    A(m, mat, at, rot)
    A(lathe([(r * .98, h), (r * .92, h), (r * .92, h - .03), (.001, h - .03)], 18), mat, at, rot)
    for y in (.03, .22, .78, .97):
        q = r * (1 + .17 * (1 - (2 * y - 1) ** 2))
        A(lathe([(q + .002, y * h - .020), (q + .011, y * h - .017), (q + .011, y * h + .017), (q + .002, y * h + .020)], 18), "wh_iron", at, rot)


def _mule_cart(load=True):
    R = Rec()
    A = R.add
    r, zw, fy = .66, .81, .90
    for k, s in enumerate((-1, 1)):
        R.part(f"w{k}", (-.12, r, s * zw))
        cart_wheel(R, f"w{k}", r, .080, s, "wh_cart_red", 14)
    A(tube([(-.12, r, -zw), (-.12, r, zw)], .045, 8), "wh_iron")
    A(box(.12, .14, 1.36, .015), "wh_wood_old", (-.12, r + .02, 0))
    for s in (-1, 1):                                              # long sills that run on as shafts, springs
        A(box(2.35, .11, .09, .015), "wh_wood_old", (-.20, fy - .12, s * .46))
        A(tube(crv([(.90, fy - .06, s * .46), (1.45, .92, s * .455), (2.10, .98, s * .40), (2.80, 1.05, s * .37), (3.12, 1.04, s * .40)], 6), np.linspace(.047, .030, 25), 8), "wh_cart_red")
        for x in (1.10, 2.35, 2.95):                               # iron bands and rings for the harness
            y = np.interp(x, [.9, 1.45, 2.1, 2.8, 3.12], [fy - .06, .92, .98, 1.05, 1.04])
            z = np.interp(x, [.9, 1.45, 2.1, 2.8, 3.12], [.46, .455, .40, .37, .40])
            A(cyl(.050, .05, seg=10).move((0, -.025, 0), (0, 0, 90)), "wh_iron", (x, y, s * z))
            if x > 2:
                A(torus(.032, .007, 12, 5), "wh_iron", (x, y + .075, s * z))
        A(chain([(1.05, .86, s * .13), (1.24, .75, s * .13)], .06, .008, 6, 4), "wh_iron")
        A(chain([(1.24, .745, s * .37), (1.60, .72, s * .385), (2.00, .77, s * .385), (2.35, .95, s * .375)], .06, .008, 6, 4), "wh_iron")     # traces along the animal's sides
        A(tube(crv([(-.70, fy - .12, s * .60), (-.12, r + .16, s * .62), (.46, fy - .12, s * .60)], 5), .016, 5), "wh_iron")
    A(tube([(1.02, .89, -.5), (1.02, .89, .5)], .040, 8), "wh_wood_old")
    A(tube([(1.24, .745, -.40), (1.24, .745, 0), (1.24, .745, .40)], [.020, .032, .020], 8), "wh_varnish")                     # swingletree
    for k in range(6):                                             # floor
        A(box(2.30, .04, .212, .008), "wh_wood_old", (-.22, fy - .010 + (k % 3) * .002, (k - 2.5) * .218))
    # sides: three boards each, leaning out, with stakes and iron corners
    for s in (-1, 1):
        for k in range(3):
            A(box(2.34, .125, .030, .010), "wh_cart_blue" if k != 1 else "wh_cart_blue2", (-.22, fy + .045 + k * .140, s * (.665 + .055 * k)), (s * 14, 0, 0))
        for x in (-1.28, -.55, .18, .84):
            A(box(.06, .60, .045, .010), "wh_wood_old", (x, fy - .10, s * .690), (s * 14, 0, 0))
        A(tube([(-1.40, fy + .475, s * .812), (.96, fy + .475, s * .812)], .017, 6), "wh_iron")
    for x, a in ((.94, -7), (-1.38, 7)):
        for k in range(3):
            A(box(.030, .125, 1.34 + k * .10, .010), "wh_cart_blue", (x - (.02 * k if a > 0 else -.02 * k), fy + .045 + k * .140, 0), (0, 0, a))
        for z in (-.45, .45):
            A(box(.045, .50, .06, .010), "wh_wood_old", (x + (.035 if a < 0 else -.035), fy - .02, z), (0, 0, a))
    # seat for the driver on two iron springs
    for s in (-1, 1):
        A(tube(crv([(.56, fy + .47, s * .55), (.72, fy + .50, s * .55), (.70, fy + .58, s * .55), (.50, fy + .55, s * .55), (.40, fy + .53, s * .55)], 5), .015, 6), "wh_iron")
        A(box(.09, .50, .05, .01), "wh_wood_old", (.56, fy + .02, s * .60))
    A(box(.36, .045, 1.40, .014), "wh_wood", (.54, fy + .565, 0))
    A(box(.035, .20, 1.36, .012), "wh_wood", (.345, fy + .60, 0), (0, 0, 12))
    A(box(.34, .03, 1.10, .010), "wh_wood_old", (1.10, fy + .10, 0), (0, 0, 22))              # foot board
    if load:
        # hay
        hy = lambda x, y, z: smin(smin(ell(x, y, z, (-.72, fy + .34, .10), (.60, .52, .60)), ell(x, y, z, (-.98, fy + .42, -.22), (.42, .40, .44)), .15), ell(x, y, z, (-.30, fy + .26, .20), (.42, .34, .44)), .15) + .018 * np.sin(x * 13 + 1) * np.sin(z * 15) * np.cos(y * 11)
        H = Solid(hy, (-1.6, fy - .05, -.85), (.35, fy + 1.1, .90))
        m = H.net(.075)
        m = clip(m, lambda p: p[:, 1] - fy - .03, H)[0]
        A(m, "wh_straw")
        rg = np.random.default_rng(8)
        k = rg.choice(np.nonzero((m.v[:, 1] > fy + .36) | ((np.abs(m.v[:, 2]) < .5) & (m.v[:, 0] > -1.2) & (m.v[:, 1] > fy + .12)))[0], 620)
        st = Mesh([(-.5, 0, -.006), (-.5, 0, .006), (.5, .0, .004), (.5, .0, -.004), (0, .035, 0)], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.tile([0, 1., 0], (5, 1)))
        P = [(m.v[j] + m.n[j] * rg.uniform(.004, .03), m.n[j]) for j in k]
        for w, sl in (("wh_straw_a", slice(0, 310)), ("wh_straw_b", slice(310, 620))):
            A(join([turn(Mesh(st.v * [rg.uniform(.13, .30), .6, 1.4], st.i, st.n, st.uv), p, np.cross(n, rg.normal(0, 1, 3)) + n * rg.uniform(-.1, .45), n) for p, n in P[sl]]), w)
        # sacks, barrels, tools, bucket and lantern
        s_ = _sackm()
        for at, rot, q in (((.12, fy + .02, -.40), (0, 80, 0), 1.0), ((-.20, fy + .02, -.42), (0, 100, 0), .95), ((.0, fy + .30, -.40), (6, 175, 4), .95)):
            A(s_, "wh_sack", at, rot, q)
            A(torus(.034 * q, .010, 12, 5), "wh_varnish", tuple(np.array(at) + trs((0, 0, 0), rot)[:3, :3] @ np.array([.338, .25, 0]) * q), (0, rot[1] + 90, 0))
        _barrel(A, (.16, fy + .02, .36), .60, .215)
        _barrel(A, (-.05, fy + .02, .02), .42, .15)
        a = np.array([-.75, fy + .70, .30])                            # pitchfork stuck in the hay
        d = np.array([-.35, .90, .22]) / np.linalg.norm([-.35, .90, .22])
        A(tube([a, a + d * 1.05], .015, 7), "wh_varnish")
    A(tube([(-1.44, fy + .30, -.55), (-1.52, fy + .32, -.55)], .008, 5), "wh_iron")
    A(lathe([(.055, 0), (.060, .02), (.040, .03), (.045, .05), (.050, .10), (.042, .15), (.050, .155), (.030, .19), (.012, .20)], 14), "wh_brass", (-1.52, fy + .07, -.55))
    A(lathe([(.10, 0), (.135, .22), (.142, .225), (.128, .22), (.095, .02)], 16, smooth=False), "wh_wood", (-1.05, .40, .30))      # bucket under the floor
    for q in (.05, .17):
        A(lathe([(.108 + q * .15, q), (.114 + q * .15, q + .005), (.114 + q * .15, q + .02), (.108 + q * .15, q + .025)], 16), "wh_iron", (-1.05, .40, .30))
    A(tube(crv([(-1.05, .62, .165), (-1.05, .80, .30), (-1.05, .62, .435)], 6), .007, 5), "wh_iron")
    return R


def _bicycle():
    R = Rec()
    A = R.add
    r = .345
    F, B_ = np.array([.53, r, 0]), np.array([-.51, r, 0])
    bb, st, hd, hb = np.array([-.06, .285, 0]), np.array([-.20, .80, 0]), np.array([.335, .82, 0]), np.array([.375, .68, 0])

    def wheel_(part):
        A(torus(r - .018, .019, 34, 7), "wh_tyre", part=part)
        A(torus(r - .042, .011, 30, 5), "wh_chrome", part=part)
        for k in range(16):
            a = k * PI / 8
            s = .028 if k % 2 else -.028
            A(tube([(math.cos(a + .25) * .02, math.sin(a + .25) * .02, s), (math.cos(a) * (r - .045), math.sin(a) * (r - .045), 0)], .0028, 3, caps=False), "wh_silver", part=part)
        A(cyl(.022, .075, seg=10).move((0, -.0375, 0)), "wh_silver", rot=(90, 0, 0), part=part)
    P = lambda p, q, w=.016, m="PAINT", part=None: A(tube([p, q], w, 8), m, part=part)
    for p, q, w in ((bb, st, .017), (bb, hb, .019), (st + [.02, -.06, 0], hd - [0, .02, 0], .016), (hd, hb, .021)):
        P(p, q, w)
    for s in (-1, 1):
        P(bb + [0, 0, s * .03], B_ + [0, 0, s * .055], .010)
        P(st + [.01, -.05, s * .015], B_ + [0, 0, s * .055], .009)
    P(st, st + [-.03, .12, 0], .012, "wh_chrome")
    A(Solid(lambda x, y, z: smin(ell(x, y, z, (-.07, 0, 0), (.115, .038, .085)), worm(x, y, z, [(-.02, .0, 0, .030), (.13, .006, 0, .020)]), .05), (-.25, -.1, -.15), (.2, .1, .15)).net(.026), "wh_leather_dk", tuple(st + [-.035, .145, 0]))
    # steering part: fork, stem, handlebar, basket, lamp and front wheel turn together
    ax_ = (hd - hb) / np.linalg.norm(hd - hb)
    a = math.degrees(math.atan2(-ax_[0], ax_[1]))
    R.part("steer", tuple(hb), (0, 0, a))
    M = np.linalg.inv(trs(hb, (0, 0, a)))
    L = lambda p: (M @ np.r_[np.asarray(p, float), 1])[:3]
    Lp = lambda q: np.array([L(p) for p in np.asarray(q, float)])
    for s in (-1, 1):
        A(tube(Lp([hb + [0, -.01, s * .02], hb + [.03, -.10, s * .05], F + [0, 0, s * .05]]), [.013, .013, .010], 7), "PAINT", part="steer")
        A(tube(Lp(crv([hd + [0, .10, 0], hd + [.06, .13, s * .10], hd + [.02, .15, s * .24], hd + [-.13, .14, s * .27]], 5)), .011, 7), "wh_chrome", part="steer")
        A(tube(Lp([hd + [-.03, .149, s * .262], hd + [-.15, .139, s * .272]]), .018, 8), "wh_leather_dk", part="steer")
    A(tube(Lp([hd - [0, .02, 0], hd + [0, .11, 0]]), .015, 7), "wh_chrome", part="steer")
    A(sphere(.022, 9, 6), "wh_brass", tuple(L(hd + [.02, .165, .10])), part="steer")
    R.part("w0", tuple(L(F)), (0, 0, -a), parent="steer")
    R.part("w1", tuple(B_))
    wheel_("w0")
    wheel_("w1")
    for c, part, lo, hi in ((F, "steer", 20, 165), (B_, None, 25, 190)):      # mudguards
        t = np.radians(np.linspace(lo, hi, 12))
        g = np.array([[c + [math.cos(q) * (r + .022 - .006 * w * w), math.sin(q) * (r + .022 - .006 * w * w), w * .027] for w in (-1, 0, 1)] for q in t])
        m = sheet(g).outward(c)
        for q in (m, inside(m, .003)):
            q = Mesh(np.array([L(p) for p in q.v]), q.i, q.n @ M[:3, :3].T) if part else q
            A(q, "wh_cream", part=part)
    # basket of slats with bread and flowers in it
    for y, w in ((.0, .85), (.07, .92), (.14, 1.0)):
        o = rpoly([(-.11 * w, -.15 * w), (.11 * w, -.15 * w), (.11 * w, .15 * w), (-.11 * w, .15 * w)], .04, 4)
        A(tube(loop(Lp(np.c_[o[:, 0] + .54, np.full(len(o), .77 + y), o[:, 1]])), .009, 5, caps=False), "wh_varnish", part="steer")
    for u in np.linspace(0, 1, 15)[:-1]:
        o = rpoly([(-.11, -.15), (.11, -.15), (.11, .15), (-.11, .15)], .04, 4)
        p = o[int(u * len(o))]
        A(tube(Lp([(.54 + p[0] * .83, .765, p[1] * .83), (.54 + p[0], .915, p[1])]), .006, 4), "wh_varnish", part="steer")
    A(box(.19, .012, .26, .003), "wh_varnish", tuple(L((.54, .765, 0))), (0, 0, -a), part="steer")
    A(tube(Lp([(.50, .80, -.06), (.56, 1.05, -.10)]), [.034, .028], 8), "wh_gold", part="steer")
    rg = np.random.default_rng(4)
    for k in range(9):
        q = np.array([.55 + rg.uniform(-.06, .07), .97 + rg.uniform(-.03, .06), rg.uniform(-.03, .12)])
        A(tube(Lp([(.54, .80, .04), q]), .004, 4), "wh_leaf_c", part="steer")
        A(sphere(.026, 8, 5), ("wh_tail", "wh_yellow", "wh_ivory")[k % 3], tuple(L(q)), part="steer")
    # cranks turn as their own part
    R.part("crank", tuple(bb))
    A(zlathe([(.088, .034), (.092, .038), (.088, .042), (.060, .042), (.058, .034)], 20), "wh_chrome", part="crank")
    A(zlathe([(.018, -.05), (.018, .05), (.001, .052)], 10), "wh_silver", part="crank")
    for s in (-1, 1):
        A(tube([(0, 0, s * .050), (s * .12, -.10, s * .058)], .010, 6), "wh_chrome", part="crank")
        A(box(.085, .022, .075, .008, False), "wh_plastic", (s * .12, -.10, s * .10), part="crank")
    A(box(.40, .065, .016, .007, False), "PAINT", (-.28, .315, .046), (0, 0, -6))            # chain case
    A(tube([(-.10, .27, -.04), (-.17, .02, -.17)], .010, 6), "wh_iron")                       # stand
    A(box(.26, .012, .13, .004), "wh_silver", (-.53, .76, 0))
    for s in (-1, 1):
        A(tube([(-.44, .76, s * .055), B_ + [0, 0, s * .06]], .006, 5), "wh_silver")
    A(xlathe([(.028, 0), (.026, .02), (.001, .026)], 12), "wh_tail", (-.66, .74, 0), (0, 180, 0))
    return R


def heap(R, part, load, L, W, H, at=(0, 0, 0), seed=2, lip=.12, low=-.01):
    """what lies in a barrow or a cart: leaves, mulch, soil or stones; its foot is at y = 0 so it can grow and shrink by its scale"""
    A = lambda m, mat, **k: R.add(m, mat, at, part=part, **k)
    rg = np.random.default_rng(seed)
    f = lambda x, y, z: ell(x, y, z, (0, 0, 0), (L, H, W)) + .02 * np.sin(x * 15 + 1) * np.sin(z * 17)
    if load == "leaves":
        f0 = f
        f = lambda x, y, z: f0(x, y, z) + .022 * np.sin(x * 31 + 2 * np.sin(z * 9)) * np.sin(z * 27 + y * 20)
    B = Solid(f, (-L - .1, -.15, -W - .1), (L + .1, H + .15, W + .1))
    if load == "stones":
        for k in range(26):
            u, v = rg.uniform(-.8, .8), rg.uniform(-.8, .8)
            y = H * max(0, 1 - u * u - v * v) * rg.uniform(.3, 1)
            q = box(rg.uniform(.20, .34), rg.uniform(.13, .19), rg.uniform(.15, .22), .04, False)
            R.add(q, ("wh_stone_a", "wh_stone_b")[k % 2], tuple(np.array(at) + [u * L * .95, y + .05, v * W * .90]), tuple(rg.uniform(-22, 22, 3) + [0, rg.uniform(0, 180), 0]), part=part)
        return
    m = clip(B.net(.055), lambda p: p[:, 1] - low, B)[0]
    base = dict(leaves="wh_leaf_a", mulch="wh_mulch", soil="wh_soil")[load]
    A(m, base)
    n = dict(leaves=430, mulch=230, soil=60)[load]
    j = rg.choice(np.nonzero(m.v[:, 1] > lip)[0], n)              # nothing pokes through the sides
    if load == "leaves":
        P = [(m.v[k] + m.n[k] * rg.uniform(.0, .03), (rg.uniform(-40, 40) + 50 * m.n[k][2], rg.uniform(0, 360), rg.uniform(-40, 40)), rg.uniform(.9, 1.5)) for k in j]
        for q, mt in ((slice(0, 170), "wh_leaf_b"), (slice(170, 290), "wh_leaf_d"), (slice(290, n), "wh_leaf_a")):
            A(many(leaf(), P[q]), mt)
    else:
        b = box(1, .28, .42, 0, False) if load == "mulch" else sphere(.5, 6, 4)
        P = [(m.v[k] + m.n[k] * .008, tuple(rg.uniform(-40, 40, 3) + [0, rg.uniform(0, 180), 0]), rg.uniform(.045, .085) if load == "mulch" else rg.uniform(.03, .07)) for k in j]
        A(many(b, P[:n // 2]), base)
        A(many(b, P[n // 2:]), "wh_mulch_b" if load == "mulch" else base)


def _wheelbarrow(load, color=None):
    R = Rec()
    A = R.add
    r = .20
    R.part("wheel", (0, r, 0))
    w = lambda m, q: A(m, q, part="wheel")
    w(zlathe([(r * .62, -.034), (r * .85, -.046), (r, -.030), (r, .030), (r * .85, .046), (r * .62, .034)], 24), "wh_tyre")
    for s in (-1, 1):
        w(zlathe([(r * .66, .034), (r * .60, .030), (r * .28, .018), (r * .24, .050), (.001, .052)], 20).move(rot=(0, 0 if s > 0 else 180, 0)), "wh_yellow")
        w(many(sphere(1, 6, 4), [((math.cos(k * PI / 3) * r * .45, math.sin(k * PI / 3) * r * .45, s * .024), (0, 0, 0), (.018, .018, .008)) for k in range(6)]), "wh_dark")
    w(tube([(0, 0, -.12), (0, 0, .12)], .013, 7), "wh_iron")
    for s in (-1, 1):
        A(tube(crv([(.0, r, s * .105), (-.30, .29, s * .20), (-.80, .42, s * .285), (-1.10, .545, s * .29), (-1.42, .62, s * .29)], 5), .018, 8), "wh_varnish")
        A(tube([(-1.24, .585, s * .29), (-1.43, .622, s * .29)], .024, 9), "wh_tyre")
        A(tube(crv([(-.55, .36, s * .245), (-.80, .10, s * .275), (-.86, .016, s * .28), (-1.00, .016, s * .28), (-1.00, .10, s * .28), (-.98, .48, s * .285)], 4), .014, 7), "wh_iron")
        A(tube([(.16, .30, s * .09), (.0, r, s * .115)], .011, 6), "wh_iron")
    A(tube([(-.92, .20, -.28), (-.92, .20, .28)], .011, 6), "wh_iron")
    A(tube(crv([(.16, .30, -.09), (.22, .32, 0), (.16, .30, .09)], 4), .011, 6), "wh_iron")
    # tray: a pressed steel tub with a rolled edge
    lo = dense(rpoly([(-.70, -.17), (-.70, .17), (-.22, .15), (-.22, -.15)], .07, 5), .06, True)
    hi = dense(rpoly([(-1.02, -.33), (-1.02, .33), (.10, .30), (.10, -.30)], .13, 5), .06, True)
    n = 40
    q = lambda p: np.stack([np.interp(np.linspace(0, 1, n, endpoint=False), np.linspace(0, 1, len(p) + 1), np.r_[p[:, k], p[0, k]]) for k in (0, 1)], 1)
    lo, hi = q(lo), q(hi)
    y1 = lambda x: .66 + .05 * x
    G = [np.c_[lo[:, 0], .355 - lo[:, 0] * .06, lo[:, 1]], np.c_[(lo[:, 0] * .55 + hi[:, 0] * .45), .485 + (lo[:, 0] + .4) * -.0, (lo[:, 1] * .5 + hi[:, 1] * .5)], np.c_[hi[:, 0], y1(hi[:, 0]), hi[:, 1]]]
    g = np.array([np.vstack([k, k[:1]]) for k in G])
    m = sheet(g).outward((-.45, .5, 0))
    A(m, "PAINT")
    A(inside(m, .012), "PAINT")
    A(tube(loop(G[2]), .015, 7, caps=False), "PAINT")
    A(facing(Mesh(np.vstack([[G[0].mean(0)], G[0]]), [[0, 1 + k, 1 + (k + 1) % n] for k in range(n)]), (-.45, 9, 0)), "PAINT")
    A(facing(Mesh(np.vstack([[G[0].mean(0)], G[0]]) - [0, .012, 0], [[0, 1 + k, 1 + (k + 1) % n] for k in range(n)]), (-.45, -9, 0)), "PAINT")
    R.part("load", (-.46, .50, 0))
    if load:
        heap(R, "load", load, .47, .295, .33, low=.10)
        g = G[1] * .25 + G[2] * .75
        A(facing(Mesh(np.vstack([[[0, .115, 0]], np.c_[(g[:, 0] + .46) * .965, g[:, 1] - .50, g[:, 2] * .965]]), [[0, 1 + k, 1 + (k + 1) % n] for k in range(n)]), (0, 9, 0)), dict(leaves="wh_leaf_a", mulch="wh_mulch", soil="wh_soil", stones="wh_soil")[load], part="load")
    return R


def _handcart(load):
    R = Rec()
    A = R.add
    r = .44
    for k, s in enumerate((-1, 1)):
        R.part(f"w{k}", (0, r, s * .54))
        cart_wheel(R, f"w{k}", r, .060, s, "wh_yellow", 12)
    A(tube([(0, r, -.54), (0, r, .54)], .026, 8), "wh_iron")
    for k in range(5):
        A(box(1.36, .032, .172, .008), "wh_wood_old", (.02, .565 + (k % 2) * .002, (k - 2) * .178))
    for s in (-1, 1):
        A(box(1.5, .075, .06, .012), "PAINT", (.0, .488, s * .34))
        for k in range(2):
            A(box(1.36, .130, .026, .010), "PAINT", (.02, .605 + k * .142, s * (.452 + .012 * k)), (s * 4, 0, 0))
        for x in (-.55, .02, .60):
            A(box(.05, .36, .035, .008), "wh_wood_old", (x, .52, s * .480), (s * 4, 0, 0))
        A(tube(crv([(-.70, .53, s * .34), (-1.05, .66, s * .335), (-1.36, .90, s * .33)], 5), [.034, .034, .033, .032, .031, .030, .028, .027, .026, .025, .024], 8), "wh_varnish")
        A(box(.17, .125, .085, .012, False), "wh_iron", (-.735, .528, s * .34), (0, 0, -8))    # iron shoe where the handle joins the frame
        A(tube([(.62, .48, s * .30), (.66, .03, s * .30)], .020, 7), "wh_iron")
        A(cyl(.035, .025, seg=10), "wh_iron", (.66, .0, s * .30))
        A(tube(crv([(-.30, .49, s * .36), (0, .455, s * .36), (.30, .49, s * .36)], 4), .014, 5), "wh_iron")
    A(tube([(-1.36, .90, -.39), (-1.36, .90, .39)], .021, 9), "wh_varnish")
    for x, k in ((.70, 2), (-.66, 2)):
        for q in range(k):
            A(box(.026, .130, .92, .010), "PAINT", (x, .605 + q * .142, 0))
    A(tube([(-.60, .72, .50), (.20, .74, .51), (.95, .80, .52)], .014, 6), "wh_varnish")       # broom tied to the side
    A(many(tube([(0, 0, 0), (.32, -.02, 0)], [.006, .004], 4), [((.93, .80 + math.sin(k * 2.4) * .02, .52 + math.cos(k * 2.4) * .02), (math.sin(k) * 6, math.cos(k * 1.7) * 9, math.sin(k * 2.3) * 9), 1) for k in range(22)]), "wh_straw_b")
    A(cyl(.032, .07, seg=9).move((0, 0, 0), (0, 0, -90)), "wh_iron", (.90, .80, .52))
    R.part("load", (.02, .60, 0))
    if load:
        heap(R, "load", load, .62, .40, .42, seed=5, lip=.16)
    return R


OPEN = dict(                                                      # driver = hips of a sitting person; wheel = middle of the steering wheel; grips in the wheel's own metres (right hand, left hand)
    today=dict(color="#d9201c", driver=(-.24, .60, -.385), passenger=(-.24, .60, .385), rear=((-.985, .62, -.30), (-.985, .62, .30)), wheel=(.205, .985, -.385), tilt=28, grips=((.208, .12, .02), (-.208, .12, .02)), make=_today),
    tourer15=dict(color="#24222f", driver=(-.27, .925, -.235), passenger=(-.27, .925, .235), rear=((-.98, .945, -.21), (-.98, .945, .21)), wheel=(.165, 1.275, -.235), tilt=40, grips=((.195, .112, .02), (-.195, .112, .02)), make=_tourer15),
    tourer40=dict(color="#2f7d4a", driver=(-.27, .74, -.325), passenger=(-.27, .74, .325), rear=((-1.02, .76, -.27), (-1.02, .76, .27)), wheel=(.185, 1.125, -.325), tilt=30, grips=((.208, .12, .02), (-.208, .12, .02)), make=_tourer40),
)
CLOSED = dict(                                                    # colour, second colour (wings, roof or side flash), maker
    sedan40=("#5b3f7a", "#5b3f7a", _sedan40), sedan30=("#2b6f8f", "#1f2f45", _sedan30), coupe50=("#1fa3a0", "#fbf1d8", _coupe50),
    hatch=("#f4b21f", "#f4b21f", _hatch), wagon=("#2a66b8", "#2a66b8", _wagon))
W4, W2 = ("w0", "w1", "w2", "w3"), ("w0", "w1")
SPEC = dict(                                                      # the numbers a story needs, in the vehicle's own metres: see the top of this file
    today=dict(size=(5.04, 1.98, 1.24), r=0.345, wheels=W4, seat=(-.24, .60, -.385), scale=1.0),
    tourer15=dict(size=(3.66, 1.76, 1.51), r=0.405, wheels=W4, seat=(-.27, .925, -.235), scale=1.0),
    tourer40=dict(size=(5.03, 2.12, 1.35), r=0.365, wheels=W4, seat=(-.27, .74, -.325), scale=1.0),
    sedan40=dict(size=(5.03, 2.12, 1.59), r=0.365, wheels=W4, seat=(-.28, .74, -.27), scale=.65),
    sedan30=dict(size=(4.37, 1.84, 1.84), r=0.4, wheels=W4, seat=(-.26, .90, -.25), scale=.65),
    coupe50=dict(size=(5.19, 1.97, 1.49), r=0.36, wheels=W4, seat=(-.25, .78, -.29), scale=.64),
    hatch=dict(size=(3.72, 1.93, 1.61), r=0.325, wheels=W4, seat=(-.22, .57, -.24), scale=.66),
    wagon=dict(size=(4.49, 1.99, 1.62), r=0.345, wheels=W4, seat=(-.16, .68, -.27), scale=.66),
    pickup=dict(size=(5.54, 2.15, 1.93), r=0.405, wheels=W4, seat=(.04, .86, -.31), scale=.66),
    log_truck=dict(size=(7.56, 2.63, 2.51), r=0.47, wheels=W4, seat=(.80, 1.22, -.36), scale=1.0),
    mule_cart=dict(size=(4.7, 1.92, 2.56), r=0.66, wheels=W2, seat=(.52, 1.52, -.12), scale=1.0, animal=(2.0, 0, 0)),
    bicycle=dict(size=(1.75, 0.58, 1.06), r=0.345, wheels=W2, saddle=(-.235, .93, 0), grips=((.25, .96, -.27), (.25, .96, .27))),
    wheelbarrow=dict(size=(1.67, 0.78, 0.91), r=0.2, wheels=("wheel",), grips=((-1.34, .60, -.29), (-1.34, .60, .29))),
    handcart=dict(size=(2.63, 1.3, 1.09), r=0.44, wheels=W2, grips=((-1.36, .90, -.26), (-1.36, .90, .26))),
)


def mattem(S, color):
    """flat paint for carts in any colour; the material is called wh_matte_<hex without #>"""
    k = "wh_matte_" + color[1:].lower()
    if k not in S.mats:
        S.mat(k, color, rough=.85)
    return k


def _dim(color, k=.86):
    return "#" + "".join(f"{min(255, int(int(color[i:i + 2], 16) * k)):02x}" for i in (1, 3, 5))


def open_car(S, at, yaw=0, node="car", style="today", color=None):
    """open car with seats and a turning steering wheel. Returns its measures: driver, passenger, rear, wheel, tilt, grips (all in the car's own metres; grips in the wheel's)"""
    mats(S)
    q = OPEN[style]
    put(S, made(("open", style), q["make"]), at, yaw, node, dict(PAINT=paintm(S, color or q["color"])))
    return {k: v for k, v in q.items() if k != "make"}


def closed_car(S, at, yaw=0, node=None, style="sedan40", color=None, second=None):
    """car with a roof: sedan40, sedan30, coupe50, hatch, wagon; node=None: one still object, merged into the place. second = wings (sedan30) or roof and side flash (coupe50)"""
    mats(S)
    c, c2, fn = CLOSED[style]
    put(S, made(("closed", style), fn), at, yaw, node, dict(PAINT=paintm(S, color or c), PAINT2=paintm(S, second or c2)))


def pickup(S, at, yaw=0, node="pickup", color="#e8e4d8", load=True):
    """work pickup with a lamp bar on the roof; load: ladder, tools, cones and leaf bags in the bed (False = an empty bed)"""
    mats(S)
    put(S, made(("work", "pickup" if load else "pickup_bare"), _pickup, load), at, yaw, node, dict(PAINT=paintm(S, color)))


def log_truck(S, at, yaw=0, node="truck", color="#a63a2a", second="#26303c", load=True):
    """old flat-bed lorry; load: one huge log, chained down, with cut branches beside it (False = an empty bed). second = the wings"""
    mats(S)
    put(S, made(("work", "log_truck" if load else "log_truck_bare"), _log_truck, load), at, yaw, node, dict(PAINT=paintm(S, color), PAINT2=paintm(S, second)))


def mule_cart(S, at, yaw=0, node="cart", load=True, color=None, second=None):
    """two-wheeled farm cart with shafts for one animal (a drawn animal of the cast goes between them: see the top of this file).
    load: hay, sacks, barrels and a pitchfork (False = empty). color = the side boards, second = wheels and shafts"""
    mats(S)
    p = {}
    if color:
        p.update(wh_cart_blue=mattem(S, color), wh_cart_blue2=mattem(S, _dim(color)))
    if second:
        p.update(wh_cart_red=mattem(S, second))
    put(S, made(("work", "mule_cart" if load else "mule_cart_bare"), _mule_cart, load), at, yaw, node, p)


def bicycle(S, at, yaw=0, node="bike", color="#2aa5a0"):
    """upright bicycle with a basket of flowers, a lamp, mudguards and a stand; it stands upright on its own"""
    mats(S)
    put(S, made(("small", "bicycle"), _bicycle), at, yaw, node, dict(PAINT=paintm(S, color)))


def wheelbarrow(S, at, yaw=0, node="barrow", load="leaves", color="#2f8f5a"):
    """load: leaves, mulch, soil, stones or None. The wheel is in front (+x); the pivot is the ground under it"""
    mats(S)
    put(S, made(("small", f"barrow_{load}"), _wheelbarrow, load), at, yaw, node, dict(PAINT=paintm(S, color)))


def handcart(S, at, yaw=0, node="handcart", load="stones", color="#3f6fa8"):
    """two-wheeled street cart, pushed by the bar behind (-x). load: stones, leaves, mulch, soil or None"""
    mats(S)
    put(S, made(("small", f"handcart_{load}"), _handcart, load), at, yaw, node, dict(PAINT=paintm(S, color)))


def car(S, at, yaw=0, kind="today", color=None, second=None, node=None):
    """any car by its kind: today, tourer15, tourer40 (open), sedan40, sedan30, coupe50, hatch, wagon (closed) or pickup.
    node=None: a still car, merged into the place; with a node name its wheels turn. Returns SPEC[kind]"""
    if kind in OPEN:
        open_car(S, at, yaw, node, kind, color)
    elif kind in CLOSED:
        closed_car(S, at, yaw, node, kind, color, second)
    elif kind == "pickup":
        pickup(S, at, yaw, node, color or "#e8e4d8")
    else:
        raise SystemExit(f"no car called {kind}; there are: {', '.join([*OPEN, *CLOSED, 'pickup'])}")
    return SPEC[kind]


def cart(S, at, yaw=0, kind="farm", node=None, load=True, color=None):
    """any cart by its kind: farm (two big wheels, shafts for an animal), hand (street cart with a push bar) or barrow (wheelbarrow).
    load=True: what it usually carries; False or None: empty; for hand and barrow also "leaves", "mulch", "soil" or "stones". Returns its SPEC entry"""
    if kind == "farm":
        mule_cart(S, at, yaw, node, bool(load), color)
        return SPEC["mule_cart"]
    if kind == "hand":
        handcart(S, at, yaw, node, "stones" if load is True else load or None, color or "#3f6fa8")
        return SPEC["handcart"]
    if kind == "barrow":
        wheelbarrow(S, at, yaw, node, "leaves" if load is True else load or None, color or "#2f8f5a")
        return SPEC["wheelbarrow"]
    raise SystemExit(f"no cart called {kind}; there are: farm, hand, barrow")


def roll(node, kind, speed=3.0, at=-5):
    """keys for the plan's "nodes" that turn the wheels of the vehicle `node` going at `speed` metres a second (negative = backwards).
    kind = a key of SPEC. roll("car", "today", 3.0) -> {"car_w0": [{"at": -5, "spin": [0, 0, -498.2]}], "car_w1": ...}"""
    q = SPEC[kind]
    v = round(-math.degrees(speed / q["r"]), 1)
    return {f"{node}_{w}": [dict(at=at, spin=[0, 0, v])] for w in q["wheels"]}
