"""A big V12 aircraft engine of the 1940s, a hero object, with its carburettor and porthole.

    import bigengine
    k = bigengine.engine(S, at=(0, 1.75, 0), rot=(0, 0, 0), node="engine", scale=1.0)

Own metres of the engine: x forward (the propeller shaft points to +x), y up, z = the engine's side that shows its porthole (+z).
The origin lies on the crankshaft in the middle of the engine, so `at` is that point: the lowest part (carburettor) is .57 below it,
the highest (rocker covers) .70 above it. The engine is 2.42 m long (x -1.23 to 1.19), about 1.1 m wide over the exhaust stubs.
Parts (only with a node name): <node>_fuel = the fuel and the float seen through the porthole, turns on z about the porthole's middle.
Every material name starts with be_.
"""
import math

import cv2
import numpy as np

import forge as F
import haulers as H
import tex as T
import wheels as W
from kit import Mesh, box, cyl, extrude, lathe, many, sphere, trs, tube
from snowkit import loft

PI = math.pi
TILT = 30.0                                                       # each cylinder bank leans this far from upright
SHAFT_Y = .16                                                     # the propeller shaft lies this far above the crankshaft
PORT = (-1.0, -.385, .272)                                        # middle of the porthole's glass; it looks to +z
PORT_R = .118                                                     # radius of the glass
CYL_X = [.605 - .204 * k for k in range(6)]                       # middle of the six cylinders of a bank, front to back
X0, X1 = -.56, .72                                                # the banks' length
COVER = (-1.215, -.785, -.565, -.205)                             # the carburettor: x0, x1, y0, y1
ELBOW = (-.988, -1.122, .080)                                     # the intake pipe: x where its bend begins at the blower, x of its upright leg on the carburettor, its radius
FUEL_IN = (-.30, -.47, .36)                                       # where the fuel line of the aircraft or the test stand is screwed on
UNION = (-.735, -.330, .13)                                       # the brass union on the carburettor


# ---------------------------------------------------------------- painted surfaces
def tex_cast(base="#b9bdc2", n=1024, seed=11, stain=.35):
    """sand-cast alloy: a fine grain, soft cloudy tones, a little oil in the hollows, a few file marks"""
    a, b, c = T.noise(n, 5, seed, 4), T.noise(n, 120, seed + 1, 2), T.noise(n, 16, seed + 2, 4)
    im = T.rgb(base) * (.94 + .07 * a + .09 * (b - .5))[..., None]
    k = (np.clip((c - .60) / .22, 0, 1) * stain * .30)[..., None]
    im = im * (1 - k) + T.rgb("#5d5347") * k
    return T.done(im + np.clip(T.strokes(n, 130, 46, 2, .4, 1.4, seed + 3), 0, 1)[..., None] * 10)


def tex_burnt(n=512, seed=21):
    """an exhaust stub, left = at the engine, right = the open end: straw, bronze, violet and blue heat colours, soot at the mouth"""
    x = np.linspace(0, 1, n)[None, :] + .10 * (T.noise(n, 5, seed, 4) - .5) + .03 * (T.noise(n, 40, seed + 1, 2) - .5)
    at = [-.1, .10, .26, .42, .54, .66, .80, .93, 1.1]
    col = np.array([T.rgb(c) for c in ("#8d7a68", "#b98a4e", "#c0783a", "#9a5038", "#7d4a72", "#4a5f9c", "#6f8ea6", "#7a6a58", "#39322f")])
    im = np.stack([np.interp(x, at, col[:, k]) for k in range(3)], 2)
    im *= (.90 + .2 * T.noise(n, 60, seed + 2, 3))[..., None]
    return T.done(im + np.clip(T.strokes(n, 60, 40, 2, 0, .3, seed + 3), 0, 1)[..., None] * 26)


def tex_braid(base="#c9b27a", n=256, k=16):
    """woven cover of an ignition lead or a hose"""
    y, x = np.mgrid[0:n, 0:n] / n
    a, b = (x + y) * k % 1, (x - y) * k % 1
    h = np.where(((np.floor((x + y) * k) + np.floor((x - y) * k)) % 2) == 0, np.sin(a * PI), np.sin(b * PI))
    return T.done(T.rgb(base) * (.62 + .46 * h)[..., None])


def mats(S):
    """every material of the engine; safe to call more than once"""
    if "be_alloy" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "be_" + name, fn, *a, **k)
    S.mat("be_alloy", "#ffffff", g("cast2", tex_cast, "#a4abb3"), .55, .36, .58, bump=.12)
    S.mat("be_alloy_dk", "#ffffff", g("cast2_dk", tex_cast, "#777e88", 1024, 12, .5), .55, .40, .55, bump=.12)
    S.mat("be_carb", "#ffffff", g("cast2_lt", tex_cast, "#b9bfc5", 1024, 13, .16), .55, .30, .60, bump=.10)
    S.mat("be_block", "#ffffff", g("block2", tex_cast, "#4f5c6e", 1024, 14, .22), .55, .38, .18, bump=.16)
    S.mat("be_hatch", "#ffffff", g("cast2_green", tex_cast, "#2c6a4c", 1024, 15, .30), .40, .32, .12, bump=.20)
    S.mat("be_black", "#22242b", rough=.24, metal=.10)
    S.mat("be_rib", "#454a55", rough=.22, metal=.25)
    S.mat("be_exh", "#ffffff", g("burnt", tex_burnt), 1.0, .34, .45)
    S.mat("be_braid", "#ffffff", g("braid", tex_braid), .10, .7, bump=.4)
    S.mat("be_loom", "#ffffff", g("braid_s", tex_braid, "#aab0b8"), .10, .42, .5, bump=.4)
    for n, c, r, m in (("be_steel", "#b6bdc5", .24, .85), ("be_steel_dk", "#7f8791", .34, .6), ("be_brass", "#cf9734", .22, .9), ("be_copper", "#cf7440", .24, .75), ("be_hose", "#9a3b28", .62, 0),
                       ("be_rubber", "#26252b", .7, 0), ("be_bakelite", "#7c2c1c", .28, 0), ("be_ceramic", "#f4ecd8", .25, 0), ("be_soot", "#17140f", .95, 0), ("be_plate", "#caa24c", .35, .5),
                       ("be_red", "#b9302a", .35, 0), ("be_chamber", "#8f7f68", .5, .2)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("be_fuel", "#f0a62c", rough=.16, emit=.22)
    S.mat("be_glass", "#cfe8ee", rough=.04, metal=.1, alpha=.16)
    S.mat("be_shine", "#ffffff", kind="flat", alpha=.5)


# ---------------------------------------------------------------- shapes
J = W.join


def slabx(poly, x0, x1, bev=.01):
    """a block along x with the outline poly = [(z, y), ...] and softened ends"""
    p = np.asarray(poly, float)
    c, h = (p.min(0) + p.max(0)) / 2, (p.max(0) - p.min(0)) / 2
    q = c + (p - c) * (1 - bev / np.maximum(h, 1e-6))
    ring = lambda x, r: np.c_[np.full(len(r), x), r[:, 1], r[:, 0]]
    R = [ring(x0, q), ring(x0 + bev, p), ring(x1 - bev, p), ring(x1, q)] if bev > 0 else [ring(x0, p), ring(x1, p)]
    return loft(R).outward(((x0 + x1) / 2, c[1], c[0]))


def round_hull(*discs, n=26):
    """outline round several discs (z, y, radius) in the z-y plane"""
    from scipy.spatial import ConvexHull
    a = np.linspace(0, 2 * PI, n, endpoint=False)
    p = np.vstack([np.c_[z + r * np.cos(a), y + r * np.sin(a)] for z, y, r in discs])
    return p[ConvexHull(p).vertices]


def circle_x(x, y, z, r, n, a0=0.0):
    """n points on a ring round the x axis"""
    a = a0 + np.arange(n) * 2 * PI / n
    return [(x, y + r * math.cos(q), z + r * math.sin(q)) for q in a]


def nuts_x(pts, r=.013):
    """nuts whose axis lies along x"""
    return H.nuts(pts, r, (0, 0, -90))


def bend(pts, r, n=7, seg=10, caps=False):
    """a smooth round pipe through a few points"""
    return tube(W.crv(pts, n), r, seg, caps)


def clip_x(at, r, w=.018, rot=(0, 0, 0)):
    """a hose clip: a thin band and its screw, axis along x"""
    m = W.xlathe([(r, -w / 2), (r + .004, -w / 2), (r + .004, w / 2), (r, w / 2)], 18) + box(.014, .018, .026, .003, False).move((0, r + .008, 0))
    return m.move(rot=rot).move(at)


def along(m, p, d):
    """sets a mesh made along +x at p so that it points along d"""
    d = np.asarray(d, float)
    return W.turn(m, np.asarray(p, float), d, (0, 1, 0) if abs(d[1]) < .92 * np.linalg.norm(d) else (1, 0, 0))


def hexunion(r=.030, L=.07):
    """a brass pipe union along +x from 0: a hexagon nut, a collar and a smaller nut"""
    a = lambda q, x0, x1, s: cyl(q, x1 - x0, None, s).move(rot=(0, 0, -90)).move((x0, 0, 0))
    return a(r * .8, 0, L * .22, 14) + a(r, L * .22, L * .62, 6) + a(r * .72, L * .62, L * .74, 14) + a(r * .84, L * .74, L, 6)


class Rec:
    """collects pieces in the engine's own metres"""

    def __init__(s):
        s.p, s.k = [], {}

    def add(s, m, mat, part=None, shadow=True):
        s.p.append((m, mat, part, shadow))

    def pair(s, m, mat, shadow=True):
        """a piece made for the +z side, and its mirror image on the other side"""
        s.add(m + m.move(scale=(1, 1, -1)), mat, shadow=shadow)

    def bank(s, m, mat, shadow=True, both=True):
        """a piece made in a bank's own metres (y away from the crankshaft, +z outward), set on both banks"""
        q = m.move(rot=(TILT, 0, 0))
        (s.pair if both else s.add)(q, mat, shadow=shadow)


def of_bank(p, s=1):
    """a point of a bank (x, y away from the crankshaft, z outward) in the engine's metres; s = 1: the bank on the +z side"""
    a = math.radians(TILT)
    x, y, z = p
    return (x, y * math.cos(a) - z * math.sin(a), s * (y * math.sin(a) + z * math.cos(a)))


# ---------------------------------------------------------------- the engine, group by group
def _case(R):
    """crankcase with its ribs, the split flange, the sump, engine feet"""
    up = W.rpoly([(-.30, -.045), (.30, -.045), (.30, .05), (.245, .10), (.03, .235), (-.03, .235), (-.245, .10), (-.30, .05)], [.004, .004, .03, .03, .02, .02, .03, .03], 4)
    R.add(slabx(up, -.62, .76, .014), "be_alloy")
    rib = W.rpoly([(-.318, -.045), (.318, -.045), (.318, .06), (.255, .112), (-.255, .112), (-.318, .06)], [.004, .004, .03, .03, .03, .03], 3)
    xs = [.707 - .204 * k for k in range(7)]
    R.add(J([slabx(rib, x - .016, x + .016, .006) for x in xs]), "be_alloy")
    R.add(slabx(W.rpoly([(-.345, -.064), (.345, -.064), (.345, -.034), (-.345, -.034)], .006, 3), -.63, .77, .006), "be_alloy")
    side = [(x, y, z) for x in np.linspace(-.60, .74, 15) for y in (-.030,) for z in (-.332, .332)]
    R.add(H.nuts(side, .0125, (0, 0, 0)) + H.nuts([(x, -.070, z) for x, _, z in side], .0125, (180, 0, 0)), "be_steel")
    cross = [(x, .012, s * .318) for x in xs for s in (-1, 1)]    # the bolts that hold the main bearings from the side
    R.add(many(H.NUT, [(p, (90 if p[2] > 0 else -90, 0, 0), .017) for p in cross]), "be_steel")
    R.add(many(lathe([(.026, 0), (.026, .004), (.018, .006), (.001, .006)], 12), [((p[0], p[1], p[2] - .001 * np.sign(p[2])), (90 if p[2] > 0 else -90, 0, 0), 1.0) for p in cross]), "be_alloy_dk")
    # the lower half: a deep sump behind, a shallow part in front
    deep = W.rpoly([(-.285, -.05), (-.275, -.20), (-.165, -.375), (.165, -.375), (.275, -.20), (.285, -.05)], [.004, .05, .06, .06, .05, .004], 4)
    flat = W.rpoly([(-.285, -.05), (-.27, -.17), (-.17, -.265), (.17, -.265), (.27, -.17), (.285, -.05)], [.004, .05, .05, .05, .05, .004], 4)
    R.add(slabx(deep, -.60, .20, .02) + slabx(flat, .18, .74, .02), "be_alloy_dk")
    R.add(J([slabx(deep * [1.03, 1.02], x - .010, x + .010, .004) for x in (-.50, -.30, -.10, .10)] + [slabx(flat * [1.035, 1.03], x - .010, x + .010, .004) for x in (.30, .50, .66)]), "be_alloy_dk")
    R.add(J([box(.70, .035, .012, .004).move((-.20, -.405, z)) for z in np.linspace(-.13, .13, 7)]), "be_alloy_dk")
    R.add(cyl(.030, .030, None, 6).move((.02, -.40, .0)) + W.xlathe([(.055, 0), (.055, .02), (.001, .02)], 16).move(rot=(0, 0, -90)).move((.02, -.375, 0)), "be_brass")
    # feet: four cast brackets with rubber blocks between two plates
    foot = extrude(W.rpoly([(.30, -.005), (.30, -.085), (.40, -.112), (.505, -.112), (.505, -.085), (.42, -.060)], .006, 2), .10).move(rot=(0, -90, 0))
    foot = foot if foot.v[:, 2].mean() > 0 else foot.move(scale=(1, 1, -1))
    for x in (-.34, .46):
        R.pair(foot.move((x, 0, 0)), "be_alloy")
        R.pair(J([box(.014, .07, .16, .003, False).move((x + d, -.068, .375), (18, 0, 0)) for d in (-.035, .035)]), "be_alloy")
        R.pair(box(.13, .022, .10, .004).move((x, -.134, .455)), "be_rubber")
        R.pair(H.nuts([(x - .035, -.088, .455), (x + .035, -.088, .455)], .014, (0, 0, 0)), "be_steel")


def _front(R):
    """reduction gear case, the round nose with its ribs, the splined propeller shaft, the coolant pump below and the header tank above"""
    y = SHAFT_Y
    R.add(slabx(round_hull((0, -.02, .235), (0, y, .262)), .755, .785, .006), "be_alloy")
    R.add(slabx(round_hull((0, -.02, .205), (0, y, .235)), .78, .93, .035), "be_alloy")
    pts = round_hull((0, -.02, .222), (0, y, .249), n=20)
    R.add(nuts_x([(.785, p[1], p[0]) for p in W.dense(pts, .075, True)], .0125), "be_steel")
    R.add(W.xlathe([(.205, .90), (.205, .935), (.198, .945), (.182, .955), (.130, 1.005), (.112, 1.03), (.105, 1.035), (.082, 1.035)], 36).move((0, y, 0)), "be_alloy")
    R.add(nuts_x(circle_x(.944, y, 0, .190, 14), .0115), "be_steel")
    fin = extrude([(.945, .176), (.945, .19), (1.008, .134), (1.02, .118), (1.0, .11)], .012)
    R.add(J([fin.move(rot=(a, 0, 0)).move((0, y, 0)) for a in np.arange(12) * 30 + 15]), "be_alloy")
    R.add(W.xlathe([(.088, 1.028), (.088, 1.040), (.074, 1.046), (.064, 1.046)], 28).move((0, y, 0)), "be_steel_dk")
    R.add(W.xlathe([(.062, 1.02), (.062, 1.10), (.052, 1.104), (.052, 1.172), (.046, 1.18), (.024, 1.18), (.020, 1.15), (.001, 1.15)], 26).move((0, y, 0)), "be_steel")
    a = np.arange(18) * 20
    R.add(J([box(.058, .008, .010, .002, False).move((1.072, .062, 0)).move(rot=(q, 0, 0)).move((0, y, 0)) for q in a]), "be_steel")
    # the pump that drives the cooling water, and its two pipes to the banks
    R.add(W.xlathe([(.001, .70), (.075, .70), (.105, .72), (.108, .79), (.09, .82), (.045, .83), (.040, .86), (.001, .86)], 24).move((0, -.285, 0)), "be_alloy")
    R.add(nuts_x(circle_x(.818, -.285, 0, .088, 8), .009), "be_steel")
    pipe = W.crv([(.755, -.27, .085), (.765, -.26, .20), (.765, -.17, .335), (.755, -.02, .392), (.735, .075, .380), (.70, .115, .330)], 7)
    R.pair(tube(pipe, .030, 12, False), "be_steel_dk")
    k = len(pipe)
    R.pair(tube(pipe[int(k * .30):int(k * .48)], .037, 12), "be_hose")
    for j in (int(k * .33), int(k * .45)):
        R.pair(along(clip_x((0, 0, 0), .037, .014), pipe[j], pipe[j + 1] - pipe[j - 1]), "be_steel")
    R.pair(along(W.xlathe([(.050, 0), (.050, .016), (.032, .020)], 16), of_bank((.727, .255, .02)), (1, 0, 0)), "be_alloy")
    # the header tank of the cooling water over the gear case
    zl = lambda prof, seg=24: W.zlathe(prof, seg)
    R.add(zl([(.001, -.250), (.050, -.245), (.082, -.222), (.092, -.185), (.092, .185), (.082, .222), (.050, .245), (.001, .250)], 28).move((.855, .545, 0)), "be_copper")
    R.add(J([zl([(.092, -.013), (.098, -.011), (.098, .011), (.092, .013)], 28).move((.855, .545, z)) for z in (-.15, .15)]), "be_steel")
    R.add(J([box(.034, .24, .020, .004).move((.855, .345, z), (0, 0, 0)) for z in (-.15, .15)]), "be_steel_dk")
    R.add(lathe([(.034, 0), (.034, .028), (.050, .030), (.050, .052), (.044, .060), (.018, .062), (.016, .074), (.001, .076)], 18).move((.855, .632, 0)) + J([box(.012, .02, .012, .003).move((.855 + .05 * math.cos(q), .664, .05 * math.sin(q))) for q in np.arange(8) * PI / 4]), "be_brass")
    for s in (1, -1):
        a, b = np.array(of_bank((.735, .535, .0), s)), np.array([.852, .545, s * .243])
        path = W.crv([a, a + [.055, 0, 0], (a + b) / 2 + [.060, .012, 0], b + [0, 0, s * .05], b], 6)
        R.add(tube(path, .030, 12, False), "be_steel_dk")
        R.add(tube(path[8:16], .037, 12), "be_hose")
        R.add(along(W.xlathe([(.052, -.012), (.052, .012), (.032, .018)], 16), a, (1, 0, 0)), "be_alloy")


def _banks(R):
    """cylinder blocks, heads, exhaust stubs, plugs and their leads, black rocker covers"""
    lo = [(-.140, .172), (.140, .172), (.140, .212), (.124, .222), (.124, .492), (-.124, .492), (-.124, .222), (-.140, .212)]
    R.bank(slabx(lo, X0, X1, .010), "be_block")
    R.bank(slabx([(-.142, .488), (.142, .488), (.142, .520), (.134, .526), (.134, .588), (-.134, .588), (-.134, .526), (-.142, .520)], X0 - .008, X1 + .008, .008), "be_block")
    R.bank(H.nuts([(x, .211, z) for x in np.linspace(X0 + .03, X1 - .03, 13) for z in (.133,)], .011, (0, 0, 0)), "be_steel")
    for x in [.707 - .204 * k for k in range(7)]:                 # pillars between the cylinders
        x = min(max(x, X0 + .022), X1 - .022)
        R.bank(box(.030, .262, .030, .010).move((x, .224, .124)), "be_block")
    pan, plug, stud = [], [], []
    for x in CYL_X:
        pan.append(box(.142, .112, .024, .009).move((x, .236, .126)))
        plug.append(W.zlathe([(.043, .136), (.043, .146), (.036, .150), (.030, .144), (.001, .143)], 20).move((x, .292, 0)))
        stud += [(x + d, .292, .151) for d in (-.056, .056)]
    R.bank(J(pan), "be_block")
    R.bank(J(plug), "be_alloy")
    R.bank(H.nuts(stud, .009), "be_steel")
    # end plates of the blocks
    for x, d in ((X1 + .002, 1), (X0 - .002, -1)):
        R.bank(box(.012, .20, .17, .004, False).move((x, .355, 0)), "be_alloy")
        R.bank(nuts_x([(x + d * .004, .355 + a, b) for a in (-.08, 0, .08) for b in (-.070, .070)], .010), "be_steel")
    # exhaust: a flange with four nuts, a bent stub with a flattened open mouth
    flange, fn = box(.128, .094, .014, .004, False), []
    a = np.linspace(0, 2 * PI, 18, endpoint=False)
    path = W.crv([(0, .552, .134), (-.006, .555, .172), (-.036, .562, .212), (-.092, .570, .240), (-.176, .578, .256)], 5)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    f = np.linspace(0, 1, len(path))
    rings, inner = [], []
    for p, d, q in zip(path, t, f):
        u = np.array([0, 1.0, 0]) - d * d[1]
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        up, wd = .040 + .012 * q, .040 - .014 * q
        rings.append(p + np.outer(np.cos(a) * up, u) + np.outer(np.sin(a) * wd, w))
        inner.append(p + np.outer(np.cos(a) * (up - .006), u) + np.outer(np.sin(a) * (wd - .006), w))
    stub = loft(rings, caps=False)
    stub.uv = np.stack([np.repeat(f[:, None], len(a) + 1, 1), np.repeat(np.linspace(0, 1, len(a) + 1)[None], len(f), 0)], 2).reshape(-1, 2)
    stub = stub.outward(path[len(path) // 2])
    if np.sum((stub.v - np.repeat(path, len(a) + 1, 0)) * stub.n) < 0:
        stub = Mesh(stub.v, stub.i[:, ::-1], -stub.n, stub.uv)
    hole = loft(inner[-6:], caps=False)
    if np.sum((hole.v - np.repeat(path[-6:], len(a) + 1, 0)) * hole.n) > 0:
        hole = Mesh(hole.v, hole.i[:, ::-1], -hole.n, hole.uv)
    disc = Mesh(np.vstack([path[-6], inner[-6]]), [[0, 1 + k, 1 + (k + 1) % len(a)] for k in range(len(a))])
    lip = tube(np.vstack([(rings[-1] + inner[-1]) / 2, (rings[-1] + inner[-1])[:2] / 2]), .0055, 5, False)
    lip.uv = np.full((len(lip.v), 2), (.90, .5))
    for x in CYL_X:
        R.bank(flange.move((x, .552, .139)), "be_steel_dk")
        fn += [(x + i, .552 + j, .149) for i in (-.050, .050) for j in (-.032, .032)]
        R.bank(stub.move((x, 0, 0)) + lip.move((x, 0, 0)), "be_exh")
        R.bank(hole.move((x, 0, 0)) + disc.move((x, 0, 0)) + Mesh(disc.v, disc.i[:, ::-1]).move((x, 0, 0)), "be_soot", shadow=False)
    R.bank(H.nuts(fn, .0095), "be_brass")
    # the ignition loom: a braided pipe along the head, a lead to every plug
    yl, zl = .408, .163
    R.bank(tube([(X0 - .05, yl, zl), (X1 - .03, yl, zl)], .0165, 12), "be_loom")
    R.bank(J([box(.020, .050, .030, .004, False).move((x, yl, zl - .016)) for x in [.655 - .204 * k for k in range(6)]]), "be_steel")
    lead, elbow, pot, hexa = [], [], [], []
    for x in CYL_X:
        for dx in (-.048, .066):
            p = np.array([x + dx, .462, .138])
            d = np.array([0, -.30, .954])
            pot.append(along(W.xlathe([(.012, 0), (.013, .010), (.010, .018), (.010, .030)], 10), p, d))
            hexa.append(along(cyl(.0165, .012, None, 6).move(rot=(0, 0, -90)), p - d * .012, d))
            e = p + d * .030
            elbow.append(tube([e, e + d * .016, e + d * .024 + [0, -.012, 0]], .0125, 8))
            lead.append(bend([e + d * .022 + [0, -.008, 0], e + [dx * .15, -.036, .018], (x + dx * .7, yl, zl + .010)], .0068, 5, 6))
    R.bank(J(lead), "be_braid")
    R.bank(J(elbow), "be_brass")
    R.bank(J(pot), "be_ceramic")
    R.bank(J(hexa), "be_steel")
    # the black rocker covers: a skirt with a row of bolts, a domed top with raised ribs
    sec = W.rpoly([(-.142, .586), (.142, .586), (.142, .612), (.124, .618), (.118, .672), (.086, .716), (-.086, .716), (-.118, .672), (-.124, .618), (-.142, .612)], [.002, .002, .006, .006, .034, .040, .040, .034, .006, .006], 4)
    a, b = X0 - .030, X1 + .022
    R.bank(slabx(sec, a, b, .022), "be_black")
    top = np.array([p for p in sec if p[1] > .640])
    top = top[np.argsort(top[:, 0])]

    def hoop(x, w, h):
        """a raised rib across the cover at x, w wide, h high"""
        n = top - [0, .60]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        o, i = top + n * h, top - n * .012
        poly = np.vstack([o, i[::-1]])
        r = lambda x_, q: np.c_[np.full(len(q), x_), q[:, 1], q[:, 0]]
        m = loft([r(x - w / 2, poly), r(x + w / 2, poly)], caps=False)
        f = extrude(poly, w).move(rot=(0, -90, 0))
        f = f.move((x - (f.v[:, 0].min() + f.v[:, 0].max()) / 2, 0, 0))
        del m
        return f
    R.bank(J([hoop(x, .020, .010) for x in (a + .045, (a + b) / 2, b - .045)]), "be_rib")
    ribs = []
    for z in np.linspace(-.066, .066, 6):                         # the long ribs between them
        for u, v in ((a + .058, (a + b) / 2 - .014), ((a + b) / 2 + .014, b - .058)):
            ribs.append(box(v - u, .013, .010, .003).move(((u + v) / 2, .7135, z)))
    R.bank(J(ribs), "be_rib")
    xs = np.linspace(a + .035, b - .035, 12)
    dome = lathe([(.0125, 0), (.0125, .006), (.009, .008), (.009, .014), (.005, .019), (.001, .020)], 10)
    R.bank(many(dome, [((x, .611, s * .1325), (0, 0, 0), 1.0) for x in xs for s in (-1, 1)]), "be_brass")
    R.bank(lathe([(.026, 0), (.026, .020), (.034, .022), (.034, .040), (.028, .046), (.001, .047)], 18).move((b - .12, .712, 0)), "be_brass", both=False)      # oil filler on one bank
    R.bank(J([W.xlathe([(.018, 0), (.018, .012), (.011, .016), (.011, .034)], 12).move((b - .004, .650, z)) for z in (-.045, .045)]), "be_steel")


def _valley(R):
    """between the banks: the induction pipe with six pairs of branches, primer pipe, flame-trap covers"""
    y = .478
    R.add(W.xlathe([(.001, .655), (.040, .650), (.068, .630), (.080, .595), (.080, -.60)][::-1], 24).move((0, y, 0)), "be_alloy")
    for x in CYL_X:
        m = bend([(x, y + .02, .050), (x, y + .055, .095), (x, y + .045, .150)], .031, 4, 12)
        R.pair(m, "be_alloy")
        R.pair(clip_x((0, 0, 0), .0315, .014).move(rot=(0, 90, 0)).move((x, y + .056, .098), (10, 0, 0)), "be_steel")
        R.add(W.xlathe([(.0805, -.010), (.087, -.008), (.087, .008), (.0805, .010)], 24).move((x - .10, y, 0)), "be_alloy")
    R.add(box(1.06, .022, .056, .005).move((.02, y + .072, 0)), "be_alloy_dk")
    R.add(H.nuts([(x, y + .095, z) for x in np.linspace(-.46, .50, 9) for z in (-.018, .018)], .008, (0, 0, 0)), "be_brass")
    R.add(tube([(-.60, y + .128, 0), (.56, y + .128, 0)], .008, 8), "be_copper")
    for x in CYL_X:
        R.add(many(cyl(.0135, .026, None, 6), [((x + .04, y + .115, 0), (0, 0, 0), 1.0)]), "be_brass")
        R.pair(bend([(x + .04, y + .130, .008), (x + .04, y + .150, .06), (x + .04, y + .110, .128)], .0052, 4, 6), "be_copper")


def _back(R):
    """gear case, supercharger with its ribbed snail housing, the elbow to the carburettor, magnetos with their looms, generator, starter, oil and fuel pumps"""
    R.add(slabx(round_hull((0, -.05, .27), (0, .27, .205)), -.700, -.605, .012), "be_alloy")
    R.add(slabx(round_hull((0, -.05, .295), (0, .27, .230)), -.655, -.632, .005), "be_alloy")
    pts = W.dense(round_hull((0, -.05, .283), (0, .27, .218), n=20), .078, True)
    R.add(nuts_x([(-.630, p[1], p[0]) for p in pts] + [(-.665, p[1], p[0]) for p in pts], .011), "be_steel")
    # the snail: a round body whose radius grows round the shaft and runs into the pipe to the banks
    y = .085
    prof = [(.150, -.700), (.255, -.705), (.300, -.725), (.322, -.765), (.322, -.815), (.300, -.860), (.255, -.885), (.215, -.892)]
    n = 48
    ang = np.linspace(0, 2 * PI, n + 1)
    grow = .90 + .20 * ang / (2 * PI)                             # begins and ends at the top
    P = np.array([[(x, y + r * g_ * math.cos(a), -r * g_ * math.sin(a)) for a, g_ in zip(ang, grow)] for r, x in prof])
    m = loft([p for p in P], close=False, caps=False)
    if np.sum((m.v - [-.80, y, 0]) * m.n) < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    R.add(m, "be_alloy")
    for a in np.arange(14) * 2 * PI / 14 + .22:                   # ribs over the snail
        k = .90 + .20 * a / (2 * PI)
        q = [(r * k + .012, x) for r, x in prof[1:-1]]
        poly = [(x, r) for r, x in q] + [(x, r - .024) for r, x in q[::-1]]
        R.add(extrude(poly, .013).move(rot=(math.degrees(-a), 0, 0)).move((0, y, 0)), "be_alloy")
    R.add(W.xlathe([(.262, -.715), (.262, -.690), (.150, -.688)], 40).move((0, y, 0)), "be_alloy")
    R.add(W.xlathe([(.001, -.965), (.110, -.962), (.120, -.950), (.128, -.925), (.205, -.915), (.222, -.908), (.222, -.888), (.215, -.885)], 40).move((0, y, 0)), "be_alloy_dk")
    R.add(many(H.NUT, [(p, (0, 0, 90), .0115) for p in circle_x(-.908, y, 0, .206, 16)]), "be_steel")
    R.add(J([box(.030, .080, .012, .004, False).move((-.932, .158, 0)).move(rot=(a, 0, 0)).move((0, y, 0)) for a in np.arange(12) * 30 + 15]), "be_alloy_dk")
    out = W.crv([(-.790, y + .250, .055), (-.800, y + .345, .030), (-.770, .478, .006), (-.690, .485, 0), (-.590, .478, 0)], 7)
    R.add(tube(out, np.linspace(.092, .080, len(out)), 18, False), "be_alloy")
    R.add(clip_x((-.632, .480, 0), .084, .020) + clip_x((-.590, .478, 0), .084, .020), "be_steel")
    R.add(tube([(-.640, .480, 0), (-.582, .478, 0)], .084, 18), "be_hose")
    # the elbow from the carburettor up into the middle of the supercharger: a true quarter bend, both ends run on into their sockets, a clamp on each joint
    xs, xe, r = ELBOW
    R_, n = xs - xe, 18
    q = np.linspace(0, PI / 2, n + 1)
    el = np.vstack([[(x, y, 0) for x in np.linspace(-.952, xs, 4)[:-1]], np.c_[xs - R_ * np.sin(q), y - R_ + R_ * np.cos(q), q * 0], [(xe, v, 0) for v in np.linspace(y - R_, COVER[3] + .050, 8)[1:]]])
    R.add(tube(el, r, 30, False), "be_alloy")
    R.add(W.xlathe([(r - .003, -.990), (r + .014, -.988), (r + .018, -.977), (.127, -.974), (.128, -.971), (.128, -.953), (r, -.950)], 34).move((0, y, 0)), "be_alloy")
    R.add(many(H.NUT, [(p, (0, 0, 90), .010) for p in circle_x(-.974, y, 0, .113, 10, .3)]), "be_steel")
    band = [(r - .002, -.013), (r + .007, -.013), (r + .009, -.010), (r + .009, .010), (r + .007, .013), (r - .002, .013)]
    lug = J([box(.012, .026, .024, .003, False).move((s * .011, 0, r + .017)) for s in (-1, 1)]), cyl(.0055, .060, None, 8).move((0, -.030, 0)).move(rot=(0, 0, 90)).move((0, 0, r + .019)) + H.nuts([(.018, 0, r + .019)], .0095, (0, 0, -90)) + H.nuts([(-.018, 0, r + .019)], .0095, (0, 0, 90))
    for m, mt in ((lathe(band, 34), "be_steel"), (lug[0], "be_steel"), (lug[1], "be_brass")):
        R.add(m.move((xe, COVER[3] + .104, 0)) + m.move(rot=(0, 0, 90)).move((xs - .016, y, 0)), mt)
    p = np.array([xs - R_ * math.sin(PI / 4), y - R_ + R_ * math.cos(PI / 4), 0])                       # a boss with a brass plug on its cheek
    R.add(along(W.xlathe([(.026, -.02), (.026, .004), (.020, .010), (.001, .010)], 18), p + [0, 0, r - .004], (0, 0, 1)), "be_alloy")
    R.add(along(W.xlathe([(.014, 0), (.014, .012), (.001, .014)], 6), p + [0, 0, r + .005], (0, 0, 1)), "be_brass")
    # two magnetos with red-brown caps and the leads that run into the looms
    for s in (1, -1):
        c = np.array([-.745, .225, s * .372])
        R.add(W.xlathe([(.001, -.115), (.050, -.115), (.066, -.100), (.070, -.04), (.070, .052), (.060, .070), (.001, .070)], 22).move(c), "be_steel_dk")
        R.add(J([W.xlathe([(.070, q - .004), (.075, q - .002), (.075, q + .002), (.070, q + .004)], 22).move(c) for q in (-.03, 0, .03)]), "be_steel")
        R.add(W.xlathe([(.001, -.185), (.052, -.182), (.074, -.165), (.080, -.140), (.080, -.112), (.060, -.110)], 22).move(c), "be_bakelite")
        R.add(cyl(.042, .10, None, 16).move((0, 0, 0), (90, 0, 0)).move(c + [.02, 0, -s * .05 - .05]), "be_alloy")
        R.add(box(.10, .024, .10, .005).move(c + [.0, -.090, -s * .02]), "be_alloy")
        end = np.array(of_bank((X0 - .045, .408, .163), s))
        tw, ld = [], []
        for j, a in enumerate(np.arange(7) * 2 * PI / 7 + .3):
            p = c + [-.176, .052 * math.cos(a), .052 * math.sin(a)]
            tw.append(along(W.xlathe([(.013, 0), (.012, .016), (.008, .018), (.001, .018)], 8), p, (-1, 0, 0)))
            o = np.array([0, .006 * math.cos(a), .006 * math.sin(a)])
            ld.append(bend([p + [-.012, 0, 0], p + [-.034, .012 * math.cos(a), s * .010 + .012 * math.sin(a)], c + [-.150, .100, s * .050] + o * 2, c + [-.030, .108, s * .030] + o, end + o], .0066, 5, 6))
        R.add(J(tw), "be_bakelite")
        R.add(J(ld), "be_braid")
        R.add(along(W.xlathe([(.024, -.012), (.024, .030), (.018, .034)], 12), end - [.02, 0, 0], (1, 0, 0)), "be_brass")
    # generator low on the porthole side, starter on the other
    for s, r, L, mat in ((1, .074, .24, "be_black"), (-1, .066, .30, "be_steel_dk")):
        c = np.array([-.52 if s > 0 else -.50, -.150, s * .372])
        R.add(W.xlathe([(.001, -L / 2), (r * .8, -L / 2), (r, -L / 2 + .015), (r, L / 2 - .015), (r * .8, L / 2), (.001, L / 2)], 22).move(c), mat)
        R.add(J([W.xlathe([(r, q - .010), (r + .006, q - .008), (r + .006, q + .008), (r, q + .010)], 22).move(c) for q in (-L * .33, L * .33)]), "be_steel")
        R.add(J([box(L * .42, .005, .010, .002, False).move((0, r, 0)).move(rot=(a, 0, 0)).move(c) for a in np.arange(12) * 30]), mat)
        R.add(cyl(.030, .022, None, 14).move((0, 0, 0), (0, 0, 90)).move(c + [-L / 2, 0, 0]), "be_brass")
        R.add(box(.10, .030, .11, .005).move(c + [.02, .055, -s * .05]), "be_alloy")
    # copper oil pipes up to the covers, a brass pump on the gear case
    R.pair(bend([(-.620, -.02, .285), (-.640, .10, .315), (-.630, .30, .250), (-.615, .52, .285), (-.610, .575, .322), of_bank((X0 - .034, .665, 0))], .0085, 6, 8), "be_copper")
    R.pair(along(hexunion(.018, .040), of_bank((X0 - .030, .665, 0)), (-1, 0, 0)), "be_brass")
    R.pair(along(hexunion(.018, .040), (-.618, -.045, .270), (0, .5, 1)), "be_brass")


def _filter(R):
    """oil filter with fins and a brass cap, its pipes; a blank brass plate with four rivets"""
    c = np.array([.47, -.40, .30])
    R.add(lathe([(.001, 0), (.040, 0), (.060, .012), (.064, .03), (.064, .170), (.058, .186), (.001, .186)], 22).move(c), "be_black")
    R.add(J([lathe([(.064, q), (.070, q + .003), (.070, q + .007), (.064, q + .010)], 22).move(c) for q in np.linspace(.04, .15, 6)]), "be_steel")
    R.add(lathe([(.001, -.022), (.020, -.022), (.022, -.004), (.034, 0), (.034, .006)], 6).move(c), "be_brass")
    R.add(box(.10, .05, .13, .008).move(c + [0, .176, -.04]), "be_alloy")
    for d in (-1, 1):
        R.add(along(hexunion(.022, .045), c + [d * .045, .200, 0], (d, 0, 0)), "be_brass")
    R.add(bend([c + [-.085, .200, 0], c + [-.150, .196, .005], c + [-.185, .160, -.030], c + [-.190, .100, -.110], c + [-.230, .085, -.150], c + [-.272, .085, -.155]], .011, 6, 8), "be_copper")
    R.add(along(hexunion(.020, .040), c + [-.268, .085, -.155], (1, 0, 0)), "be_brass")                    # into the deep sump
    R.add(bend([c + [.085, .200, 0], c + [.130, .202, .010], c + [.165, .235, .026], c + [.170, .300, .030], c + [.170, .330, .030]], .011, 6, 8), "be_copper")
    R.add(along(hexunion(.020, .040), c + [.170, .338, .030], (0, -1, 0)), "be_brass")                      # into the split flange
    R.add(box(.150, .078, .006, .002, False).move((-.137, -.155, .283), (-12, 0, 0)), "be_plate")
    R.add(H.studs([(-.137 + i * .066, -.155 + j * .030, .287 - j * .006) for i in (-1, 1) for j in (-1, 1)], .005), "be_steel")
    R.add(J([box(.10 - .02 * k, .005, .004, .001, False).move((-.137, -.137 - .015 * k, .2865 - .0032 * -k), (-12, 0, 0)) for k in range(4)]), "be_brass")


def sq(half, n=3.2, m=56):
    """a square with round corners as a closed line round 0, 0: half = half its width; n = 2 would be a circle"""
    a = (np.arange(m) + .5) * 2 * PI / m
    r = half / (np.abs(np.cos(a)) ** n + np.abs(np.sin(a)) ** n) ** (1 / n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def _hatch(R, px, py):
    """the window of the float chamber, a small cast hatch painted bottle green: a flange with four big bolts, a raised rim, a hinge on the left, a swing bolt with a wing nut on the right (the same one stands large in carb.py)"""
    from kit import sheet
    h = PORT_R

    def rings(rows, mat):
        V = np.array([np.c_[sq(a, n) + [px, py], np.full(56, z)] for a, n, z in rows])
        m = sheet(np.concatenate([V, V[:, :1]], 1))
        c = m.v[m.i].mean(1) - [px, py, 0]
        k = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
        inner = rows[0][0] == rows[-1][0] and rows[0][2] > rows[-1][2]
        want = -c * [1, 1, 0] if inner else c * [1, 1, 0] * (rows[0][0] == rows[-1][0]) + [0, 0, 1e-3 + (rows[0][0] != rows[-1][0])]
        if (k * want).sum() < 0:
            m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
        R.add(m, mat)
    rings([(h + .040, 4.2, .222), (h + .040, 4.2, .243)], "be_hatch")
    rings([(h + .040, 4.2, .243), (h + .036, 4.2, .247)], "be_steel_dk")
    rings([(h + .036, 4.2, .247), (h + .013, 3.2, .247)], "be_hatch")
    rings([(h + .013, 3.2, .247), (h + .011, 3.2, .260)], "be_hatch")
    rings([(h + .011, 3.2, .260), (h + .007, 3.2, .264)], "be_steel_dk")
    rings([(h + .007, 3.2, .264), (h - .003, 3.2, .264)], "be_hatch")
    rings([(h - .003, 3.2, .264), (h - .003, 3.2, .205)], "be_hatch")
    c = h * 1.03
    R.add(H.nuts([(px + sx * c * .985, py + sy * c * .985, .247) for sx in (-1, 1) for sy in (-1, 1)], .0135), "be_steel")
    R.add(cyl(.006, .19, None, 10).move((px - h - .050, py - .095, .250)), "be_steel")
    R.add(J([cyl(.0125, .046, None, 14).move((px - h - .050, py + s * .055 - .023, .250)) for s in (-1, 1)] + [box(.060, .026, .010, .003).move((px - h - .022, py + s * .055 - .013, .252)) for s in (-1, 1)]), "be_hatch")
    R.add(box(.052, .034, .018, .004).move((px + h + .030, py - .017, .256)), "be_hatch")
    R.add(cyl(.0065, .050, None, 10).move(rot=(90, 0, 0)).move((px + h + .048, py, .235)) + W.zlathe([(.016, .262), (.016, .266), (.001, .267)], 16).move((px + h + .048, py, 0)), "be_steel")
    R.add(W.zlathe([(.0125, .266), (.0105, .280), (.007, .284), (.001, .285)], 14).move((px + h + .048, py, 0)) + J([W.zlathe([(.0125, -.0035), (.0125, .0035), (.001, .0045)], 14).move(rot=(0, 70, 0)).move((px + h + .048 + s * .017 * .5, py + s * .017, .281)) for s in (-1, 1)]), "be_brass")


def _carb(R, node):
    """the carburettor: a cast aluminium box with ribs, a bolted lid, a square hatch window in a green cast frame, the fuel union and pipe. Behind the glass lies a round chamber with fuel and a brass float"""
    x0, x1, y0, y1 = COVER
    px, py, pz = PORT
    zf, zb = .225, -.225
    out = W.rpoly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], .040, 5)
    a = np.linspace(0, 2 * PI, 40, endpoint=False)
    hole = sq(PORT_R + .004) + [px, py]
    d = zf - .012 + .03
    R.add(F.holed(out, [hole], d).move((0, 0, -.03 + d / 2)), "be_carb")
    small = W.rpoly([(x0 + .012, y0 + .012), (x1 - .012, y0 + .012), (x1 - .012, y1 - .012), (x0 + .012, y1 - .012)], .032, 5)
    R.add(F.holed(small, [hole], .012).move((0, 0, zf - .006)), "be_carb")                   # the stepped front edge
    R.add(extrude(out, -.03 - zb - .012).move((0, 0, (zb + .012 - .03) / 2)) + extrude(small, .012).move((0, 0, zb + .006)), "be_carb")
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # flanges and ribs that stand out from the sides
    R.add(J([box(x1 - x0 + .034, .022, zf - zb + .034, .006).move((cx, y, 0)) for y in (y1 - .066, y1 - .042)]), "be_carb")
    b = [(x, z) for x in np.linspace(x0 - .003, x1 + .003, 6) for z in (zb - .004, zf + .004)] + [(x, z) for z in np.linspace(zb + .06, zf - .06, 4) for x in (x0 - .003, x1 + .003)]
    R.add(H.nuts([(x, y1 - .021, z) for x, z in b], .0115, (0, 0, 0)) + H.nuts([(x, y1 - .067, z) for x, z in b], .0115, (180, 0, 0)), "be_steel")
    R.add(J([box(.012, y1 - y0 - .11, .012, .004).move((x, y0 + .03, s)) for x in (x0 + .036, x1 - .036) for s in (zb - .004,)] + [box(.012, y1 - y0 - .11, .020, .004).move((s, y0 + .03, z)) for s in (x0 - .004, x1 + .004) for z in (-.14, 0, .06)]), "be_carb")
    R.add(J([box(.30, .014, .014, .004).move((cx, y0 - .008, z)) for z in np.linspace(-.16, .16, 5)]), "be_carb")
    R.add(lathe([(.001, 0), (.022, 0), (.022, .014), (.034, .016), (.034, .026)], 6).move((cx + .13, y0 - .026, .10)), "be_brass")              # drain plug
    # the throat on top, square below and round above, into the elbow
    q = lambda w, d_, y, p, xc: np.c_[xc + w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / p), np.full(len(a), y), d_ * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / p)]
    xe, r = ELBOW[1], ELBOW[2]
    R.add(loft([q(.165, .175, y1 - .004, 7, cx - .026), q(.160, .165, y1 + .020, 6, cx - .030), q(.146, .148, y1 + .038, 4, cx - .046), q(.112, .116, y1 + .060, 2.5, (cx + 3 * xe) / 4), q(r + .016, r + .016, y1 + .074, 2, xe), q(r + .016, r + .016, y1 + .086, 2, xe), q(r + .012, r + .012, y1 + .090, 2, xe), q(r - .004, r - .004, y1 + .090, 2, xe)]).outward((cx - .04, y1 + .03, 0)), "be_carb")
    R.add(J([box(.012, .055, .050, .004).move((cx + .098, y1 + .000, z), (0, 0, 38)) for z in (-.07, .07)]), "be_carb")
    # throttle shaft and lever on the back and front of the throat
    R.add(cyl(.011, .44, None, 10).move((0, -.22, 0)).move(rot=(90, 0, 0)).move((cx + .06, y1 + .022, 0)), "be_steel")
    R.add(box(.018, .105, .010, .004, False).move((cx + .078, y1 + .060, .212), (0, 0, -24)) + H.nuts([(cx + .06, y1 + .022, .222), (cx + .097, y1 + .102, .218)], .015), "be_steel")
    R.add(tube([(cx + .097, y1 + .102, .222), (cx + .30, y1 + .125, .225)], .0065, 8), "be_steel")
    # the hatch window: chamber wall, green frame, glass
    _hatch(R, px, py)
    R.add(W.zlathe([(PORT_R * 1.16, -.028), (.001, -.028)], 40).move((px, py, 0)), "be_chamber")
    R.add(J([W.zlathe([(r - .003, -.028), (r, -.024), (r + .003, -.028)][::-1], 40).move((px, py, 0)) for r in (.045, .085)]), "be_steel_dk")
    g = F.holed(sq(PORT_R - .001) + [px, py], [], .003).move((0, 0, .247))
    R.add(g, "be_glass", shadow=False)
    for r, t0, t1, w in ((.098, 112, 162, .0050), (.086, 122, 143, .0035)):                  # two light streaks on the glass
        t = np.radians(np.linspace(t0, t1, 14))
        k = np.sin(np.linspace(0, PI, 14)) * w + .0004
        z = .2505
        V = np.stack([np.c_[px + (r + k) * np.cos(t), py + (r + k) * np.sin(t), np.full(14, z)], np.c_[px + (r - k) * np.cos(t), py + (r - k) * np.sin(t), np.full(14, z)]])
        from kit import sheet
        m = sheet(V)
        R.add(m if m.n[:, 2].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "be_shine", shadow=False)
    # the fuel and the float, on their own part so that the level can stay level, or fly to the top
    part = "fuel" if node else None
    o = np.array([px, py, 0.0]) if not node else np.zeros(3)
    r, lv = PORT_R * 1.145, .016                                  # as wide as the corners of the window
    t0 = math.asin(lv / r)
    t = np.linspace(PI - t0, 2 * PI + t0, 34)
    seg = np.c_[r * np.cos(t), r * np.sin(t)]
    R.add(extrude(seg, .150).move(o + [0, 0, .050]), "be_fuel", part)
    fl = W.zlathe([(.001, .010), (.036, .012), (.042, .020), (.042, .130), (.036, .138), (.001, .140)], 24)
    R.add(fl.move(o + [-.036, lv + .012, .018]), "be_brass", part)
    R.add(J([W.zlathe([(.042, q - .003), (.044, q), (.042, q + .003)], 24).move(o + [-.036, lv + .012, .018]) for q in (.05, .10)]), "be_steel", part)
    R.add(tube([o + [-.030, lv + .012, .160], o + [.030, lv + .020, .164], o + [.078, lv + .036, .160]], .0048, 8), "be_steel", part)
    R.add(cyl(.0095, .10, None, 10).move(rot=(90, 0, 0)).move(o + [.078, lv + .036, .070]) + box(.018, .046, .018, .003).move(o + [.078, lv + .036, .150]), "be_steel_dk", part)
    R.add(H.nuts([o + [-.036, lv + .012, .158], o + [.078, lv + .036, .170]], .010), "be_brass", part)
    # the fuel union and its copper pipe
    u = np.array(UNION)
    R.add(along(hexunion(.038, .095), u - [.055, 0, 0], (1, 0, 0)), "be_brass")
    e = np.array(FUEL_IN)
    R.add(bend([u + [.030, 0, 0], u + [.075, -.008, .008], u + [.115, -.060, .080], u + [.165, -.120, .180], e - [.17, -.002, -.004], e - [.03, 0, 0]], .0165, 7, 12), "be_copper")
    R.add(along(hexunion(.034, .085), e - [.045, 0, 0], (1, 0, 0)), "be_brass")
    R.add(box(.030, .012, .250, .003, False).move((e[0] - .13, e[1] + .066, e[2] - .110)) + box(.030, .062, .012, .003).move((e[0] - .13, e[1] + .006, e[2] + .006)) + W.xlathe([(.0165, -.015), (.024, -.013), (.024, .013), (.0165, .015)], 14).move((e[0] - .13, e[1] - .002, e[2])), "be_steel")       # the clip that carries the pipe


def _build(node):
    R = Rec()
    _case(R)
    _front(R)
    _banks(R)
    _valley(R)
    _back(R)
    _filter(R)
    _carb(R, node)
    return R


# ---------------------------------------------------------------- setting down
def points():
    """every useful point in the engine's own metres"""
    ex = []
    d = np.array([-.176 + .092, .578 - .570, .256 - .240])
    d /= np.linalg.norm(d)
    for s in (1, -1):
        for x in CYL_X:
            ex.append(dict(at=of_bank((x - .178, .578, .256), s), dir=of_bank(d, s)))
    cov = [dict(a=of_bank((X0 - .03, .716, 0), s), b=of_bank((X1 + .022, .716, 0), s)) for s in (1, -1)]
    return dict(porthole=PORT, porthole_dir=(0, 0, 1), porthole_r=PORT_R, union=UNION, union_dir=(1, 0, 0), fuel_in=FUEL_IN, fuel_in_dir=(1, 0, 0), exhausts=ex, covers=cov,
                shaft=(1.10, SHAFT_Y, 0), shaft_dir=(1, 0, 0), feet=[(x, -.145, z) for x in (-.34, .46) for z in (.455, -.455)], carb=COVER, top=(-.70, .575, 0))


def world(at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    """the same points in the metres of the place (or of the parent part) when the engine stands at `at`, turned by `rot`"""
    M = trs(at, rot, scale)
    p = lambda q: tuple(round(float(v), 4) for v in (M @ [*q, 1.0])[:3])
    v = lambda q: tuple(round(float(c), 4) for c in (M[:3, :3] @ np.asarray(q, float)) / float(np.mean(np.broadcast_to(scale, 3))))
    out = {}
    for k, q in points().items():
        if k in ("porthole_r",):
            out[k] = q * float(np.mean(np.broadcast_to(scale, 3)))
        elif k == "carb":
            continue
        elif k == "exhausts":
            out[k] = [dict(at=p(e["at"]), dir=v(e["dir"])) for e in q]
        elif k == "covers":
            out[k] = [dict(a=p(e["a"]), b=p(e["b"])) for e in q]
        elif k == "feet":
            out[k] = [p(e) for e in q]
        else:
            out[k] = v(q) if k.endswith("_dir") else p(q)
    return out


_KEPT = {}


def engine(S, at=(0, 0, 0), rot=(0, 0, 0), node=None, scale=1.0, parent=None):
    """sets the engine down with its crankshaft's middle at `at`. node = its name as a moving part (parent = the part it rides on), None = fixed. Returns its points (see world())"""
    mats(S)
    key = bool(node)
    if key not in _KEPT:
        _KEPT[key] = _build(node)
    R = _KEPT[key]
    if node:
        S.node(node, at, rot, parent=parent, scale=scale)
        S.node(node + "_fuel", (PORT[0], PORT[1], 0), parent=node)
    groups = {}
    for m, mat, part, sh in R.p:
        groups.setdefault((mat, part, sh), []).append(m)
    for (mat, part, sh), ms in groups.items():
        m = J(ms)
        if node:
            S.add(m, mat, node=f"{node}_{part}" if part else node, shadow=sh)
        else:
            S.add(m, mat, at, rot, scale, shadow=sh)
    return world(at, rot, scale)
