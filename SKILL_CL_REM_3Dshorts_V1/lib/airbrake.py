"""A train's air brake cut open, and the places around it (railplaces.py lists them).
Air is a pale mint glow; everything that is sliced open has an orange edge."""
import math
import numpy as np
import forge as F
import groundwork as GW
import haulers as H
import houses as HO
import land as L
import looks
import outdoors as O
import props as P
import rollingstock as RO
import rooms as RM
import tex as T
import trains as TR
import wheels as W
import woods as WD
import works as WK
from haulers import Rig, bx, nuts, rod, strut
from kit import Mesh, box, cyl, extrude, ground, lathe, many, sheet, sphere, tube

PI, RT = math.pi, TR.RT
YW = RT + .46                                                     # axle height of a coach
_s = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def _t_air(n=512):
    """soft streaks that run along the pipe"""
    a = T.noise(n, 4, 7, 4)
    u = np.linspace(0, 2 * PI, n, endpoint=False)
    s = .5 + .5 * np.sin(u * 4 + 5 * a)
    x = T.rgb("#a9f0e2") * (.80 + .25 * s)[..., None] + T.rgb("#ffffff") * (.35 * s ** 3)[..., None]
    return T.done(np.clip(x, 0, 255))


def gmats(S):
    TR.mats(S); F.basics(S)
    if "ax_glass" in S.mats: return
    S.mat("ax_glass", "#d5eef0", rough=.05, metal=.1, alpha=.24)
    S.mat("ax_air", "#a9e8d8", T.get(S.texdir, "ax_air", _t_air), .8, .6, emit=.32, flow=(1.1, 0.0))
    S.mat("ax_haze", "#b8f5e8", rough=.8, emit=.55, alpha=.62)
    S.mat("ax_cut", "#e0762c", rough=.5)
    S.mat("ax_iron", "#66727a", rough=.38, metal=.45)
    S.mat("ax_blk", "#34383f", rough=.5, metal=.3)
    S.mat("ax_shoe", "#c23e2e", rough=.55)
    S.mat("ax_bright", "#d3dae0", rough=.22, metal=.75)
    S.mat("ax_wheel", "#59705a", rough=.45)
    S.mat("ax_hose", "#8f3a30", rough=.75)


def drumcut(x0, x1, r, th=.035, mid=22, half=72, dome=0.0):
    """a cylinder along x with a window cut into its side (towards +z, a little up). Returns wall, cut edges"""
    a = np.radians(np.linspace(mid + half, mid + 360 - half, 40))
    xs = [(x0 - dome * r * math.cos(q), math.sin(q)) for q in np.linspace(0, PI / 2, 6)[:-1]] if dome else [(x0, 1.0)]
    xs = xs + [(x0, 1.0), (x1, 1.0)] + ([(x1 + dome * r * math.sin(q), math.cos(q)) for q in np.linspace(0, PI / 2, 6)[1:]] if dome else [])
    ring = lambda R: np.array([[(x, R * k * math.sin(q), R * k * math.cos(q)) for x, k in xs] for q in a])
    wall = [P.both(sheet(ring(r))), P.both(sheet(ring(r - th)))]
    o, i = ring(r), ring(r - th)
    edge = [P.both(sheet(np.array([o[k], i[k]]))) for k in (0, -1)]
    return wall, edge


def shoe(r=.46, wide=.13, half=31):
    a = np.radians(np.linspace(180 - half, 180 + half, 11))
    p = [(math.cos(v) * (r + .006), math.sin(v) * (r + .006)) for v in a] + [(math.cos(v) * (r + .095), math.sin(v) * (r + .095)) for v in a[::-1]]
    return extrude(p[::-1], wide)


def cylinder(R, x0, y, z, r, part, air, stroke=.10, L_=.80):
    """brake cylinder, cut open: piston and rod belong to `part` (moves +x), the air behind the piston is part `air` (scale x 0..1)"""
    w, e = drumcut(x0, x0 + L_, r)
    for m in w: R.add(m, "ax_iron", (0, y, z))
    for m in e: R.add(m, "ax_cut", (0, y, z))
    for x in (x0, x0 + L_):
        R.add(W.xlathe([(.001, -.025), (r + .035, -.025), (r + .035, .025), (.001, .025)] if x == x0 else [(.05, -.025), (r + .035, -.025), (r + .035, .025), (.05, .025)], 36), "ax_iron", (x, y, z))
        R.add(nuts([(x + .026 * (1 if x > x0 else -1), y + math.sin(q) * (r + .012), z + math.cos(q) * (r + .012)) for q in np.linspace(0, 2 * PI, 9)[:-1]], .016, (0, 0, -90 if x > x0 else 90)), "ax_bright")
    px = x0 + .20                                                 # piston at rest
    R.add(W.xlathe([(.001, -.035), (r - .042, -.035), (r - .042, .035), (.001, .035)], 36), "ax_bright", (px, y, z), part=part)
    R.add(W.xlathe([(r - .040, -.012), (r - .038, -.012), (r - .038, .012), (r - .040, .012)], 36), "ax_blk", (px, y, z), part=part)
    R.add(rod((px, y, z), (x0 + L_ + .30, y, z), .034, 14), "ax_bright", part=part)
    R.own(air, (x0 + .026, y, z))
    R.add(W.xlathe([(.001, 0), (r - .05, 0), (r - .05, .14 + stroke), (.001, .14 + stroke)], 30), "ax_air", (x0 + .026, y, z), part=air, shadow=False)


PZ, PY = 1.30, 1.13                                               # the train pipe under the edge of the cars


def _gearcar():
    """the coach of the film with its lower half replaced by the brake, bare and cut open"""
    B = F.keep(("coach", "saloon", False, False), TR._coach, "saloon", False, None)
    R = Rig()
    R.n = {k: v for k, v in B.n.items() if k.startswith("door")}
    R.off = {k: B.off[k] for k in R.n if k in B.off}
    for m, mat, part, sh in B.p:
        if part and not part.startswith("door"): continue
        if not part:
            c = m.v.mean(0)
            if c[1] < 1.27 and abs(c[0]) < 8.6: continue
        R.p.append((m, mat, part, sh))
    R.l = [q for q in B.l if not q[3] or q[3].startswith("door")]
    A = R.add
    x1 = 8.8
    for s in (-1, 1):
        A(bx(-x1, x1, 1.20, 1.27, s * 1.36 - .03, s * 1.36 + .03, .008), "ax_blk")
    A(bx(-x1, x1, 1.21, 1.25, -1.36, 1.36, .004), "ax_blk")
    for i, xw in enumerate((7.3, 4.9, -4.9, -7.3)):
        TR._wheelset(R, f"w{i}", xw, .46, None, "spoke", "ax_wheel", None, 0, False, 10)
    for x in (6.1, -6.1):                                         # trucks: a slim frame, so that the wheels stay in sight
        for s in (-1, 1):
            z = s * .93
            A(bx(x - 1.75, x + 1.75, YW + .13, YW + .22, z - .03, z + .03, .012), "ax_blk")
            for d in (1.2, -1.2):
                A(bx(x + d - .10, x + d + .10, YW - .10, YW + .16, z - .05, z + .05, .02), "ax_blk")
                A(W.zlathe([(.001, 0), (.062, 0), (.05, .02), (.001, .024)], 18), "ax_bright", (x + d, YW, z + .05 * s))
            for d in (-.16, 0, .16):
                A(cyl(.06, .20, None, 10), "ax_iron", (x + d, YW + .20, z))
    for s in (1, -1):                                             # each truck: cylinder, rod, two shoes
        xw = 4.9 if s > 0 else -7.3
        g = "" if s > 0 else "2"
        x0 = xw - 1.92
        R.own("sh" + g, (x0, YW, 1.0))
        cylinder(R, x0, YW, 1.02, .25, "sh" + g, "ac" + g)
        N = dict(part="sh" + g)
        A(bx(x0 + 1.06, x0 + 1.15, YW - .07, YW + .07, .72, 1.08, .02), "ax_blk", **N)
        for k, xx in enumerate((xw, xw + 2.4)):
            A(shoe(), "ax_shoe", (xx - .075, YW, .79), **N)
            A(bx(xx - .46 - .23, xx - .46 - .165, YW - .20, YW + .20, .74, .84, .015), "ax_blk", **N)
        A(bx(x0 + 1.07, x0 + 1.13, YW + .02, YW + .335, 1.02, 1.08, .012), "ax_blk", **N)
        A(rod((x0 + 1.10, YW + .30, 1.05), (xw + 2.4 - .66, YW + .30, 1.05), .022, 10), "ax_bright", **N)
        A(strut((xw + 2.4 - .66, YW + .32, 1.05), (xw + 2.4 - .66, YW, .80), .05, .05), "ax_blk", **N)
        t1 = x0 - .42                                             # the car's own tank of air
        w, e = drumcut(t1 - 1.0, t1, .25, .03, 22, 60, .55)
        for m in w: A(m, "ax_iron", (0, YW, 1.02))
        for m in e: A(m, "ax_cut", (0, YW, 1.02))
        for x in (t1 - .82, t1 - .16):
            A(F.ring([(x, YW + math.sin(q) * .262, 1.02 + math.cos(q) * .262) for q in np.radians(np.linspace(95, 310, 20))], .018) if False else tube([(x, YW + math.sin(q) * .262, 1.02 + math.cos(q) * .262) for q in np.radians(np.linspace(84, 320, 20))], .016, 6), "ax_blk")
            A(rod((x, YW + .25, .95), (x, 1.22, .95), .016, 6), "ax_blk")
        R.own("at" + g, (t1 - .5, YW, 1.02))
        A(sphere(.205, 26, 16).move(scale=(3.0, 1, 1)), "ax_air", (t1 - .5, YW, 1.02), part="at" + g, shadow=False)
        v = t1 + .22                                              # the valve between pipe, tank and cylinder
        A(bx(v - .085, v + .085, YW - .13, YW + .15, .93, 1.12, .03), "fg_brass")
        A(W.zlathe([(.001, 0), (.075, 0), (.075, .02), (.05, .05), (.001, .055)], 22), "fg_brass", (v, YW + .02, 1.12))
        A(nuts([(v + a, YW + b, 1.121) for a in (-.06, .06) for b in (-.10, .12)], .012, (90, 0, 0)), "ax_bright")
        A(rod((t1 + .10, YW, 1.02), (v, YW, 1.02), .032, 10), "ax_bright"); A(rod((v, YW, 1.02), (x0, YW, 1.02), .032, 10), "ax_bright")
        A(tube(W.crv([(v, YW + .14, 1.03), (v, YW + .26, 1.05), (v, PY - .05, 1.20), (v, PY, PZ)], 5), .030, 9), "fg_brass")
    A(W.xlathe([(.070, -x1 - .02), (.070, x1 + .02)], 18), "ax_glass", (0, PY, PZ), shadow=False)
    for x in np.linspace(-x1 + .5, x1 - .5, 9):
        A(W.xlathe([(.069, -.03), (.092, -.03), (.092, .03), (.069, .03)], 18), "fg_brass", (x, PY, PZ))
        A(bx(x - .015, x + .015, PY + .06, 1.24, PZ - .02, PZ + .02, .004), "ax_blk")
    R.own("ap", (x1, PY, PZ))
    A(W.xlathe([(.001, -2 * x1), (.052, -2 * x1), (.052, 0), (.001, 0)], 14), "ax_air", (x1, PY, PZ), part="ap", shadow=False)
    for d in (-1, 1):                                             # half a hose at each end; the brass heads meet in the middle
        A(W.xlathe([(.069, -.06), (.10, -.06), (.10, .06), (.069, .06)], 18), "fg_brass", (d * x1, PY, PZ))
        A(tube(W.crv([(d * x1, PY, PZ), (d * (x1 + .16), PY - .03, PZ), (d * (x1 + .36), PY - .20, PZ), (d * (x1 + .50), PY - .30, PZ)], 6), .062, 12), "ax_hose")
        A(rod((d * (x1 + .47), PY - .285, PZ), (d * (x1 + .60), PY - .325, PZ), .078, 14), "fg_brass")
    R.meta = dict(B.meta)
    return R


def gearcar(S, at, node, color, lining, roof, seat):
    gmats(S)
    R = F.keep(("gearcar",), _gearcar)
    q = TR._paints(S, color, H._tone(color, .72))
    q.update(LINE=F.plain(S, "line_" + lining[1:], lining, .35, .3), WOOD=F.plain(S, "trim_6b3d22", "#6b3d22", .4), PANEL="tn_panel", CEIL="tn_ceiling")
    q.update(ROOF=F.iron(S, roof, .15), SEAT=F.plain(S, "seat_" + seat[1:], seat, .85))
    TR._set(S, R, at, 0, node, q)


def pump(S, node="en", x=.55, tender=None):
    """the air pump on the engine's side: steam cylinder above, air cylinder below, the rod between them beats (node <node>_pmp); a pipe runs back along the engine"""
    gmats(S)
    k = dict(node=node)
    y, z = 1.96, 1.16
    A = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0): S.add(m, mat, at, rot, **k)
    A(lathe([(.001, 0), (.19, 0), (.19, .04), (.165, .05), (.165, .40), (.19, .41), (.19, .45), (.05, .47), (.05, .50)], 28), "ax_iron", (x, y, z))
    A(lathe([(.05, 0), (.15, .02), (.15, .05), (.13, .06), (.13, .40), (.15, .41), (.15, .45), (.09, .50), (.001, .52)], 28), "fg_brass", (x, y + .74, z))
    for a in range(4):
        q = a * PI / 2 + PI / 4
        A(rod((x + math.cos(q) * .13, y + .45, z + math.sin(q) * .13), (x + math.cos(q) * .13, y + .78, z + math.sin(q) * .13), .014, 7), "ax_bright")
    for h in range(5):
        A(F.ring([(math.cos(q) * .175, 0, math.sin(q) * .175) for q in np.linspace(0, 2 * PI, 25)[:-1]], .010).move((x, y + .09 + h * .065, z)) if False else W.torus(.170, .010, 28, 6).move(rot=(90, 0, 0)).move((x, y + .09 + h * .065, z)), "ax_iron")
    A(bx(x - .10, x + .10, y + .05, y + 1.15, .84, 1.02, .02), "ax_blk")
    A(tube(W.crv([(x, y + 1.24, z), (x, y + 1.34, z - .03), (x + .10, y + 1.40, z - .22), (x + .3, y + 1.38, z - .48)], 5), .026, 8), "fg_copper")
    S.node(node + "_pmp", (x, y + .47, z), parent=node)
    S.add(cyl(.028, .34, None, 12), "ax_bright", (0, -.02, 0), node=node + "_pmp")
    S.add(lathe([(.03, 0), (.075, .01), (.075, .06), (.03, .07)], 20), "fg_red", (0, .10, 0), node=node + "_pmp")
    path = PUMP_PIPE(x)
    A(tube(W.crv(path, 5), .052, 12), "ax_glass")
    A(tube(W.crv(path, 5), .034, 8), "ax_air")
    for a, b in zip(path[1:], path[2:]):
        c = (np.array(a) + b) / 2
        A(sphere(.072, 14, 9), "fg_brass", tuple(c))


def PUMP_PIPE(x=.55):
    return [(x - .16, 2.02, 1.18), (x - .34, 1.98, 1.24), (x - .8, 1.84, 1.36), (-1.4, 1.80, 1.38), (-3.0, 1.70, 1.42), (-4.2, 1.30, 1.44), (-4.75, PY, 1.42)]


def tender_pipe(S, node="td"):
    gmats(S)
    S.add(W.xlathe([(.070, -3.0), (.070, 4.1)], 18), "ax_glass", (0, PY, 1.42), node=node, shadow=False)
    S.add(W.xlathe([(.001, -3.0), (.045, -3.0), (.045, 4.1), (.001, 4.1)], 12), "ax_air", (0, PY, 1.42), node=node, shadow=False)
    for x in (-2.9, -1.2, .6, 2.4, 4.0): S.add(W.xlathe([(.069, -.03), (.092, -.03), (.092, .03), (.069, .03)], 18), "fg_brass", (x, PY, 1.42), node=node)
    S.add(tube(W.crv([(-3.0, PY, 1.42), (-3.3, PY - .16, 1.38), (-3.75, PY - .22, 1.32), (-4.17, PY, PZ)], 6), .062, 12), "ax_hose", node=node)


def beads(S, n=8):
    """bright drops that shoot along the pipe (nodes bd0..)"""
    gmats(S)
    for i in range(n):
        S.node(f"bd{i}", (0, -30, 0))
        S.add(sphere(.066, 16, 10).move(scale=(2.6, 1, 1)), "ax_haze", node=f"bd{i}", shadow=False)
        S.add(sphere(.042, 12, 8).move(scale=(3.0, 1, 1)), "ax_air", node=f"bd{i}", shadow=False)


# ================================================================ cut: the open train on a line that can run
def cut_h(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = .5 * np.sin(x * .19 + z * .15) + .4 * np.sin(z * .33 - x * .08 + 1)
    return -.02 - .28 * _s((z - 3.2) / 3) + .2 * n * _s((np.abs(z) - 4) / 5) + 3.2 * _s((-9 - z) / 24)


def cut(S, HERO, COACH, TD, C1, C2):
    S.room = [-90, 90, .05, 60, -60, 50]
    looks.dome(S, "line")
    GW.mats(S); L.mats(S); WK.mats(S); P.mats(S)
    S.mat("tr_far1", "#6f9a63", rough=1); S.mat("tr_far2", "#7fa58f", rough=1); S.mat("tr_far3", "#93b2c0", rough=1)
    O.hills(S, "f1", "tr_far1", 41, 95, 160, 20, (-180, 180), y=-2, trees=170)
    O.hills(S, "f2", "tr_far2", 43, 170, 250, 40, (-180, 180), sharp=.6, y=-2)
    S.node("scn", (0, 0, 0)); S.into = "scn"
    H_ = cut_h
    GW.terrain(S, H_, -100, 90, -44, 40, step=.7)
    TR.track(S, [(-100, 0), (90, 0)], near=(-12, 0, 24), weeds=.5)
    TR.track(S, [(-100, -5.2), (90, -5.2)], near=(-12, -5, 8), weeds=.8)
    S.into = None
    HO.mats(S)
    S.into = "scn"
    WD.forest_wall(S, [(-98, -17), (88, -17)], 10.0, "mixed", 3, 9.0, H_, "summer", leafnode="scn")
    L.telegraph(S, [(x, float(H_(x, -8.2)), -8.2) for x in range(-96, 88, 17)], 7.4, 0)
    GW.rail_fence(S, [(-98, -9.6), (88, -9.6)], 1.05, 3, H_, seed=9, node="scn")
    GW.meadow(S, lambda x, z: z > 5.2, H_, (-46, 46, 5.2, 18), 20000, .40, 2, focus=(-12, 7), fall=20, node="scn")
    GW.lawn(S, lambda x, z: (z > 3.0) & (z < 5.6), H_, (-52, 52, 3.0, 5.6), 22000, .15, 5, focus=(-12, 4), fall=24, node="scn")
    GW.lawn(S, lambda x, z: (z < -7.3) & (z > -11), H_, (-60, 60, -11, -7.3), 14000, .2, 6, focus=(-12, -8), fall=24, node="scn")
    r = np.random.default_rng(4)
    for x in (-34, -13, 14, 33): L.oak(S, (x, float(H_(x, -12.6)), -12.6), 7.4 + (x % 3), int(x + 50), 260)
    S.into = None
    en = TR.steam_loco(S, (0, 0, 0), node="en", **HERO)
    TR.tender(S, (TD, 0, 0), node="td", color=HERO["color"], lining=HERO["lining"], text=HERO["number"])
    pump(S); tender_pipe(S); beads(S, 10)
    S.node("step", (0, 0, 0)); S.into = "step"
    WK.crate(S, (-.15, 0, 1.95), 1.3, .92, .8, 0); WK.crate(S, (-1.35, 0, 2.0), .8, .5, .7, 12)
    S.into = None
    for n, x in (("c1", C1), ("c2", C2)): gearcar(S, (x, 0, 0), n, COACH["color"], COACH["lining"], COACH["roof"], COACH["seat"])


# ================================================================ rooms
def _paper(a, b, c, sprig, n=1024, seed=51):
    import cv2
    x = T.blotch(a, b, c, n, 5, seed).astype(np.float32)
    x *= np.where((np.arange(n) * 12 // n) % 2 == 0, 1.06, .95)[None, :, None]
    x = T.done(x)
    for i in range(6):
        for j in range(6):
            o = np.array([(j + .5) * n / 6, (i + (.75 if j % 2 else .25)) * n / 6])
            q = [o + np.array([math.cos(k * PI / 4) * (30 if k % 2 else 52), math.sin(k * PI / 4) * (30 if k % 2 else 60)]) for k in range(8)]
            cv2.polylines(x, [np.int32(q)], True, sprig, 5, cv2.LINE_AA)
            cv2.circle(x, tuple(int(v) for v in o), 9, sprig, -1, cv2.LINE_AA)
    return x


def _t_city(n=1024):
    """what the boss sees: evening sky over his roofs and chimneys"""
    import cv2
    r = np.random.default_rng(8)
    v = np.linspace(0, 1, n)[:, None, None]
    x = (T.rgb("#7fb4dc") * (1 - v) + T.rgb("#ffe2ae") * v) * np.ones((n, n, 1))
    x = T.done(x + 14 * (T.noise(n, 4, 9, 4)[..., None] - .5) * 2)
    for k, (c, y, h) in enumerate((("#b7b4bb", .66, .10), ("#938f9c", .76, .13), ("#6d6877", .88, .16))):
        px = 0
        col = tuple(int(q) for q in T.rgb(c))
        while px < n:
            w = int(r.uniform(36, 96)); t = int(n * (y - r.uniform(0, h)))
            cv2.rectangle(x, (px, t), (px + w, n), col, -1)
            if r.random() < .5: cv2.fillPoly(x, [np.int32([(px, t), (px + w // 2, t - 26), (px + w, t)])], col)
            if r.random() < .4: cv2.rectangle(x, (px + 10, t - 90), (px + 24, t), col, -1)
            for a in range(px + 8, px + w - 10, 16):
                for b in range(t + 14, min(n, t + 160), 24):
                    if r.random() < .35: cv2.rectangle(x, (a, b), (a + 6, b + 10), (255, 214, 140), -1)
            px += w + int(r.uniform(0, 6))
    return x


def _t_oil(w=1024, h=720):
    """an oil painting of a train in hills"""
    import cv2
    v = np.linspace(0, 1, h)[:, None, None]
    x = T.done((T.rgb("#c9a468") * (1 - v) + T.rgb("#8a6a3c") * v) * (.85 + .3 * T.noise(w, 6, 3, 5)[:h, :w])[..., None])
    for c, y, a, f in (((116, 104, 74), 430, 70, 5), ((84, 86, 54), 520, 46, 9)):
        cv2.fillPoly(x, [np.int32([(0, h)] + [(u, y + a * math.sin(u / w * f + y)) for u in range(0, w + 1, 16)] + [(w, h)])], c)
    cv2.rectangle(x, (250, 540), (560, 610), (58, 44, 40), -1); cv2.rectangle(x, (170, 500), (260, 610), (90, 44, 34), -1); cv2.rectangle(x, (500, 480), (530, 545), (40, 34, 34), -1)
    for a in (200, 300, 380, 460, 540): cv2.circle(x, (a, 620), 26, (34, 28, 30), -1, cv2.LINE_AA)
    for k in range(9): cv2.circle(x, (510 - k * 40, 440 - k * 22), 26 + k * 6, (226, 210, 178), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(x, (0, 0), 2.2)


def _t_plan(w=1200, h=860):
    """George's drawing: air pushes the shoe on the wheel. One big arrow: upside down it points away"""
    import cv2
    x = T.done(T.rgb("#efe0bb") * (.90 + .16 * T.noise(w, 5, 72, 4)[:h, :w])[..., None])
    c = (62, 50, 84); red = (190, 52, 36)
    cv2.rectangle(x, (30, 30), (w - 30, h - 30), c, 5)
    cv2.circle(x, (900, 430), 235, c, 12, cv2.LINE_AA); cv2.circle(x, (900, 430), 196, c, 5, cv2.LINE_AA); cv2.circle(x, (900, 430), 42, c, 9, cv2.LINE_AA)
    for k in range(10):
        a = k * PI / 5
        cv2.line(x, (int(900 + 42 * math.cos(a)), int(430 + 42 * math.sin(a))), (int(900 + 196 * math.cos(a)), int(430 + 196 * math.sin(a))), c, 6, cv2.LINE_AA)
    cv2.ellipse(x, (900, 430), (262, 262), 0, 148, 212, c, 34, cv2.LINE_AA)
    cv2.rectangle(x, (150, 330), (430, 530), c, 10); cv2.rectangle(x, (330, 340), (362, 520), c, -1); cv2.line(x, (362, 430), (625, 430), c, 14, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(300, 640), (620, 640), (620, 590), (760, 690), (620, 790), (620, 740), (300, 740)])], red, cv2.LINE_AA)
    for y in (110, 150, 190): cv2.line(x, (150, y), (480 - (y - 110) * 2, y), c, 5, cv2.LINE_AA)
    cv2.line(x, (150, 270), (430, 270), c, 3); cv2.line(x, (150, 255), (150, 285), c, 3); cv2.line(x, (430, 255), (430, 285), c, 3)
    return x


def quadv(w, h):
    return Mesh([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def dado(S, a, b, h=1.1, mat="wood_dark", y=0):
    """panelled lower wall from a to b (x, z), the room on its left hand"""
    a, b = np.array(a, float), np.array(b, float)
    L_ = float(np.hypot(*(b - a))); u = (b - a) / L_; yaw = -math.degrees(math.atan2(u[1], u[0]))
    g = WK.Grp(S, (a[0], y, a[1]), yaw)
    n = max(1, round(L_ / .85)); w = L_ / n
    g.add(box(L_, h, .04, .004), mat, (L_ / 2, 0, .02))
    g.add(box(L_, .16, .07, .012), mat, (L_ / 2, 0, .035)); g.add(box(L_, .07, .10, .012), mat, (L_ / 2, h - .03, .05))
    for k in range(n):
        g.add(box(w - .20, h - .40, .03, .014), "wood", (w * (k + .5), .24, .05))


def model(S, node, at, yaw, s, what="loco", **k):
    """a real engine or coach of trains.py as a table model"""
    (TR.steam_loco if what == "loco" else TR.coach)(S, at, yaw, node=node, **k)
    S.nodes[node]["scale"] = [s] * 3


def office(S):
    W_, D, H_ = 9.6, 7.4, 4.6
    S.room = [-W_ / 2 + .2, W_ / 2 - .2, .15, H_ - .15, -D / 2 + .4, 9]
    P.mats(S); RM.mats(S, "paper", "planks"); gmats(S); WK.mats(S)
    looks.dome(S, "indoor")
    S.mat("of_wall", "#ffffff", T.get(S.texdir, "of_wall", _paper, "#8a6a34", "#6f5228", "#a5803f", (206, 170, 96)), 2.2, .9, bump=.3)
    S.mat("of_city", "#ffffff", T.get(S.texdir, "of_city", _t_city), 1.0, kind="flat")
    S.mat("of_oil", "#ffffff", T.get(S.texdir, "of_oil", _t_oil), 1.0, .5)
    S.mat("of_curt", "#7a2436", rough=.95); S.mat("of_gold", "#c9973f", rough=.35, metal=.55); S.mat("of_leather", "#5b2a20", rough=.45); S.mat("of_paper", "#f6eeda", rough=.95)
    S.add(ground(W_ + 6, D + 9, 1).move((0, 0, 4)), "rfloor")
    S.add(ground(W_, D + 4, 1).move((0, H_, 2), (180, 0, 0)), "rceil", shadow=False)
    holes = [F.arched(x - .72, x + .72, .95, 3.75, 12, .55) for x in (-1.95, 1.95)]
    S.add(F.holed(F.rect(-W_ / 2, W_ / 2, 0, H_), holes, .18), "of_wall", (0, 0, -D / 2 - .09))
    for s in (-1, 1): S.add(F.holed(F.rect(-D / 2 - 3, D / 2 + 3, 0, H_), (), .12), "of_wall", (s * (W_ / 2 + .06), 0, 3), (0, 90, 0))
    S.add(quadv(13, 7.5), "of_city", (0, 2.3, -D / 2 - 2.6), shadow=False)
    for x in (-1.95, 1.95):                                       # tall windows, curtains, a beam of light
        o = np.array(F.arched(x - .72, x + .72, .95, 3.75, 12, .55))
        S.add(F.ring(np.c_[o, np.zeros(len(o))], .055), "cream", (0, 0, -D / 2 + .02))
        S.add(box(.05, 2.75, .05, .006), "cream", (x, .95, -D / 2 - .06))
        for y in (1.7, 2.45, 3.2): S.add(box(1.44, .04, .05, .006), "cream", (x, y, -D / 2 - .06))
        S.add(box(1.75, .07, .30, .012), "cream", (x, .88, -D / 2 + .13))
        for s in (-1, 1):
            t = np.linspace(0, 1, 33)
            S.add(P.both(sheet(np.array([np.stack([x + s * (.98 - (0 if y > 1.7 else .10)) + (t - .5) * (.62 if y != 1.55 else .36), np.full(33, y), -D / 2 + .20 + .055 * np.sin(t * 34)], 1) for y in (4.05, 3.3, 2.5, 1.9, 1.55, 1.2, .05)]))), "of_curt")
            S.add(tube([(x + s * .74, 1.55, -D / 2 + .32), (x + s * 1.18, 1.62, -D / 2 + .30)], .025, 7), "of_gold")
        S.add(tube([(x - 1.35, 4.08, -D / 2 + .2), (x + 1.35, 4.08, -D / 2 + .2)], .035, 9), "of_gold")
        for s in (-1, 1): S.add(sphere(.07, 14, 9), "of_gold", (x + s * 1.38, 4.08, -D / 2 + .2))
        S.add(Mesh([[x - .6, 3.7, -D / 2 + .1], [x + .6, 3.7, -D / 2 + .1], [x + .1, .02, -D / 2 + 3.6], [x - 1.1, .02, -D / 2 + 3.6]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 1], [1, 1], [1, 0], [0, 0]]), "rbeam", shadow=False)
    dado(S, (-W_ / 2, -D / 2), (W_ / 2, -D / 2), .88)
    dado(S, (-W_ / 2, D / 2 + 1), (-W_ / 2, -D / 2)); dado(S, (W_ / 2, -D / 2), (W_ / 2, D / 2 + 1))
    S.add(box(W_, .24, .16, .03), "wood_dark", (0, H_ - .24, -D / 2 + .08))
    for x in np.linspace(-3.6, 3.6, 4): S.add(box(.22, .22, D + 3, .03), "wood_dark", (x, H_ - .22, 1.5))
    # between the windows: the big painting, below it a glass case with a model engine
    P.frame(S, (0, 2.15, -D / 2 + .06), 1.55, 1.10, "of_oil")
    S.add(F.ring([(-.84, 2.09, 0), (.84, 2.09, 0), (.84, 3.31, 0), (-.84, 3.31, 0)], .06), "of_gold", (0, 0, -D / 2 + .12))
    S.add(box(1.7, .86, .46, .02), "wood_red", (0, 0, -D / 2 + .32)); S.add(box(1.8, .06, .54, .015), "wood_dark", (0, .86, -D / 2 + .32))
    model(S, "m_a", (0, .93, -D / 2 + .32), 0, .135, color="#8a2f3c", lining="#e6c878", number="1", wheels="#3a4a58", front="pilot", beam="#3a4a58", cab="#6a3a24")
    # left: fire, books; right: map, globe, book case
    RM.fireplace(S, (-W_ / 2 + .28, 0, -.6), 90)
    S.add(lathe([(.10, 0), (.16, .08), (.05, .26), (.10, .36), (.001, .36)], 18), "of_gold", (-W_ / 2 + .35, 1.48, -1.1)); RM.clock(S, (-W_ / 2 + .10, 2.35, -.6), .32, 90)
    P.shelf(S, (-W_ / 2 + 1.0, 0, -D / 2 + .25), 1.35, 3.1, 0, 11); P.shelf(S, (W_ / 2 - 1.0, 0, -D / 2 + .25), 1.35, 3.1, 0, 17); P.shelf(S, (W_ / 2 - .22, 0, -.4), 2.6, 3.0, -90, 23)
    P.shelf(S, (-W_ / 2 + .22, 0, 1.9), 2.0, 3.0, 90, 29)
    g = (3.25, 0, -1.9)
    S.add(lathe([(.26, 0), (.28, .05), (.06, .12), (.05, .62), (.12, .70), (.001, .72)], 22), "wood_red", g)
    S.add(sphere(.34, 34, 20), "oldmap", (g[0], 1.10, g[2]), (0, 40, 20)); S.add(W.torus(.40, .018, 40, 7), "of_gold", (g[0], 1.10, g[2]), (0, 0, 20)); S.add(W.torus(.41, .016, 40, 7), "of_gold", (g[0], 1.10, g[2]), (90, 0, 0))
    S.add(Mesh([[-3.0, .012, 3.0], [3.0, .012, 3.0], [3.0, .012, -2.3], [-3.0, .012, -2.3]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "rug2")
    # the desk
    dk = (0, 0, -.55)
    S.add(box(2.9, .09, 1.20, .025), "wood_red", (0, .78, dk[2])); S.add(box(2.98, .05, 1.28, .02), "wood_dark", (0, .73, dk[2])); S.add(box(2.4, .012, .78, .004), "of_leather", (0, .868, dk[2] + .02))
    for s in (-1, 1):
        S.add(box(.82, .72, 1.06, .02), "wood_red", (s * .98, 0, dk[2]))
        for y in (.10, .32, .54): S.add(box(.62, .17, .02, .012), "wood", (s * .98, y, dk[2] + .54)); S.add(sphere(.022, 10, 7), "of_gold", (s * .98, y + .085, dk[2] + .565))
    S.add(box(1.2, .56, .03, .01), "wood_red", (0, .16, dk[2] + .30)); S.add(box(.9, .36, .02, .012), "wood", (0, .26, dk[2] + .325))
    P.desk_lamp(S, (1.18, .87, dk[2] - .25)); S.lamp((1.0, 1.35, dk[2]), "#ffd08a", 2.2, 4.5)
    S.lamp((0, 3.1, .8), "#ffe0b0", 5.0, 9.0); S.lamp((-3.6, .7, -.4), "#ff9a4a", 4.0, 6.0)
    P.clutter(S, (-1.12, .87, dk[2] - .28), .5, .4, 3, ("book", "paper"))
    model(S, "m_b", (-.98, .90, dk[2] + .30), 0, .062, color="#3f5f7a", lining="#e6c878", number="4", wheels="#7a3a2a", front="pilot", beam="#7a3a2a", cab="#6a3a24")
    S.add(box(.74, .035, .20, .01), "wood_dark", (-.98, .868, dk[2] + .30))
    S.node("ink", (.62, .872, dk[2] + .20))
    S.add(lathe([(.001, 0), (.085, 0), (.09, .02), (.07, .09), (.038, .11), (.045, .13), (.03, .13), (.001, .125)], 20), "tankwater" if "tankwater" in S.mats else "of_gold", node="ink"); S.add(lathe([(.034, .112), (.001, .114)], 14), "soot", node="ink")
    S.add(tube(W.crv([(0, .10, 0), (.05, .30, .01), (.14, .44, .02)], 5), [.006] * 16 if False else .008, 6), "of_paper", node="ink")
    S.node("bell", (.88, .872, dk[2] + .34)); S.add(lathe([(.085, 0), (.085, .012), (.07, .03), (.045, .075), (.012, .085), (.012, .105), (.001, .106)], 20), "of_gold", node="bell")
    for k in range(4): S.node(f"pp{k}", (-.12 + .11 * k, .874 + .003 * k, dk[2] + .16 + .05 * (k % 2)), (0, 9 * k - 12, 0)); S.add(box(.22, .003, .30, .001), "of_paper", node=f"pp{k}")
    S.node("deal", (.02, .892, dk[2] + .12), (0, 0, 0)); S.add(box(.36, .004, .46, .001), "of_paper", node="deal")
    for k in range(6): S.add(box(.26 - .1 * (k == 5), .002, .012, 0), "soot", (-.02 * (k == 5), .004, -.17 + .052 * k), node="deal")
    S.add(cyl(.032, .006, None, 16), "fg_red", (.10, .004, .17), node="deal")
    c = (0, 0, -1.75)                                             # his chair
    S.add(box(.86, .16, .74, .05), "of_leather", (c[0], .40, c[2])); S.add(box(.92, 1.15, .16, .06), "of_leather", (c[0], .50, c[2] - .38)); S.add(box(1.0, .12, .2, .05), "wood_dark", (c[0], 1.62, c[2] - .38))
    for s in (-1, 1): S.add(box(.10, .40, .74, .02), "wood_dark", (s * .42, 0, c[2])); S.add(box(.13, .09, .62, .03), "of_leather", (s * .46, .74, c[2] + .02)); S.add(sphere(.075, 14, 9), "of_gold", (s * .46, 1.76, c[2] - .38))
    # chandelier
    S.add(rod((0, H_, 1.0), (0, 3.55, 1.0), .018, 8), "of_gold"); S.add(W.torus(.62, .028, 44, 8), "of_gold", (0, 3.5, 1.0), (90, 0, 0)); S.add(lathe([(.001, -.16), (.09, -.08), (.05, .02), (.10, .08), (.001, .14)], 18), "of_gold", (0, 3.5, 1.0))
    for k in range(8):
        a = k * PI / 4
        S.add(rod((0, 3.5, 1.0), (.62 * math.cos(a), 3.5, 1.0 + .62 * math.sin(a)), .012, 6), "of_gold"); S.add(cyl(.028, .13, None, 10), "cream", (.62 * math.cos(a), 3.52, 1.0 + .62 * math.sin(a))); S.add(sphere(.035, 10, 8, 1.7), "lamp_on", (.62 * math.cos(a), 3.69, 1.0 + .62 * math.sin(a)), shadow=False)
    # two years later: crates of brakes everywhere (hide "boxes" and "ht" before)
    S.node("boxes", (0, 0, 0)); S.into = "boxes"
    for x, z, y, w, yaw in ((-2.75, .35, 0, 1.25, 8), (-2.85, .25, .82, 1.15, -6), (3.0, -.9, 0, 1.3, -10), (3.05, -.95, .82, 1.1, 5), (-3.2, 1.75, 0, 1.2, 14)):
        WK.crate(S, (x, y, z), w, .8, .8, yaw, text="AIR BRAKES")
    S.into = None
    S.node("ht", (0, -20, 0)); S.into = "ht"
    WK.hand_truck(S, (0, 0, 0), 0, 0); WK.crate(S, (.42, .14, 0), .72, .66, .7, 0, text="AIR"); WK.crate(S, (.40, .81, 0), .62, .5, .6, 4, text="AIR")
    S.into = None


def attic(S):
    W_, D, h0, h1 = 8.6, 6.8, 2.1, 4.9
    S.room = [-W_ / 2 + .3, W_ / 2 - .3, .15, 4.4, -D / 2 + .4, 9]
    P.mats(S); RM.mats(S, "brick", "planks"); WK.mats(S); gmats(S)
    looks.dome(S, "indoor")
    S.mat("at_sky", "#ffffff", T.get(S.texdir, "of_city", _t_city), 1.0, kind="flat"); S.mats["at_sky"]["color"] = "#b98fb8"
    S.mat("at_plan", "#ffffff", T.get(S.texdir, "at_plan", _t_plan), 1.0, .95)
    S.mat("at_belt", "#6d4a30", rough=.9)
    bd = F.boards(S, "#9a6a44", .4, 1.3)
    S.add(ground(W_ + 5, D + 9, 1).move((0, 0, 4)), "rfloor")
    out = [(-W_ / 2, 0), (W_ / 2, 0), (W_ / 2, h0), (0, h1), (-W_ / 2, h0)]
    a = np.linspace(0, 2 * PI, 33)[:-1]
    S.add(F.holed(out, [np.stack([.2 + .82 * np.cos(a), 3.05 + .82 * np.sin(a)], 1)], .22), "rwall", (0, 0, -D / 2 - .11))
    S.add(quadv(7, 6), "at_sky", (.2, 3.2, -D / 2 - 2.0), shadow=False)
    S.add(F.ring([(.2 + .84 * math.cos(q), 3.05 + .84 * math.sin(q), 0) for q in a], .06), "wood_dark", (0, 0, -D / 2 + .02))
    for k in range(4):
        q = k * PI / 4
        S.add(rod((.2 - .82 * math.cos(q), 3.05 - .82 * math.sin(q), -D / 2 - .05), (.2 + .82 * math.cos(q), 3.05 + .82 * math.sin(q), -D / 2 - .05), .022, 6), "wood_dark")
    for s in (-1, 1):
        S.add(F.holed(F.rect(-D / 2 - 3, D / 2 + 3, 0, h0), (), .1), bd, (s * (W_ / 2 + .05), 0, 3), (0, 90, 0))
        A, B = np.array([s * W_ / 2, h0]), np.array([0, h1])
        S.add(P.both(Mesh([[A[0], A[1], -D / 2], [A[0], A[1], D / 2 + 4], [B[0], B[1], D / 2 + 4], [B[0], B[1], -D / 2]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [D + 4, 0], [D + 4, 5], [0, 5]])), bd)
        n = np.array([-(B - A)[1], (B - A)[0]]) * -s; n = n / np.hypot(*n) * .10
        for z in np.arange(-D / 2 + .3, D / 2 + 3, 1.15): S.add(strut((A[0] - n[0] * 0 - s * .05, A[1] - .02, z), (B[0] - s * -.02, B[1] - .10, z), .16, .12), "wood_dark")
    for z in np.arange(-D / 2 + .3, D / 2 + 3, 2.3): S.add(box(5.4, .17, .13, .02), "wood_dark", (0, 3.55, z)) if z > -D / 2 + 1.5 else None
    S.add(box(.2, .24, D + 4, .03), "wood_dark", (0, h1 - .26, 2))
    WK.workbench(S, (-1.3, 0, -D / 2 + .55), 0, 2.8); WK.workbench(S, (-W_ / 2 + .5, 0, .8), 90, 2.4)
    P.shelf(S, (3.35, 0, -D / 2 + .22), 1.5, 2.0, 0, 5); P.shelf(S, (W_ / 2 - .22, 0, -.8), 2.2, 1.95, -90, 8); P.shelf(S, (-3.5, 0, -D / 2 + .22), 1.3, 1.95, 0, 9)
    P.clutter(S, (-1.9, .89, -D / 2 + .62), .5, .3, 3, ("book", "mug", "gear")); P.clutter(S, (-.55, .89, -D / 2 + .58), .5, .3, 6, ("jar", "gear", "flask"))
    WK.crate(S, (3.4, 0, 1.5), .9, .7, .7, -12); WK.crate(S, (3.45, .7, 1.5), .6, .5, .5, 10); P.barrel(S, (3.6, 0, .55), .9); P.barrel(S, (-3.7, 0, 2.7), .95)
    for k, (x, y) in enumerate(((2.35, 2.55), (2.75, 2.2), (-2.6, 2.6))):       # coils of hose on the brick wall
        for j in range(4): S.add(W.torus(.24 - .012 * j, .026, 30, 7), "ax_hose", (x, y, -D / 2 + .08 + .045 * j))
    for x, y, w, h, m in ((-1.9, 1.75, .62, .46, "at_plan"), (-1.15, 1.95, .5, .38, "oldmap"), (-.55, 1.62, .42, .32, "at_plan")): S.add(quadv(w, h), m, (x, y, -D / 2 + .03), (0, 0, (x * 37) % 9 - 4), shadow=False)
    S.add(Mesh([[-2.2, .012, 2.6], [1.0, .012, 2.6], [1.0, .012, .1], [-2.2, .012, .1]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "rug2")
    r = np.random.default_rng(6)
    for k in range(9): S.add(box(.24, .004, .32, .001), "cream" if k % 3 else "at_plan", (r.uniform(-3, 3), .016 + k * .0006, r.uniform(-1.6, 2.6)), (0, r.uniform(0, 360), 0))
    # lamps: an oil lamp on the bench, one on a beam
    for at in ((-2.35, .89, -D / 2 + .55), (-.9, 2.72, .1)):
        S.add(lathe([(.001, 0), (.10, 0), (.11, .03), (.07, .08), (.05, .12), (.06, .13)], 20), "fg_brass", at); S.add(lathe([(.055, .13), (.085, .22), (.045, .36), (.04, .42)], 20), "ax_glass", at, shadow=False); S.add(sphere(.032, 12, 9, 1.9), "lamp_on", (at[0], at[1] + .20, at[2]), shadow=False)
    S.add(tube([(-.9, 2.72 + .44, .1), (-.9, 3.6, .1)], .010, 5), "yd_chain"); S.add(tube(W.crv([(-1.02, 2.80, .1), (-1.0, 3.10, .1), (-.9, 3.18, .1), (-.8, 3.10, .1), (-.78, 2.80, .1)], 4), .009, 5), "fg_brass")
    S.lamp((-2.2, 1.3, -D / 2 + .8), "#ffc070", 4.0, 5.0); S.lamp((-.9, 2.75, .35), "#ffd090", 5.0, 8.0); S.lamp((1.7, 2.6, 1.2), "#ffd9a0", 2.6, 6.0)
    # ---- the test wheel with its brake; a belt from the shaft under the roof keeps it turning
    X, Y, Z, r_ = 1.75, 1.18, -1.15, .58
    S.node("tw", (X, Y, Z))
    k = dict(node="tw")
    S.add(W.zlathe([(r_ * .86, -.07), (r_ + .035, -.07), (r_ + .035, -.045), (r_, -.035), (r_ - .01, .07), (r_ * .86, .07), (r_ * .86, -.07)], 56), "ax_bright", **k)
    S.add(many(tube([(.06, 0, 0), (r_ * .5, 0, 0), (r_ * .88, 0, 0)], [.034, .026, .030], 8), [((0, 0, 0), (0, 0, q * 36), 1.0) for q in range(10)]), "ax_wheel", **k)
    S.add(W.zlathe([(r_ * .80, -.05), (r_ * .88, -.055), (r_ * .88, .055), (r_ * .80, .05), (r_ * .80, -.05)], 48), "ax_wheel", **k); S.add(W.zlathe([(.001, -.10), (.11, -.10), (.11, .10), (.07, .13), (.001, .13)], 26), "ax_wheel", **k)
    S.add(W.zlathe([(.001, -.46), (.035, -.46), (.035, .22), (.001, .22)], 14), "ax_bright", **k); S.add(W.zlathe([(.001, -.42), (.16, -.42), (.15, -.36), (.16, -.30), (.001, -.30)], 24), "wood_red", **k)
    for z in (Z - .22, Z + .17):                                  # cast frame
        for s in (-1, 1): S.add(strut((X + s * .50, .04, z), (X + s * .06, Y - .04, z), .09, .05), "ax_blk")
        S.add(bx(X - .12, X + .12, Y - .09, Y + .08, z - .035, z + .035, .03), "ax_blk"); S.add(bx(X - .42, X + .42, .34, .41, z - .025, z + .025, .012), "ax_blk")
    S.add(box(3.0, .06, .80, .015), "wood_dark", (X - .85, 0, Z)); S.add(nuts([(X + a, .062, Z + b) for a in (-2.2, -1.2, -.6, .55) for b in (-.33, .33)], .026), "ax_bright")
    yS = 3.72                                                     # line shaft and belt
    S.add(rod((X, yS, -D / 2 + .1), (X, yS, 2.4), .032, 12), "ax_bright"); S.add(W.zlathe([(.001, -.06), (.24, -.06), (.23, 0), (.24, .06), (.001, .06)], 34), "wood_red", (X, yS, Z - .36))
    for s in (-1, 1): S.add(strut((X + s * .16, Y, Z - .36), (X + s * .24, yS, Z - .36), .012, .085), "at_belt")
    for z in (-2.6, .8): S.add(strut((X, yS, z), (X, 4.0, z), .05, .06), "ax_blk")
    R = Rig()
    x0 = X - r_ - 1.92 + .46
    R.own("sh", (x0, Y, Z)); cylinder(R, x0, Y, Z, .21, "sh", "ac", L_=.80)
    R.add(shoe(r_, .13, 30), "ax_shoe", (X - .075, Y, Z), part="sh"); R.add(bx(X - r_ - .245, X - r_ - .165, Y - .20, Y + .20, Z - .05, Z + .05, .015), "ax_blk", part="sh")
    for x in (x0 + .12, x0 + .68):
        R.add(bx(x - .05, x + .05, .06, Y - .20, Z - .12, Z + .12, .02), "ax_blk")
    TR._set(S, R, (0, 0, 0), 0, "tb", {})
    v = (x0 - .55, 1.06, Z + .25)                                 # the valve on its post, the hose to the cylinder
    S.add(cyl(.035, v[1], None, 12), "ax_blk", (v[0], 0, v[2])); S.add(lathe([(.17, 0), (.17, .03), (.05, .05), (.001, .05)], 20), "ax_blk", (v[0], 0, v[2])); S.add(lathe([(.001, -.04), (.075, -.04), (.085, .0), (.075, .07), (.03, .09), (.001, .09)], 22), "fg_brass", v)
    S.node("tv", (v[0], v[1] + .06, v[2])); S.add(rod((0, 0, 0), (0, .30, 0), .017, 9), "ax_bright", node="tv"); S.add(sphere(.042, 14, 10), "fg_red", (0, .32, 0), node="tv")
    S.add(tube(W.crv([(v[0] + .06, v[1], v[2]), (v[0] + .22, v[1] - .10, v[2]), (x0 - .20, Y - .16, Z + .10), (x0 - .10, Y, Z), (x0, Y, Z)], 7), .034, 10), "ax_hose")
    t = (x0 - 1.15, .55, Z - .5)                                  # big riveted tank with a gauge
    S.add(lathe([(.001, 0), (.30, .0), (.34, .06), (.34, 1.15), (.28, 1.30), (.001, 1.36)], 34), "ax_iron", (t[0], .12, t[2])); S.add(nuts([(t[0] + math.cos(q) * .342, y, t[2] + math.sin(q) * .342) for y in (.25, .75, 1.2) for q in np.linspace(0, 2 * PI, 25)], .012), "ax_bright")
    S.add(tube(W.crv([(t[0], 1.44, t[2]), (t[0], 1.56, t[2]), (t[0] + .3, 1.5, t[2] + .3), (v[0] - .05, 1.10, v[2])], 6), .030, 9), "fg_copper")
    # ---- the drawing on the wall board, pinned in its middle
    b = (-2.95, 1.42, -1.55)
    g = WK.Grp(S, (b[0], 0, b[2]), 24)
    for s in (-1, 1): g.add(tube([(s * .62, 0, .08), (s * .46, 2.0, -.14)], .028, 7), "wood_dark")
    g.add(tube([(0, 0, -.8), (0, 1.9, -.16)], .026, 7), "wood_dark"); g.add(box(1.36, 1.02, .04, .01), "wood", (0, b[1] - .51, -.03)); g.add(box(1.42, .05, .11, .01), "wood_dark", (0, b[1] - .56, .02))
    S.node("sheet", g.world((0, b[1], .0)), (0, 24, 0)); S.add(box(1.06, .76, .006, .002).move((0, -.38, .006)), "cream", node="sheet"); S.add(quadv(1.06, .76), "at_plan", (0, 0, .013), node="sheet", shadow=False); S.add(sphere(.022, 12, 8), "fg_red", (0, 0, .022), node="sheet")
    # ---- the table with the model that comes apart
    S.node("mtab", (0, 0, 0)); S.into = "mtab"
    P.table(S, (-.6, 0, 1.55), 2.0, .8, .84, 0, "wood_red")
    for s in (-1, 1): S.add(box(1.9, .018, .010, .002), "ax_bright", (-.6, .866, 1.55 + s * .0225))
    for x in np.linspace(-1.5, .3, 26): S.add(box(.028, .012, .085, .002), "wood_dark", (x, .84 + .012, 1.55))
    S.into = None
    sc = .0315
    for n, s in (("mt0", -1), ("mt1", 1)): model(S, n, (-.6 + s * 9.42 * sc, .872 - RT * sc + .012, 1.55), 0, sc, "coach", color="#6b4a3a", lining="#d8c79a", roof="#4e4a4a", seat="#5a6a4a")
    S.node("stool", (0, 0, 0)); S.into = "stool"
    x, z = -.55, -D / 2 + 1.75
    S.add(lathe([(.001, .50), (.21, .50), (.22, .53), (.20, .56), (.001, .56)], 24), "wood_red", (x, 0, z))
    for q in range(4): S.add(rod((x + .20 * math.cos(q * PI / 2 + .8), 0, z + .20 * math.sin(q * PI / 2 + .8)), (x + .13 * math.cos(q * PI / 2 + .8), .51, z + .13 * math.sin(q * PI / 2 + .8)), .018, 7), "wood_dark")
    S.into = None


# ================================================================ alp: the face of a tunnel in the mountains
def alp(S):
    S.room = [-3.2, 3.2, .2, 4.4, -5, 12]
    looks.dome(S, "indoor")
    P.mats(S); L.mats(S); gmats(S); WK.mats(S); GW.mats(S)
    S.mat("al_rock", "#ffffff", T.get(S.texdir, "al_rock", T.blotch, "#8d8074", "#5f554f", "#b5a795", 2048, 9, 31, 900, "#4a4240"), 3.4, .95, bump=.95)
    S.mat("al_face", "#ffffff", S.mats["al_rock"]["tex"], 2.4, .95, bump=.95); S.mats["al_face"]["color"] = "#cfc4b4"
    S.mat("al_sun", "#fff6da", kind="flat", emit=1.4); S.mat("al_beam", "#ffe6b0", T.get(S.texdir, "shaft", T.shaft), 1.0, kind="glow", alpha=.55)
    rg = np.random.default_rng(3)
    n1, n2 = T.noise(256, 6, 5, 5), T.noise(256, 22, 6, 4)
    ro = lambda u, v, k=1.0: k * ((n1[(u * 9).astype(int) % 256, (v * 9).astype(int) % 256] - .5) * 1.3 + (n2[(u * 14).astype(int) % 256, (v * 14).astype(int) % 256] - .5) * .5)
    a, z = np.linspace(-.12 * PI, 1.12 * PI, 96), np.linspace(-6.4, 9, 150)
    A, Z = np.meshgrid(a, z, indexing="ij")
    R = 3.05 + ro(A * 3.0 + 20, Z + 20, .85)
    m = sheet(np.stack([R * np.cos(A), 1.25 + R * np.sin(A) * 1.02, Z], 2)); S.add(m.outward((0, 1.5, 1)) if False else P.both(m), "al_rock")
    x, y = np.linspace(-3.6, 3.6, 90), np.linspace(-.3, 5, 70)
    X, Y = np.meshgrid(x, y, indexing="ij")
    f = sheet(np.stack([X, Y, -4.6 + ro(X + 9, Y + 5, .75) - .10 * np.hypot(X, Y - 1.6)], 2)); S.add(P.both(f), "al_face")
    S.node("dark", (0, 0, 0)); S.node("hole", (0, -30, 0))        # the break-through: day light behind the face
    q = np.linspace(0, 2 * PI, 27)[:-1]
    rr = .95 + .28 * np.sin(q * 3 + 1) + .16 * np.sin(q * 7)
    S.add(Mesh([[0, 0, 0]] + [[rr[i] * math.cos(q[i]), rr[i] * math.sin(q[i]), 0] for i in range(26)], [[0, i + 1, (i + 1) % 26 + 1] for i in range(26)]), "al_sun", node="hole", shadow=False)
    for i in range(7):
        c = i * .9 + .2
        S.add(P.both(Mesh([[0, 0, .02], [math.cos(c) * .5, math.sin(c) * .5, .02], [math.cos(c) * 2.6 + .3, math.sin(c) * 1.8 - .8, 6.5], [math.cos(c + .5) * 2.4 + .3, math.sin(c + .5) * 1.8 - .8, 6.5]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 1], [1, 1], [1, 0], [0, 0]])), "al_beam", node="hole", shadow=False)
    def stone(sd, s):
        r = np.random.default_rng(sd); m = sphere(s, 9, 6)
        v = m.v / np.linalg.norm(m.v, axis=1, keepdims=True); k = np.round(v * 1.7) / 1.7
        return sheet((k * s * (1 + .2 * np.sin(v @ r.uniform(-4, 4, 3))[:, None])).reshape(-1, 3)) if False else Mesh(k * s * (1 + .18 * np.sin(v @ r.uniform(-4, 4, 3))[:, None]), m.i).flat()
    for i in range(16):                                           # lumps of the face that burst out
        c = i * 2.4; d = .28 + .085 * i
        S.node(f"rk{i}", (.15 + math.cos(c) * d, 1.75 + math.sin(c) * d * .9, -4.55)); S.add(stone(i, .20 + .16 * ((i * 7) % 5) / 5), "al_face", node=f"rk{i}")
    gx, gz = np.meshgrid(np.linspace(-3.4, 3.4, 80), np.linspace(-5.4, 9, 150), indexing="ij")
    S.add(sheet(np.stack([gx, .02 + .16 * ro(gx + 30, gz + 30, 1) + .5 * _s((np.abs(gx) - 2.0) / 1.3), gz], 2)).outward((0, -9, 0)), "al_rock")
    pts = [(rg.uniform(1.4, 2.7) * rg.choice([-1, 1]), rg.uniform(-4.4, 6)) for _ in range(150)] + [(rg.uniform(-2.4, 2.4), rg.uniform(-4.5, -3.8)) for _ in range(50)]
    for i, (px, pz) in enumerate(pts): S.add(stone(100 + i % 9, float(rg.uniform(.05, .24))), "al_rock", (px, .06 + .45 * float(_s((abs(px) - 2.0) / 1.3)), pz), tuple(rg.uniform(0, 360, 3)))
    TR.track(S, [(0, -3.4), (0, 11)], near=(0, 0, 0), weeds=0, stones=.4)
    for z_ in (-1.9, 1.0, 3.9, 6.8):                              # timber frames and lamps
        for s in (-1, 1): S.add(strut((s * 2.35, 0, z_), (s * 2.05, 3.25, z_), .20, .20, .02), "wood_dark")
        S.add(box(4.7, .24, .24, .02), "wood_dark", (0, 3.22, z_)); S.add(strut((-2.1, 2.6, z_), (-1.4, 3.25, z_), .10, .12), "wood"); S.add(strut((2.1, 2.6, z_), (1.4, 3.25, z_), .10, .12), "wood")
        for s in (-1, 1):
            c = (s * 1.86, 2.45, z_ + .16)
            S.add(lathe([(.085, 0), (.09, .03), (.06, .05)], 16), "fg_brass", c); S.add(lathe([(.06, .05), (.075, .13), (.055, .23)], 16), "ax_glass", c, shadow=False); S.add(lathe([(.085, .23), (.03, .30), (.001, .31)], 16), "fg_brass", c); S.add(sphere(.034, 10, 8, 1.7), "lamp_on", (c[0], c[1] + .12, c[2]), shadow=False)
            S.add(tube([(c[0], c[1] + .3, c[2]), (c[0], 3.3, z_)], .010, 5), "yd_chain")
        S.lamp((1.5, 2.4, z_ + .3), "#ffb868", 3.6, 5.5); S.lamp((-1.5, 2.4, z_ + .3), "#ffb868", 3.0, 5.5) if z_ < 2 else None
    # the drill on its carriage: it hammers along z (node dr), its bit turns
    for z_ in (-2.2, -1.0): S.add(W.torus(.24, .05, 26, 8), "ax_blk", (.72, RT + .27, z_), (0, 90, 0)); S.add(W.torus(.24, .05, 26, 8), "ax_blk", (-.72, RT + .27, z_), (0, 90, 0)); S.add(rod((-.72, RT + .27, z_), (.72, RT + .27, z_), .04, 9), "ax_bright")
    S.add(box(1.30, .14, 2.0, .02), "ax_iron", (0, RT + .36, -1.6)); S.add(cyl(.085, 1.55, None, 18), "ax_iron", (0, RT + .48, -1.7), scale=(1, .42, 1)); S.add(strut((0, RT + .5, -.75), (0, 1.22, -1.68), .06, .06), "ax_iron")
    S.add(lathe([(.14, 0), (.14, .20), (.001, .20)], 20), "fg_brass", (0, 1.10, -1.7))
    S.node("dr", (0, 1.42, -1.7), (4, 0, 0)); k = dict(node="dr"); T_ = lambda pr, s=24: W.zlathe(pr, s)
    S.add(T_([(.001, .85), (.10, .85), (.13, .80), (.13, .50), (.165, .48), (.165, -.55), (.13, -.58), (.10, -.80), (.055, -.84), (.001, -.84)]), "fg_brass", **k)
    for z_ in (.46, .10, -.26, -.52): S.add(T_([(.166, z_ - .025), (.19, z_ - .025), (.19, z_ + .025), (.166, z_ + .025)]), "ax_iron", **k)
    S.add(box(.10, .10, 1.7, .02), "ax_blk", (0, -.26, -.10), **k)
    for s in (-1, 1): S.add(rod((s * .12, 0, .72), (s * .42, -.04, .86), .022, 9), "ax_bright", **k); S.add(rod((s * .40, -.04, .85), (s * .54, -.05, .90), .032, 10), "fg_leather", **k)
    S.node("bit", (0, 0, -.8), parent="dr"); S.add(T_([(.001, .1), (.036, .1), (.036, -1.65), (.001, -1.65)], 8), "ax_bright", node="bit"); S.add(T_([(.001, -1.62), (.085, -1.68), (.085, -1.78), (.001, -1.90)], 8), "ax_bright", node="bit")
    for q in range(6): S.add(W.torus(.040, .010, 12, 5), "ax_blk", (0, 0, -.2 - q * .24), (18, 0, 0), node="bit")
    for q in range(5):                                            # the air hose: jerks with every blow (nodes hs0..4 hang on each other)
        S.node(f"hs{q}", ((.16, .06, .35) if not q else (.34, -.10 - .05 * q, .42)), parent="dr" if not q else f"hs{q - 1}")
        S.add(tube(W.crv([(0, 0, 0), (.12, -.02, .12), (.24, -.05 - .025 * q, .30), (.34, -.10 - .05 * (q + 1), .42)], 5), .058, 12), "ax_hose", node=f"hs{q}"); S.add(sphere(.060, 14, 9), "fg_brass" if not q else "ax_hose", node=f"hs{q}")
    # tools about
    WK.crate(S, (-1.95, .25, -2.6), .7, .55, .55, 20); P.barrel(S, (2.0, .15, -2.9), .8); WK.crate(S, (2.0, .2, 1.9), .8, .6, .6, -15)
    for x_, z_, q in ((-1.7, -.8, 12), (-1.85, -.7, 16), (1.75, -.3, -14)): S.add(rod((x_, .1, z_), (x_ - math.sin(math.radians(q)) * 1.4, 1.5, z_ - .1), .022, 7), "wood"); S.add(box(.46, .05, .06, .015), "ax_iron", (x_ - math.sin(math.radians(q)) * 1.4, 1.5, z_ - .1))


# ================================================================ gorge: a mountain line on a rock shelf over a river
def gorge_h(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = .6 * np.sin(x * .13 + z * .2) + .4 * np.sin(z * .37 - x * .07 + 1)
    return -13 * _s((z - 4.2 - .8 * n) / 17) + .25 * n * _s((np.abs(z) - 3.4) / 3) + 1.5 * _s((-4.2 - z) / 3) + 15 * _s((z - 34) / 40) - .02


GX = [-14.16 - 5 - q for q in (1.0, 11.4, 21.8, 32.2, 42.6)]       # middles of the goods cars behind an engine whose middle is x = 0


def gorge(S, HERO, TD):
    S.room = [-150, 150, -6, 80, -80, 60]
    looks.dome(S, "warmday")
    GW.mats(S); L.mats(S); WK.mats(S); gmats(S); P.mats(S)
    S.mat("tr_g1", "#7c8f6d", rough=1); S.mat("tr_g2", "#8ea3a6", rough=1); S.mat("go_water", "#3f8fa0", rough=.12, metal=.1)
    O.hills(S, "f1", "tr_g1", 51, 120, 190, 46, (-180, 180), y=-14, sharp=.8, trees=260)
    O.hills(S, "f2", "tr_g2", 53, 200, 300, 86, (-180, 180), y=-14, sharp=.9)
    H_ = gorge_h
    GW.terrain(S, H_, -150, 120, -12, 60, step=.9)
    S.add(ground(290, 26, 40).move((-15, -12.2, 26)), "go_water")
    TR.track(S, [(-150, 0), (120, 0)], near=(-20, 0, 26), weeds=.4)
    L.cliff(S, [(-152, -7.0), (-80, -8.0), (-30, -6.8), (20, -7.8), (70, -6.6), (122, -7.5)], 8.5, "rock_grey", 5, 1.0, 0)
    L.cliff(S, [(-152, -21), (-40, -20), (40, -21), (122, -20)], 19, "rock_grey", 8, 1.2, 0, .25)
    top = lambda x, z: 8.2 + 0 * np.asarray(x, float)
    WD.grove(S, lambda x, z: (z < -11) & (z > -19), (-150, 120, -19, -11), 60, ("pine", "spruce"), top, 4, 0, None, "summer", gap=.7)
    WD.grove(S, lambda x, z: (z > 9) & (z < 20), (-150, 120, 9, 20), 90, ("spruce", "pine", "birch"), H_, 7, 0, None, "summer", gap=.7)
    WD.grove(S, lambda x, z: z > 40, (-150, 120, 40, 58), 90, ("spruce", "pine"), H_, 9, 0, None, "summer", gap=.7)
    GW.lawn(S, lambda x, z: (z > 2.9) & (z < 8), H_, (-70, 50, 2.9, 8), 24000, .22, 5, focus=(-20, 4), fall=26); GW.lawn(S, lambda x, z: (z < -2.9) & (z > -6), H_, (-70, 50, -6, -2.9), 12000, .2, 6, focus=(-20, -4), fall=26)
    r = np.random.default_rng(5)
    GW.flowers(S, [(x, z) for x, z in zip(r.uniform(-60, 40, 260), r.uniform(3.2, 7.5, 260))], "mixed", H_, 1.2, 3)
    L.telegraph(S, [(x, float(H_(x, -4.0)), -4.0) for x in range(-146, 118, 18)], 7.2, 0)
    GW.rail_fence(S, [(-148, 4.6), (118, 4.6)], .95, 2, H_, seed=9, gap=2.6)
    TR.steam_loco(S, (0, 0, 0), node="en", **HERO); TR.tender(S, (TD, 0, 0), node="td", color=HERO["color"], lining=HERO["lining"], text=HERO["number"]); pump(S)
    for i, c in enumerate(("#6f7f5a", "#8a4a38", "#5f6f7a", "#8a6a3a")): RO.goods(S, (GX[i], 0, 0), f"b{i}", c, snow=False)
    for i in range(4):                                            # the pipe under the cars and its hoses
        S.add(W.xlathe([(.001, -4.6), (.055, -4.6), (.055, 4.6), (.001, 4.6)], 12), "ax_iron", (0, .92, 1.36), node=f"b{i}")
        for d in (-1, 1):
            n = f"hz{i}{'b' if d < 0 else 'f'}"
            S.node(n, (d * 4.6, .92, 1.36), parent=f"b{i}")
            S.add(tube(W.crv([(0, 0, 0), (d * .14, -.02, 0), (d * .36, -.17, 0), (d * .56, -.26, 0)], 6), .066, 12), "ax_hose", node=n); S.add(W.xlathe([(.055, -.06), (.095, -.06), (.095, .06), (.055, .06)], 16), "fg_brass", node=n)
            S.add(rod((d * .52, -.25, 0), (d * .62, -.275, 0), .084, 14), "fg_brass", node=n)
    S.land = gorge_h


# ================================================================ street: the bike whose brake is always on
def street(S):
    S.opt = dict(getattr(S, "opt", None) or {}, car_color="#4a7fb0", car_second="#f3ead6", sign="", dress=0)
    HO.sidestreet(S)
    gmats(S)
    W.bicycle(S, (0, .03, 0), 0, "bk", color="#f0a92e")
    R_ = .345
    c = (.53, R_, 0)
    for n, a, s in (("pa", 128, 1), ("pb", 52, -1)):              # two red shoes that bite the front tyre
        S.node(n, c, parent="bk")
        q = np.radians(np.linspace(a - 17, a + 17, 9))
        o = [(math.cos(v) * (R_ + .004), math.sin(v) * (R_ + .004)) for v in q] + [(math.cos(v) * (R_ + .062), math.sin(v) * (R_ + .062)) for v in q[::-1]]
        S.add(extrude(o[::-1] if s else o, .075), "ax_shoe", node=n); S.add(sphere(.030, 14, 9), "ax_bright", (math.cos(math.radians(a)) * (R_ + .07), math.sin(math.radians(a)) * (R_ + .07), .02), node=n)
    S.add(tube(W.crv([(c[0] + math.cos(math.radians(q)) * (R_ + .10), c[1] + math.sin(math.radians(q)) * (R_ + .10), .045) for q in (136, 112, 90, 68, 44)], 5), .016, 8), "ax_bright", node="bk")
    S.add(tube(W.crv([(.50, .80, .045), (.42, .90, .10), (.34, 1.0, .16), (.30, .97, .22)], 6), .008, 6), "ax_blk", node="bk")
    S.node("lev", (.30, .955, .27), parent="bk"); S.add(rod((0, 0, 0), (-.02, -.085, .01), .011, 7), "ax_shoe", node="lev"); S.add(rod((-.02, -.085, .01), (-.13, -.095, .01), .011, 7), "ax_shoe", node="lev")
    S.nodes["bk"]["scale"] = [.72] * 3


# ================================================================ modern: a long goods train of today at sunrise
MOD = [("diesel", 0.0)]


def modern_h(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = .5 * np.sin(x * .11 + z * .1) + .4 * np.sin(z * .23 - x * .05 + 1)
    return -.02 - .45 * _s((z - 3.4) / 3) + .35 * n * _s((np.abs(z) - 5) / 8)


def modern(S):
    S.room = [-150, 150, .1, 80, -70, 60]
    looks.dome(S, "sunset")
    GW.mats(S); L.mats(S); WK.mats(S); gmats(S); P.mats(S)
    S.mat("fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 120.0, .95); S.mat("tr_m2", "#7f8fa8", rough=1)
    O.hills(S, "f1", "fields", 61, 110, 180, 12, (-180, 180), y=-1, trees=90); O.hills(S, "f2", "tr_m2", 63, 200, 300, 38, (-180, 180), y=-1, sharp=.6)
    H_ = modern_h
    GW.terrain(S, H_, -150, 120, -60, 40, step=.9)
    TR.track(S, [(-150, 0), (120, 0)], near=(0, 0, 26), weeds=.4); TR.track(S, [(-150, -5.4), (120, -5.4)], near=(0, -5, 8), weeds=.3)
    GW.meadow(S, lambda x, z: z > 4.6, H_, (-44, 44, 4.6, 18), 22000, .45, 2, focus=(0, 6), fall=20); GW.lawn(S, lambda x, z: (z > 2.9) & (z < 5), H_, (-50, 50, 2.9, 5), 18000, .16, 5, focus=(0, 4), fall=24)
    GW.lawn(S, lambda x, z: (z < -8) & (z > -14), H_, (-60, 60, -14, -8), 14000, .26, 6, focus=(0, -9), fall=30)
    L.telegraph(S, [(x, float(H_(x, -9.5)), -9.5) for x in range(-146, 118, 22)], 8.5, 0)
    for i, (x, z, h) in enumerate(((-46, -44, 30), (-8, -52, 34), (34, -40, 28), (74, -56, 33))):      # wind turbines
        S.add(lathe([(.9, 0), (.42, h), (.001, h)], 18), "trim", (x, 0, z)); S.add(box(3.0, 1.1, 1.1, .3), "trim", (x - .0, h - .2, z), (0, 90, 0)); S.node(f"tb{i}", (x, h + .3, z + 1.8))
        S.add(sphere(.75, 16, 10), "trim", node=f"tb{i}")
        for k in range(3): S.add(sheet(np.array([[(-.55 * (1 - v) - .08, v * 13, .1), (.10, v * 13, .22 * (1 - v)), (.42 * (1 - v) + .05, v * 13, -.05)] for v in np.linspace(0, 1, 9)])), "trim", rot=(0, 0, k * 120), node=f"tb{i}"); S.add(sheet(np.array([[(.42 * (1 - v) + .05, v * 13, -.05), (.10, v * 13, -.12), (-.55 * (1 - v) - .08, v * 13, .1)] for v in np.linspace(0, 1, 9)])), "trim", rot=(0, 0, k * 120), node=f"tb{i}")
    for x in (-24, -19, -14): WK.silo(S, (x, 0, -24), 12, 2.3)
    L.barn(S, (-32, 0, -26), 10, wall="#9a4a3c")
    for x, z, h in ((14, -17, 9), (22, -21, 8), (48, -18, 10), (-56, -19, 9), (-70, -16, 10)): L.oak(S, (x, float(H_(x, z)), z), h, int(x + 80), 300)
    m = [TR.diesel_loco(S, (0, 0, 0), node="d0", color="#d8622c", second="#2c3f58", line="#f4e6c4", number="51")]
    X = [0.0]
    for i, (k, c) in enumerate((("tank", "#d9d4c6"), ("box", "#3f6f8c"), ("tank", "#c9ccd0"), ("box", "#b5503a"), ("tank", "#d9d4c6"), ("box", "#4f7a58"))):
        q = TR.tank_wagon(S, (0, 0, 0), node=f"m{i}", color=c) if k == "tank" else TR.boxcar(S, (0, 0, 0), node=f"m{i}", color=c)
        X.append(round(X[-1] + TR.couple(m[-1], q), 3)); m.append(q); S.nodes[f"m{i}"]["at"] = [X[-1], 0, 0]
    S.extra_train = X
    for i, q in enumerate(m):                                     # the pipe and its hoses, as on the old train
        n = "d0" if not i else f"m{i - 1}"
        f, b = q["front"], q["back"]
        S.add(W.xlathe([(.001, b + .55), (.055, b + .55), (.055, f - .55), (.001, f - .55)], 12), "ax_iron", (0, .95, 1.42), node=n)
        for x, d in ((f - .55, 1), (b + .55, -1)):
            S.add(tube(W.crv([(x, .95, 1.42), (x + d * .14, .94, 1.42), (x + d * .36, .78, 1.42), (x + d * .52, .70, 1.42)], 6), .062, 12), "ax_hose", node=n); S.add(rod((x + d * .47, .71, 1.42), (x + d * .57, .685, 1.42), .080, 14), "fg_brass", node=n); S.add(W.xlathe([(.055, -.06), (.095, -.06), (.095, .06), (.055, .06)], 16), "fg_brass", (x, .95, 1.42), node=n)
