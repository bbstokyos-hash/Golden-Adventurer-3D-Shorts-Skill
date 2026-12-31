"""Heavy equipment: bulldozer with a long boom, water cannon, oil derrick, well head, pumps, tents, tank lorry, detonator.

Every object faces +x. Give `node` a name and shots can move it.
"""
import math
import numpy as np
import tex as T
import props as P
import rides as V
from kit import box, cyl, lathe, sphere, sheet, extrude, tube, sag, many, Mesh
from land import frame

INK = .026


def mats(S):
    V.mats(S)
    if "canvas" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    S.mat("canvas", "#ffffff", g("canvas", T.blotch, "#d8c79c", "#a8925f", "#efe2bd", 1024, 7, 71, 0), 3.0, .95, bump=.35)
    S.mat("canvas_dark", "#ffffff", g("canvas_dark", T.blotch, "#8f7a55", "#5f4f38", "#ad9769", 1024, 7, 72, 0), 3.0, .95, bump=.35)
    S.mat("dozer", "#f0a51c", rough=.34, metal=.1)
    S.mat("dozer_dark", "#b8700f", rough=.5, metal=.1)
    S.mat("shield", "#ffffff", g("shield", T.ribs, "#b9c3cc", seed=73, dirt=.7), 1.6, .32, .6, bump=.6)
    S.mat("burnt", "#3a2f33", rough=.8, metal=.3)
    S.mat("hot", "#ff7a2a", kind="flat", emit=1.5)
    S.mat("danger", "#d8301f", rough=.3)
    S.mat("hosepipe", "#b5483a", rough=.8)


def _bolts(A, pts, r=.022, mat="iron"):
    A(many(sphere(r, 6, 4), [(p, (0, 0, 0), 1) for p in pts]), mat, shadow=False)


def _sum(L):
    M = L[0]
    for m in L[1:]:
        M = M + m
    return M


def lattice(a, b, w0, w1, n, r=.05, r2=.028):
    """square lattice beam from a to b: (main bars, braces)"""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0, 0, 1]) if abs(d[2]) < .9 else np.cross(d, [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    C = lambda k, s, t: a + (b - a) * k + (u * s + v * t) * (w0 + (w1 - w0) * k) / 2
    q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    br = []
    for k in range(n):
        for j in range(4):
            c, e = q[j], q[(j + 1) % 4]
            x, y = (c, e) if (k + j) % 2 else (e, c)
            br.append(tube([C(k / n, *x), C((k + 1) / n, *y)], r2, 4, False))
            br.append(tube([C(k / n, *c), C(k / n, *e)], r2, 4, False))
    return _sum([tube([C(0, *c), C(.5, *c), C(1, *c)], r, 6) for c in q]), _sum(br)


def dozer(S, at, yaw=0, node="dozer", boom=16.0, charge="charge", color="dozer"):
    """bulldozer, 4.4 m long, with a heat shield; boom > 0 adds a lattice arm that long with a steel drum hanging from its tip (node `charge`)"""
    mats(S)
    S.node(node, at, (0, yaw, 0))
    A = frame(S, (0, 0, 0), 0, node)
    ln = lambda p, w=.012: S.line(p, w, node=node)
    for s in (-1, 1):                                             # tracks: plates round two big wheels
        z, L, R = s * 1.12, 1.35, .50
        per = 4 * L + 2 * math.pi * R
        pl, path = [], []
        for k in np.linspace(0, 1, 47)[:-1]:
            d = k * per
            if d < 2 * L:
                p, a = (-L + d, 2 * R), 0
            elif d < 2 * L + math.pi * R:
                q = (d - 2 * L) / R
                p, a = (L + math.sin(q) * R, R + math.cos(q) * R), -math.degrees(q)
            elif d < 4 * L + math.pi * R:
                p, a = (L - (d - 2 * L - math.pi * R), 0), 180
            else:
                q = (d - 4 * L - math.pi * R) / R
                p, a = (-L - math.sin(q) * R, R - math.cos(q) * R), 180 - math.degrees(q)
            pl.append(((p[0], p[1] + .08, z), (0, 0, a), 1))
            path.append((p[0], p[1] + .08))
        A(many(box(.155, .075, .52, .012, False), pl), "iron", ink=.012, edge=0)
        A(many(box(.04, .09, .52, .006, False).move((0, .05, 0)), pl), "steel_grey", edge=0)
        A(extrude(np.array(path) * [.96, .90] + [0, .058], .34), "burnt", (0, 0, z))
        for x, r in ((-L, .40), (L, .40)):
            A(lathe([(.001, .02), (r * .30, .05), (r * .34, .02), (r * .80, .02), (r * .86, .06), (r, .06), (r, -.06)], 22), color, (x, R + .08, z + s * .20), (90 * s, 0, 0), ink=.012)
            _bolts(A, [(x + math.cos(q) * r * .55, R + .08 + math.sin(q) * r * .55, z + s * .235) for q in np.linspace(0, 2 * math.pi, 7)[:-1]], .028)
        for x in (-.72, -.24, .24, .72):
            A(lathe([(.001, .06), (.14, .05), (.15, 0), (.15, -.04)], 14), "dozer_dark", (x, .28, z + s * .18), (90 * s, 0, 0), ink=.008)
        A(box(2.2, .16, .10, .02), color, (0, .50, z + s * .20), ink=.012)
        A(box(1.7, .05, .56, .015), "iron", (-.2, 1.18, z), ink=.012)      # mud guard
    A(box(3.0, .50, 1.5, .05), "iron", (0, .55, 0), ink=.02)
    A(extrude([(.10, 1.0), (.10, 1.92), (.22, 2.02), (1.62, 1.94), (1.74, 1.82), (1.74, 1.0)], 1.10), color, ink=INK)      # engine cover
    for s in (-1, 1):
        for x in np.linspace(.36, 1.42, 7):
            A(box(.045, .46, .02, .005), "iron", (x, 1.30, s * .555))
        ln([[(.16, 1.22, s * .562), (1.68, 1.22, s * .562)], [(.16, 1.84, s * .562), (1.66, 1.82, s * .562)]], .008)
    A(box(.05, .70, .90, .01), "iron", (1.765, 1.10, 0), ink=.012)
    for z in np.linspace(-.38, .38, 8):
        A(box(.03, .64, .035, .006), "steel_grey", (1.80, 1.13, z), edge=0)
    A(tube([(.95, 1.9, .28), (.95, 2.75, .28), (.86, 2.92, .28)], .062, 10), "burnt", ink=.014)
    A(cyl(.095, .40, seg=14), "burnt", (.95, 2.05, .28), ink=.012)
    A(cyl(.11, .22, seg=14), "iron", (.55, 1.98, -.22), ink=.012)
    for s in (-1, 1):
        A(lathe([(.11, -.07), (.12, .03), (.09, .05), (.001, .055)], 16), "chrome", (1.70, 2.06, s * .42), (0, 0, -90), ink=.012)
        A(sphere(.088, 12, 6).move(scale=(.35, 1, 1)), "headlight", (1.74, 2.06, s * .42), shadow=False)
    A(box(.95, .16, 1.30, .03), "iron", (-.55, 1.06, 0), ink=.016)             # driver's place
    A(box(.62, .16, .70, .06), "seat", (-.62, 1.22, 0), ink=.014)
    A(box(.16, .62, .70, .06), "seat", (-.94, 1.28, 0), (0, 0, 8), ink=.014)
    for z in (-.22, -.10, .12, .24):
        A(tube([(-.10, 1.5, z), (-.24, 2.02, z)], .016, 6), "steel_grey")
        A(sphere(.036, 8, 5), "red" if z > 0 else "iron", (-.24, 2.03, z), ink=.006)
    A(box(.5, .40, 1.3, .04), color, (-1.42, 1.0, 0), ink=INK)                 # tank behind
    A(cyl(.07, .06, seg=12), "chrome", (-1.42, 1.40, .3), ink=.006)
    # heat shield: corrugated sheets in front and on top, with a slit to look through
    for s in (-1, 1):
        A(tube([(-1.30, 1.2, s * .95), (-1.30, 3.62, s * .95)], .042, 7), "iron", ink=.010)
        A(tube([(.06, 1.2, s * .95), (.06, 3.70, s * .95)], .042, 7), "iron", ink=.010)
        A(box(1.3, .26, .03, .006), "shield", (-.62, 1.02, s * 1.0), ink=.016)
    A(box(1.75, .05, 2.2, .012), "shield", (-.62, 3.62, 0), (0, 0, 3), ink=.020)
    A(box(.04, 1.02, 2.1, .006), "shield", (.10, 1.10, 0), ink=.018)
    A(box(.04, .52, 2.1, .006), "shield", (.10, 3.14, 0), ink=.018)
    _bolts(A, [(.13, y, z) for y in (1.18, 2.04, 3.20, 3.58) for z in np.linspace(-.95, .95, 8)], .024)
    # blade
    B = np.array([[(2.52 + .26 * (2 * k - 1) ** 2, .12 + 1.05 * k, z) for z in (-1.62, 1.62)] for k in np.linspace(0, 1, 9)])
    A(sheet(B).outward((99, 1, 0)), "dozer_dark")
    A(sheet(B - [.09, 0, 0]).outward((99, 1, 0)), "dozer_dark", ink=INK)
    A(sheet(B + [.02, 0, 0]).outward((-99, 1, 0)), color)
    A(box(.12, .14, 3.26, .02), "steel_grey", (2.76, .06, 0), ink=.014)
    for s in (-1, 1):
        A(tube([(2.5, .5, s * 1.1), (.9, .46, s * 1.46), (-.4, .56, s * 1.46)], .085, 8), color, ink=.016)
        A(tube([(1.72, 1.62, s * .40), (2.50, .86, s * .70)], .05, 8), "chrome", ink=.010)
        A(tube([(1.60, 1.74, s * .37), (2.10, 1.25, s * .55)], .075, 8), "iron", ink=.010)
    if boom:
        h0, tip = np.array([1.5, 2.36, 0]), np.array([2.2 + boom, 3.05, 0])
        for s in (-1, 1):
            A(tube([(.9, 1.2, s * .62), (1.5, 2.34, s * .34)], .06, 7), "iron", ink=.012)
            A(tube([(2.1, 1.3, s * .62), (1.5, 2.34, s * .34)], .06, 7), "iron", ink=.012)
        M, R_ = lattice(h0, tip, .66, .40, 17, .050, .026)
        A(M, "danger", ink=.016)
        A(R_, "steel_grey", ink=.008)
        mast = np.array([1.3, 4.5, 0])
        for s in (-1, 1):
            A(tube([(1.4, 2.5, s * .33), mast], .05, 6), "danger", ink=.012)
            A(tube([mast, tip * .55 + h0 * .45 + [0, .3, s * .24]], .018, 4), "iron")
            A(tube([mast, (-1.42, 3.70, s * 1.0)], .018, 4), "iron")          # stays end on the roof, clear of the driver
        A(tube([mast, tip + [0, .2, 0]], .020, 4), "iron")
        S.node(charge, tuple(tip - [0, .25, 0]), (0, 0, 0), node)
        barrel_bomb(S, (0, -.78, 0), charge, True)
    return node


def barrel_bomb(S, at, node=None, chains=False):
    """red steel drum lying on its side, with hoops, warning signs and a fuse wire"""
    mats(S)
    C = frame(S, at, 0, node)
    if chains:
        for s in (-1, 1):
            C(tube([(0, .78, 0), (0, .36, s * .30)], .022, 5), "iron", ink=.006)
    C(cyl(.36, 1.06, seg=24), "danger", (-.53, 0, 0), (0, 0, -90), ink=.026)
    for k in (.03, .34, .66, .97):
        C(lathe([(.36, -.03), (.392, 0), (.36, .03)], 24), "danger", (-.53 + 1.06 * k, 0, 0), (0, 0, -90), ink=.008)
    S.mat("tnt", "#ffffff", T.get(S.texdir, "sign_tnt", T.sign, "DANGER", 1024, 420, "#f7d23c", "#1b1420", "#1b1420", .80, None, .12), 1.0, .5)
    for s in (-1, 1):
        C(V.decal([(-s * .34, -.15, s * .395), (s * .34, -.15, s * .395), (s * .34, .13, s * .395), (-s * .34, .13, s * .395)]), "tnt", shadow=False)
    C(tube(sag((-.4, .28, 0), (-1.3, .55, 0), .18), .016, 5), "yellow")


def cannon(S, at, yaw=0, node=None, shield=True):
    """water cannon on a sled behind a metal sheet. The nozzle ends 1.35 m ahead of `at`, 1.6 m up"""
    mats(S)
    A = frame(S, at, yaw, node)
    for s in (-1, 1):
        A(tube([(-1.0, .10, s * .42), (.9, .10, s * .42), (1.1, .24, s * .42)], .05, 7), "iron", ink=.012)
        A(tube([(-.2, .12, s * .40), (.1, .95, 0)], .04, 6), "iron", ink=.010)
    A(tube([(.6, .12, 0), (.1, .95, 0)], .04, 6), "iron", ink=.010)
    A(lathe([(.001, -.14), (.16, -.13), (.19, 0), (.16, .13), (.001, .14)], 16), "red", (.1, 1.02, 0), ink=.016)
    A(tube([(.1, 1.05, 0), (.6, 1.28, 0), (1.35, 1.58, 0)], [.095, .085, .058], 10), "red", ink=.016)
    A(cyl(.075, .16, seg=12), "brass", (1.30, 1.56, 0), (0, 0, -68), ink=.010)
    A(tube([(-.05, 1.02, 0), (-.8, .9, 0), (-1.1, .3, 0)], .07, 8), "hosepipe", ink=.012)
    t = np.linspace(0, 2 * math.pi, 17)
    A(tube(np.stack([t * 0 - .12, 1.20 + np.sin(t) * .15, np.cos(t) * .15], 1), .018, 5, False), "yellow", ink=.006)
    if shield:
        A(box(.04, .85, 1.5, .006), "shield", (.48, .30, 0), (0, 0, -8), ink=.018)
        A(box(.05, .10, 1.5, .01), "iron", (.50, .62, 0), (0, 0, -8), ink=.008)


def wellhead(S, at, node=None):
    """torn pipe stump with flanges, bolts and broken valves"""
    mats(S)
    A = frame(S, at, 0, node)
    A(cyl(1.5, .22, 1.6, 20), "concrete", (0, 0, 0), ink=.02)
    for r, y, h in ((.34, .2, .5), (.58, .62, .12), (.58, .78, .12), (.36, .9, .55), (.54, 1.38, .12)):
        A(cyl(r, h, seg=20), "burnt", (0, y, 0), ink=.018)
    _bolts(A, [(math.cos(q) * .48, 1.52, math.sin(q) * .48) for q in np.linspace(0, 2 * math.pi, 9)[:-1]], .05)
    r = np.random.default_rng(4)
    for k in range(7):                                            # torn lip
        q = k / 7 * 2 * math.pi
        A(Mesh([(math.cos(q) * .28, 1.48, math.sin(q) * .28), (math.cos(q + .7) * .28, 1.48, math.sin(q + .7) * .28), (math.cos(q + .35) * .46, 1.9 + r.random() * .3, math.sin(q + .35) * .46)], [[0, 1, 2], [2, 1, 0]]), "burnt", ink=.012)
    t = np.linspace(0, 2 * math.pi, 17)
    for yaw in (30, 200):
        a = math.radians(yaw)
        A(tube([(0, 1.15, 0), (math.cos(a) * 1.1, 1.15, math.sin(a) * 1.1)], .15, 10), "burnt", ink=.016)
        A(cyl(.30, .12, seg=16), "burnt", (math.cos(a) * 1.05, 1.15, math.sin(a) * 1.05), (0, -yaw, -90), ink=.014)
        A(tube(np.stack([np.cos(t) * .26 + math.cos(a) * .7, t * 0 + 1.62, np.sin(t) * .26 + math.sin(a) * .7], 1), .03, 5, False), "danger", ink=.008)


def derrick(S, at, h=22.0, yaw=0, wreck=0.0, node=None, mat="steel_grey"):
    """oil derrick; wreck = 0 stands straight, 1 is bent over and broken"""
    mats(S)
    A = frame(S, at, yaw, node)
    n = 9
    bend = lambda k: np.array([wreck * 9.0 * k ** 2.2 * h / 22, -wreck * 6.0 * k ** 3 * h / 22, wreck * 2.4 * math.sin(k * 5)])
    C = lambda k, s, t: np.array([s * (2.6 - 2.0 * k), k * h, t * (2.6 - 2.0 * k)]) + bend(k)
    q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    r = np.random.default_rng(6)
    for c in q:
        A(tube([C(k, *c) for k in np.linspace(0, 1, 14)], .12, 6), mat, ink=.03)
    B = []
    for k in range(n):
        for j in range(4):
            if wreck and r.random() < .22 * wreck:
                continue
            c, e = q[j], q[(j + 1) % 4]
            B += [tube([C(k / n, *c), C((k + 1) / n, *e)], .055, 4, False), tube([C(k / n, *e), C((k + 1) / n, *c)], .055, 4, False), tube([C((k + 1) / n, *c), C((k + 1) / n, *e)], .065, 4, False)]
    A(_sum(B), mat, ink=.018)
    if not wreck:
        A(box(1.6, .5, 1.6, .05), "iron", (0, h, 0), ink=.03)
        return
    for k in range(9):                                            # fallen bars
        a, d = r.uniform(0, 6.28), r.uniform(3, 7)
        p = np.array([math.cos(a) * d, .12, math.sin(a) * d])
        A(tube([p, p + [r.uniform(-2, 2), r.uniform(.1, 1.1), r.uniform(-2, 2)]], .09, 5), mat, ink=.02)


def _two(A, m, inside, outside_mat, inside_mat, **k):
    """cloth: the face away from `inside` gets one material, the other face the second"""
    A(Mesh(m.v, m.i, None, m.uv).outward(inside), outside_mat, **k)
    far = 2 * m.v.mean(0) - np.array(inside, float)
    A(Mesh(m.v, m.i, None, m.uv).outward(far), inside_mat)


def tent(S, at, yaw=0, w=4.2, d=5.2, h=2.7, mat="canvas"):
    """ridge tent with low walls, guy ropes and pegs; its door faces +z"""
    mats(S)
    A = frame(S, at, yaw)
    lo = .95
    for s in (-1, 1):
        G = [[(s * (w / 2 + .25) * k, h - .07 * math.sin((z / d + .5) * math.pi) - (h - lo + .06) * k - .10 * math.sin(math.pi * k), z) for k in np.linspace(0, 1, 7)] for z in np.linspace(-d / 2 - .12, d / 2 + .12, 9)]
        _two(A, sheet(np.array(G)), (0, -9, 0), mat, "canvas_dark", ink=.024)
        W = [[(s * (w / 2) + s * .03 * math.sin(z * 7), y, z) for y in (0, lo * .5, lo)] for z in np.linspace(-d / 2, d / 2, 14)]
        _two(A, sheet(np.array(W)), (0, .5, 0), mat, "canvas_dark", ink=.018)
        for z in (-d / 2, 0, d / 2):
            A(tube([(s * (w / 2 + .22), lo + .02, z), (s * (w / 2 + 1.35), .04, z * 1.06)], .014, 4), "rope")
            A(tube([(s * (w / 2 + 1.30), .22, z * 1.06), (s * (w / 2 + 1.42), -.1, z * 1.06)], .028, 5), "wood_dark", ink=.006)
        F = [[(s * (w / 2 * (1 - k * (.42 + .35 * u))), max(0, (lo + (h - lo) * k * (.42 + .35 * u)) * u), d / 2 + .05 * math.sin(k * 9 + u * 3)) for k in np.linspace(0, 1, 6)] for u in np.linspace(0, 1, 8)]
        _two(A, sheet(np.array(F)), (0, 1, -99), mat, "canvas_dark", ink=.02)      # door flap tied back
    _two(A, Mesh([(-w / 2, 0, -d / 2), (w / 2, 0, -d / 2), (w / 2, lo, -d / 2), (0, h, -d / 2), (-w / 2, lo, -d / 2)], [[0, 1, 2], [0, 2, 3], [0, 3, 4]]), (0, 1, 99), mat, "canvas_dark", ink=.02)
    for z in (-d / 2, d / 2):
        A(tube([(0, 0, z), (0, h + .16, z)], .045, 6), "wood_dark", ink=.012)


def tanker(S, at, yaw=0, color="#c5432d", node=None, text="WATER"):
    """lorry with a round tank"""
    mats(S)
    V.lorry(S, at, yaw, color, "flat", node=node)
    if node:
        at, yaw = (0, 0, 0), 0
    A = frame(S, at, yaw, node)
    A(lathe([(.001, -1.95), (.70, -1.92), (.86, -1.80), (.88, 0), (.86, 1.80), (.70, 1.92), (.001, 1.95)], 28), "steel_white", (-.98, 1.85, 0), (0, 0, -90), ink=INK)
    for x in (-2.4, -1.45, -.5, .45):
        A(lathe([(.885, -.04), (.91, 0), (.885, .04)], 28), "red", (x, 1.85, 0), (0, 0, -90))
    A(cyl(.26, .16, seg=16), "iron", (-.98, 2.68, 0), ink=.012)
    k = "tank_" + V.slug(text)
    S.mat(k, "#ffffff", T.get(S.texdir, "sign_" + k, T.sign, text, 1024, 300, "#e9e4d6", "#c5432d", None, .92, None, .2), 1.0, .5)
    for s in (-1, 1):
        A(V.decal([(-.98 - s * .85, 1.62, s * .91), (-.98 + s * .85, 1.62, s * .91), (-.98 + s * .85, 2.10, s * .89), (-.98 - s * .85, 2.10, s * .89)]), k, shadow=False)
        A(tube([(-2.6, 2.3, s * .80), (.6, 2.3, s * .80)], .022, 5), "chrome")


def pump(S, at, yaw=0):
    """engine-driven water pump on skids"""
    mats(S)
    A = frame(S, at, yaw)
    for s in (-1, 1):
        A(box(2.2, .14, .12, .02), "iron", (0, 0, s * .42), ink=.012)
    A(box(1.0, .72, .78, .05), "green", (-.5, .16, 0), ink=INK)
    for x in np.linspace(-.85, -.15, 6):
        for s in (-1, 1):
            A(box(.05, .42, .02, .005), "iron", (x, .30, s * .395))
    A(tube([(-.7, .88, .2), (-.7, 1.35, .2), (-.8, 1.46, .2)], .045, 7), "burnt", ink=.010)
    A(lathe([(.001, -.20), (.34, -.18), (.40, 0), (.34, .18), (.001, .20)], 22), "danger", (.55, .56, 0), (90, 0, 0), ink=.020)
    A(tube([(.55, .56, 0), (.55, 1.1, 0), (1.0, 1.1, 0)], .10, 10), "danger", ink=.016)
    A(cyl(.17, .08, seg=14), "iron", (.98, 1.1, 0), (0, 0, -90), ink=.012)
    A(lathe([(.11, 0), (.11, .04), (.001, .045)], 14), "cream", (-.02, .74, .30), (90, 0, 0), ink=.008)


def hose(S, path, r=.07, mat="hosepipe"):
    """fire hose lying on the ground along (x, z) points"""
    p = np.array(path, float)
    n = 14 * len(p)
    u = np.linspace(0, len(p) - 1, n)
    q = np.stack([np.interp(u, range(len(p)), p[:, k]) for k in (0, 1)], 1)
    for _ in range(5):
        q[1:-1] = (q[:-2] + q[1:-1] * 2 + q[2:]) / 4
    S.add(tube(np.c_[q[:, 0], np.full(n, r), q[:, 1]], r, 7), mat, ink=.014)


def sandbags(S, a, b, rows=4, seed=1):
    """wall of sandbags from a to b (x, z)"""
    r = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    L, yaw = np.hypot(*(b - a)), -math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    for k in range(rows):
        n = max(2, int(L / .62))
        for j in range(n - (k % 2)):
            q = a + (b - a) * (j + .5 + .5 * (k % 2)) / n
            P.sack(S, (q[0] + r.normal(0, .02), k * .24, q[1] + r.normal(0, .02)), yaw + r.normal(0, 5), .82)


def detonator(S, at, yaw=0, node="plunger"):
    """wooden box with a T handle; move the node `plunger` down .34 to fire"""
    mats(S)
    A = frame(S, at, yaw)
    A(box(.46, .42, .36, .02), "wood_red", ink=.018)
    A(box(.50, .06, .40, .01), "iron", (0, .40, 0), ink=.010)
    for s in (-1, 1):
        A(cyl(.025, .08, seg=8), "brass", (s * .15, .46, .12), ink=.005)
    S.mat("tnt2", "#ffffff", T.get(S.texdir, "sign_fire", T.sign, "FIRE", 512, 256, "#f7d23c", "#1b1420", "#1b1420", .8, None, .1), 1.0, .5)
    A(V.decal([(-.17, .10, .187), (.17, .10, .187), (.17, .30, .187), (-.17, .30, .187)]), "tnt2", shadow=False)
    S.node(node, at, (0, yaw, 0))
    B = frame(S, (0, 0, 0), 0, node)
    B(cyl(.025, .50, seg=8), "chrome", (0, .44, 0), ink=.008)
    B(tube([(-.24, .94, 0), (.24, .94, 0)], .038, 8), "wood_dark", ink=.012)


def pipes(S, at, yaw=0, n=5, L=6.0, r=.16, mat="rust"):
    """stack of drill pipe"""
    mats(S)
    A = frame(S, at, yaw)
    for k in range(n):
        for j in range(n - k):
            z, y = (j - (n - k - 1) / 2) * r * 2.05, r + .12 + k * r * 1.78
            A(lathe([(r, -L / 2), (r, L / 2), (r * .78, L / 2), (r * .78, L / 2 - .3)], 16), mat, (0, y, z), (0, 0, -90), ink=.016)
            A(lathe([(r * 1.12, -.12), (r * 1.12, .12)], 16), mat, (L / 2 - .14, y, z), (0, 0, -90), ink=.010)
    for x in (-L * .3, L * .3):
        A(box(.16, .12, n * r * 2.4, .02), "wood_dark", (x, 0, 0), ink=.012)
