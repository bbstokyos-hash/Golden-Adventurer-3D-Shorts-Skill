"""Desert places: 'wellfield' (a burning gas well, its camp and machines), 'tent' (inside the command tent), 'underground' (the earth cut open)."""
import math
import numpy as np
import cv2
import tex as T
import props as P
import land as L
import rigs as R
import rides as V
import looks
from puppet import mixc
from kit import box, cyl, lathe, sphere, sheet, ground, tube, Mesh

WELL = (24.0, 0.0, -26.0)


def _sandtex(n=2048):
    """sand with wind ripples"""
    x = T.blotch("#e0ad66", "#b97f45", "#f6d49a", n, 5, 81, 160, "#c98f55").astype(np.float32)
    v, u = np.mgrid[0:n, 0:n] / n
    r = np.sin((v * 34 + (T.noise(n, 4, 82, 4) - .5) * 5.5 + .5 * np.sin(u * 2 * np.pi)) * 2 * np.pi)
    m = np.clip(T.noise(n, 3, 83, 3) * 2.2 - .55, 0, 1)[..., None]
    return T.done(x + (np.clip(r, -.2, 1)[..., None] * 17 - 5) * m * [1, .92, .70])


def _map(w=1024, h=680):
    x = T.blotch("#ecd9ac", "#cdb27c", "#f8ecca", 1024, 5, 91)[:h, :w].copy()
    a = np.linspace(0, 2 * np.pi, 90)
    for k in range(7):
        rr = 60 + 42 * k
        p = np.stack([330 + np.cos(a) * rr * (1.3 + .12 * np.sin(a * 3 + k)), 360 + np.sin(a) * rr * (.8 + .10 * np.cos(a * 4))], 1).astype(np.int32)
        cv2.polylines(x, [p], True, (176, 130, 84), 4, cv2.LINE_AA)
    cv2.polylines(x, [np.array([[0, 620], [240, 540], [500, 580], [760, 470], [1024, 500]])], False, (70, 110, 160), 9, cv2.LINE_AA)
    cv2.line(x, (660, 60), (820, 220), (200, 44, 30), 20, cv2.LINE_AA)
    cv2.line(x, (820, 60), (660, 220), (200, 44, 30), 20, cv2.LINE_AA)
    cv2.circle(x, (740, 140), 118, (200, 44, 30), 9, cv2.LINE_AA)
    return x


def _dunes(S, seed, z0, z1, h, mat, x=230):
    """rows of crescent dunes: long windward side, steep lee side, sharp crest"""
    X, Z = np.meshgrid(np.linspace(-x, x, 190), np.linspace(z0, z1, 46))
    r = np.random.default_rng(seed)
    Y = np.zeros_like(X)
    for _ in range(26):
        cx, cz, w, d, a = r.uniform(-x, x), r.uniform(min(z0, z1), max(z0, z1)), r.uniform(24, 62), r.uniform(9, 20), r.uniform(.35, 1) * h
        u, v = (X - cx) / w, (Z - cz - 6 * np.sin(X * .05 + cx)) / d
        s = np.where(v < 0, np.clip(1 + v, 0, 1) ** 1.3, np.clip(1 - v * 2.2, 0, 1))
        Y = np.maximum(Y, a * s * np.clip(1 - u * u, 0, 1) ** 1.2)
    k = np.clip(np.abs(Z - z0) / 10, 0, 1)
    _land(S, np.stack([X, Y * k - .5 * (1 - k) - .05, Z], 2), mat)


def _land(S, G, mat):
    m = sheet(np.array(G)).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, mat, shadow=False)


def _disc(S, at, rx, rz, mat, wob=0, seed=1, y=.012):
    q = np.random.default_rng(seed)
    ph = q.uniform(0, 6, 4)
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    f = 1 + wob * sum(k * np.sin(a * n + p) for k, n, p in zip((1, .7, .45, .35), (3, 7, 13, 23), ph))
    v = np.vstack([[[at[0], y, at[2]]], np.stack([at[0] + np.cos(a) * f * rx, np.full(80, y), at[2] + np.sin(a) * f * rz], 1)])
    m = Mesh(v, [[0, 1 + (k + 1) % 80, 1 + k] for k in range(80)]).outward((at[0], -99, at[2]))
    m.uv = v[:, [0, 2]]
    S.add(m, mat, shadow=False)


def _mats(S):
    P.mats(S)
    L.mats(S)
    R.mats(S)
    sand = T.get(S.texdir, "dsand", _sandtex)
    S.mat("dsand", "#ffffff", sand, 11.0, .95, bump=.55)
    S.mat("dune", "#f4c07c", sand, 30.0, .95)
    S.mat("soot", "#ffffff", T.get(S.texdir, "soot", T.blotch, "#4a3c3c", "#2a2229", "#6f5850", 1024, 5, 84, 120, "#241d22"), 6.0, .9, bump=.5)
    S.mat("water_pool", "#ffffff", T.get(S.texdir, "pool", T.water, "#1a6f96", "#2f9cc0", "#d8fbf6"), 9.0, .10, bump=.5, flow=(.010, .016))


def wellfield(S):
    """burning gas well at (24, 0, -26), bulldozer (node 'dozer', drives along +x at z = -26; at x = 7 its charge, node 'charge', hangs beside the well),
    water cannons, reservoir, tents, lorries, sandbag shelter with a detonator (node 'plunger'), radio mast (node 'flag'); the lorries are nodes 'tanker' and 'truck' and can be hidden"""
    S.room = [-70, 70, .22, 80, -90, 60]
    _mats(S)
    for k in ("desert", "dusk", "firenight"):
        looks.dome(S, k)
    S.add(ground(260, 200, 1), "dsand")
    _dunes(S, 2, -52, -120, 8, "dune")
    _dunes(S, 3, -110, -240, 17, "dune")
    _dunes(S, 4, 46, 150, 9, "dune")
    for s in (-1, 1):
        _land(S, [[(s * x, 10 * max(0, math.sin((z + 40) * .05 + x * .03)) * min(1, (x - 62) / 25) - .05, z) for z in np.linspace(-120, 110, 60)] for x in np.linspace(62, 190, 16)], "dune")
    L.mesa(S, (-96, -1, -190), 26, 30, "rock_red", 3)
    L.mesa(S, (70, -1, -230), 34, 24, "rock_red", 5)
    wx, _, wz = WELL
    _disc(S, WELL, 11.5, 11.5, "soot", .12, 5)
    R.wellhead(S, (wx, 0, wz))
    S.node("wreck", (wx + 4.5, 0, wz - 4.5), (0, 20, 0))          # the bent tower after the blow-out
    R.derrick(S, (0, 0, 0), 20, 0, 1.0, "wreck")
    S.node("tower", (wx, -80, wz - 1.6))                          # the straight one from before: bring it up to y 0 and sink `wreck`
    R.derrick(S, (0, 0, 0), 20, 0, 0, "tower")
    P.rocks(S, [((wx + math.cos(a) * d, .05, wz + math.sin(a) * d), q) for a, d, q in ((.4, 5, .4), (1.3, 7, .55), (2.2, 5.5, .35), (4.4, 6, .4), (5.3, 7.5, .7), (5.9, 9, .35))], "burnt", 3)
    c, rx, rz = (-19.0, 0, -5.5), 8.5, 5.2                        # reservoir with a bank of sand
    a = np.linspace(0, 2 * np.pi, 73)
    _land(S, [[(c[0] + math.cos(q) * rx * k, y * (1 + .18 * math.sin(q * 7)), c[2] + math.sin(q) * rz * k) for q in a] for k, y in ((1.0, .02), (1.03, .30), (1.10, .62), (1.18, .60), (1.34, 0))], "dsand")
    _disc(S, c, rx * 1.03, rz * 1.03, "water_pool", 0, 1, .18)
    R.pump(S, (-9.2, 0, -8.6), 0)
    R.pump(S, (-9.6, 0, -11.2), 0)
    S.add(tube([(-10.2, .5, -8.6), (-10.8, 1.0, -7.8), (-12.2, .1, -6.6)], .09, 8), "iron", ink=.014)
    R.cannon(S, (12.6, 0, -18.2), 34)
    R.cannon(S, (11.0, 0, -35.0), -34)
    R.hose(S, [(-8.2, -8.6), (-4, -10.5), (1, -9.4), (5, -13.0), (9, -15.4), (11.4, -17.4)])
    R.hose(S, [(-8.6, -11.2), (-5, -14.0), (-1, -17.5), (3, -20), (4, -24), (3, -30), (7, -34), (9.8, -34.4)])
    R.dozer(S, (-9, 0, -26), 0, "dozer", 14.6, "charge")
    R.tent(S, (-13.5, 0, -19.5), 24)
    R.tent(S, (-20.5, 0, -18.0), 12, 4.6, 6, 2.9)
    R.tent(S, (-28, 0, -15), 0)
    R.tent(S, (15.5, 0, 3.5), -50, 4.4, 5.4, 2.8)
    R.tanker(S, (-3.6, 0, -18.6), 158, "#c5432d", "tanker")
    V.lorry(S, (9.6, 0, -9.0), 196, "#6f7f4a", "flat", node="truck")
    R.pipes(S, (14.6, 0, -4.2), 62, 4)
    P.board(S, "WELL 2", (2.2, 2.3, -13.4), 2.6, 12, posts=2.2, ratio=.36, size=.8, bg="#d8301f", sub="DANGER  GAS")
    for x, y, z, w, r in ((-6.6, 0, -5.0, .9, 10), (-7.6, 0, -4.7, .8, -8), (-7.1, .9, -4.9, .7, 30), (8.4, 0, -4.0, .9, 4), (9.4, 0, -3.7, .75, 25)):
        P.crate(S, (x, y, z), w, r)
    for x, z, m in ((-5.2, -6.2, "red"), (-4.5, -6.6, "red"), (-4.8, -5.7, "blue"), (10.6, -5.2, "blue"), (11.2, -4.6, "red")):
        P.drum(S, (x, 0, z), m)
    R.sandbags(S, (-2.3, -4.2), (3.0, -4.2), 4, 3)
    R.sandbags(S, (-2.5, -4.0), (-3.3, -2.2), 3, 4)
    R.detonator(S, (.15, 0, -2.9), 0)
    S.add(tube(np.array([(.3, .05, -3.1), (2.9, .05, -3.6), (4.2, .05, -6.5), (3.4, .05, -12), (6.4, .05, -18), (8, .05, -25)]), .02, 5), "yellow", shadow=False)
    L.telegraph(S, [(x, 0, -44) for x in range(-78, 8, 14)], 6.2, 0)
    S.add(tube([(-11.4, 0, -14.6), (-11.4, 8.6, -14.6)], .07, 7), "iron", ink=.016)
    for d in ((3, 0), (-2.6, 1.8), (-2.4, -2.2)):
        S.add(tube([(-11.4, 8.2, -14.6), (-11.4 + d[0], .05, -14.6 + d[1])], .012, 4), "iron")
    S.node("flag", (-11.4, 8.0, -14.6))
    F = sheet(np.array([[(u * 1.5, .75 * k - .4, .10 * math.sin(u * 7)) for u in np.linspace(0, 1, 10)] for k in (0, 1)]))
    for z in (-99, 99):
        S.add(Mesh(F.v, F.i, None, F.uv).outward((.7, 0, z)), "cloth_red", node="flag", ink=.014 if z > 0 else 0)
    r = np.random.default_rng(8)
    P.rocks(S, [((x, .03, z), q) for x, z, q in zip(r.uniform(-40, 14, 40), r.uniform(-40, 16, 40), r.uniform(.08, .30, 40)) if abs(x) > 4 or z < -6], "rock_red", 6)
    P.tufts(S, [(x, 0, z) for x, z in zip(r.uniform(-50, 50, 60), np.where(r.random(60) < .5, r.uniform(-50, -40, 60), r.uniform(4, 26, 60)))], .38, ("yellow", "brass"), 7)
    for n, q in (("well", WELL), ("shelter", (0, 0, -2.4)), ("camp", (-2, 0, 1.5)), ("pond", (-19, 0, .8))):
        S.spot(n, q)


def tent(S):
    """inside the command tent: map table, hanging lamp (node 'lamp'), radio, crates; the door at the back opens on the desert"""
    S.room = [-3.5, 3.5, .25, 3.6, -3.2, 9]
    _mats(S)
    for k in ("tent", "firenight"):
        looks.dome(S, k)
    S.add(ground(80, 120, 1), "dsand", (0, 0, -30))
    _dunes(S, 5, -40, -110, 8, "dune", 90)
    S.add(box(8.4, .03, 9.4, .01), "wood_grey", (0, 0, 1))
    S.mat("rug", "#ffffff", T.get(S.texdir, "rug", T.weave), 2.6, .95, bump=.4)
    S.add(box(4.4, .02, 3.2, .005), "rug", (0, .032, .4))
    for s in (-1, 1):                                             # cloth walls and roof hang between poles
        G = np.array([[(s * (4.1 - .05 * math.cos(z * 3.1)), y, z) for y in np.linspace(0, 2.1, 4)] for z in np.linspace(-3.6, 5.6, 40)])
        S.add(sheet(G).outward((s * 99, 1, 0)), "canvas")
        G = np.array([[(s * 4.15 * k, 4.2 - 2.1 * k - .16 * math.sin(math.pi * k) - .05 * math.sin(z * 1.7), z) for k in np.linspace(0, 1, 8)] for z in np.linspace(-3.6, 5.6, 30)])
        S.add(sheet(G).outward((0, 99, 0)), "canvas")
        for z in (-3.5, -.4, 2.8):
            S.add(tube([(s * 4.0, 0, z), (s * 4.0, 2.1, z)], .045, 7), "wood_dark", ink=.012)
            S.add(tube([(s * 4.0, 2.08, z), (0, 4.10, z)], .045, 7), "wood_dark", ink=.012)
        e = lambda u: 2.75 - 1.0 * (1 - u) ** 1.5
        F = np.array([[(s * (4.1 - k * e(u)), (2.1 + 2.1 * k * e(u) / 4.1) * u, -3.55 + .07 * math.sin(k * 16)) for k in np.linspace(0, 1, 26)] for u in np.linspace(0, 1, 12)])
        S.add(sheet(F).outward((0, 1, -99)), "canvas", ink=.016)
    S.add(tube([(0, 4.12, -3.6), (0, 4.12, 5.6)], .05, 7), "wood_dark", ink=.012)
    P.table(S, (0, .03, .1), 2.5, 1.2, .86, 0)
    m = T.get(S.texdir, "map_desert", _map)
    S.mat("map", "#ffffff", m, 1.0, .9)
    S.add(V.decal([(-.95, .905, .58), (.95, .905, .58), (.95, .905, -.42), (-.95, .905, -.42)]), "map", shadow=False)
    S.add(box(2.3, 1.6, .05, .01), "wood_dark", (2.75, 1.0, -2.9), (0, -32, 0), ink=.018)
    S.add(V.decal([(-1.08, -.72, 0), (1.08, -.72, 0), (1.08, .72, 0), (-1.08, .72, 0)]), "map", (2.73, 1.8, -2.868), (0, -32, 0), shadow=False)
    S.node("lamp", (0, 4.0, .2))
    S.add(tube([(0, 0, 0), (0, -.95, 0)], .012, 5), "iron", node="lamp")
    S.add(lathe([(.04, -.92), (.10, -.98), (.34, -1.16), (.35, -1.19), (.30, -1.17)], 22), "green", node="lamp", ink=.014)
    S.add(sphere(.10, 12, 8), "lamp_on", (0, -1.18, 0), node="lamp", shadow=False)
    P.crate(S, (-2.9, .03, -1.6), .85, 8)
    S.add(box(.72, .44, .36, .03), "green", (-2.9, .88, -1.6), (0, 20, 0), ink=.018)
    for x in (-.2, .0, .2):
        S.add(cyl(.05, .04, seg=12), "cream", (-2.84 + x, 1.18, -1.40 - x * .36), (90, 20, 0), ink=.006)
    S.add(tube([(-3.1, 1.3, -1.6), (-3.1, 2.2, -1.7)], .008, 4), "chrome")
    for x, y, z, w, r in ((-3.2, .03, .9, .9, 5), (-3.25, .93, .9, .7, 20), (3.2, .03, -.9, .95, -8), (3.2, .03, 1.2, .8, 10)):
        P.crate(S, (x, y, z), w, r)
    P.drum(S, (-3.2, .03, 2.3), "red")
    P.sack_pile(S, (3.1, .03, 2.6), 3, 2, 90)
    P.clutter(S, (-.75, .90, -.2), .5, .3, 3, ("mug", "paper", "book"))
    P.clutter(S, (3.2, .98, -.9), .6, .4, 5, ("gear", "flask", "book"))
    for n, q in (("left", (-1.0, .05, 1.1)), ("right", (1.0, .05, 1.1)), ("table", (0, .95, .2))):
        S.spot(n, q)


def underground(S):
    """the earth cut open: sand, bands of rock, a drill pipe and a gas-filled layer 32 m down; the surface is y = 0"""
    S.room = [-40, 40, -60, 60, -60, 90]
    _mats(S)
    for k in ("desert", "dusk", "firenight"):
        looks.dome(S, k)
    W, D = 60.0, 34.0
    S.add(ground(W * 4, D, 1), "dsand", (0, 0, -D / 2))
    _dunes(S, 6, -18, -90, 7, "dune", 120)
    x = np.linspace(-W, W, 121)
    wave = lambda y, k, a: y + a * np.sin(x * .09 + k) + a * .5 * np.sin(x * .23 + k * 2.1)
    lay = [("#e8b56d", 0, 0), ("#c9763f", -4.0, .7), ("#9c4a3c", -8.5, .9), ("#d99a5a", -13.5, 1.1), ("#6f5566", -18.0, 1.0), ("#b5623f", -23.0, 1.2), ("#4a4460", -27.5, 1.0), ("#ffb84a", -32.0, .8), ("#3a3450", -38.0, .9)]
    for i, (c, y, a) in enumerate(lay):
        top = np.zeros_like(x) if i == 0 else wave(y, i, a)
        bot = wave(lay[i + 1][1], i + 1, lay[i + 1][2]) if i + 1 < len(lay) else np.full_like(x, -70)
        m = sheet(np.array([np.stack([x, bot + (top - bot) * k, x * 0], 1) for k in np.linspace(0, 1, 5)])).outward((0, -20, -99))
        m.uv = m.v[:, [0, 1]]
        k = f"layer{i}"
        if i == 7:
            S.mat(k, "#ffffff", T.get(S.texdir, "gasrock", T.stones, ("#ffc45a", "#ff9a3a", "#ffd98a", "#f07a2a"), 1024, 22, 88, "#8a3a1c"), 7.0, .9, bump=.6)
        elif i % 2:
            S.mat(k, "#ffffff", T.get(S.texdir, k, T.strata, c, mixc(c, "#2a1830", .40), mixc(c, "#ffe9c0", .34), 1024, 60 + i), 12.0, .95, bump=.7)
        else:
            S.mat(k, "#ffffff", T.get(S.texdir, k, T.blotch, c, mixc(c, "#2a1830", .40), mixc(c, "#ffe9c0", .34), 1024, 6, 60 + i, 90, mixc(c, "#2a1830", .3)), 12.0, .95, bump=.7)
        S.add(m, k, shadow=False)
        if i:
            S.line([np.stack([x, top, x * 0 + .03], 1)], .09)
    r = np.random.default_rng(7)
    P.rocks(S, [((r.uniform(-26, 26), y, -.15), q) for y, q in zip(r.uniform(-30, -3, 46), r.uniform(.3, .95, 46))], "stone_warm", 4)
    S.add(tube([(0, -34, .1), (0, -16, .1), (0, 1.0, .1)], .95, 18), "steel_grey", ink=.08)
    S.mat("bore", "#5a1f14", kind="flat")
    S.add(box(1.15, 34.5, .05, 0), "bore", (0, -34, 1.06), shadow=False)
    for y in range(-32, 0, 4):
        S.add(lathe([(.95, -.25), (1.14, -.18), (1.14, .18), (.95, .25)], 18), "iron", (0, y, .1), ink=.04)
    R.wellhead(S, (0, 0, -1.2))
    R.derrick(S, (0, 0, -6), 18, 0, .55)
    R.tent(S, (-9.5, 0, -5), 20)
    R.tanker(S, (10, 0, -4.5), 170)
    R.pipes(S, (-5, 0, -3.5), 8, 3, 4)
    S.spot("surface", (3.0, 0, -1.5))
    S.spot("deep", (0, -34.5, 0))


DESERT = dict(wellfield=wellfield, tent=tent, underground=underground)
