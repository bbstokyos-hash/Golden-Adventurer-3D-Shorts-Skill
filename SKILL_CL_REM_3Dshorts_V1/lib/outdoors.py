"""Built-in outdoor places made from rides, wings, land and sails: street, airfield, railway, countryside, ocean.

Composition used in all of them: something close at the picture's edge, the walking area in the middle, a clear hero object behind it,
then two or three hazy layers (trees, buildings, hills) so the picture never ends at a flat horizon.
"""
import math
import numpy as np
import tex as T
import looks
import props as P
import rides as V
import wings
import land as L
import golden_buildings                                            # noqa: F401  Golden Adventurer 3D buildings & cobblestone streets
import sails
from kit import box, cyl, lathe, sphere, sheet, ground, tube, many, Mesh


def _base(S, skies, room):
    S.room = room
    P.mats(S)
    L.mats(S)
    for k in skies:
        looks.dome(S, k)
    S.mat("grass", "#ffffff", T.get(S.texdir, "grass", T.grass), 6.0, .92, bump=.5)


def hills(S, name, mat, seed, r0, r1, h, arc=(-110, 110), y=-1.5, tile=60.0, trees=0, sharp=.8, crowns=None):
    """one layer of rolling land far away; put two or three behind each other. trees = number of small round trees on it"""
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6, 8)
    a = np.radians(np.linspace(*arc, 150))
    f = lambda q, t: .5 + .5 * sum(np.sin(q * k * 2.1 + p + t * .9) / k ** sharp for k, p in zip((1, 2, 4, 7, 12), ph)) / 2.2
    rows = []
    for t in np.linspace(0, 1, 18):
        R = r0 + (r1 - r0) * t
        rows.append(np.stack([np.sin(a) * R, y + h * math.sin(math.pi * .5 * min(1, t * 1.25)) * (.25 + .75 * np.clip(f(a, t), 0, 1.2)), -np.cos(a) * R], 1))
    G = np.array(rows)
    m = sheet(G).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, mat, shadow=False)
    if trees:
        sp = []
        for _ in range(trees):
            i, j = int(r.integers(1, 15)), int(r.integers(2, 148))
            sp.append((G[i, j] + [r.uniform(-2, 2), 1.4, r.uniform(-2, 2)], (0, r.uniform(0, 360), 0), r.uniform(1.6, 3.2)))
        if crowns:                                                # leafy crowns instead of plain balls: [(mesh, material), ...] of radius 1
            for m, q in crowns:
                S.add(many(m, sp), q, shadow=False)
            return
        S.add(many(sphere(1, 8, 6, .95), sp[::2]), "leaf_dark", shadow=False, ink=.10)
        S.add(many(sphere(1, 8, 6, .95), sp[1::2]), "leaf", shadow=False, ink=.10)


def peaks(S, seed, r0=150.0, r1=230.0, h=70.0, arc=(-100, 100), y=-2.0, snow=.62, rock="#7c8aa6", forest=.30):
    """a far mountain range: sharp ridges, forest on the lower slopes, snow above `snow` (share of the height).
    Haze makes it pale and blue; put rolling hills() in front of it."""
    r = np.random.default_rng(seed)
    if "peak_rock" not in S.mats:
        S.mat("peak_rock", rock, rough=.95)
        S.mat("peak_forest", "#3d6a5a", rough=.95)
        S.mat("peak_snow", "#f4f7fd", rough=.6)
    a = np.radians(np.linspace(*arc, 220))
    ph = r.uniform(0, 6, 9)
    ridge = sum(np.abs(np.sin(a * k * 3.1 + p)) ** .7 / k ** .75 for k, p in zip((1, 2, 3, 5, 8, 13, 21), ph)) / 2.3
    ridge = .35 + .65 * np.clip(ridge, 0, 1)
    rows = []
    for t in np.linspace(0, 1, 26):
        R = r0 + (r1 - r0) * t
        up = np.sin(math.pi * t) ** .65 * ridge * (1 + .12 * np.sin(a * 41 + t * 9))
        rows.append(np.stack([np.sin(a) * R, y + h * up, -np.cos(a) * R], 1))
    G = np.array(rows)
    m = sheet(G).outward((0, -9999, 0))
    hy = (m.v[m.i].mean(1)[:, 1] - y) / h
    for name, sel in (("peak_forest", hy < forest), ("peak_rock", (hy >= forest) & (hy < snow)), ("peak_snow", hy >= snow)):
        if sel.any():
            S.add(Mesh(m.v, m.i[sel]).outward((0, -9999, 0)), name, shadow=False)


def far_trees(S, x0, x1, z, n, h=8, seed=1, mix=True):
    """a belt of background trees, cheap enough for dozens"""
    r = np.random.default_rng(seed)
    for k in range(n):
        p = (x0 + (x1 - x0) * (k + r.uniform(.1, .9)) / n, 0, z + r.uniform(-4, 4))
        q = r.random()
        if mix and q < .25:
            L.pine(S, p, h * r.uniform(1.0, 1.35), seed * 50 + k, 34, 6)
        elif mix and q < .38:
            L.poplar(S, p, h * r.uniform(1.0, 1.3), seed * 50 + k, 200)
        else:
            P.tree(S, p, h * r.uniform(.8, 1.15), seed * 50 + k, 80)


def street(S):
    """town street: shops with real fronts, road with kerbs and a crossing, parked cars (node 'car' can drive), trees, skyline"""
    _base(S, ("day", "morning", "sunset", "night"), [-42, 42, .3, 40, -11.0, 40])
    road = L.road_mat(S, "town")
    S.add(ground(400, 400, 1, y=-.08), "grass")
    L.ribbon(S, [(x, -4.0) for x in np.linspace(-64, 64, 60)], 8.0, road, y=-.02)
    for z, d in ((5.2, 10), (-10.6, 5)):
        S.add(box(128, .16, d, .03), "concrete", (0, -.02, z), ink=.02)
        for x in np.arange(-60, 61, 3.0):
            S.line([[(x, .142, z - d / 2 + .06), (x, .142, z - d / 2 + .34), (x, -.02, z - d / 2 - .002 if z > 0 else z + d / 2 + .002)]], .007)
    for z in (.24, -8.14):
        S.line([[(-64, .143, z + (.26 if z > 0 else -.26)), (64, .143, z + (.26 if z > 0 else -.26))]], .008)
    L.zebra(S, (2.6, -.012, -4.0), 7.2)
    for x, z in ((-11, -5.8), (19, -2.2)):                        # manhole covers
        S.add(cyl(.42, .02, seg=22), "iron", (x, -.02, z), shadow=False)
        S.line([[(x + math.cos(a) * q, .004, z + math.sin(a) * q) for a in np.linspace(0, 6.283, 20)] for q in (.2, .31)], .012, mat="steel_grey")
    shops = (("BAKERY", 8.2, 3, "#b5523d", "#f3e7cd", "#2f6f62", "cloth_red", False), ("BOOKS", 7.6, 4, "#e2c48c", "#fff6e0", "#8c3f4f", "cloth_blue", False),
             ("HARDWARE", 8.8, 2, "#6fa89a", "#fff6e0", "#c8452c", "cloth_gold", True), ("HOTEL", 9.0, 5, "#8f4a45", "#f0dfc0", "#2c3f6b", "cloth_blue", False),
             ("CAFE", 7.4, 2, "#e8a99a", "#fff8ea", "#5b3a2a", "cloth_green", True), ("POST", 8.2, 3, "#c98f5c", "#fff6e0", "#26437f", "cloth_red", False),
             ("BANK", 9.4, 3, "#cfc4ac", "#ffffff", "#1f5f4a", None, False), ("TOYS", 7.8, 4, "#5f7fa8", "#f6ead0", "#d8642c", "cloth_gold", False))
    x = -34.0
    names = S.opt.get("shops", [])
    for k, (t, w, fl, wall, trim, front, awn, st) in enumerate(shops):
        L.shop(S, (x + w / 2, .14, -17.0), 0, w, 8, fl, wall, trim, front, names[k] if k < len(names) else t, awn, seed=k + 1, stucco=st, tank=k in (2, 5))
        for q in (-1, 1):
            P.pot(S, (x + w - 1.35 + q * .92, .14, -12.45), .22, k * 2 + q + 5, ("petal_red", "petal_yellow", "petal_white")[k % 3])
        x += w + (.05 if k % 3 else 1.6)
    for k, x in enumerate((-30, -19.5, -8.5, 9, 20, 31)):
        P.lamp_post(S, (x, .14, -8.7), 4.6, 0)
    for k, x in enumerate((-25, -14, 14.4, 25.6)):
        L.oak(S, (x, .14, -9.3), 6.2, k + 2, 190)
        S.add(lathe([(.62, 0), (.62, .03), (.5, .03), (.5, .0)], 20), "iron", (x, .14, -9.3))
    V.car(S, (9.4, -.02, -6.9), 180, "classic", "#25b9a5", "#f7ead0")
    V.car(S, (15.6, -.02, -6.9), 180, "wagon", "#e98a2a")
    V.car(S, (-8.4, -.02, -6.9), 180, "mini", "#f4d35e", "#fff6df")
    V.car(S, (-15.0, -.02, -6.9), 180, style="taxi")
    V.car(S, (-21, -.02, -2.0), 0, "sedan", S.opt.get("car_color", "#d9382c"), node="car")
    V.lorry(S, (24.5, -.02, -6.6), 180, text=S.opt.get("lorry", "FAST PARCELS"))
    L.traffic_light(S, (4.9, .14, -8.3), 0)
    L.sign_post(S, (-5.2, .14, .6), "STOP", yaw=-60)
    P.postbox(S, (3.9, .14, .85), 160)
    P.hydrant(S, (-3.6, .14, .55))
    P.bench(S, (6.6, .14, 2.4), 190)
    P.bench(S, (-9.5, .14, -10.1), 0)
    P.bench(S, (11.2, .14, -10.1), 0)
    P.stall(S, (-14.5, .14, 2.3), 20, "cloth_green")
    for k in range(4):
        P.bunting(S, (-30 + k * 15, 4.6, -8.7), (-17 + k * 15, 4.6, -8.7), 18, .55, k)
    for a, q in (((-1.9, -.01, -2.4), .9), ((6.6, -.01, -5.2), .6)):
        P.puddle(S, a, q, int(q * 10))
    P.cone(S, (-5.4, -.02, -1.6))
    P.cone(S, (-6.3, -.02, -1.3))
    r = np.random.default_rng(41)
    P.tufts(S, [(x, .12, z) for x, z in zip(r.uniform(-30, 30, 56), r.choice([.52, 10.15], 56))], .13, seed=8)
    for k, (w, h, kind, c) in enumerate(((13, 34, "glass", "#5b86b4"), (12, 26, "stone", "#d8c7a4"), (15, 44, "glass", "#4d9aa6"), (13, 30, "stone", "#c98f74"), (12, 38, "glass", "#6f82c2"), (16, 27, "stone", "#b9c0c4"), (12, 33, "glass", "#5b86b4"))):
        L.tower(S, (-62 + k * 20.5, 0, -62 - k % 2 * 14), w, w, h, c, yaw=0, kind=kind, line=c if kind == "stone" else "#dfe6ee", seed=k + 1)
    for k in range(5):                                            # the near side of the street, seen when the camera turns round
        L.shop(S, (-26 + k * 13, .14, 62), 180, 10, 8, 2 + k % 3, ("#c98f5c", "#8f4a45", "#e2c48c", "#6f8fa8", "#b5523d")[k], "#fff6e0", ("#2c3f6b", "#2f6f62", "#8c3f4f", "#c8452c", "#1f5f4a")[k], None, None, seed=k + 11, goods=False)
    for k in range(5):
        P.gull(S, (-19 + k * 10.2, 12.6 + k % 2 * 3, -12.8), 60 + k * 50, 1.2, k % 2 == 0)
    S.spot("pavement", (0, .14, 2.0))
    S.spot("far_side", (0, .14, -9.5))
    S.spot("road", (0, -.02, -2.4))


def airfield(S):
    """northern airfield: hangars, propeller airliner (node 'plane', propellers plane_p0..3), lorries, goods, control tower, woods"""
    _base(S, ("grey", "day", "morning"), [-60, 60, .25, 60, -18, 60])
    S.mat("tarmac", "#ffffff", T.get(S.texdir, "tarmac", T.slabs, "#9aa3ad", "#555c66", 2048, 3, 61, False, .07, 2.5, 5), 14.0, .70, bump=.35)
    S.add(ground(420, 420, 1, y=-.05), "grass")
    S.add(ground(120, 46, 1).move((0, 0, -8)), "tarmac")
    S.mat("paint", "#f2c230", rough=.8)
    S.mat("paint_w", "#f5f1e6", rough=.8)
    for k in range(18):
        S.add(box(3.6, .02, .22, .002), "paint", (-47 + k * 5.6, 0, 9.5), shadow=False, edge=0)
    S.add(box(104, .02, .16, .002), "paint", (0, 0, -1.6), shadow=False, edge=0)
    S.add(tube([(math.sin(a) * 9 + 1, .01, -6 - math.cos(a) * 6) for a in np.linspace(1.2, 5.1, 30)], .05, 4), "paint_w", shadow=False)
    wings.airplane(S, (-.5, 0, -13.5), -14, text=S.opt.get("airline", "AIR FREIGHT"), stripe=S.opt.get("stripe", "#c8352b"))
    a = np.linspace(0, math.pi, 26)
    for x0, m, c in ((24, "ribs_grey", "#c8352b"), (47, "ribs_red", "#f3ead6")):      # hangars with sliding doors and roof windows
        G = np.array([[(x0 + math.cos(q) * 10.5, math.sin(q) * 9.0, z) for q in a] for z in (-22, -44)])
        S.add(sheet(G).outward((x0, 0, -33)), m, ink=.10)
        S.add(sheet(np.array([G[0] * [1, 1, 0] + [0, 0, -22.02], G[0] * [0, 0, 0] + [x0, 0, -22.02]])).outward((x0, 3, -30)), "cabin")
        S.add(tube(G[0] + [0, 0, .05], .24, 6), V.paintm(S, c), ink=.05)
        for q in range(5, 21, 5):
            S.line([G[:, q] + [0, .04, 0]], .04)
        for s in (-1, 1):
            for j in range(2):
                S.add(box(2.5, 6.2, .16, .03), V.paintm(S, c), (x0 + s * (5.0 + j * 2.5), 0, -21.7 + j * .2), ink=.04)
                for y in (.5, 2.5, 4.5):
                    S.add(box(2.1, 1.5, .06, .02), V.paintm(S, c), (x0 + s * (5.0 + j * 2.5), y, -21.6 + j * .2), ink=.016)
    P.board(S, S.opt.get("town", "BERLIN"), (24, 6.9, -21.4), 8, 0, ratio=.20, size=.9, bg="#f3ead6", fg="#a8382b")
    tx, tz = -14, -44                                             # control tower
    S.add(lathe([(2.9, 0), (2.3, 3), (2.1, 10), (2.9, 10.8), (3.3, 11.0)], 8), "cream", (tx, 0, tz), ink=.08)
    S.add(lathe([(3.4, 11), (3.5, 11.4), (3.4, 11.5)], 8), V.paintm(S, "#c8352b"), (tx, 0, tz), ink=.06)
    S.add(lathe([(2.9, 11.5), (3.5, 14.0)], 8, False), "pane", (tx, 0, tz))
    S.line([[(tx + math.cos(q) * 2.92, 11.5, tz - math.sin(q) * 2.92), (tx + math.cos(q) * 3.53, 14.0, tz - math.sin(q) * 3.53)] for q in np.linspace(0, 2 * math.pi, 9)], .07)
    S.add(lathe([(3.9, 14.0), (3.8, 14.5), (.3, 15.0), (.001, 15.0)], 8), V.paintm(S, "#c8352b"), (tx, 0, tz), ink=.07)
    S.add(tube([(tx, 15, tz), (tx, 19, tz)], .06, 6), "iron")
    for y in (3.5, 6, 8.5):
        S.add(box(.9, 1.1, .14, .02), "window", (tx, y, tz + 2.1), ink=.04, edge=0)
    L.cottage(S, (-27, 0, -46), 0, 12, 7, 3, 2, "#e6d6ae", "roof_red", "#3f7a8c", False, seed=3)
    L.cottage(S, (-42, 0, -44), 8, 9, 6.5, 3, 1, "#b9c9cf", "roof_grey", None, True, seed=4)
    far_trees(S, -78, 78, -66, 20, 9, 3)
    S.mat("fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 130.0, .95)
    hills(S, "near", "fields", 8, 95, 190, 15, trees=46)
    S.mat("far_blue", "#6f93a8", rough=1)
    hills(S, "far", "far_blue", 21, 210, 330, 44, sharp=.6)
    V.lorry(S, (-12.4, 0, -3.8), 12, "#3f8f78", "flat")
    P.sack_pile(S, (-13.4, .94, -3.6), 3, 3, 12, "cream", .95)
    V.lorry(S, (16.5, 0, -3.5), 196, "#2c3f6b", "box", text=S.opt.get("lorry", "SKY POST"))
    P.sack_pile(S, (4.6, 0, -5.2), 4, 5, -10, "cream", 1.1)
    P.sack_pile(S, (8.2, 0, -4.4), 3, 4, 12, "cream", 1.1)
    P.crate(S, (-5.2, 0, -5.6), 1.2, 12)
    P.crate(S, (-5.0, 1.2, -5.6), .9, 30)
    P.drum(S, (-6.6, 0, -5.2), "blue")
    P.drum(S, (-7.3, 0, -5.5), "red")
    P.board(S, S.opt.get("cargo", "CARGO"), (4.7, 1.45, -4.6), 1.9, -10, ratio=.24, bg="#c5432d", size=.8)
    for x, z in ((-3.4, -5.6), (2.5, -6.4), (7.4, -2.2), (-9, -1.2)):
        P.cone(S, (x, 0, z))
    for p, q in (((1.8, 0, -2.2), 1.0), ((-4.4, 0, -2.8), .7), ((9, 0, 1.5), 1.2), ((-12, 0, 3), 1.1)):
        P.puddle(S, p, q, int(q * 9))
    P.pallet(S, (2.0, 0, -5.8), 14)
    P.pallet(S, (2.02, .15, -5.8), 20)
    P.handcart(S, (-8.8, 0, -6.2), 25)
    for p, yw, m in (((19.5, 0, -14.5), 12, "ribs_blue"), ((20.0, 2.62, -14.6), 8, "ribs_red"), ((-25, 0, -15), -20, "ribs_red")):
        P.container(S, p, yw, m)
    P.lamp_post(S, (12.6, 0, -9), 6.5, 200)
    P.lamp_post(S, (-18.5, 0, -8), 6.5, 160)
    S.add(tube([(-21, 0, -21), (-21, 6.2, -21)], .07, 8), "cream", ink=.03)      # windsock
    for k in range(5):
        S.add(lathe([(.46 - k * .06, k * .55), (.40 - k * .06, (k + 1) * .55)], 14), ("orange", "cream")[k % 2], (-21, 6.0, -21), (0, 0, -78), ink=.02)
    r = np.random.default_rng(31)
    P.tufts(S, [(x, -.04, z) for x, z in zip(r.uniform(-50, 50, 300), np.where(r.random(300) < .5, r.uniform(15.1, 17, 300), r.uniform(-35, -31.2, 300)))], .42, seed=6)
    S.spot("apron", (0, 0, -3.4))
    S.spot("plane_door", (-2.2, 0, -9.0))


def railway(S):
    """desert railway: track through a red canyon, steam train (node 'train'), little station, telegraph line, cactus, flat-topped hills"""
    _base(S, ("day", "morning", "sunset", "night"), [-60, 60, .25, 50, -10.4, 50])
    S.mat("red_sand", "#ffffff", T.get(S.texdir, "red_sand", T.blotch, "#e08a4e", "#b85f38", "#f5b377", 2048, 6, 31, 260, "#a85a3a"), 12.0, .95, bump=.5)
    S.mat("far_rock", "#c97a66", rough=1)
    S.add(ground(420, 420, 1), "red_sand")
    V.track(S, -90, 90, -3.6, near=(-9, 9))
    V.steam_engine(S, (-17, 0, -3.6), 0, S.opt.get("engine", "#26324a"), number=S.opt.get("number", "27"))
    V.wagon(S, node="train", dx=-12.6, text=S.opt.get("line", "CANYON LINE"))
    V.wagon(S, node="train", dx=-22.2, color="#2f5f4a")
    V.wagon(S, node="train", dx=-31.8, kind="goods", color="#a8542f")
    L.cliff(S, [(-100, -18), (-64, -20), (-34, -17), (-8, -20), (12, -21), (34, -20), (60, -18), (100, -20)], 19, seed=3)
    for p, q, h, s in (((-46, 0, -120), 26, 34, 1), ((20, 0, -150), 34, 42, 2), ((84, 0, -110), 22, 30, 3), ((60, 0, 90), 24, 30, 4), ((-40, 0, 110), 30, 36, 5)):
        L.mesa(S, p, q, h, seed=s)
    hills(S, "far", "far_rock", 5, 190, 300, 30, (-180, 180), sharp=.5)
    L.telegraph(S, [(x, 0, -16.6) for x in range(-78, 79, 13)], 6.4, 0)
    # the station
    S.add(box(15, .62, 4.2, .04), "wood_grey", (11.5, 0, -8.6), ink=.03)
    for x in np.arange(4.4, 19, .9):
        S.line([[(x, .625, -6.54), (x, .625, -10.66)]], .006)
    L.cottage(S, (13, .3, -13.0), 0, 8.5, 4.2, 2.8, 1, "#e9c46a", "roof_green", "#8e2f35", False, "trim", "wood_teal", 2)
    for x in (6.0, 10.2, 14.4, 18.2):
        S.add(box(.14, 2.9, .14, .012), "trim", (x, .62, -7.6), ink=.014)
        for s in (-1, 1):
            S.add(box(.08, .75, .08, .01), "trim", (x + s * .30, 2.86, -7.6), (0, 0, 42 * s), ink=.010)
    m = sheet(np.array([[(x, 3.40, -6.85), (x, 4.05, -10.7)] for x in (4.6, 19.2)]))
    m.uv = np.array([[q[0], q[2]] for q in m.v])
    S.add(m.outward((12, -99, -9)), "roof_green", ink=.03)
    S.add(Mesh(m.v - [0, .06, 0], m.i, m.n, m.uv).outward((12, 99, -9)), "trim")
    S.add(box(14.8, .24, .08, .01), "trim", (11.9, 3.26, -6.84), ink=.014)
    P.board(S, S.opt.get("station", "RED CANYON"), (12, 2.62, -7.25), 4.4, 180, ratio=.17, size=.85, bg="#26324a")
    P.board(S, S.opt.get("station", "RED CANYON"), (12, 2.62, -6.92), 4.4, 0, ratio=.17, size=.85, bg="#26324a")
    P.bench(S, (8.4, .62, -9.6), 0)
    P.lamp_post(S, (5.0, .62, -7.3), 3.0, 0)
    for x, w in ((16.6, .7), (17.4, .6), (16.9, .5)):
        P.crate(S, (x, .62 + (.7 if w == .5 else 0), -8.8), w, x * 40)
    P.barrel(S, (18.4, .62, -8.4), .9)
    S.node("signal", (3.2, 4.6, -6.4))                            # semaphore arm, can be turned
    S.add(tube([(3.2, 0, -6.4), (3.2, 5.0, -6.4)], .08, 8), "cream", ink=.018)
    S.add(box(1.3, .26, .05, .01).move((.6, -.13, .1)), "red", node="signal", ink=.018)
    S.add(box(.16, .27, .06, .004).move((1.02, -.13, .1)), "white", node="signal")
    L.water_tank(S, (-9.5, 0, -8.6), 1.0)
    r = np.random.default_rng(9)
    for k, (x, z, h) in enumerate(((-6.4, 4.6, 2.4), (-9.8, 7.2, 3.2), (-13, 2.4, 1.7), (4.2, 8.8, 2.8), (-20, 6, 3.4), (26, -9.6, 2.6), (-27, -8.2, 2.2), (31, 5, 3.1))):
        L.cactus(S, (x, 0, z), h, k + 2)
    P.rocks(S, [((x, .05, z), q) for x, z, q in zip(r.uniform(-40, 40, 46), np.where(r.random(46) < .6, r.uniform(-16, -11.2, 46), r.uniform(5, 14, 46)), r.uniform(.15, .75, 46))], "rock_red", 6)
    P.tufts(S, [(x, 0, z) for x, z in zip(r.uniform(-34, 34, 130), np.where(r.random(130) < .4, r.uniform(-9, -6.8, 130), r.uniform(-.6, 13, 130)))], .34, ("yellow", "brass"), 7)
    L.sign_post(S, (-3.6, 0, -.5), "TRAINS", "diamond", 0, 2.2, .5)
    P.handcart(S, (-2.4, 0, 4.4), 160)
    S.spot("trackside", (0, 0, 1.2))
    S.spot("on_track", (2, .42, -3.6))
    S.spot("platform", (11, .62, -8.0))


def countryside(S):
    """green valley: wooden house with a porch and picket fence, red barn, dirt lane, big old tree, main road with a car (node 'car'), patchwork hills"""
    _base(S, ("day", "morning", "sunset", "night", "grey"), [-60, 60, .25, 50, -11.5, 50])
    S.mat("fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 120.0, .95)
    S.mat("far_blue", "#7ba3b4", rough=1)
    S.mat("far_green", "#5f9f76", rough=1)
    S.add(ground(420, 420, 1), "grass")
    L.ribbon(S, [(x, 7.4 + .9 * math.sin(x * .09)) for x in np.linspace(-80, 80, 90)], 6.6, L.road_mat(S, "country"), y=.02)
    t = np.linspace(0, 1, 40)
    L.ribbon(S, np.stack([2.6 + 3.0 * np.sin(t * 2.6), 4.6 - 17 * t], 1), 3.4, L.road_mat(S, "dirt"), y=.015)
    hc = S.opt.get("house", "#f3ead2")
    L.cottage(S, (-5.2, 0, -14.6), 8, 9.2, 6.4, 3.0, 2, hc, "roof_red", "#3f7a8c", True, seed=1)
    L.barn(S, (14.5, 0, -19), -16)
    L.picket(S, (-12.5, 0, -6.2), (-.4, 0, -6.2))
    L.picket(S, (-12.5, 0, -16), (-12.5, 0, -6.2))
    L.rail_fence(S, (6.2, 0, -6.4), (30, 0, -7.4))
    L.rail_fence(S, (-14, 0, 2.6), (-44, 0, 1.6))
    L.oak(S, (7.8, 0, -8.6), 9.5, 5, 420, 1.1)
    L.oak(S, (-17.5, 0, -9.5), 8.0, 2, 300)
    S.add(box(.10, 1.05, .10, .01), "wood_grey", (-1.2, 0, 3.6), ink=.014)      # letter box
    S.add(lathe([(.17, 0), (.17, .52)], 16, arc=180).move((0, 0, 0), (90, 0, 0)).move((0, .0, -.26)), "silver", (-1.2, 1.16, 3.6), ink=.016)
    S.add(box(.34, .13, .52, .01), "silver", (-1.2, 1.04, 3.6), ink=.016)
    S.add(box(.02, .24, .05, .004), "red", (-1.01, 1.12, 3.5), ink=.008)
    L.telegraph(S, [(x, 0, -25.5) for x in range(-84, 90, 21)], 8.2, 0, drop=.7)
    L.sign_post(S, (4.2, 0, 3.3), S.opt.get("village", "OLD MILL 3"), "board", 0, 2.3, .46)
    V.car(S, (-14, .03, 8.1), 0, S.opt.get("car", "classic"), S.opt.get("car_color", "#25b9a5"), "#f7ead0", node="car")
    V.car(S, (4.0, .02, -13.6), 100, "pickup", "#d98a2e")
    S.mat("hay", "#ffffff", T.get(S.texdir, "hay", T.planks, "#dfb550", 1024, 14, 71, "#a87a2c", False), 1.2, .95, bump=.8)
    for x, z, yw in ((20.5, -10.2, 28), (23.6, -11.6, -14), (17.4, -11.2, 70), (27.5, -9.6, 40)):
        S.add(lathe([(.001, -.76), (.96, -.76), (1.01, -.6), (1.01, .6), (.96, .76), (.001, .76)], 24).move((0, 1.0, 0), (90, 0, 0)), "hay", (x, 0, z), (0, yw, 0), ink=.03)
        S.line([[(math.cos(a) * (.10 + a * .045), 1 + math.sin(a) * (.10 + a * .045), s * .765) for a in np.linspace(0, 18, 90)] for s in (-1, 1)], .010, (x, 0, z), (0, yw, 0))
    far_trees(S, -70, -22, -34, 9, 9, 5)
    far_trees(S, 24, 76, -38, 9, 9, 6)
    far_trees(S, -90, 90, 70, 14, 9, 7)
    hills(S, "near", "fields", 12, 62, 150, 14, (-180, 180), trees=70)
    hills(S, "mid", "far_green", 17, 150, 240, 34, (-180, 180), sharp=.7, trees=0)
    hills(S, "far", "far_blue", 23, 250, 350, 66, (-180, 180), sharp=.5)
    r = np.random.default_rng(14)
    side = lambda n: list(zip(r.uniform(-26, 26, n), r.choice([3.5, 11.8], n) + r.uniform(-.5, .5, n)))
    P.tufts(S, [(x, 0, z) for x, z in side(230)], .36, seed=9)
    P.tufts(S, [(x, 0, z) for x, z in zip(r.uniform(-24, 24, 180), r.uniform(-7, 3, 180)) if abs(x - 4.5) > 3], .24, seed=10)
    L.flowers(S, [(x, 0, z) for x, z in side(110)], .34, 3)
    L.flowers(S, [(x, 0, -6.6 + r.uniform(-.25, .25)) for x in r.uniform(-12, -1, 60)], .42, 4)
    P.rocks(S, [((x, .02, z), q) for x, z, q in ((-3.4, 2.9, .22), (9.6, 3.3, .30), (-11, 3.2, .26), (13, -5.2, .42), (-19, 2.2, .5))], "rock_grey", 3)
    for k in range(5):
        P.gull(S, (r.uniform(-20, 20), r.uniform(10, 16), r.uniform(-40, -20)), r.uniform(0, 360), 1.5, True)
    S.spot("lane", (2.6, 0, 1.6))
    S.spot("garden", (-5, 0, -4.6))
    S.spot("road", (0, .02, 6.2))


def ocean(S):
    """open sea with green rock towers and a sailing ship (node 'sailer', flags sailer_flag0..1); spots 'deck', 'stern' and 'bow' lie on the ship"""
    _base(S, ("day", "morning", "sunset", "night", "grey"), [-60, 60, .4, 60, -50, 60])
    S.mat("sea", "#ffffff", T.get(S.texdir, "sea", T.water), 15.0, .18, bump=.55, flow=(.007, .012))
    S.add(ground(700, 700, 1), "sea", shadow=False)
    d = sails.sailship(S, (0, -1.4, 0), name=S.opt.get("ship_name", "SEA FOX"), main=S.opt.get("ship_color", "#c23227"))
    sails.foam(S, 23.4, 6.6, at=(0, .05, 0), node=None)
    for k, (x, z, q, h) in enumerate(((-30, -44, 6, 26), (-17, -62, 5, 34), (26, -52, 7, 24), (44, -40, 5, 30), (9, -84, 8, 38), (-58, -30, 8, 30), (38, 46, 7, 28), (-36, 52, 8, 34))):
        L.pillar(S, (x, -1, z), q, h, seed=k + 1)
        sails.foam(S, q * 2.7, q * 2.7, at=(x, .05, z), seed=k)
    r = np.random.default_rng(3)
    S.mat("isle", "#8fb0c4", rough=1)
    for k, (x, z) in enumerate(((-95, -150), (-40, -180), (60, -170), (120, -130))):
        L.pillar(S, (x, -2, z), 14, r.uniform(38, 60), "isle", k + 20, False)
    for k, (x, z, yw) in enumerate(((17, -13, 30), (-20, 12, 200))):
        S.node(f"boat{k}", (x, -.25, z), (0, yw, 0))
        P.boat(S, (0, 0, 0), 5.5, 0, ("wood_teal", "wood_red")[k], f"boat{k}", True)
        sails.foam(S, 5.6, 1.9, f"boat{k}", (0, .30, 0), seed=k + 5)
    for k in range(11):
        P.gull(S, (r.uniform(-18, 18), r.uniform(9, 22), r.uniform(-30, 8)), r.uniform(0, 360), 1.7, True)
    y = d["deck"] - 1.4
    S.spot("deck", (.6, y, .6))
    S.spot("bow", (6.6, y, 0))
    S.spot("stern", (-8.8, d["stern"] - 1.4, 1.1))


BUILT = dict(street=street, airfield=airfield, railway=railway, countryside=countryside, ocean=ocean)
