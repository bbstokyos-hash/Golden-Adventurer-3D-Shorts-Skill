"""Built-in places. build(name, folder, texture_folder) makes and saves one. Copy a function to add your own place.

Rules that keep a place looking right: fill the foreground, the middle and the far background; give it at least one
readable sign; keep the walking area within about 12 m of the origin; name every useful standing point with S.spot().
"""
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import types
import numpy as np
import tex as T
import props as P
import looks
import outdoors
import golden_buildings                                            # noqa: F401  Golden Adventurer 3D buildings & cobblestone streets
import desert
import rooms
import rides as V
from kit import Scene, box, cyl, lathe, sphere, sheet, ground, tube, sag, many, Mesh, extrude, trs


def _hills(S, seed, r0, r1, h, mat, y=-2, arc=(-110, 110), cells=.05):
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6, 6)
    a = np.radians(np.linspace(*arc, 120))
    rows = []
    for t in np.linspace(0, 1, 14):
        R = r0 + (r1 - r0) * t
        f = sum(np.sin(a * k * 2.3 + p + t * 1.4) / (k ** .8) for k, p in zip((1, 2, 4, 7, 11, 17), ph)) / 2.6
        hh = h * (math.sin(math.pi * min(t * .62, .5)) ** 1.2) * (.62 + .38 * f)
        rows.append(np.stack([np.sin(a) * R, y + np.maximum(hh, -.5), -np.cos(a) * R], 1))
    S.add(sheet(np.array(rows), flip=False), mat, shadow=False)


def _sea(S, y, size=520, near=0.0, mat="sea"):
    S.mat(mat, "#ffffff", T.get(S.texdir, "sea", T.water), 15.0, .18, bump=.55, flow=(.007, .012))
    S.add(ground(size, size, 1, y=y).move((0, 0, near - size / 2)), mat, shadow=False)


def harbour(S):
    """stone quay, sea, a cargo ship (node 'ship'), crane, warehouse, moored boats and a sandy city"""
    S.room = [-40, 40, .25, 60, -60, 26]
    P.mats(S)
    for l in ("day", "morning", "sunset", "night"):
        looks.dome(S, l)
    S.mat("sand", "#ffffff", T.get(S.texdir, "sand", T.blotch, "#dcb67c", "#b98f57", "#f0d5a2", 2048, 6, 31, 260, "#c39a62"), 14.0, .95, bump=.4)
    S.mat("far_sand", "#ffffff", T.get(S.texdir, "far_sand", T.blotch, "#cfa877", "#a9845f", "#e6c796", 512, 7, 33), 40.0, .95)
    S.mat("dome", "#1fa3a8", rough=.35)
    S.mat("tiles", "#c9553a", rough=.9)
    _sea(S, -1.7)
    # quay
    S.add(ground(90, 34, 1).move((0, 0, 17)), "stone")
    S.add(box(90, .34, .8, .06), "concrete", (0, -.02, -.1), ink=.03)
    S.add(Mesh([[-45, -5, -.3], [45, -5, -.3], [45, .05, -.3], [-45, .05, -.3]], [[2, 1, 0], [3, 2, 0]]), "quaywall")
    S.add(Mesh([[-45, -5, -.31], [45, -5, -.31], [45, .05, -.31], [-45, .05, -.31]], [[0, 1, 2], [0, 2, 3]]), "quaywall")
    for x in (-15, -8.5, -2.6, 4.2, 11, 18):
        P.bollard(S, (x, .32, -.1))
    for x in (-12, 7.6, 14.5):
        S.add(many(lathe([(.28, -.16), (.46, -.1), (.46, .1), (.28, .16)], 14), [((x, -.9, -.48), (90, 0, 0), 1), ((x, -1.5, -.48), (90, 0, 0), 1)]), "rubber", ink=.02)
    # goods on the quay
    for a, w, y, m in (((-5.4, 0, 2.2), 1.25, 8, "wood"), ((-6.8, 0, 2.0), 1.25, -6, "wood"), ((-6.1, 1.25, 2.1), 1.1, 14, "wood"), ((-7.9, 0, 3.6), 1.4, 20, "wood"), ((7.2, 0, 1.9), 1.3, -10, "wood"), ((8.6, 0, 2.3), 1.1, 12, "wood"), ((7.6, 1.3, 2.0), .95, 26, "wood"), ((15.4, 0, 4.0), 1.5, 4, "wood")):
        P.crate(S, a, w, y, m)
    for a in ((-4.2, 0, 1.3), (-3.5, 0, 1.75), (9.9, 0, 1.4), (10.5, 0, 2.1), (6.0, 0, 1.2)):
        P.barrel(S, a)
    P.drum(S, (-9.3, 0, 2.2), "blue")
    P.drum(S, (-9.9, 0, 2.8), "red")
    P.sack_pile(S, (12.8, 0, 2.2), 4, 4, 8)
    P.coil(S, (2.6, 0, 1.0))
    P.coil(S, (-1.5, 0, .9), .34)
    for x in (-11, 5.4, 17):
        P.lamp_post(S, (x, 0, .9), 4.4, 180)
    P.crane(S, (13, 0, 6.2), 13, 12, 205)
    V.lorry(S, (-13.5, 0, 7.0), 168, "#3f8f78", "flat")
    P.sack_pile(S, (-12.6, .94, 6.85), 3, 3, 168, "sack", .95)
    # harbour office and warehouses behind and beside
    S.add(box(6, 3.4, 4, .06), "wood_teal", (-17, 0, 2.6), (0, 24, 0), ink=.05)
    _harbour_goods(S)
    S.add(box(6.6, .3, 4.8, .05), "wood_grey", (-17, 3.4, 2.6), (0, 24, 0), ink=.05)
    o = trs((-17, 0, 2.6), (0, 24, 0))
    at = lambda x, y, z: (o @ [x, y, z, 1])[:3]
    S.add(box(1.0, 2.2, .1, .02), "wood_dark", at(1.6, 0, 2.02), (0, 24, 0), ink=.03)
    for x in (-1.7, 0):
        S.add(box(1.2, 1.0, .08, .02), "cream", at(x, 1.15, 2.02), (0, 24, 0), ink=.03)
        S.add(box(1.0, .8, .1, .01), "pane", at(x, 1.25, 2.03), (0, 24, 0))
    P.board(S, S.opt.get("office", "HARBOUR MASTER"), at(0, 2.45, 2.1), 4.2, 24, ratio=.17, size=.75)
    for k, (x, m) in enumerate(((-30, "#e0a96a"), (-18, "#f0d9a8"), (-5, "#d67f56"), (9, "#f2e2bd"), (22, "#8fc0b4"), (35, "#f0cf8c"))):
        P.house(S, (x, 0, 34 + (k % 2) * 3), 11.5, 8 + (k * 7 % 4), 8, 180, m, 2, 4, k + 1, "dome" if k == 3 else "flat")
    for k, (x, z) in enumerate(((-22, 24), (-10, 27), (3, 28), (16, 25), (27, 24))):
        P.palm(S, (x, 0, z), 5.5 + k % 3, k + 3)
    # breakwater, boats, far shore with the city
    P.rocks(S, [((x + (k % 3) * .6, -2.0 + (k % 2) * .5, -62 + (k * 5 % 4)), 1.5 + (k * 7 % 5) * .25) for k, x in enumerate(np.arange(14, 72, 1.5))], "concrete", 4)
    S.add(lathe([(1.5, 0), (1.1, 8), (1.5, 8.1), (1.5, 8.5), (.9, 8.6), (.9, 10), (1.2, 10.1), (.02, 11.4)], 18), "cream", (15, -1, -61), ink=.08)
    for y0 in (1.5, 4.6):
        S.add(lathe([(1.5 - y0 * .05 + .02, y0), (1.5 - (y0 + 1.5) * .05 + .02, y0 + 1.5)], 18), "red", (15, -1, -61))
    for k, (x, z, yw, sl, m) in enumerate(((-9, -7.5, 18, False, "wood_teal"), (-20, -20, 30, True, "wood_red"), (20, -13, 160, False, "wood_red"), (27, -34, 20, True, "wood_teal"), (-32, -40, 200, True, "wood"))):
        S.node(f"boat{k}", (x, -1.95, z), (0, yw, 0))
        P.boat(S, (0, 0, 0), 5.5 + k % 2, 0, m, f"boat{k}", sl)
    r = np.random.default_rng(6)
    S.add(box(330, 3, 60, .5), "far_sand", (0, -3.6, -158), shadow=False)
    for k, x in enumerate(np.linspace(-120, 120, 27)):
        h = r.uniform(6, 15)
        P.house(S, (x + r.uniform(-2, 2), -.6, -133 - r.uniform(0, 14)), r.uniform(7, 11), h, 8, r.uniform(-12, 12), ["#f0d49a", "#e0a070", "#fbeccb", "#9cc7bd", "#e6b96c"][k % 5], 3, 3, k % 5, "dome" if k % 8 == 3 else "flat", ink=.10)
    for x, h in ((-58, 27), (33, 31)):
        S.add(lathe([(1.7, 0), (1.4, h * .7), (2.1, h * .72), (2.1, h * .76), (1.2, h * .77), (1.1, h * .9), (.04, h)], 14), "cream", (x, -.6, -136), ink=.12)
    _hills(S, 5, 190, 330, 26, "far_sand", -1, (-75, 75))
    P.ship(S, (1.5, -5.0, -17.0), 44, 9, 7, node="ship", name=S.opt.get("ship_name", "MARIGOLD"))
    S.spot("quay", (0, 0, 2.0))
    S.spot("quay_left", (-2.2, 0, 2.2))
    S.spot("quay_right", (2.2, 0, 2.2))
    S.spot("office", (-13.6, 0, 5.2), 24)
    S.spot("edge", (.6, 0, .9))
    S.spot("ship", (1.5, 1.25, -17.0))


def _harbour_goods(S):
    """everything that makes the quay look used"""
    r = np.random.default_rng(17)
    for a, yw, m, t in (((-24, 0, 5.2), 12, "ribs_blue", "SEA LINE"), ((-24.3, 2.62, 5.3), 16, "ribs_red", None), ((-27.5, 0, 9.4), 95, "ribs_grey", None), ((23.5, 0, 5.6), -14, "ribs_red", "NORTH STAR"), ((24.2, 2.62, 5.8), -10, "ribs_blue", None), ((29.5, 0, 9), 80, "ribs_grey", None)):
        P.container(S, a, yw, m, text=t)
    P.net(S, (-3.2, 0, 3.6), .75, 2)
    P.net(S, (10.6, 0, 3.4), .9, 5)
    for a, yw in (((-7.3, 0, .95), 8), ((8.8, 0, 1.0), -6), ((11.9, 0, 3.6), 22)):
        P.pallet(S, a, yw)
    P.handcart(S, (4.6, 0, 3.6), 150)
    for x in (-11, 5.4, 17):
        P.lifebuoy(S, (x, 1.55, 1.07))
    for a, b in (((-11, 4.2, .9), (-21, 3.2, 6)), ((-9.6, 2.6, 8.8), (-21, 3.2, 12)), ((17, 4.2, .9), (28, 3.6, 5))):
        P.bunting(S, a, b, 20 if b[0] - a[0] > 14 else 13, .85, 3)
    for k, (x, y, z, yw) in enumerate(((-2.6, .74 + .32, -.1, 40), (11, 1.06, -.1, 160), (-6.6, 2.35, 2.2, 200), (7.4, 2.25, 2.0, 20), (1.2, .32, -.15, 100))):
        P.gull(S, (x, y, z), yw, 1.0)
    for k in range(9):
        P.gull(S, (r.uniform(-22, 22), r.uniform(6, 15), r.uniform(-40, -10)), r.uniform(0, 360), 1.7, True)
    for a, q in (((-1.9, 0, 5.4), .8), ((3.4, 0, 2.6), .42), ((9.2, 0, 5.2), 1.0), ((-9.4, 0, 5.0), .9)):
        P.puddle(S, a, q, int(q * 10))
    P.tufts(S, [(x, .01, z) for x, z in zip(r.uniform(-20, 20, 46), r.choice([.42, 1.5, 3.0, 4.5, 6.0, 7.5], 46) + r.uniform(-.05, .05, 46))], .16, seed=4)
    P.stall(S, (-9.6, 0, 9.5), 170, "cloth_red")
    P.stall(S, (8.6, 0, 10.5), 190, "cloth_blue", ("leaf_light", "orange", "red"), 3)
    for k, (x, z, c) in enumerate(((-14, -12, "red"), (9, -9, "orange"), (28, -18, "red"), (-27, -30, "yellow"))):      # buoys
        S.node(f"buoy{k}", (x, -1.7, z), (0, 0, 5))
        S.add(lathe([(.001, -.3), (.62, -.2), (.66, .2), (.42, .42), (.12, 1.5), (.001, 1.5)], 18), c, node=f"buoy{k}", ink=.03)
        S.add(lathe([(.67, -.02), (.67, .16)], 18), "cream", node=f"buoy{k}")
        S.add(sphere(.12, 10, 7), "lamp_on", (0, 1.6, 0), node=f"buoy{k}", shadow=False)
    for k in range(9):                                            # weed and shells along the quay wall
        S.add(lathe([(.001, 0), (.20, .03), (.12, .14), (.001, .17)], 9), "leaf_dark", (-16 + k * 4.1, -1.5, -.36), (90, 0, 0), 1 + k % 3 * .3)


def seabed(S):
    """under water: sand, rocks, weed, light beams and a ship cut open so its hold can be seen. Nodes 'wreck', 'hose' (a pipe down from the surface with "hose": true in the place row)"""
    S.room = [-30, 30, .2, 15.5, -20, 23]
    P.mats(S)
    looks.dome(S, "underwater")
    S.mat("bed", "#ffffff", T.get(S.texdir, "bed", T.blotch, "#d9c48a", "#8f9478", "#f6e6b0", 2048, 5, 41, 330, "#b0a27c"), 9.0, .95, bump=.6)
    S.mat("caustic", "#c8fff2", T.get(S.texdir, "caustic", T.caustic), 6.5, kind="glow", alpha=.34, flow=(.018, .011))
    S.mat("weed_dark", "#14613f", rough=.8)
    S.mat("weed_gold", "#b9a13a", rough=.8)
    S.mat("pink", "#f27a9a", rough=.6)
    S.mat("violet", "#8d62c9", rough=.6)
    S.mat("rock", "#ffffff", T.get(S.texdir, "rock", T.blotch, "#7d8f98", "#4c5f70", "#b4c2bd", 1024, 7, 47, 60, "#93a39c"), 2.6, .9, bump=.8)
    S.mat("weed", "#2fae62", rough=.7)
    S.mat("coral", "#f2664a", rough=.6)
    S.mat("beam", "#d9fff6", T.get(S.texdir, "shaft", T.shaft), 1.0, kind="glow", alpha=.50)
    S.mat("surface", "#ffffff", T.get(S.texdir, "surface", T.water, "#2fa3c2", "#7fe0e6", "#f2fffb"), 14.0, .3, kind="flat", flow=(.02, .03))
    f = lambda x, z: .30 * np.sin(x * .35 + 1) * np.cos(z * .30) + .16 * np.sin(x * 1.1 + z * .7) + .05 * np.sin(z * 3.1 + x * .6)
    S.add(ground(120, 110, 90, f, -.45).move((0, 0, -30)), "bed")
    S.add(ground(900, 900, 1, y=0).move((0, 17, -40), (180, 0, 0)), "surface", shadow=False)
    r = np.random.default_rng(9)
    P.rocks(S, [((r.uniform(-34, 34), -.5, r.uniform(-34, -11)), r.uniform(.7, 2.8)) for _ in range(26)] + [((x, -.4, z), s) for x, z, s in ((-7.6, 2.4, .9), (8.2, 1.8, 1.1), (7.0, 3.0, .5), (-9.0, 1.0, 1.4))], "rock", 3)
    S.add(ground(60, 46, 60, f, -.425).move((0, 0, -6)), "caustic", shadow=False)
    for k in range(44):
        x, z = r.uniform(-28, 28), r.uniform(-28, 3)
        if abs(x) < 9.5 and z > -9:
            x += 12 * np.sign(x + .01)
        P.kelp(S, (x, float(f(x, z)) - .5, z), r.uniform(1.2, 4.2), k, "weed_gold" if k % 4 == 0 else "weed")
    for k in range(26):
        x, z = r.uniform(8.6, 24) * r.choice([-1, 1]), r.uniform(-18, 2)
        y, m = float(f(x, z)) - .48, ("coral", "pink", "violet", "orange")[k % 4]
        if k % 3 == 0:
            P.fan(S, (x, y, z), r.uniform(.7, 1.5), r.uniform(-40, 40), m)
        elif k % 3 == 1:
            for _ in range(7):
                j = r.uniform(-.35, .35, 2)
                h = r.uniform(.3, .9)
                S.add(lathe([(.07, 0), (.11, h * .8), (.12, h), (.07, h), (.06, h * .9), (.001, h * .85)], 12), m, (x + j[0], y, z + j[1]), (r.uniform(-14, 14), 0, r.uniform(-14, 14)), ink=.016)
        else:
            q = r.uniform(.3, .6)
            b_ = sphere(q, 18, 12, .8)
            b_.v *= 1 + .05 * np.sin(b_.v[:, :1] * 40 / q * .5) * np.sin(b_.v[:, 2:] * 40 / q * .5)
            S.add(Mesh(b_.v, b_.i), m, (x, y + q * .3, z), ink=.022)
    for k in range(12):
        x, z = r.uniform(-9, 9), r.uniform(1.0, 4.4)
        P.star(S, (x, float(f(x, z)) - .44, z), r.uniform(.14, .24), r.uniform(0, 360), ("orange", "coral", "pink")[k % 3]) if k % 2 else S.add(lathe([(.001, .0), (.10, .02), (.07, .09), (.001, .13)], 12), "cream", (x, float(f(x, z)) - .45, z), (20, 0, 10), ink=.010)
    for k in range(30):                                           # shoals
        g = k % 3
        P.fish(S, (-10.5 + g * 10.4 + r.normal(0, 1.2), 7.8 + g * .8 + r.normal(0, .6), -7 + r.normal(0, 1.2)), [12, 172, 20][g] + r.uniform(-8, 8), r.uniform(.34, .52), ("orange", "cream", "pink")[g])
    for k, (x, y, z, yw) in enumerate(((-8.6, 2.3, 1.2, 8), (8.9, 3.4, .6, 176), (-9.6, 4.6, -.5, -10))):
        P.fish(S, (x, y, z), yw, .62, ("yellow", "orange", "violet")[k])
    for k in range(9):
        x = -21 + k * 5.3
        P.quad(S, "beam", (x, -1, -9 - (k % 3) * 4), 5.5, 19, 0)
    # the open hull: a thick U in cross section, seen from the front
    S.node("wreck", (0, 0, 0))
    W, H, D, t = 12.4, 6.4, 5.2, .34
    prof = [(-W / 2, H), (-W / 2, 1.5), (-W / 2 + .5, .6), (-W / 2 + 1.6, 0), (W / 2 - 1.6, 0), (W / 2 - .5, .6), (W / 2, 1.5), (W / 2, H)]
    inn = [(x * (1 - 2 * t / W), max(y, 0) * (H - t) / H + t if y < H else H) for x, y in prof]
    for a, b, m in ((prof, None, "steel_dark"), (inn, None, "steel_green")):
        rows = np.array([[(x, y, z) for x, y in a] for z in (0, -D)])
        S.add(sheet(rows, flip=m != "steel_dark"), m, node="wreck")
    S.add(sheet(np.array([[(x, y, .01) for x, y in prof], [(x, y, .01) for x, y in inn]]), flip=True), "red", node="wreck", ink=.05)
    S.add(Mesh([[-W / 2, 0, -D], [W / 2, 0, -D], [W / 2, H, -D], [-W / 2, H, -D]], [[0, 1, 2], [0, 2, 3]]), "steel_green", node="wreck")
    S.add(Mesh([[-W / 2, 0, -D - .1], [W / 2, 0, -D - .1], [W / 2, H, -D - .1], [-W / 2, H, -D - .1]], [[2, 1, 0], [3, 2, 0]]), "steel_dark", node="wreck")
    for s in (-1, 1):                                             # deck with a hatch opening
        S.add(box(4.6, t, D, .05), "wood_grey", (s * (W / 2 - 2.3), H - t, -D / 2), node="wreck", ink=.05)
        S.add(box(.16, 1.0, .16, .02), "steel_white", (s * 5.9, H, -.3), node="wreck", ink=.02)
        S.add(box(.16, 1.0, .16, .02), "steel_white", (s * 3.4, H, -.3), node="wreck", ink=.02)
        S.add(box(2.6, .1, .1, .02), "steel_white", (s * 4.65, H + .9, -.3), node="wreck", ink=.02)
        S.add(box(.2, .55, D, .03), "steel_white", (s * 1.62, H, -D / 2), node="wreck", ink=.03)
        for x in (2.1, 4.0):                                      # ribs
            S.add(box(.20, H - .7, .22, .03), "steel_dark", (s * x, .34, -D + .12), node="wreck", ink=.03)
    S.add(box(W - .9, .18, .24, .03), "steel_dark", (0, 3.0, -D + .14), node="wreck", ink=.03)
    S.into = "wreck"
    P.crate(S, (-4.2, .34, -3.4), 1.1, 12)
    P.barrel(S, (4.4, .8, -3.2), tilt=80, yaw=30)
    S.into = None
    S.node("hose", (0, 0, 0))
    if S.opt.get("hose"):                                         # a pipe from the surface into the hold, only when a story asks for it
      S.add(tube([(1.1, 18, -2.2), (1.0, 13, -2.2), (.5, 9.2, -2.3), (.05, 7.4, -2.4), (0, 5.6, -2.4), (0, 4.4, -2.4)], .20, 12), "orange", node="hose", ink=.05)
      S.add(lathe([(.21, 0), (.30, 0), (.30, .45), (.21, .5)], 14), "brass", (0, 4.15, -2.4), node="hose", ink=.03)
    S.spot("hold", (0, .34, -2.4))
    S.spot("seabed", (0, -.3, 3.0))


def workshop(S):
    """an inventor's room: desk with a glass tank (nodes 'toy' boat and 'tankballs' spot), shelves, window, chalk board"""
    S.room = [-4.1, 4.1, .2, 3.8, -3, 7.6]
    P.mats(S)
    looks.dome(S, "indoor")
    S.mat("plaster", "#ffffff", T.get(S.texdir, "plaster", _wallpaper), 2.4, .9, bump=.35)
    S.mat("ceiling", "#f0dfba", rough=.95)
    S.mat("sunbeam", "#ffe6b0", T.get(S.texdir, "shaft", T.shaft), 1.0, kind="glow", alpha=.30)
    S.mat("rug", "#ffffff", T.get(S.texdir, "rug", T.weave), 1.0, .95)
    S.mat("chalk", "#ffffff", T.get(S.texdir, "chalk", _chalk), 1.0, .9)
    S.mat("plan", "#ffffff", T.get(S.texdir, "plan", _plan), 1.0, .9)
    S.mat("glass", "#bfe9f2", rough=.08, alpha=.16)
    S.mat("plan_paper", "#8fb8dc", rough=.9)
    S.mat("tankwater", "#4fb4d6", rough=.15, alpha=.38)
    S.mat("gravel", "#ffffff", T.get(S.texdir, "gravel", T.blotch, "#caa87a", "#96744a", "#ecd3a8", 512, 12, 52, 300, "#b08a5c"), 1.0, .95)
    W, H, D = 9.0, 4.2, 7.0
    S.add(ground(W + 8, D + 6, 1).move((0, 0, 3)), "wood")
    S.add(Mesh([[-W / 2, 0, -D / 2], [W / 2, 0, -D / 2], [W / 2, H, -D / 2], [-W / 2, H, -D / 2]], [[0, 1, 2], [0, 2, 3]]), "plaster")
    S.add(Mesh([[-W / 2, 0, D / 2], [-W / 2, 0, -D / 2], [-W / 2, H, -D / 2], [-W / 2, H, D / 2]], [[0, 1, 2], [0, 2, 3]]), "plaster")
    z0, z1, y0, y1 = -2.0, .6, 1.2, 3.2                           # window hole in the right wall
    for a, b, c, d in ((-D / 2, z0, 0, H), (z1, D / 2, 0, H), (z0, z1, 0, y0), (z0, z1, y1, H)):
        S.add(Mesh([[W / 2, c, a], [W / 2, c, b], [W / 2, d, b], [W / 2, d, a]], [[0, 1, 2], [0, 2, 3]]), "plaster")
        S.add(Mesh([[W / 2 + .02, c, a], [W / 2 + .02, c, b], [W / 2 + .02, d, b], [W / 2 + .02, d, a]], [[2, 1, 0], [3, 2, 0]]), "plaster")
    for q in ((z0 + z1) / 2,):
        S.add(box(.12, y1 - y0, .07, .01), "cream", (W / 2, y0, q), ink=.014)
    S.add(box(.12, .07, z1 - z0, .01), "cream", (W / 2, (y0 + y1) / 2 + .2, (z0 + z1) / 2), ink=.014)
    for y, h in ((y0 - .12, .14), (y1, .14)):
        S.add(box(.30, h, z1 - z0 + .4, .02), "cream", (W / 2 - .05, y, (z0 + z1) / 2), ink=.02)
    for z in (z0 - .1, z1 + .1):
        S.add(box(.16, y1 - y0, .14, .02), "cream", (W / 2, y0, z), ink=.02)
    S.add(ground(W, D, 1).move((0, H, 0), (180, 0, 0)), "ceiling", shadow=False)
    for x in (-3, 0, 3):
        S.add(box(.28, .26, D, .03), "wood_dark", (x, H - .26, 0), ink=.03)
    for a in (((W, .34, .07), (0, 0, -D / 2 + .03)), ((.07, .34, D), (-W / 2 + .03, 0, 0)), ((W, .12, .09), (0, 1.25, -D / 2 + .03))):
        S.add(box(*a[0], .015), "wood_dark", a[1], ink=.012)
    S.add(Mesh([[-2.1, .012, 2.3], [2.1, .012, 2.3], [2.1, .012, -.6], [-2.1, .012, -.6]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "rug")
    P.shelf(S, (-3.1, 0, -3.2), 2.4, 2.9, 0, 2)
    P.shelf(S, (3.2, 0, -3.2), 2.0, 2.5, 0, 5)
    P.shelf(S, (-4.2, 0, -.6), 2.2, 2.6, 90, 8)
    P.frame(S, (.05, 1.75, -D / 2 + .04), 2.5, 1.5, "chalk")
    P.frame(S, (-4.46, 1.6, 1.9), 1.5, 1.1, "plan", 90)
    P.table(S, (0, 0, -1.25), 2.7, 1.05, .86)
    P.table(S, (3.3, 0, -1.6), 1.3, .8, .80, 90, "wood")
    P.crate(S, (2.5, 0, 1.9), .8, 15)
    P.crate(S, (3.5, 0, 2.2), 1.0, -8)
    P.barrel(S, (-3.7, 0, 2.6))
    P.desk_lamp(S, (-1.12, .86, -1.45))
    S.lamp((-1.0, 1.25, -1.45), "#ffd08a", 3.0, 5.0)
    S.lamp((0, 2.7, -.2), "#ffe0a8", 5.0, 9.0)
    S.add(tube([(0, H, -.2), (0, 3.2, -.2)], .015, 5), "iron")
    S.add(lathe([(.03, .24), (.38, 0), (.42, 0), (.06, .26)], 20), "leaf_dark", (0, 2.95, -.2), ink=.018)
    S.add(sphere(.10, 10, 7), "lamp_on", (0, 2.97, -.2), shadow=False)
    _workshop_goods(S)
    # the tank: 1.3 x .62 x .52 on the desk
    tx, ty, tz, tw, th, td = .22, .86, -1.22, 1.34, .66, .54
    for x in (-1, 1):
        for z in (-1, 1):
            S.add(box(.035, th, .035, .005), "brass", (tx + x * tw / 2, ty, tz + z * td / 2), ink=.008)
    for y in (0, th):
        for z in (-1, 1):
            S.add(box(tw + .04, .035, .035, .005), "brass", (tx, ty + y - .01, tz + z * td / 2), ink=.008)
        for x in (-1, 1):
            S.add(box(.035, .035, td, .005), "brass", (tx + x * tw / 2, ty + y - .01, tz), ink=.008)
    S.add(box(tw - .04, .07, td - .04, .005), "gravel", (tx, ty + .01, tz))
    S.add(box(tw - .04, .50, td - .04, .002), "tankwater", (tx, ty + .08, tz), shadow=False)
    S.node("toy", (tx, ty + .13, tz), (0, 0, 0))
    _toy(S, "toy")
    S.spot("desk", (-1.05, 0, -.35))
    S.spot("desk_right", (1.45, 0, -.35))
    S.spot("room", (0, 0, .8))
    S.spot("tank", (tx, ty + .3, tz))


def _workshop_goods(S):
    """panelling, tools, plants, pictures, papers, lights and the beams of sun from the window"""
    r = np.random.default_rng(23)
    W, H, D = 9.0, 4.2, 7.0
    for k in range(18):                                           # wainscot boards
        S.add(box(.49, 1.24, .04, .012), "wood", (-W / 2 + .25 + k * .5, 0, -D / 2 + .02), ink=.007)
    for k in range(14):
        S.add(box(.04, 1.24, .49, .012), "wood", (-W / 2 + .02, 0, -D / 2 + .25 + k * .5), ink=.007)
    S.add(box(W, .10, .14, .015), "wood_dark", (0, 3.42, -D / 2 + .07), ink=.012)
    for k in range(13):                                           # things on the picture rail
        x = -4.1 + k * .68 + r.uniform(-.08, .08)
        [lambda: S.add(lathe([(.10, 0), (.14, .10), (.06, .24), (.08, .28), (.001, .28)], 14), ("brass", "red", "pane")[k % 3], (x, 3.52, -D / 2 + .10), ink=.010),
         lambda: P.pot(S, (x, 3.52, -D / 2 + .12), .09, k, None),
         lambda: S.add(box(.30, .20, .10, .01), ("wood_red", "wood_teal")[k % 2], (x, 3.52, -D / 2 + .09), ink=.010)][k % 3]()
    # tool board between the chalk board and the right shelf
    S.add(box(.80, 1.15, .04, .01), "wood_grey", (1.83, 1.75, -D / 2 + .05), ink=.012)
    z = -D / 2 + .10
    for k, (x, m) in enumerate(((1.58, "red"), (1.76, "yellow"), (1.94, "blue"), (2.10, "wood_dark"))):
        S.add(box(.035, .26, .03, .008), m, (x, 2.02, z), ink=.006)
        S.add(box(.10 if k % 2 else .03, .10 if k % 2 else .20, .03, .006), "silver", (x, 2.28, z), ink=.006)
    a = np.linspace(.6, 5.7, 18)
    S.add(tube(np.stack([1.70 + np.cos(a) * .10, 1.90 + np.sin(a) * .10, a * 0 + z], 1), .020, 6), "brass", ink=.006)
    S.add(extrude([(1.86, 1.84), (2.14, 1.84), (2.14, 1.92), (1.86, 1.97)], .012), "silver", (0, 0, z), ink=.005)
    P.clutter(S, (-.86, .86, -1.02), .62, .34, 3, ("book", "mug", "paper"))
    P.clutter(S, (1.08, .86, -1.10), .34, .40, 5, ("gear", "flask"))
    P.clutter(S, (3.3, .80, -1.6), .6, .8, 7, ("jar", "book", "flask"))
    P.pot(S, (4.05, 1.34, -1.45), .11, 2, "red")
    P.pot(S, (4.05, 1.34, .10), .11, 5, "yellow")
    P.pot(S, (-2.0, 0, -2.75), .30, 8, None)
    P.bulbs(S, (-4.4, 3.95, -3.2), (0, 3.94, -2.4), 9, .42)
    P.bulbs(S, (0, 3.94, -2.4), (4.4, 3.95, -3.2), 9, .42)
    for z0 in (-2.28, .88):                                       # curtains
        t = np.linspace(0, 1, 17)
        S.add(P.both(sheet(np.array([np.stack([4.34 + .05 * np.sin(t * 18), np.full(17, y), z0 + (t - .5) * .52 * (1 - .25 * (y < 2))], 1) for y in (3.36, 2.6, 1.9, .95)]))), "cloth_gold", ink=0)
    S.add(tube([(4.34, 3.40, -2.7), (4.34, 3.40, 1.3)], .025, 6), "brass", ink=.008)
    d = -np.array(looks.sun_dir(looks.LOOKS["indoor"])) * 6.2     # sunbeams
    for z in (-1.75, -1.1, -.45, .2):
        q = np.array([[4.42, 1.25, z], [4.42, 3.15, z + .22]])
        S.add(Mesh([q[0], q[1], q[1] + d, q[0] + d], [[0, 1, 2], [0, 2, 3]], uv=[[.15, 1], [.85, 1], [.85, 0], [.15, 0]]), "sunbeam", shadow=False)
    for k in range(7):                                            # plans and shavings on the floor
        S.add(box(.24, .004, .32, .001), ("cream", "white", "plan_paper")[k % 3], (r.uniform(-3, 3), .004 + k * .0005, r.uniform(-.9, 2.6)), (0, r.uniform(0, 360), 0))
    S.add(lathe([(.16, 0), (.20, .42), (.19, .42), (.15, .03), (.001, .03)], 16), "wood_teal", (-1.75, 0, -1.0), ink=.014)
    for k in range(5):
        S.add(cyl(.028, .62 + .05 * k, seg=8), "cream", (-1.75 + .03 * k - .06, .06, -1.0 + .03 * (k % 2)), (r.uniform(-9, 9), 0, r.uniform(-9, 9)), ink=.007)


def _wallpaper(n=1024):
    """painted wall: soft stripes with small drawn sprigs"""
    import cv2
    x = T.blotch("#2c8a86", "#1f6a6c", "#45a69c", n, 5, 51).astype(np.float32)
    u = np.arange(n)
    x *= np.where((u * 8 // n) % 2 == 0, 1.07, .95)[None, :, None]
    x = T.done(x)
    for a in range(8):
        for b in range(8):
            c = np.array([(b + .5) * n / 8, (a + (.75 if b % 2 else .25)) * n / 8])
            for k in range(5):
                q = -np.pi / 2 + (k - 2) * .62
                e = c + np.array([np.cos(q), np.sin(q)]) * (26 if k % 2 else 34)
                cv2.line(x, tuple(int(v) for v in c + [0, 16]), tuple(int(v) for v in e), (196, 214, 150), 4, cv2.LINE_AA)
                cv2.circle(x, tuple(int(v) for v in e), 8, (246, 206, 112) if k % 2 == 0 else (236, 236, 196), -1, cv2.LINE_AA)
    return x


def _toy(S, node):
    from props import hull_sections
    V = hull_sections(.74, .20, .13, 18, 7, .03)
    V[..., 0] -= 0
    M = sheet(V, flip=True)
    S.add(M, "red", node=node, ink=.010)
    dk = np.concatenate([V[:, :1], V[:, -1:]], 1)
    dk[..., 1] -= .012
    S.add(sheet(dk), "wood", node=node)
    S.add(box(.20, .075, .13, .008), "cream", (-.16, .115, 0), node=node, ink=.008)
    S.add(box(.12, .06, .10, .008), "cream", (-.14, .19, 0), node=node, ink=.008)
    S.add(cyl(.028, .11, seg=12), "orange", (-.19, .25, 0), node=node, ink=.007)
    S.add(cyl(.008, .22, seg=6), "wood_dark", (.12, .11, 0), node=node, ink=.004)


def _chalk(w=1024, h=614):
    """a workshop blackboard with nothing but a sketch of gears and a lever, and a sum: no story of its own"""
    import cv2
    x = T.done(T.rgb("#26413a") * (.86 + .3 * T.noise(w, 5, 71, 5)[:h, :w])[..., None])
    c = (228, 236, 226)
    L = lambda *p: cv2.polylines(x, [np.int32(p)], False, c, 4, cv2.LINE_AA)
    for cx, cy, R, n in ((210, 250, 90, 12), (345, 330, 55, 8)):  # two gears in mesh
        a = np.linspace(0, 2 * np.pi, n * 4, endpoint=False)
        rr = np.where((np.arange(n * 4) // 2) % 2 == 0, R, R * .82)
        L(*[(cx + q * np.cos(b), cy + q * np.sin(b)) for q, b in zip(rr, a)], (cx + rr[0], cy))
        cv2.circle(x, (cx, cy), int(R * .22), c, 3, cv2.LINE_AA)
    L((90, 520), (470, 470))                                      # a lever on a wedge
    L((260, 497), (230, 545), (290, 545), (260, 497))
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(x)
    d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.truetype(T.FONT, s)
    d.text((580, 150), "IDEA", font=f(64), fill=c)
    d.text((580, 250), "No. 7", font=f(64), fill=c)
    d.text((580, 420), "x + y = ?", font=f(50), fill=(246, 214, 120))
    return np.array(im)


def _plan(w=1024, h=750):
    import cv2
    x = T.done(T.rgb("#2a5d9c") * (.92 + .14 * T.noise(w, 5, 72, 4)[:h, :w])[..., None])
    for k in range(0, w, 48):
        cv2.line(x, (k, 0), (k, h), (70, 122, 184), 1)
        cv2.line(x, (0, k), (w, k), (70, 122, 184), 1)
    c = (232, 242, 250)
    cv2.polylines(x, [np.int32([(110, 350), (900, 350), (840, 500), (190, 500), (110, 350)])], False, c, 5, cv2.LINE_AA)
    cv2.rectangle(x, (230, 250), (430, 350), c, 4)
    cv2.rectangle(x, (270, 180), (390, 250), c, 4)
    for a in (520, 680):
        cv2.line(x, (a, 350), (a, 160), c, 4)
        cv2.line(x, (a, 190), (a + 90, 340), c, 2, cv2.LINE_AA)
    cv2.arrowedLine(x, (110, 590), (900, 590), c, 3, cv2.LINE_AA, 0, .03)
    return x


BUILT = dict(harbour=harbour, seabed=seabed, workshop=workshop, **outdoors.BUILT, **desert.DESERT, **rooms.BUILT)


SEASONS = {
    "spring": dict(leaf="#f29bb5", leaf_light="#f9c6d6", leaf_dark="#3f8a3a"),
    "autumn": dict(leaf="#e0812c", leaf_dark="#b4441f", leaf_light="#f4c33e", needle_light="#7f9a4a"),
    "winter": dict(leaf="#dfe7f6", leaf_dark="#b9c8e6", leaf_light="#ffffff", needle_light="#eef3fb", needle="#2c6a52"),
}


def season(S, kind):
    """recolours a finished place: spring blossom, autumn leaves and golden grass, or winter snow on the ground, roofs and treetops"""
    if not kind or kind == "summer":
        return
    if kind not in SEASONS:
        raise SystemExit(f"no season called {kind}; there are: summer, {', '.join(SEASONS)}")
    for k, c in SEASONS[kind].items():
        if k in S.mats:
            S.mats[k]["color"] = c
    g = S.mats.get("grass")
    if g and kind == "autumn":
        S.mat("grass", "#ffffff", T.get(S.texdir, "grass_autumn", T.grass, "#a99b42", "#6f6528", "#dcbc5c", seed=63), g["uv"], .92, bump=.5)
    if kind == "winter":
        snow = T.get(S.texdir, "snow", T.snow)
        for k in [k for k in S.mats if k == "grass" or k.startswith("roof_") or k in ("dirt", "field", "fields", "mud")]:
            S.mat(k, "#ffffff", snow, max(S.mats[k]["uv"], 4.0), .55, bump=.25)


def recolor(S, want):
    """gives surfaces of a ready place other colours: {"cw_stone*": "#9fb0b8", "roof_*": "#3f6b4f"}. A name may hold * for "anything".
    Drawn joints, grain and stains stay; the picture is shifted so that its average is the wanted colour. `catalog.py surfaces PLACE` lists the names."""
    for pat, col in want.items():
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(col)):
            raise SystemExit(f"recolor of '{S.name}': '{pat}' needs a colour like #9fb0b8, not {col!r}")
        hit = [k for k, m in S.mats.items() if fnmatch.fnmatchcase(k, pat) and m["kind"] != "sky" and k != "ink"]
        if not hit:
            raise SystemExit(f"recolor of '{S.name}': no surface called '{pat}'; see `catalog.py surfaces {S.name}`")
        for k in hit:
            m = S.mats[k]
            src = os.path.join(S.texdir, m["tex"] or "")
            if m["tex"] and os.path.exists(src):
                m["tex"], m["color"] = T.shifted(S.texdir, m["tex"], col), "#ffffff"
            else:
                m["color"] = col


def build(name, folder, texdir, extra=None, opt=None):
    """opt = choices for this place from the plan's "setup", such as {"ship_name": "...", "season": "winter"}"""
    S = Scene(name, texdir)
    S.opt = opt or {}
    (extra or {}).get(name, BUILT.get(name))(S)
    if S.opt.get("mountains"):                                    # a snowy range far behind everything
        outdoors.peaks(S, int(S.opt.get("seed", 3)), snow=.55 if S.opt.get("season") == "winter" else .66)
    season(S, S.opt.get("season"))
    if getattr(S, "outdoor", False) or any(k.startswith("sky_") for k in S.mats):      # an outdoor place takes any outdoor look the Short asks for
        for k in sorted(looks.WANT or ()):
            if "sky_" + k not in S.mats and k not in ("indoor", "underwater", "tent", "shop"):
                looks.dome(S, k)
    auto = {"countryside": 1.0, "airfield": .8, "railway": .8, "street": .35, "wellfield": .3}.get(name, 0.0)   # own places: "dress": 1 in the plan's setup
    P.dress(S, S.opt.get("dress", auto), season=S.opt.get("season"), skip=tuple(S.opt.get("bare", ())))
    recolor(S, S.opt.get("recolor") or {})
    return S.save(folder), S


# ---------------------------------------------------------------- kept places
UNDERFOOT = dict(countryside="grass", dunes="dust")               # place -> what flies up from under a boot there: "snow", "dust", "grass", "leaves" (see takes.py)


def _later(where):
    """a place in a big module that is loaded only when the place is used: "module.function" """
    def f(S):
        import importlib
        m, _, n = where.rpartition(".")
        return getattr(importlib.import_module(m), n)(S)
    f.where = where
    return f


for _m in looks.index():
    BUILT.update({k: _later(v) for k, v in getattr(_m, "PLACES", {}).items()})
    UNDERFOOT.update(getattr(_m, "UNDERFOOT", {}))
DRAWN = ("compile", "puppet", "fx", "synth", "wardrobe", "guard", "acting", "takes", "actions", "aim", "cast", "animals", "detail", "holds", "board", "flames", "solids", "cattle", "cow3d", "camel3d", "horse3d", "golden_adventurer", "golden_wardrobe")      # modules that do not shape a place


def painters(lib):
    """the library files that shape places and paint their surfaces"""
    return [f for f in sorted(os.listdir(lib)) if f.endswith(".py") and f[:-3] not in DRAWN]


def imports(folders, start="places.py"):
    """a file and every module it imports, looked for in these folders in turn (a folder name alone is also taken)"""
    folders = [folders] if isinstance(folders, str) else list(folders)
    out, todo, seen = [], [start], set()
    while todo:
        m = todo.pop()
        f = next((os.path.join(d, m) for d in folders if os.path.exists(os.path.join(d, m))), None)
        if m in seen or f is None:
            continue
        seen.add(m)
        out.append(f)
        for a, b in re.findall(r"^\s*(?:from\s+(\w+)\s+import|import\s+([\w ,]+))", open(f, encoding="utf8").read(), re.M):
            todo += [q.split(" as ")[0].strip() + ".py" for q in (a or b).split(",")]
    return sorted(out)


def needs(name, extra=None, own=()):
    """the files a place depends on: the file that builds it and all it imports from the Short's folders and the library.
    A change in one of them builds the place again; a change anywhere else leaves it as it is."""
    lib = os.path.dirname(os.path.abspath(__file__))
    if name in (extra or {}):
        fs = {f for d in own for f in imports([d, *[o for o in own if o != d], lib])}
    else:
        fs = set(imports([lib], getattr(BUILT.get(name), "where", "sets.x").rpartition(".")[0] + ".py"))
    return sorted(f for f in fs if not (os.path.dirname(f) == lib and os.path.basename(f)[:-3] in DRAWN))


def kept(name, folder, texdir, extra=None, opt=None, store=None, own=(), want=None):
    """build, but a finished place is kept in `store` and used again until its own code, the library, its options or the looks it is shown in change.
    own = the folders of the Short and its channel; want = the looks this place is shown in. KEEP_FRESH=1 builds everything new."""
    if want is not None:
        all_, looks.WANT = looks.WANT, set(want)
        try:
            return kept(name, folder, texdir, extra, opt, store, own)
        finally:
            looks.WANT = all_
    lib = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.md5(repr((name, sorted((opt or {}).items(), key=str), looks.STYLE, os.environ.get("SHORT_WORLD_STYLE", ""),
                          json.dumps({k: [looks.LOOKS.get(k), looks.LAMPS.get(k)] for k in sorted(looks.WANT or looks.LOOKS)}, sort_keys=True, default=str))).encode())
    for f in needs(name, extra, own):
        h.update(open(f, "rb").read())
    d = os.path.join(store, f"{name}_{h.hexdigest()[:12]}")
    fresh = bool(os.environ.get("KEEP_FRESH"))
    if os.path.exists(d + "/done") and not fresh:
        os.makedirs(folder, exist_ok=True)
        os.makedirs(texdir, exist_ok=True)
        for e in (".json", ".bin"):
            shutil.copy(f"{d}/{name}{e}", f"{folder}/{name}{e}")
        for f in os.listdir(d + "/tex"):
            if not os.path.exists(f"{texdir}/{f}") or (f.endswith(".key") and open(f"{texdir}/{f}").read() != open(f"{d}/tex/{f}").read()):
                for e in ([".png", "_n.png", "_r.png", "_g.png", ".key"] if f.endswith(".key") else [None]):      # the kept picture and its relief replace an older version
                    a = f if e is None else f[:-4] + e
                    if os.path.exists(f"{d}/tex/{a}"):
                        shutil.copy(f"{d}/tex/{a}", f"{texdir}/{a}")
        q = json.load(open(f"{d}/{name}.json", encoding="utf8"))
        return dict(parts=len(q["parts"]), triangles=0), types.SimpleNamespace(**{k: q.get(k) for k in ("name", "room", "mats", "nodes", "spots", "lamps", "land")})
    if fresh:
        shutil.rmtree(d, ignore_errors=True)
    old = sorted((os.path.join(store, o) for o in (os.listdir(store) if os.path.isdir(store) else []) if o.rpartition("_")[0] == name), key=os.path.getmtime)
    if old and not fresh and os.path.isdir(old[-1] + "/tex"):      # finished pictures of the last version are taken over; those whose recipe changed are painted again
        os.makedirs(texdir, exist_ok=True)
        for f in os.listdir(old[-1] + "/tex"):
            if not os.path.exists(f"{texdir}/{f}"):
                shutil.copy(f"{old[-1]}/tex/{f}", f"{texdir}/{f}")
    info, S = build(name, folder, texdir, extra, opt)
    if getattr(S, "land", None) is not None and S.land_ref() is None:      # a height function that lives only in memory (a lambda) cannot be kept
        return info, S
    tmp = d + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp + "/tex")
    for e in (".json", ".bin"):
        shutil.copy(f"{folder}/{name}{e}", f"{tmp}/{name}{e}")
    for f in set(re.findall(r'"([^"/\\]+)\.png"', open(f"{folder}/{name}.json", encoding="utf8").read())):
        for e in (".png", "_g.png", ".key"):
            if os.path.exists(f"{texdir}/{f}{e}"):
                shutil.copy(f"{texdir}/{f}{e}", f"{tmp}/tex/{f}{e}")
    open(tmp + "/done", "w").write("ok")
    os.replace(tmp, d)
    for o in old[:-1]:                                            # the last version but one is of no more use
        shutil.rmtree(o, ignore_errors=True)
    return info, S
