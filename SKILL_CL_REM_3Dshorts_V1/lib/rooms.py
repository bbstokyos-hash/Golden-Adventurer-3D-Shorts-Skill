"""Rooms: a shell with real walls (panelling, brick, plaster or paper), trim, a window that throws a sunbeam,
a door, a ceiling lamp that lights the room, and furniture sets. The front (towards +z) stays open for the camera.

    room(S, w=8, d=7, h=3.6, wall="panel", floor="planks", furnish="office")

Spots for people: 'middle', 'desk' (office), 'sofa' (parlour), 'window', 'door'.
Moving parts: 'clock_min' and 'clock_hr' (spin them), 'door' (turn it on y to open).
"""
import math
import numpy as np
import cv2
import tex as T
import props as P
import looks
from kit import Mesh, box, cyl, lathe, sphere, tube, ground, trs

INK = .03


def _quad(a, b, c, d, uv=None):
    return Mesh([a, b, c, d], [[0, 1, 2], [0, 2, 3]], uv=uv)


def _clockface(n=512):
    x = np.full((n, n, 3), 0, np.uint8)
    c = n // 2
    cv2.circle(x, (c, c), c - 2, (248, 240, 222), -1, cv2.LINE_AA)
    for k in range(60):
        a = k / 60 * 2 * math.pi
        r0 = c * (.78 if k % 5 == 0 else .86)
        p = (int(c + math.sin(a) * r0), int(c - math.cos(a) * r0))
        q = (int(c + math.sin(a) * c * .92), int(c - math.cos(a) * c * .92))
        cv2.line(x, p, q, (40, 34, 40), 14 if k % 5 == 0 else 4, cv2.LINE_AA)
    cv2.circle(x, (c, c), c - 6, (60, 44, 34), 14, cv2.LINE_AA)
    return x


def _map(w=1024, h=720, seed=7):
    """an old map: coast, rivers, roads and a dashed route; no words"""
    r = np.random.default_rng(seed)
    x = T.done(T.paint("#e9d6a8", "#c9ab72", "#f6e8c4", T.noise(w, 4, seed, 4)[:h, :w]))
    f = T.noise(w, 3, seed + 1, 5)[:h, :w]
    sea = f < .42
    x[sea] = T.done(x[sea] * .55 + np.array(T.rgb("#7fb0c4")) * .45)
    edge = cv2.Canny((sea * 255).astype(np.uint8), 50, 150)
    x[cv2.dilate(edge, np.ones((5, 5))) > 0] = (70, 90, 100)
    for _ in range(5):
        p = r.uniform([0, 0], [w, h])
        pts = [p]
        for _ in range(30):
            p = p + r.normal(0, 14, 2) + [12, 6]
            pts.append(p)
        cv2.polylines(x, [np.int32(pts)], False, (90, 130, 160), 3, cv2.LINE_AA)
    for _ in range(14):
        c = tuple(int(q) for q in r.uniform([40, 40], [w - 40, h - 40]))
        cv2.rectangle(x, (c[0] - 6, c[1] - 6), (c[0] + 6, c[1] + 6), (120, 60, 50), -1)
    route = np.cumsum(r.normal(0, 30, (9, 2)) + [w / 10, h / 14], 0) + [60, 80]
    for a, b in zip(route[:-1], route[1:]):
        for t in np.linspace(0, 1, 6)[:-1:2]:
            cv2.line(x, tuple(int(q) for q in a + (b - a) * t), tuple(int(q) for q in a + (b - a) * (t + .17)), (200, 50, 40), 6, cv2.LINE_AA)
    cv2.circle(x, tuple(int(q) for q in route[-1]), 16, (200, 50, 40), 5, cv2.LINE_AA)
    cv2.rectangle(x, (0, 0), (w - 1, h - 1), (110, 80, 50), 10)
    return x


def mats(S, wall, floor):
    P.mats(S)
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    walls = {
        "panel": lambda: g("panels", T.panels),
        "brick": lambda: g("roombrick", T.bricks, "#a5583f", "#cdbb9c", 2048, 14, 31),
        "plaster": lambda: g("roomplaster", T.blotch, "#e8dcc2", "#cdbb98", "#f6eedc", 1024, 5, 32),
        "paper": lambda: g("roompaper", T.blotch, "#3e8c7c", "#2e6e62", "#58a894", 1024, 5, 33),
    }
    if wall not in walls:
        raise SystemExit(f"no wall called {wall}; there are: {', '.join(walls)}")
    S.mat("rwall", "#ffffff", walls[wall](), 2.4 if wall != "brick" else 3.0, .9, bump=.5)
    S.mat("rpanel", "#ffffff", g("panels_low", T.panels, "#6e4428", 1024, 4, 1, 74), 2.0, .7, bump=.6)
    floors = {
        "planks": lambda: (g("rfloor", T.planks, "#a8713f", 2048, 8, 41), 3.0),
        "checker": lambda: (g("rchecker", T.checker), 2.4),
        "slabs": lambda: (g("rslabs", T.slabs, "#cdb894", "#7c6544", 2048, 5, 42), 4.0),
    }
    if floor not in floors:
        raise SystemExit(f"no floor called {floor}; there are: {', '.join(floors)}")
    f, uv = floors[floor]()
    S.mat("rfloor", "#ffffff", f, uv, .55, bump=.5)
    S.mat("rceil", "#efe2c6", rough=.95)
    S.mat("rbeam", "#fff3cf", T.get(S.texdir, "shaft", T.shaft), 1.0, kind="glow", alpha=.26)
    S.mat("clockface", "#ffffff", g("clockface", _clockface), 1.0, .6)
    S.mat("oldmap", "#ffffff", g("map_old", _map), 1.0, .85)
    S.mat("rug2", "#ffffff", g("rug2", T.weave, "#7d2f36", "#d9a44a", "#253a5a", 1024, 77), 1.0, .95)
    S.mat("leather", "#7a3a26", rough=.55)
    S.mat("fabric", "#3f6e8c", rough=.9)
    S.mat("ember", "#ff8a2a", emit=2.5, kind="glow")
    S.mat("soot", "#1e1820", rough=1)
    S.mat("metal_cab", "#7d8f86", rough=.45, metal=.3)


def shell(S, w, d, h, window=True, door=True):
    """floor, ceiling, three walls with a low panelled band, skirting, rail and cornice; window in the right wall, door in the left"""
    S.add(ground(w + 6, d + 8, 1).move((0, 0, 2)), "rfloor")
    S.add(ground(w, d + 2, 1).move((0, h, 1), (180, 0, 0)), "rceil", shadow=False)
    lo = 1.05
    for side in ("back", "left", "right"):
        if side == "back":
            A, B, n = np.array([-w / 2, 0, -d / 2]), np.array([w / 2, 0, -d / 2]), (0, 0, 1)
        elif side == "left":
            A, B, n = np.array([-w / 2, 0, d / 2 + 1]), np.array([-w / 2, 0, -d / 2]), (1, 0, 0)
        else:
            A, B, n = np.array([w / 2, 0, -d / 2]), np.array([w / 2, 0, d / 2 + 1]), (-1, 0, 0)
        L = float(np.linalg.norm(B - A))
        u = (B - A) / L
        holes = []
        if side == "right" and window:
            holes.append((d / 2 - 1.2 - 2.2, d / 2 - 1.2, 1.0, 2.6))     # (from, to along the wall, bottom, top)
        if side == "left" and door:
            holes.append((1.2, 2.3, 0, 2.2))
        cuts = sorted({0.0, L, *[q for hq in holes for q in hq[:2]]})
        for a, b in zip(cuts[:-1], cuts[1:]):
            hole = next((hq for hq in holes if hq[0] <= a and b <= hq[1]), None)
            bands = [(0, h)] if not hole else [(0, hole[2]), (hole[3], h)]
            for y0, y1 in bands:
                if y1 - y0 < .01:
                    continue
                for (ya, yb, m) in ((y0, min(y1, lo), "rpanel"), (max(y0, lo), y1, "rwall")):
                    if yb - ya > .01:
                        p, q = A + u * a, A + u * b
                        S.add(_quad(p + [0, ya, 0], q + [0, ya, 0], q + [0, yb, 0], p + [0, yb, 0],
                                    uv=[[a, ya], [b, ya], [b, yb], [a, yb]]).outward(p + (q - p) / 2 + np.array(n) * -1 + [0, (ya + yb) / 2, 0]), m)
        yaw = {"back": 0, "left": 90, "right": -90}[side]
        mid = A + u * L / 2 + np.array(n) * .03
        for y, hh, dd in ((0, .16, .05), (lo - .03, .07, .06), (h - .18, .18, .10)):   # skirting, rail, cornice
            S.add(box(L, hh, dd, .012), "wood_dark", (mid[0], y, mid[2]), (0, yaw, 0), ink=.012)
        for (a, b, y0, y1) in holes:                               # frames round the openings
            for s_, at in ((a, 0), (b, 0)):
                p = A + u * s_ + np.array(n) * .05
                S.add(box(.12, y1 - y0 + .1, .12, .01), "cream" if side == "right" else "wood_dark", (p[0], y0, p[2]), (0, yaw, 0), ink=.016)
            p = A + u * (a + b) / 2 + np.array(n) * .05
            S.add(box(b - a + .24, .12, .14, .01), "cream" if side == "right" else "wood_dark", (p[0], y1, p[2]), (0, yaw, 0), ink=.016)
            if side == "right":
                S.add(box(b - a + .3, .07, .3, .01), "cream", (p[0], y0 - .07, p[2]), (0, yaw, 0), ink=.016)
                S.add(box(.06, y1 - y0, .05, .006), "cream", (p[0], y0, p[2]), (0, yaw, 0), ink=.01)
                S.add(box(b - a, .05, .05, .006), "cream", (p[0], (y0 + y1) / 2, p[2]), (0, yaw, 0), ink=.01)
                c = A + u * (a + b) / 2                            # the sunbeam falls in through the window onto the floor
                S.add(Mesh([[c[0], y1, c[2] - (b - a) / 2], [c[0], y1, c[2] + (b - a) / 2], [c[0] - 2.6, 0.02, c[2] + (b - a) / 2 - .6], [c[0] - 2.6, 0.02, c[2] - (b - a) / 2 - .6]],
                                [[0, 1, 2], [0, 2, 3]], uv=[[0, 1], [1, 1], [1, 0], [0, 0]]), "rbeam", shadow=False)
                S.spot("window", (c[0] - 1.0, 0, c[2]), -90)
            else:
                S.node("door", (p[0], 0, A[2] + u[2] * a), (0, 0, 0))
                S.add(box(.06, y1 - y0 - .02, b - a - .04, .01), "wood_red", (0, 0, -(b - a) / 2), node="door", ink=.02)
                S.add(sphere(.04, 8, 6), "brass", (.07, 1.0, -(b - a) + .15), node="door", shadow=False)
                S.spot("door", (p[0] + 1.0, 0, A[2] + u[2] * (a + b) / 2), 90)
    for x in np.linspace(-w / 2 + 1.2, w / 2 - 1.2, 3):           # ceiling beams
        S.add(box(.24, .24, d + 2, .03), "wood_dark", (x, h - .24, 1), ink=.03)
    S.add(tube([(0, h, 0), (0, h - .7, 0)], .012, 5), "iron")      # the ceiling lamp lights the room
    S.add(lathe([(.03, .26), (.34, 0), (.38, 0), (.05, .28)], 20), "leaf_dark", (0, h - .98, 0), ink=.018)
    S.add(sphere(.09, 10, 7), "lamp_on", (0, h - .96, 0), shadow=False)
    S.lamp((0, h - 1.1, 0), "#ffdca0", 6.0, 10.0, ("indoor", "night", "dusk", "firenight", "shop", "stormy", "grey"))


def clock(S, at, r=.34, yaw=0):
    """a wall clock; spin the nodes clock_min and clock_hr"""
    R = trs(at, (0, yaw, 0))
    S.add(cyl(r + .04, .07, seg=28).move(rot=(90, 0, 0)), "wood_dark", at, (0, yaw, 0), ink=.016)
    o = (R @ [0, 0, .075, 1])[:3]
    S.add(Mesh([[-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "clockface", o, (0, yaw, 0), shadow=False)
    q = (R @ [0, 0, .09, 1])[:3]
    for name, L, wd in (("clock_hr", r * .5, .03), ("clock_min", r * .78, .02)):
        S.node(name, q, (0, yaw, 0))
        S.add(box(wd, L, .01, .003), "soot", (0, 0, 0), node=name, shadow=False)
    S.add(cyl(.025, .03, seg=10).move(rot=(90, 0, 0)), "brass", q, (0, yaw, 0), shadow=False)


def chair(S, at, yaw=0, mat="wood_red", cushion="leather"):
    R = trs(at, (0, yaw, 0))
    p = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    for x in (-.2, .2):
        for z in (-.2, .2):
            S.add(box(.05, .46, .05, .008), mat, p(x, 0, z), (0, yaw, 0), ink=.01)
    S.add(box(.5, .07, .5, .02), cushion, p(0, .46, 0), (0, yaw, 0), ink=.014)
    S.add(box(.5, .55, .06, .02), mat, p(0, .5, -.23), (0, yaw, 0), ink=.014)


def sofa(S, at, yaw=0, w=2.2, mat="fabric"):
    R = trs(at, (0, yaw, 0))
    p = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    S.add(box(w, .42, .9, .06), mat, p(0, 0, 0), (0, yaw, 0), ink=.02)
    for k in range(2):
        S.add(box(w / 2 - .08, .16, .74, .07), mat, p((k - .5) * w / 2, .42, .06), (0, yaw, 0), ink=.014)
    S.add(box(w, .55, .22, .08), mat, p(0, .42, -.34), (0, yaw, 0), ink=.018)
    for s in (-1, 1):
        S.add(box(.2, .62, .9, .08), mat, p(s * (w / 2 - .1), 0, 0), (0, yaw, 0), ink=.018)


def cabinet(S, at, yaw=0, drawers=4):
    R = trs(at, (0, yaw, 0))
    p = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    S.add(box(.5, 1.3, .6, .015), "metal_cab", at, (0, yaw, 0), ink=.018)
    for k in range(drawers):
        y = .08 + k * 1.2 / drawers
        S.add(box(.44, 1.2 / drawers - .05, .02, .006), "metal_cab", p(0, y, .3), (0, yaw, 0), ink=.008)
        S.add(box(.12, .025, .03, .004), "silver", p(0, y + 1.2 / drawers * .55, .32), (0, yaw, 0), shadow=False)


def fireplace(S, at, yaw=0):
    """a brick hearth with a glowing fire; it lights the room in dark looks"""
    R = trs(at, (0, yaw, 0))
    p = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    for x in (-.7, .7):
        S.add(box(.36, 1.1, .5, .02), "brick", p(x, 0, 0), (0, yaw, 0), ink=.02)
    S.add(box(1.8, .3, .5, .02), "brick", p(0, 1.1, 0), (0, yaw, 0), ink=.02)
    S.add(box(2.0, .08, .62, .015), "wood_dark", p(0, 1.4, .04), (0, yaw, 0), ink=.016)
    S.add(box(1.05, 1.1, .05, .01), "soot", p(0, 0, -.22), (0, yaw, 0))
    for k in range(3):
        S.add(cyl(.06, .7, seg=8).move(rot=(0, 0, 90)), "trunk", p(0, .07 + k * .05, .05 - k * .06), (0, yaw + 10 * (k - 1), 0), ink=.01)
    for k in range(5):                                            # flame tongues in front of the logs
        S.add(sphere(.09 + .03 * (k % 2), 8, 6, 2.6 - .4 * abs(k - 2)), "ember", p((k - 2) * .15, .22, .14), shadow=False)
    S.lamp(p(0, .6, .8), "#ff9a4a", 5.0, 8.0)


def office(S, w, d, h):
    P.table(S, (0, 0, -.9), 2.2, 1.0, .8, 0, "wood_red")
    P.desk_lamp(S, (-.75, .8, -1.1))
    S.lamp((-.6, 1.2, -1.0), "#ffd08a", 2.5, 5.0)
    P.clutter(S, (.2, .8, -.95), 1.2, .5, 3, ("paper", "book", "mug"))
    chair(S, (0, 0, -1.75))
    S.spot("desk", (0, 0, -1.6), 0)
    P.shelf(S, (-w / 2 + 1.6, 0, -d / 2 + .25), 2.4, h - .5, 0, 11)
    cabinet(S, (w / 2 - .5, 0, -d / 2 + .4))
    cabinet(S, (w / 2 - 1.05, 0, -d / 2 + .4))
    clock(S, (1.5, 2.3, -d / 2 + .03))
    P.frame(S, (-w / 2 + .05, 1.35, -.6), 1.7, 1.2, "oldmap", 90)
    S.add(tube([(w / 2 - .5, 0, -.9), (w / 2 - .5, 1.8, -.9)], .03, 6), "wood_dark", ink=.012)        # coat stand, against the wall and out of the camera's way
    S.add(sphere(.2, 10, 7, 1.3), "cloth_blue", (w / 2 - .5, 1.6, -.85), ink=.012)


def parlour(S, w, d, h):
    fireplace(S, (0, 0, -d / 2 + .25))
    sofa(S, (-.3, 0, 1.0), 180)
    chair(S, (-2.2, 0, -.6), 60, "wood_dark", "leather")
    S.add(Mesh([[-1.8, .012, 1.8], [1.8, .012, 1.8], [1.8, .012, -1.4], [-1.8, .012, -1.4]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "rug2")
    P.table(S, (-.2, 0, -.1), 1.1, .6, .45, 0, "wood_dark")
    clock(S, (0, 2.25, -d / 2 + .31))
    P.frame(S, (-w / 2 + .05, 1.5, -1.2), 1.2, .9, "oldmap", 90)
    P.shelf(S, (w / 2 - 1.4, 0, -d / 2 + .25), 1.8, h - .7, 0, 13)
    S.spot("sofa", (-.3, 0, .2), 180)


def room(S, w=8.0, d=7.0, h=3.6, wall="panel", floor="planks", furnish="office", window=True, door=True):
    S.room = [-w / 2 + .3, w / 2 - .3, .2, h - .2, -d / 2 + .5, d / 2 + 6]
    mats(S, wall, floor)
    looks.dome(S, "indoor")
    for k in ("day", "morning", "sunset", "night"):              # seen through the window
        looks.dome(S, k)
    shell(S, w, d, h, window, door)
    S.spot("middle", (0, 0, .6), 0)
    if furnish:
        {"office": office, "parlour": parlour}[furnish](S, w, d, h)


def _room_place(S):
    o = getattr(S, "opt", {}) or {}
    room(S, o.get("w", 8.0), o.get("d", 7.0), o.get("h", 3.6), o.get("wall", "panel"), o.get("floor", "planks"), o.get("furnish", "office"))


BUILT = {"room": _room_place}
